import math
import unittest
from dataclasses import replace
from unittest.mock import patch

import torch
from torch import nn

from rlpd.__main__ import run
from rlpd.control import ARM, BOUND, GRIP, HZ, RATE, State
from rlpd.insertion import CONTRACT, CONTEXT_DIM, rollout
from rlpd.learner import Actor, Learner, Recipe, bellman
from rlpd.replay import Batch, Key, Replay, Split


def buffer():
    replay = Replay(CONTRACT, CONTEXT_DIM, seed=11)
    for split in (Split.OFFLINE, Split.ONLINE):
        replay.ingest(rollout(Key(split.value, split, CONTRACT, 0), 107))
    return replay


def setUpModule():
    torch.set_num_threads(1)


class ControlTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9)
        self.s = State(torch.randn(48, 4), torch.randn(48, 14),
                       torch.randint(-1, 2, (48, 12)).float(),
                       torch.tensor([0.01, 1 / HZ, 0.05, 0.1] * 12))
        self.u = torch.rand(48, 12) * 2 - 1

    def test_reserved_grippers_absolute_and_slew_bounds(self):
        a, d = self.s.compose(self.u)
        self.assertTrue(torch.equal(a[:, GRIP], self.s.base[:, GRIP]))
        self.assertLessEqual(d.abs().max(), 1.0)
        self.assertTrue(((d - self.s.previous).abs() * BOUND <= RATE * self.s.decision_dt[:, None] + 1e-7).all())
        torch.testing.assert_close(a[:, ARM] - self.s.base[:, ARM], d * BOUND)

    def test_tanh_jacobian_and_saturation(self):
        actor = Actor(self.s.vector().shape[-1])
        with torch.no_grad():
            actor.mu.bias.fill_(0.8)
            _, logp, _ = actor(self.s, deterministic=True)
            expected = len(ARM) * (2 - math.log(2 * math.pi) / 2 - math.log(1 - math.tanh(0.8)**2))
            torch.testing.assert_close(logp, torch.full_like(logp, expected))
            actor.mu.bias.fill_(60)
            self.assertTrue(torch.isfinite(actor(self.s)[1]).all())


class LearningTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(37)
        self.replay = buffer()
        self.cfg = Recipe(ensemble=4, batch_size=8)
        self.b = self.replay.sample(8, 0.5)
        self.agent = Learner(self.b.state.vector().shape[-1], self.cfg)

    def test_hand_calculated_targets_and_no_broadcast(self):
        x = self.replay.online[0]
        live = replace(x, dt=2/HZ, reward=0.0)
        trunc = replace(x, dt=1/HZ, reward=0.0, truncated=True)
        terminal = replace(x, dt=1/HZ, reward=1.0, terminated=True)
        b = Batch.collate([live, trunc, terminal], 1)
        q = torch.tensor([[2., 4., 6.], [3., 2., 5.]], requires_grad=True)
        lp = torch.full((3,), -2.0)
        cfg = replace(self.cfg, gamma=0.5)
        y = bellman(b, q, lp, torch.tensor(0.5), cfg)
        torch.testing.assert_close(y, torch.tensor([0.75, 1.5, 1.0]))
        self.assertFalse(y.requires_grad)
        y = bellman(b, q, lp, torch.tensor(0.5), replace(cfg, backup_entropy=False))
        torch.testing.assert_close(y, torch.tensor([0.5, 1.0, 1.0]))
        with self.assertRaises(ValueError):
            bellman(b, q, lp[:, None], torch.tensor(0.1), cfg)

    def test_target_subset_shared_and_next_frame_used(self):
        agent = self.agent
        with torch.no_grad():
            for i, head in enumerate(agent.target.heads):
                head[-1].weight.zero_()
                head[-1].bias.fill_(i)
        with patch.object(agent.actor, "forward", wraps=agent.actor.forward) as actor:
            seen = set()
            for _ in range(10):
                y, ids, qmin, lp = agent.td_target(self.b)
                self.assertIs(actor.call_args.args[0], self.b.next_state)
                self.assertEqual(len(set(ids)), 2)
                self.assertTrue((qmin == min(ids)).all())
                self.assertFalse(y.requires_grad or lp.requires_grad)
                seen.add(tuple(sorted(ids)))
            self.assertGreater(len(seen), 1)

    def test_all_heads_updated_polyak_exact_actor_unchanged(self):
        agent = self.agent
        old = [p.detach().clone() for p in agent.target.parameters()]
        actor_before = [p.detach().clone() for p in agent.actor.parameters()]
        with patch.object(agent.q, "forward", wraps=agent.q.forward) as critic:
            agent.critic_step(self.b)
            self.assertIs(critic.call_args.args[1], self.b.action)
        for head in agent.q.heads:
            self.assertGreater(head[-1].weight.grad.abs().sum(), 0)
        for p, target, q in zip(old, agent.target.parameters(), agent.q.parameters(), strict=True):
            self.assertIsNone(target.grad)
            torch.testing.assert_close(target, p.lerp(q.detach(), self.cfg.tau))
        for p, after in zip(actor_before, agent.actor.parameters(), strict=True):
            self.assertTrue(torch.equal(p, after))

    def test_actor_gradient_passes_through_frozen_q_and_temperature_is_separate(self):
        class LinearQ(nn.Module):
            def __init__(self):
                super().__init__()
                self.scale = nn.Parameter(torch.tensor(1.0))

            def forward(self, s, a):
                x = self.scale * a[:, 0] / BOUND
                return torch.stack((x, 2 * x))

        agent = self.agent
        agent.q = LinearQ()
        with torch.no_grad():
            agent.log_alpha.fill_(-25)
        p = agent.log_alpha.item()
        metrics = agent.actor_step(self.b)
        self.assertGreater(agent.actor.mu.bias[0].item(), 0)
        self.assertIsNone(agent.q.scale.grad)
        self.assertTrue(agent.q.scale.requires_grad)
        self.assertEqual(agent.log_alpha.item() > p, metrics["entropy"] < self.cfg.target_entropy)

    def test_update_budget_fresh_batches_and_no_double_spending(self):
        cfg = replace(self.cfg, utd=3, actor_every=2, layer_norm=False)
        agent = Learner(self.b.state.vector().shape[-1], cfg)
        self.assertFalse(any(isinstance(m, nn.LayerNorm) for m in agent.q.modules()))
        with patch.object(self.replay, "sample", wraps=self.replay.sample) as draw:
            agent.train_new(self.replay)
            self.assertEqual(agent.q_steps, 3 * self.replay.new_online)
            self.assertEqual(agent.pi_steps, agent.q_steps // 2)
            self.assertEqual(draw.call_count, agent.q_steps)
            self.assertEqual(agent.train_new(self.replay), {})
            self.assertEqual(draw.call_count, agent.q_steps)

    def test_smoke_reproducible_and_evaluation_disjoint_from_training(self):
        cfg = replace(Recipe.hil(), batch_size=8)
        short = run(cfg, seed=7, episodes=1, assist=True)
        self.assertEqual(short, run(cfg, seed=7, episodes=1, assist=True))
        long = run(cfg, seed=7, episodes=2, assist=True)
        self.assertEqual(short["history"][0], long["history"][0])
        self.assertEqual(short["online"], short["history"][0]["accepted"])
        self.assertGreater(short["history"][0]["takeover_steps"], 0)
        self.assertEqual(short["training_outcomes"]["assisted_successes"], 1)
        self.assertEqual(short["training_outcomes"]["unassisted_successes"], 0)
        sides = short["evaluation"]["by_side"]
        self.assertEqual([sides[k]["cases"] for k in ("left", "right")], [16, 16])
        self.assertEqual(sum(x["successes"]["actor"] for x in sides.values()),
                         short["evaluation"]["successes"]["actor"])
        self.assertEqual(long["history"][1]["behavior_version"], short["pi_steps"])
        for a, b in zip(short["evaluation"]["paired"], long["evaluation"]["paired"], strict=True):
            self.assertEqual((a["seed"], a["frozen"], a["fixed"]), (b["seed"], b["frozen"], b["fixed"]))

    def test_report_reconstructs_the_recorded_targets(self):
        for cfg in (self.cfg, Recipe.hil()):
            record = run(cfg, seed=7, episodes=1, assist=True)["trace"]
            self.assertEqual([x["owner"] for x in record["steps"][-3:]], ["policy", "human", "human"])
            for x in record["steps"]:
                q = x["min_next_q"]
                if record["backup_entropy"]:
                    q -= record["alpha"] * x["next_logp"]
                self.assertAlmostEqual(x["target"], x["reward"] + x["discount"] * q, places=6)
            self.assertEqual(record["steps"][-1]["target"], 1.0)
            self.assertLess(record["steps"][5]["projected_0"], record["steps"][5]["issued_0"])
