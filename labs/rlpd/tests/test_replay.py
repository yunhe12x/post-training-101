import unittest
from dataclasses import replace

import torch

from rlpd.control import BOUND
from rlpd.insertion import CONTRACT, CONTEXT_DIM, rollout
from rlpd.replay import End, Key, Owner, Replay, Split, transitions


def episode(name="trial", split=Split.ONLINE, assist=False):
    # 初态偏移足以让零修正卡住，脚本接管可恢复。
    return rollout(Key(name, split, CONTRACT, 3), 107, assist=assist)


def replace_frame(ep, i, **kwargs):
    frames = list(ep.frames)
    frames[i] = replace(frames[i], **kwargs)
    return replace(ep, frames=tuple(frames))


class ReplayTest(unittest.TestCase):
    def setUp(self):
        self.ep = episode(assist=True)
        self.buf = Replay(CONTRACT, CONTEXT_DIM, seed=13, dual_write=True)

    def test_handover_does_not_terminate_and_terminal_reward_occurs_once(self):
        rows = transitions(self.ep, CONTEXT_DIM)
        self.assertEqual([row.reward for row in rows], [0.0] * (len(rows) - 1) + [1.0])
        self.assertEqual(sum(x.terminated for x in rows), 1)
        self.assertEqual(rows[4].owner, Owner.POLICY)
        self.assertEqual(rows[5].owner, Owner.HUMAN)
        self.assertFalse(rows[4].terminated or rows[5].terminated)
        self.assertAlmostEqual(rows[4].dt, rows[5].state.decision_dt.item())
        self.assertNotAlmostEqual(rows[4].dt, rows[4].state.decision_dt.item())

    def test_critic_sees_original_override_only_bc_can_project(self):
        command = self.ep.frames[5].issued.clone()
        command[0], command[6] = 3 * BOUND, 0.25
        ep = replace_frame(self.ep, 5, issued=command)
        self.buf.ingest(ep)
        x = self.buf.online[5]
        self.assertTrue(torch.equal(x.action, command))
        center, radius = x.state.reachable()
        self.assertAlmostEqual(x.state.teacher_target(x.action)[0].item(), (center[0] + radius).item())
        command.zero_()
        self.assertAlmostEqual(x.action[0].item(), 3 * BOUND)

    def test_unusable_episodes_are_atomic(self):
        ep = self.ep
        f = ep.frames[2]
        bad = [
            replace(ep, sealed=False), replace(ep, success_ns=None),
            replace(ep, success_ns=ep.frames[1].t_ns),
            replace_frame(ep, 2, key=replace(f.key, version=4)),
            replace_frame(ep, 2, key=replace(f.key, episode="reset")),
            replace_frame(ep, 2, seq=7), replace_frame(ep, 2, ready_ns=f.t_ns + 1),
            replace_frame(ep, 2, issued=None), replace_frame(ep, 2, issued=torch.ones(14)),
            replace_frame(ep, 2, issued=torch.full((14,), torch.nan)),
            replace_frame(ep, 2, t_ns=ep.frames[1].t_ns + 100_000_001),
            replace_frame(ep, 2, t_ns=ep.frames[1].t_ns, ready_ns=ep.frames[1].t_ns),
            replace_frame(ep, 2, state=f.state._replace(previous=torch.ones(12))),
            replace(ep, key=replace(ep.key, contract="other-prior")),
            episode("reserved", Split.EVAL),
        ]
        for i, invalid in enumerate(bad):
            with self.subTest(i=i), self.assertRaises(ValueError):
                self.buf.ingest(invalid)
        self.assertEqual((self.buf.online, self.buf.prior, self.buf.new_online, self.buf.seen),
                         ([], [], 0, set()))
        self.buf.ingest(ep)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.buf.ingest(ep)

    def test_failure_is_data_and_truncation_retains_final_observation(self):
        failure = episode()
        self.assertEqual(failure.end, End.FAILURE)
        self.buf.ingest(failure)
        self.assertTrue(self.buf.online[-1].terminated)
        self.assertEqual(sum(x.reward for x in self.buf.online), 0)
        cut = transitions(replace(failure, end=End.TRUNCATED), CONTEXT_DIM)[-1]
        self.assertFalse(cut.terminated)
        self.assertTrue(cut.truncated)
        self.assertTrue(torch.equal(cut.next_state.vector(), failure.frames[-1].state.vector()))

    def test_double_membership_changes_provenance_but_not_online_count(self):
        n = self.buf.ingest(self.ep)
        # 只写入一个有接管的在线回合。先验池中此时全部是接管，无离线行。
        self.assertEqual(self.buf.new_online, n)
        self.assertIs(self.buf.prior[0], self.buf.online[5])
        self.assertFalse(any(x.owner == Owner.POLICY for x in self.buf.prior))
        b = self.buf.sample(64, 0.5)
        self.assertEqual((b.n_prior, b.audit()["offline_rows"]), (32, 0))
        self.assertTrue(b.teacher[:32].all())
        self.assertLessEqual(b.audit()["unique_rows"], n)

    def test_strict_two_pools_quota_and_offline_is_not_automatically_teacher(self):
        buf = Replay(CONTRACT, CONTEXT_DIM, seed=23)
        buf.ingest(self.ep)
        with self.assertRaises(RuntimeError):
            buf.sample(16, 0.5)
        demo = episode("old", Split.OFFLINE)
        frames = tuple(replace(f, owner=Owner.LOGGED) if f.issued is not None else f for f in demo.frames)
        buf.ingest(replace(demo, frames=frames))
        for size, fraction, expected in [(9, 0.5, 5), (8, 0.75, 6), (2, 0.001, 1)]:
            b = buf.sample(size, fraction)
            self.assertEqual(b.audit()["online_draws"], expected)
            self.assertEqual(b.audit()["offline_rows"], size - expected)
            self.assertFalse(b.teacher[:b.n_prior].any())
        for fraction in (-1, 0, 1, 2):
            with self.assertRaises(ValueError):
                buf.sample(4, fraction)

    def test_fifo_eviction_removes_both_references(self):
        buf = Replay(CONTRACT, CONTEXT_DIM, 0, dual_write=True, capacity=3)
        buf.ingest(episode("demo", Split.OFFLINE))
        n = buf.ingest(self.ep)
        self.assertGreater(len(buf.prior), len(buf.seeds))
        n += buf.ingest(episode("fail"))
        self.assertEqual(buf.new_online, n)
        self.assertEqual(len(buf.prior), len(buf.seeds))
        self.assertEqual(len(buf.online), 3)

    def test_eval_rejects_assistance_and_future_prior(self):
        key = Key("reserved", Split.EVAL, CONTRACT, 0)
        with self.assertRaises(ValueError):
            rollout(key, 107, assist=True)
        from rlpd.insertion import frozen

        def late(sensors, now_ns):
            return replace(frozen(sensors, now_ns), ready_ns=now_ns + 1)

        with self.assertRaisesRegex(ValueError, "not available"):
            rollout(key, 107, prior=late)
