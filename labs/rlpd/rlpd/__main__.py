"""运行 python -m rlpd --mode hil --trace。"""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import torch

from .control import BOUND, HZ
from .insertion import CONTEXT_DIM, CONTRACT, evaluate, rollout
from .learner import Learner, Recipe
from .replay import Batch, End, Episode, Key, Owner, Replay, Split, transitions


def trace_episode(ep: Episode, learner: Learner) -> dict:
    """用训练后的网络重算首回合的 TD 标签，不计为一次训练。"""
    rows = transitions(ep, CONTEXT_DIM)
    b = Batch.collate(rows, 0)
    with torch.random.fork_rng(devices=[]):
        target, ids, q_min, logp = learner.td_target(b)
    steps = []
    for x, q, lp, y in zip(rows, q_min, logp, target, strict=True):
        discount = 0 if x.terminated else learner.cfg.gamma ** (HZ * x.dt)
        steps.append(dict(
            seq=x.seq, owner=x.owner.value, decision_ms=1000 * x.state.decision_dt.item(),
            elapsed_ms=1000 * x.dt, issued_0=(x.action[0] / BOUND).item(),
            projected_0=x.state.teacher_target(x.action)[0].item() if x.teacher else None,
            reward=x.reward, terminated=x.terminated, discount=discount,
            min_next_q=q.item(), next_logp=lp.item(), target=y.item(),
        ))
    return dict(episode=ep.key.episode, version=ep.key.version, target_heads=ids,
                alpha=learner.log_alpha.exp().item(), backup_entropy=learner.cfg.backup_entropy, steps=steps)


def print_trace(record: dict) -> None:
    print("episode={episode} behavior=v{version} target_heads={target_heads}".format(**record))
    print("alpha={alpha:.6f} backup_entropy={backup_entropy}".format(**record))
    print(" t owner    decision_ms elapsed_ms issued0/B  r  term   gamma*m    min_Q'  log_pi'       y")
    for step in record["steps"]:
        print(("{seq:2} {owner:8} {decision_ms:10.2f} {elapsed_ms:10.2f}"
               " {issued_0:9.4f} {reward:2.0f} {terminated:5d} {discount:9.5f}"
               " {min_next_q:9.4f} {next_logp:8.3f} {target:7.4f}").format(**step))


def run(cfg: Recipe, seed: int, episodes: int, assist: bool, trace: bool = False) -> dict:
    if episodes < 1 or not 0 <= seed < 2**31:
        raise ValueError("invalid episode count or seed")
    torch.manual_seed(seed)
    replay = Replay(CONTRACT, CONTEXT_DIM, seed, dual_write=cfg.dual_write)
    # 按回合分区。用于选择固定修正和最终评估的 reset 都在训练范围以外。
    for i in range(16):
        replay.ingest(rollout(Key(f"demo-{i}", Split.OFFLINE, CONTRACT, 0), seed + i))
    agent = Learner(replay.seeds[0].state.vector().numel(), cfg)
    history = []
    for i in range(episodes):
        # 回合内 learner 不更新，故 rollout 使用固定快照。v0 精确等于冻结先验。
        key = Key(f"live-{i}", Split.ONLINE, CONTRACT, agent.pi_steps)
        ep = rollout(key, seed + 100 + i, agent.actor if agent.pi_steps else None,
                     assist=assist and i % 3 == 0)
        if i == 0:
            first = ep
        n = replay.ingest(ep)
        metrics = agent.train_new(replay)
        history.append(dict(episode=i, behavior_version=key.version, accepted=n,
                            takeover_steps=sum(f.owner == Owner.HUMAN for f in ep.frames),
                            success=ep.end == End.SUCCESS, q_steps=agent.q_steps,
                            pi_steps=agent.pi_steps, last=metrics))

    record = trace_episode(first, agent)
    if trace:
        print_trace(record)
    # 评测案例与训练预算解耦。每种训练种子对应固定且独立的一组测试案例。
    evaluation = evaluate(agent.actor, agent.pi_steps, start=10_000_000_000 + 100 * seed)
    assisted = [x for x in history if x["takeover_steps"] > 0]
    outcomes = dict(assisted_episodes=len(assisted), assisted_successes=sum(x["success"] for x in assisted),
                    unassisted_episodes=len(history) - len(assisted),
                    unassisted_successes=sum(x["success"] for x in history if not x["takeover_steps"]))
    return dict(scope="synthetic-only", contract=CONTRACT, seed=seed, recipe=asdict(cfg), assistance=assist,
                offline=len(replay.seeds), online=replay.new_online, q_steps=agent.q_steps,
                pi_steps=agent.pi_steps, realized_utd=agent.q_steps / replay.new_online,
                training_outcomes=outcomes, history=history, trace=record, evaluation=evaluation)


def main():
    parser = argparse.ArgumentParser(description="单机 RLPD 插孔教具，仅合成数据")
    parser.add_argument("--mode", choices=["rlpd", "hil"], default="rlpd")
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--utd", type=int, default=2)
    parser.add_argument("--ensemble", type=int)
    parser.add_argument("--subset", type=int)
    parser.add_argument("--actor-every", type=int, help="默认等于 utd")
    parser.add_argument("--online-fraction", type=float, default=0.5)
    parser.add_argument("--bc-weight", type=float)
    parser.add_argument("--prior-weight", type=float)
    for name in ("backup-entropy", "layer-norm", "dual-write", "assist", "actor-min"):
        parser.add_argument("--" + name, action=argparse.BooleanOptionalAction)
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cfg = Recipe.hil() if args.mode == "hil" else Recipe()
    options = {k: v for k, v in vars(args).items() if hasattr(cfg, k) and v is not None}
    options.setdefault("actor_every", args.utd)
    cfg = replace(cfg, **options)
    assist = args.mode == "hil" if args.assist is None else args.assist
    result = run(cfg, args.seed, args.episodes, assist, args.trace)
    print(json.dumps({k: result[k] for k in ("scope", "offline", "online", "q_steps",
                                               "pi_steps", "realized_utd")}))
    print("last batch", json.dumps(result["history"][-1]["last"]))
    print("training", json.dumps(result["training_outcomes"]))
    print("held-out", json.dumps({k: v for k, v in result["evaluation"].items() if k != "paired"}))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
