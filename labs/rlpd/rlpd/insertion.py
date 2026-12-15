"""可重复的接触阶段教具。无真实机械臂动力学，偏移与进度只用于检验数据闭环。"""

import random

import torch
from torch import Tensor

from .control import ARM, BOUND, GRIP, HZ, FrozenPrior, PriorStep, State
from .learner import Actor
from .replay import End, Episode, Frame, Key, Owner, Split

CONTRACT = "synthetic-insertion/frozen-v1/scales-v1/terminal-dwell-v1"
CONTEXT_DIM = 4
HORIZON = 10


def frozen(sensors: Tensor, now_ns: int) -> PriorStep:
    # 底座保持抓持并尝试向前，横向存在未校正的相对偏差。
    base = torch.zeros(14)
    base[GRIP] = 0.7
    base[[1, 8]] = 0.3 * BOUND
    return PriorStep(sensors, base, now_ns)


def supervisor(s: State) -> Tensor:
    # 模拟操作者读带噪的对齐误差和位置。其命令可以在一步可达集合以外。
    error, position = s.context[:2] / 4
    correction = position + error.clamp(-0.11, 0.11)
    action = s.base.clone()
    action[0] += correction * BOUND
    action[7] -= correction * BOUND
    return action


@torch.no_grad()
def rollout(key: Key, seed: int, actor: Actor | None = None, *, assist: bool = False,
            fixed: float = 0.0, prior: FrozenPrior = frozen) -> Episode:
    """actor=None 表示给定常量 unit 的基线。seed 奇偶决定偏移方向。"""
    if not -1 <= fixed <= 1 or (key.split != Split.ONLINE and assist):
        raise ValueError("bad baseline or intervention in eval/offline")
    rng = random.Random(seed)
    socket = (1 if seed % 2 else -1) * rng.uniform(0.04, 0.26)
    position, dwell = 0.0, 0
    t_ns, decision_dt = 1_000_000_000, 1 / HZ
    previous = torch.zeros(len(ARM))
    frames = []
    for t in range(HORIZON + 1):
        # 合成任务假设接触进度可测。末帧是复位前的观测，真实 socket 不传给策略。
        error = socket - position + rng.gauss(0, 0.006)
        sensors = torch.tensor([4 * error, 4 * position, dwell / 2, (HORIZON - t) / HORIZON])
        p = prior(sensors, t_ns)
        if p.ready_ns > t_ns:
            raise ValueError("prior not available yet")
        takeover = assist and 5 <= t < HORIZON and dwell < 2
        if takeover:
            previous = torch.zeros_like(previous)
        s = State(p.context, p.base, previous, torch.tensor(decision_dt))
        if dwell == 2 or t == HORIZON:
            frames.append(Frame(key, t, t_ns, p.ready_ns, s))
            break

        if key.split == Split.OFFLINE or takeover:
            owner = Owner.DEMO if key.split == Split.OFFLINE else Owner.HUMAN
            issued = supervisor(s)
        else:
            owner = Owner.POLICY
            if actor is None:
                unit = torch.zeros(len(ARM))
                unit[0], unit[6] = fixed, -fixed
                issued, previous = s.compose(unit)
            else:
                issued, _, previous = actor(s, deterministic=key.split == Split.EVAL)

        # 下级接受命令后才记行。传感器反馈 position 与 issued 是不同变量。
        frames.append(Frame(key, t, t_ns, p.ready_ns, s, issued, owner))
        lateral = float((issued[0] - issued[7]) / (2 * BOUND))
        position = 0.2 * position + 0.8 * lateral
        dwell = dwell + 1 if abs(position - socket) < 0.072 else 0
        elapsed_ns = rng.randint(27_000_000, 40_000_000)
        t_ns += elapsed_ns
        decision_dt = elapsed_ns / 1e9

    success = dwell == 2
    return Episode(key, tuple(frames), End.SUCCESS if success else End.FAILURE,
                   success_ns=t_ns if success else None)


def evaluate(actor: Actor, version: int, start: int, cases: int = 32) -> dict:
    """开发集选定固定修正，保留集一次性配对比较。每次评测都禁止接管与探索。"""
    def trial(seed: int, name: str, model: Actor | None = None, fixed: float = 0.0) -> int:
        k = Key(f"{name}-{seed}", Split.EVAL, CONTRACT, version if model else 0)
        return int(rollout(k, seed, model, fixed=fixed).end == End.SUCCESS)

    grid = [0.0, -0.25, 0.25, -0.5, 0.5, -0.75, 0.75, -1.0, 1.0]
    best = max(grid, key=lambda u: sum(trial(i, "dev", fixed=u) for i in range(start - 16, start)))
    paired = [dict(seed=i, side="right" if i % 2 else "left",
                   frozen=trial(i, "base"), fixed=trial(i, "fixed", fixed=best),
                   actor=trial(i, "actor", actor)) for i in range(start, start + cases)]
    def successes(rows):
        return {name: sum(x[name] for x in rows) for name in ("frozen", "fixed", "actor")}

    by_side = {}
    for side in ("left", "right"):
        subset = [x for x in paired if x["side"] == side]
        by_side[side] = dict(cases=len(subset), successes=successes(subset))
    return dict(fixed_unit=best, cases=cases, successes=successes(paired), by_side=by_side, paired=paired)
