"""从封存回合构造一步转移。先验证完整回合，再一次性写入，绝不跨 reset 拼接。"""

import random
from dataclasses import dataclass
from enum import StrEnum

import torch
from torch import Tensor

from .control import ARM, BOUND, GRIP, State


class Split(StrEnum):
    OFFLINE = "offline"
    ONLINE = "online"
    EVAL = "eval"


class Owner(StrEnum):
    DEMO = "demo"
    LOGGED = "logged"   # 旧策略轨迹可以作为离线数据，但没有人工示范标签
    POLICY = "policy"
    HUMAN = "human"
    FALLBACK = "fallback"


class End(StrEnum):
    SUCCESS = "success"
    FAILURE = "failure"      # 任务本身的失败，含有明确时限的任务到期
    TRUNCATED = "truncated"  # 外部截断，必须有 reset 前最后一帧


@dataclass(frozen=True)
class Key:
    episode: str
    split: Split
    contract: str  # 应绑定任务、先验、处理器、控制坐标、奖励和时序版本
    version: int   # 回合开始锁定的行为策略版本，非 learner 的当前步数


@dataclass(frozen=True)
class Frame:
    key: Key
    seq: int
    t_ns: int
    ready_ns: int
    state: State
    issued: Tensor | None = None  # 只接受已提交给下级控制器的目标
    owner: Owner | None = None    # 最后一帧只作 successor


@dataclass(frozen=True)
class Episode:
    key: Key
    frames: tuple[Frame, ...]
    end: End
    success_ns: int | None = None
    sealed: bool = True


@dataclass(frozen=True)
class Transition:
    key: Key
    seq: int
    state: State
    action: Tensor
    owner: Owner
    reward: float
    dt: float
    next_state: State
    terminated: bool
    truncated: bool

    @property
    def teacher(self) -> bool:
        return self.owner in (Owner.DEMO, Owner.HUMAN)


def check_vector(x: Tensor, shape: tuple[int, ...]) -> None:
    if x.shape != shape or x.dtype != torch.float32 or not torch.isfinite(x).all():
        raise ValueError(f"expected finite float32 {shape}")


def transitions(ep: Episode, context_dim: int) -> list[Transition]:
    frames = ep.frames
    if not ep.sealed or not ep.key.episode or len(frames) < 2 or not isinstance(ep.end, End):
        raise ValueError("unsealed or missing final observation")
    if ep.end == End.SUCCESS:
        if ep.success_ns is None or not frames[-2].t_ns < ep.success_ns <= frames[-1].t_ns:
            raise ValueError("success requires fresh confirmation in last interval")
    elif ep.success_ns is not None:
        raise ValueError("inconsistent outcome")
    states = []
    for i, f in enumerate(frames):
        if f.key != ep.key or f.seq != i or f.ready_ns > f.t_ns:
            raise ValueError("identity, sequence or prior availability mismatch")
        for x, shape in zip(f.state, [(context_dim,), (14,), (12,), ()], strict=True):
            check_vector(x, shape)
        if f.state.previous.abs().max() > 1 or not 0 < f.state.decision_dt <= 0.1:
            raise ValueError("invalid residual history or decision interval")
        # 采集端可能复用张量缓冲区，回放独占副本。
        states.append(State(*(x.detach().clone() for x in f.state)))

    if frames[-1].issued is not None or frames[-1].owner is not None:
        raise ValueError("last frame must be observation-only")
    result = []
    for i, (f, nxt) in enumerate(zip(frames, frames[1:])):
        if f.issued is None or not isinstance(f.owner, Owner):
            raise ValueError("missing committed command")
        if (ep.key.split == Split.OFFLINE) != (f.owner in (Owner.DEMO, Owner.LOGGED)):
            raise ValueError("mismatched offline/online attribution")
        check_vector(f.issued, (14,))
        if f.owner in (Owner.POLICY, Owner.FALLBACK):
            c, r = f.state.reachable()
            offset = (f.issued[ARM] - f.state.base[ARM]) / BOUND
            if not torch.equal(f.issued[GRIP], f.state.base[GRIP]) or ((offset - c).abs() > r + 1e-5).any():
                raise ValueError("command violates residual contract")
            if nxt.owner != Owner.HUMAN and not torch.allclose(offset, nxt.state.previous, atol=1e-5):
                raise ValueError("next residual does not match committed command")
        elapsed = nxt.t_ns - f.t_ns
        if not 0 < elapsed <= 100_000_000:
            raise ValueError("non-monotonic time or gap over 100 ms")
        last = i == len(frames) - 2
        result.append(Transition(
            ep.key, i, states[i], f.issued.detach().clone(), f.owner,
            float(last and ep.end == End.SUCCESS), elapsed / 1e9, states[i + 1],
            last and ep.end != End.TRUNCATED, last and ep.end == End.TRUNCATED,
        ))
    return result


@dataclass(frozen=True)
class Batch:
    state: State
    action: Tensor
    reward: Tensor
    elapsed: Tensor
    next_state: State
    terminated: Tensor
    teacher: Tensor
    rows: tuple[Transition, ...]  # 用来追溯每次抽样
    n_prior: int                 # 前 n_prior 行从先验数据池抽取

    @classmethod
    def collate(cls, rows: list[Transition], n_prior: int) -> "Batch":
        return cls(
            State.stack([x.state for x in rows]), torch.stack([x.action for x in rows]),
            torch.tensor([x.reward for x in rows]), torch.tensor([x.dt for x in rows]),
            State.stack([x.next_state for x in rows]), torch.tensor([x.terminated for x in rows]),
            torch.tensor([x.teacher for x in rows]), tuple(rows), n_prior,
        )

    def audit(self) -> dict[str, int]:
        return {
            "prior_draws": self.n_prior, "online_draws": len(self.rows) - self.n_prior,
            "offline_rows": sum(x.key.split == Split.OFFLINE for x in self.rows),
            "takeover_rows": sum(x.owner == Owner.HUMAN for x in self.rows),
            "unique_rows": len({(x.key.episode, x.seq) for x in self.rows}),
        }


class Replay:
    def __init__(self, contract: str, context_dim: int, seed: int, *,
                 dual_write: bool = False, capacity: int = 200_000):
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.contract, self.context_dim = contract, context_dim
        self.dual_write, self.capacity = dual_write, capacity
        self.rng = random.Random(seed)
        self.seen: set[str] = set()
        self.seeds: list[Transition] = []
        self.online: list[Transition] = []
        self.prior: list[Transition] = []
        self.new_online = 0

    def ingest(self, ep: Episode) -> int:
        k = ep.key
        if k.split not in (Split.OFFLINE, Split.ONLINE) or k.contract != self.contract:
            raise ValueError("eval data or incompatible contract")
        if k.episode in self.seen:
            raise ValueError("duplicate episode")
        rows = transitions(ep, self.context_dim)
        self.seen.add(k.episode)
        if k.split == Split.OFFLINE:
            self.seeds.extend(rows)
        else:
            self.online.extend(rows)
            del self.online[:-self.capacity]
            self.new_online += len(rows)  # 一次实际执行只增加一次 UTD 分母
        # 双池只共享索引引用，过期的接管同时移出两个池。教学版按回合重建索引。
        self.prior = self.seeds + [x for x in self.online if self.dual_write and x.owner == Owner.HUMAN]
        return len(rows)

    def sample(self, size: int, online_fraction: float) -> Batch:
        if size < 2 or not 0 < online_fraction < 1:
            raise ValueError("mixed replay requires both sources")
        if not self.prior or not self.online:
            raise RuntimeError("wait for prior and online data")
        n_online = max(1, min(size - 1, int(size * online_fraction + 0.5)))
        n_prior = size - n_online
        draws = self.rng.choices(self.prior, k=n_prior) + self.rng.choices(self.online, k=n_online)
        return Batch.collate(draws, n_prior)
