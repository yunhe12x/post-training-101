"""从一条已下发命令，到一次 RLPD 更新。列向量均为 [B]，集成 Q 为 [E,B]。"""

import math
from copy import deepcopy
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .control import ARM, HZ, SCALE, State
from .replay import Batch, Replay


@dataclass(frozen=True)
class Recipe:
    ensemble: int = 10
    subset: int = 2
    layer_norm: bool = True
    batch_size: int = 64
    online_fraction: float = 0.5
    utd: int = 2              # 每新增一条在线转移，进行几次 critic 优化
    actor_every: int = 2      # 每几次 critic 优化，更新一次 actor 和温度
    gamma: float = 0.9932883883792687
    tau: float = 0.005
    backup_entropy: bool = True
    actor_min: bool = False
    dual_write: bool = False
    bc_weight: float = 0.0
    prior_weight: float = 0.0
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    alpha_init: float = 0.001
    target_entropy: float = -len(ARM) / 2

    @classmethod
    def hil(cls) -> "Recipe":
        return cls(ensemble=2, actor_min=True, backup_entropy=False, dual_write=True,
                   bc_weight=1.0, prior_weight=0.01)

    def __post_init__(self):
        if not (1 <= self.subset <= self.ensemble and 0 < self.gamma <= 1 and 0 < self.tau <= 1):
            raise ValueError("invalid ensemble or discount")
        if min(self.utd, self.actor_every) < 1 or self.batch_size < 2 or not 0 < self.online_fraction < 1:
            raise ValueError("invalid update schedule or batch")
        if min(self.alpha_init, self.actor_lr, self.critic_lr) <= 0 or min(self.bc_weight, self.prior_weight) < 0:
            raise ValueError("invalid optimizer or auxiliary loss")


class Actor(nn.Module):
    def __init__(self, obs_dim: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh())
        self.mu = nn.Linear(64, len(ARM))
        self.log_std = nn.Linear(64, len(ARM))
        nn.init.zeros_(self.mu.weight)
        nn.init.zeros_(self.mu.bias)
        nn.init.zeros_(self.log_std.weight)
        nn.init.constant_(self.log_std.bias, -2)

    def forward(self, s: State, deterministic: bool = False) -> tuple[Tensor, Tensor, Tensor]:
        h = self.net(s.vector())
        mean, log_std = self.mu(h), self.log_std(h).clamp(-5, -0.3)
        dist = torch.distributions.Normal(mean, log_std.exp())
        z = mean if deterministic else dist.rsample()
        # 熵定义在 12 维 unit 空间，不对 14 维含确定性夹爪的命令求密度。
        log_det = 2 * (math.log(2) - z - F.softplus(-2 * z))
        logp = (dist.log_prob(z) - log_det).sum(-1)
        command, residual = s.compose(z.tanh())
        return command, logp, residual


class Critics(nn.Module):
    def __init__(self, obs_dim: int, cfg: Recipe):
        super().__init__()

        def head():
            def norm():
                return nn.LayerNorm(64) if cfg.layer_norm else nn.Identity()

            return nn.Sequential(
                nn.Linear(obs_dim + 14, 64), norm(), nn.ReLU(),
                nn.Linear(64, 64), norm(), nn.ReLU(), nn.Linear(64, 1),
            )

        self.heads = nn.ModuleList(head() for _ in range(cfg.ensemble))

    def forward(self, state: State, action: Tensor, ids: list[int] | None = None) -> Tensor:
        x = torch.cat((state.vector(), action / SCALE), -1)
        selected = range(len(self.heads)) if ids is None else ids
        return torch.stack([self.heads[i](x).squeeze(-1) for i in selected])


@torch.no_grad()
def bellman(
    batch: Batch, next_q: Tensor, next_logp: Tensor, alpha: Tensor, cfg: Recipe
) -> Tensor:
    """对同一个下一动作取子集最小值。真实终止屏蔽整个未来项，外部截断保留它。"""
    shape = (cfg.subset, len(batch.rows))
    if next_q.shape != shape or next_logp.shape != batch.reward.shape:
        raise ValueError("bad Q or log-probability shape")
    future = next_q.amin(0)
    if cfg.backup_entropy:
        future = future - alpha * next_logp
    discount = cfg.gamma ** (HZ * batch.elapsed)
    return batch.reward + torch.where(batch.terminated, 0.0, discount * future)


def optimize(optimizer: torch.optim.Optimizer, loss: Tensor) -> None:
    if not torch.isfinite(loss):
        raise FloatingPointError("non-finite loss")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    params = [p for group in optimizer.param_groups for p in group["params"]]
    nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    optimizer.step()


class Learner:
    def __init__(self, obs_dim: int, cfg: Recipe):
        self.cfg = cfg
        self.actor, self.q = Actor(obs_dim), Critics(obs_dim, cfg)
        self.target = deepcopy(self.q).requires_grad_(False)
        self.log_alpha = nn.Parameter(torch.tensor(math.log(cfg.alpha_init)))
        self.q_opt = torch.optim.Adam(self.q.parameters(), lr=cfg.critic_lr)
        self.pi_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.actor_lr)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=cfg.critic_lr)
        self.q_steps = self.pi_steps = 0

    @torch.no_grad()
    def td_target(self, b: Batch) -> tuple[Tensor, list[int], Tensor, Tensor]:
        # 子集每次重抽，batch 内共用。下一动作由当前 actor 在下一帧先验上采样。
        ids = torch.randperm(self.cfg.ensemble)[:self.cfg.subset].tolist()
        action, logp, _ = self.actor(b.next_state)
        q_next = self.target(b.next_state, action, ids)
        y = bellman(b, q_next, logp, self.log_alpha.exp(), self.cfg)
        return y, ids, q_next.amin(0), logp

    def critic_step(self, b: Batch) -> dict:
        y, ids, _, _ = self.td_target(b)
        q = self.q(b.state, b.action)  # 包括超出残差空间的人工原始命令
        td = q - y.unsqueeze(0)
        loss = td.square().mean()
        optimize(self.q_opt, loss)
        with torch.no_grad():
            for dst, src in zip(self.target.parameters(), self.q.parameters(), strict=True):
                dst.lerp_(src, self.cfg.tau)
            self.q_steps += 1
            return dict(q_loss=loss.item(), q_mean=q.mean().item(), y_mean=y.mean().item(),
                        q_spread=q.std(0, unbiased=False).mean().item(), target_ids=ids,
                        prior_abs_td=td[:, :b.n_prior].abs().mean().item(),
                        online_abs_td=td[:, b.n_prior:].abs().mean().item())

    def actor_step(self, b: Batch) -> dict:
        cfg = self.cfg
        # 冻结 Q 的权重，但保留 dQ/da 和 da/dθ。这里用 no_grad 会切断策略梯度。
        self.q.requires_grad_(False)
        try:
            action, logp, residual = self.actor(b.state)
            qs = self.q(b.state, action)
            value = qs.amin(0) if cfg.actor_min else qs.mean(0)
            sac = (self.log_alpha.exp().detach() * logp - value).mean()
            goal = b.state.teacher_target(b.action)
            distance = (residual - goal).square().mean(-1)
            bc = (distance * b.teacher).sum() / b.teacher.sum().clamp_min(1)
            loss = sac + cfg.bc_weight * bc + cfg.prior_weight * residual.square().mean()
            optimize(self.pi_opt, loss)
        finally:
            self.q.requires_grad_(True)

        # log α 代理目标。熵低于目标时增大 α，logp 不向 actor 回传。
        temp_loss = -(self.log_alpha * (logp.detach() + cfg.target_entropy)).mean()
        optimize(self.alpha_opt, temp_loss)
        self.pi_steps += 1
        return dict(pi_loss=loss.item(), sac=sac.item(), bc=bc.item(),
                    entropy=-logp.detach().mean().item(), alpha=self.log_alpha.exp().item())

    def train_new(self, replay: Replay) -> dict:
        """回合封存后集中消费预算。无新增数据时不会重复训练。"""
        cfg = self.cfg
        if cfg.dual_write != replay.dual_write:
            raise ValueError("replay routing and recipe disagree")
        metrics = {}
        while self.q_steps < cfg.utd * replay.new_online:
            batch = replay.sample(cfg.batch_size, cfg.online_fraction)
            metrics = {**batch.audit(), **self.critic_step(batch)}
            if self.q_steps % cfg.actor_every == 0:
                metrics.update(self.actor_step(batch))
        return metrics
