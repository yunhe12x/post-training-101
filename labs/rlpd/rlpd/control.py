"""同一动作映射用于采样、actor 梯度和 TD target。只处理命令，不输出到硬件。"""

import math
from dataclasses import dataclass
from typing import NamedTuple, Protocol

import torch
from torch import Tensor

HZ = 30
ARM = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
GRIP = [6, 13]
BOUND = math.radians(2.0)
RATE = math.radians(7.5)
# 教具的固定尺度。真实适配器须使用冻结的预处理统计量。
SCALE = torch.tensor(([BOUND] * 6 + [1.0]) * 2)


@dataclass(frozen=True)
class PriorStep:
    context: Tensor   # 仅含决策时可见的特征，可含队列、mask、图像年龄与本体反馈
    base: Tensor      # 异步融合后此刻的单步目标，两臂各 6 个关节 + 1 个夹爪
    ready_ns: int     # 用采集端单调时钟记录可用时间


class FrozenPrior(Protocol):
    """ACT / π0.5 适配边界。模型、归一化与队列语义一起固定。"""

    def __call__(self, sensors: Tensor, now_ns: int) -> PriorStep: ...


class State(NamedTuple):
    context: Tensor
    base: Tensor
    previous: Tensor  # 上次残差 / BOUND，形状 [...,12]，人工控制时重置
    decision_dt: Tensor  # 决策时已知的间隔，秒，形状 [...]，不能用未来耗时

    def vector(self) -> Tensor:
        return torch.cat((self.context, self.base / SCALE, self.previous,
                          (HZ * self.decision_dt).unsqueeze(-1)), -1)

    def reachable(self) -> tuple[Tensor, Tensor]:
        """当前一步的可达归一化残差为 center + radius * [-1,1]^12。"""
        radius = (RATE * self.decision_dt / (2 * BOUND)).clamp(0, 1).unsqueeze(-1)
        return (1 - radius) * self.previous, radius

    def compose(self, unit: Tensor) -> tuple[Tensor, Tensor]:
        center, radius = self.reachable()
        residual = center + radius * unit  # unit = tanh(z)
        command = self.base.clone()
        command[..., ARM] += BOUND * residual
        return command, residual

    def teacher_target(self, issued: Tensor) -> Tensor:
        # 仅 BC 投影。用动态可达区间比仅按 ±BOUND 裁剪更严格。
        center, radius = self.reachable()
        raw = (issued[..., ARM] - self.base[..., ARM]) / BOUND
        return raw.clamp(center - radius, center + radius)

    @staticmethod
    def stack(items: list["State"]) -> "State":
        return State(*(torch.stack(column) for column in zip(*items, strict=True)))
