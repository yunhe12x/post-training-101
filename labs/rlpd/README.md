# 把一次插孔接管写进 RLPD

**第 5 步操作者接管，第 6 步确认插入成功。第 4 步的策略应该学到什么？**

第 4 步保留策略已下发的动作，奖励为零。用第 5 步的观测重新采样当前策略的动作，估算后续价值。第 5 步自己的 Q 回归则使用人工真正下发的命令。第 6 步收到唯一的终态奖励。训练允许用整段恢复经历，统计时要把这次成功归到有接管的一组。沿这三行数据，就能检查具身 RLPD 的大多数实现选择。

这里用单机 PyTorch 实现从冻结动作先验到残差学习、回放和独立评估的完整路径。任务取自插孔与接触恢复场景。代码里的偏差、传感器和人工接管全部由小型合成环境生成。无需下载模型或接入机器人。

## 先跑一条轨迹

[交互式源码与逐步回放](https://yunhe12x.github.io/post-training-101/?lang=zh#rlpd) · [下载独立示例](https://yunhe12x.github.io/post-training-101/assets/rlpd-lab.zip)

进入仓库的 `labs/rlpd` 或解压后的 `rlpd-lab` 目录。使用 Python 3.12 创建并激活虚拟环境。CPU 即可运行。

```bash
python -m pip install -r requirements.txt
python -m rlpd --mode rlpd --trace --report runs/rlpd.json
python -m rlpd --mode hil --trace --report runs/hil.json
python -m unittest discover -s tests -v
```

[接管版运行记录](examples/hil.json)和[基础版运行记录](examples/rlpd.json)都保存了超参数、每个回合的行为版本、更新数、最后一个批次、首回合逐步 TD 目标和逐例评估。`--trace` 用训练结束时的网络重算第一回合的 TD 标签。行为动作与原始奖励保持不变。

## 一次更新该从哪里读

```text
FrozenPrior → State.compose → policy / takeover → committed command
                                                       │
                                   sealed episode → transitions
                                                       │
offline demos ──→ prior pool ←── takeover ──→ online pool ←── policy
                      └─────────── Replay.sample ───┘
                                         │
                next state → td_target → bellman → critic_step → Polyak
                                                     │
                                      actor_step → next episode
                                                     └──→ held-out resets
```

图中接管双写用于接管版。基础版的先前数据池只收离线数据。评测回合不回流。

| 顺序 | 打开 | 带着这个问题读 |
| --- | --- | --- |
| 1 | [主循环 run](rlpd/__main__.py) | 哪些数据增加更新预算？策略在哪一刻切换版本？ |
| 2 | [合成采样 rollout](rlpd/insertion.py) | 先验提议、控制器收到的命令、传感器反馈有何区别？ |
| 3 | [回放 transitions 和 Replay](rlpd/replay.py) | 接管是否截断回报？同一条接管为何有两次入池机会？ |
| 4 | [动作映射 State.compose](rlpd/control.py) | 为什么训练、推理与下一状态估值必须共用一条限幅路径？ |
| 5 | [更新 Learner.train_new](rlpd/learner.py) | 哪几个 Q 产生目标？哪些 Q 被更新？梯度在哪里停止？ |
| 6 | [逐步推导和手算例子](IMPLEMENTATION.md) | 亲自核对第 5 行的动作、采样概率和 TD 目标。 |
| 7 | [迁移要点与实验设计](PROJECT.md) | 把同一思路迁移到 π0.5 插孔和打螺丝时需要补哪些观测与证据？ |

### 两套可运行配置

| 设置 | `--mode rlpd` | `--mode hil` |
| --- | --- | --- |
| 核心问题 | 先前数据怎样帮助在线 Q 学习 | 有人接管时怎样利用恢复段 |
| 先前数据池 / 在线池 | 离线数据 / 在线数据 | 离线示范和在线接管 / 全部在线数据 |
| 每批抽样 | 32 + 32，池内有放回 | 32 + 32，接管可由任一池抽到 |
| Q 网络 | 10 个独立 LayerNorm MLP，每次目标随机取 2 个的最小值 | 2 个独立 LayerNorm MLP，目标取两者最小值 |
| 策略优化使用的 Q | 全集均值 | 双 Q 最小值 |
| TD 目标的熵项 | 开 | 关，策略仍有熵正则和温度更新 |
| 投影 BC / 残差惩罚 | 0 / 0 | 1 / 0.01 |
| 采样期人工辅助 | 关 | 每三个回合允许一次模拟接管，存活至第 5 步才触发 |

两套配置共享冻结先验、按步残差和实际时间折扣，便于比较。`rlpd` 取自 [RLPD 论文算法 1](https://arxiv.org/pdf/2302.02948#page=5) 和[作者的 SAC 实现](https://github.com/ikostrikov/rlpd/blob/main/rlpd/agents/sac/sac_learner.py)的关键更新规则。`hil` 组合了 [HIL-SERL 的干预回放](https://github.com/rail-berkeley/hil-serl/blob/main/examples/train_rlpd.py)与受限残差、投影 BC 等任务适配。两者均为教学配置。默认 UTD 为 2，可用 `--utd 20` 检查高更新频率的行为。实际按回合封存后训练，区别于逐个环境步交错更新。

## 第一轮运行值得留意的三个数

使用 `--mode hil --seed 7 --episodes 8`。下面是本机合成数据的实测记录。

- **59 次在线转移**产生 118 次 Q 更新和 59 次策略更新。5 次接管进入了两个池，在线计数仍只有 59。
- **最后一个批次有 45 条不同转移**。64 行由 28 行离线示范、8 行在线接管和 28 行其他在线命令组成。采样配额各半，真实来源比例随接管而变。
- **独立评估中策略成功 5/32**，冻结先验为 3/32，开发集选出的固定修正为 16/32。固定修正在左偏一侧为 16/16，右偏一侧为 0/16。此时训练中的成功回合和较小的 TD 误差都不足以证明策略学会了对齐。查看 `evaluation.by_side` 和 `evaluation.paired` 可逐例核对。

这些数字只说明这个教学环境中的一次运行。四维合成观测、简化接触方程、单个训练种子都限制了结论。项目未实现 VLA、硬件控制、多机服务、生产数据读取或模型发布。
