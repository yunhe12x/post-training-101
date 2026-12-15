# Post-Training Systems · 后训练基础设施

[中文主页](https://yunhe12x.github.io/post-training-101/?lang=zh) · [English](https://yunhe12x.github.io/post-training-101/?lang=en) · [预训练与中训练](https://yunhe12x.github.io/training-systems-fieldnotes/) · [个人主页](https://yunhe12x.github.io/#post-training)

How do rollouts and environment feedback become reliable policy updates? Start with an engineering case, then follow an update into the Post-Training 101 guide.

| Direct entry | 工程问题 | Evidence |
|---|---|---|
| [Objectives → data flow](https://yunhe12x.github.io/post-training-101/#systems) | 目标改变后，采样、反馈、回放、学习和发布接口如何变化？ | SFT, online GRPO and off-policy residual learning |
| [SFT labels](https://yunhe12x.github.io/post-training-101/#sft-loss) | 训练损失在下降，实际预测目标对齐了吗？ | Toggle three label pipelines on a toy sequence |
| [Rollout lag](https://yunhe12x.github.io/post-training-101/#rollout) | 收紧版本差，为什么一整组回答的奖励信号都可能消失？ | Filter two constructed groups and inspect the surviving rewards and lengths |
| [RoboGolf · Multimodal post-training](https://yunhe12x.github.io/post-training-101/#multimodal) | 如果图片改变，训练标签和偏好顺序如何随之变化？ | Switch obstacle positions and inspect masked SFT, DPO pairs and a geometry verifier |
| [Real Robotics · Embodied post-training](https://yunhe12x.github.io/post-training-101/#robotics) | 卡滞与人工纠正如何进入训练？ | Demonstrations, residual learning, human intervention and on-policy distillation |
| [RLPD · PyTorch 源码](https://yunhe12x.github.io/post-training-101/?lang=zh#rlpd) | 人工接管之后，如何给实际命令计算 TD 目标？ | [Runnable CPU lab](labs/rlpd/README.md), recorded transitions and paired synthetic evaluations |
| [Episode boundaries](https://yunhe12x.github.io/post-training-101/#episode) | 回合中途发布新权重，如何保证动作归属？ | Reconstructed policy-pinning test and illustrative execution intervals |
| [VLA inference](https://yunhe12x.github.io/post-training-101/#vla) | 版本没变，怎样区分动作数值漂移与执行时序变化？ | [Midea case](https://yunhe12x.github.io/systems/inference/vla.html) · 3× over native inference with torch.compile disabled |
| [Fleet scaling](https://yunhe12x.github.io/post-training-101/#fleet) | 更快采完固定预算，是否意味着更早达标？ | Three-seed USB simulation, CSV and a separate two-seed warm-up study |
| [π0.5 反转复盘](https://yunhe12x.github.io/post-training-101/?lang=zh#pi05) | 16 对先采满 64 条，为什么 4 对可能先过线？ | Measured timings, worker batches and an interactive threshold sensitivity example |
| [Post-Training 101](https://yunhe12x.github.io/post-training-101/#guide) | 异步 GRPO 让单步变快，长题得分为何下降？ | A design exercise spanning sample admission, token weighting, source inspection and cost to target |
| [Check one gradient](https://yunhe12x.github.io/post-training-101/#equation) | 分母、参考分数、优势符号和教师前缀会怎样改变一次更新？ | Four worked examples with controlled input changes |

[RoboGolf 论文](https://arxiv.org/html/2406.10157v5)记录视觉问答标注与 LLaVA 微调。站内球路简图、偏好对、示例损失、监督位置与验收对照用于推演基础设施设计。具身案例把真机后训练经历与可选训练配方分开描述。上游两篇分别讨论[多模态](https://yunhe12x.github.io/training-systems-fieldnotes/systems/training-101.html#multimodal)和[具身模型](https://yunhe12x.github.io/training-systems-fieldnotes/systems/training-101.html#embodied)的预训练与中训练。

回合版本来自行为测试，逐请求重载作为对照示意。回放图仅表示时序关系。机队实验在一张 RTX 5090 上使用 Isaac Lab 仿真，冻结基础策略并使用标定控制器，训练共享视觉残差头。CSV 的结果含首轮惰性初始化，离线评测另计。预热复验更换了随机种子，在实验说明中单列。以上数据不能解读为真机任务成功率。

直接打开 `docs/index.html?lang=zh#pi05` 可展开 π0.5 复盘。图中的三种子汇总与两种子预热复验分别展示。交互表中的成功数与首轮时差为构造示例，不进入 CSV。在同一张表上调整 23、24、25 例门槛，可以分辨同条数用时差和额外轮次的影响。

## RLPD · 单步残差与人工接管

从[代码入口](labs/rlpd/rlpd/__main__.py)跟踪一次合成插孔回合，逐步核对[下发命令](labs/rlpd/rlpd/control.py)、[双池回放](labs/rlpd/rlpd/replay.py)和[价值与策略更新](labs/rlpd/rlpd/learner.py)。[手算示例](labs/rlpd/IMPLEMENTATION.md)与网站用同一条接管轨迹。四份运行记录来自单机 CPU 教学环境，和真机经历、Isaac Lab 机队实验分开。

The [RLPD walkthrough](https://yunhe12x.github.io/post-training-101/?lang=en#rlpd) shows twelve source excerpts and a matched evaluation. Run the [standalone lab](labs/rlpd/) with Python 3.12 and CPU PyTorch. The website reads generated static files and never trains a model in the browser.

```sh
cd labs/rlpd
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m rlpd --mode hil --trace --report examples/hil.json
python -m rlpd --mode hil --episodes 64 --report examples/hil64.json
python -m rlpd --mode rlpd --report examples/rlpd.json
python -m rlpd --mode rlpd --utd 20 --episodes 2 --report examples/utd20.json
cd ../..
python site_tools/export_rlpd.py
python site_tools/export_rlpd.py --check
```

The exporter extracts complete functions by name, validates TD targets and paired resets, then generates `docs/assets/rlpd-data.js` and [the standalone archive](docs/assets/rlpd-lab.zip). Regenerate both after changing the lab. The browser test compares every displayed line with its Python source.

## Post-Training 101

从同一组回答出发，先固定批次检查样本、掩码和梯度，再恢复并发，按回答长度核对完整组数、留出得分与达标成本。手册中的异步 GRPO 退化与四个数值算例均为构造对照。参考 [PPO-Clip](https://spinningup.openai.com/en/latest/algorithms/ppo.html) 和 [DPO](https://arxiv.org/abs/2305.18290)。

$$\nabla_\theta J=\mathbb{E}_{(x,y)\sim\mu}\Big[\sum_t \psi_t\,\nabla_\theta\log\pi_\theta(y_t\mid x,y_{<t})\Big]$$

已有的 [在线闭环](https://yunhe12x.github.io/post-training-101/#loop)、[框架拆解](https://yunhe12x.github.io/post-training-101/#anatomy)、[影片章节](https://yunhe12x.github.io/post-training-101/#films) 和其他旧链接保持有效。手册中的语言模型策略梯度视角不覆盖机器人价值网络的更新。

## Preview and check · 本地预览与检查

直接打开 `docs/index.html` 或运行 `python -m http.server 8000 --directory docs`。可用 `?lang=zh` 或 `?lang=en` 指定初始语言。

工程案例在 `docs/index.html`、`docs/assets/systems.css` 和 `docs/assets/systems.js`。计时图与 CSV 共用同一组汇总数据。两篇排障手记通过 `:target` 在此页展开，均为构造示例，原始长文作为文末存档。原手册、章节、框架对照仍由 `app.js`、`chapters.js` 和 `anatomy.js` 负责。

Optional tests use Node.js, `playwright-core` and Edge (or set `BROWSER_CHANNEL=chrome` for Chrome). They serve local assets at the Pages subpath without network access. The checks cover desktop and mobile layouts, deep links, language switching, engineering examples, both troubleshooting notes and the CSV. Media playback and remote font delivery are outside their scope.

```sh
npm install --no-save --package-lock=false playwright-core
node site_tools/test_portfolio.cjs
```

## What's here · 内容

| Path | What |
|---|---|
| `docs/` | The website (GitHub Pages): interactive knowledge map, calculators, both films with chapters and bilingual subtitles, the trailers |
| `docs/media/full_en.mp4`, `full_zh.mp4` | ~32-minute deep dives (24 chapters in six parts): English with narration; Chinese captioned, no voice-over |
| `docs/media/promo_en.mp4`, `promo_zh.mp4` | 1:56 trailers for video platforms (1080p60, captions burned in + soft subtitle track); the Chinese trailer is music-only |
| `docs/media/script_bilingual.md` | Side-by-side EN / 中文 narration script with timestamps |
| `reports/` | The two source research reports (framework survey + source-code engineering review, as of 2026-10-10) |
| `video/` | Source of the long films: slide engine, scenes, offline TTS, assembler |
| `promo/` | Source of the trailer: GPU motion-graphics engine, shot designs, procedural score and mix |
| `site_tools/` | Exports chapter titles, narration and timestamps for the website |

## Rebuild · 重新生成

Python 3.12 with `kokoro misaki[zh,en] torch soundfile pillow numpy`, a TeX install (`latex`, `dvipng`), `ffmpeg`,
Inter and Noto Sans/Serif CJK fonts, and system `libespeak-ng`. A CUDA GPU makes the trailer render in a few minutes.

```bash
# long films (see video/README.md)
cd video/src && python build.py both && python make_script.py
# the published Chinese film carries no voice-over: drop its audio track
ffmpeg -i video/output/post_training_systems_zh.mp4 -map 0:v -map 0:s -c copy -movflags +faststart docs/media/full_zh.mp4
# trailers: narration → timeline → score + frames → mux
cd promo/src && python make.py both
# website chapter data
python site_tools/export_chapters.py
```

English narration is synthesized offline with Kokoro-82M (`af_heart`). The Chinese film and trailer are published without voice-over (captions only).
The trailer's music and sound design are synthesized procedurally in `promo/src/music.py` (no samples).

The framework survey offers engineering judgments. It did not benchmark frameworks on a uniform GPU setup. The fleet experiment measures the effect of actor count in a different workload.
