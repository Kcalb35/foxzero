# FoxZero

《聪明绝顶》（Ganz Schön Clever）单人 AI。Rust 负责规则、模拟与搜索，PyTorch 从零自玩训练，桌面端使用 Tauri 和 React。

## 冻结基线

同一批 10,000 局历史验证，关闭探索。下列保持为历史基线；当前桌面默认见 REACH 小节。

| 策略 | 权重 | 平均终分 | 超过 280 分 |
|---|---|---:|---:|
| 无搜索 | [V68](desktop/src-tauri/b3align-s101-V68.bin) | 287.30 | 72.44% |
| 0-Roll | [V74](models/zero-roll-s101-V74.bin) | 292.33 | 77.30% |

0-Roll 展开当前可见的选骰与奖励，遇到下次掷骰时用网络估值，终局直接计分。

## 搜索优化结项

V74 与搜索后端冻结。INT16 可选推理，单线程 0-Roll 约 19–21 μs/步、1-Roll 5 万节点约 3–4 ms/步、8 线程自玩约 36–37 局/s；当时桌面默认 FP32 + 0-Roll。见[阶段总结、正负试验及 benchmark](docs/search-optimization.md)。

## REACH 风险感知策略（当前桌面默认）

当前默认模型为 [TD V35](models/reach-280.bin)，单网络 256→128→64→32→8，效用 E[S]+800·P(S>280)，结合规则可达性特征与一层随机搜索。在训练及候选选择后另取 2,000 局独立保留种子，严格 >280（280 算失败）达标率 **89.20%**，均分 **294.45**；同局 V74 + 0-Roll 为 76.50%、291.74。平均引擎决策 4.23 ms，P99 27.91 ms（5 线程批量评测）。99% 目标尚未达到。

[REACH 阶段结项、训练曲线、正负结果、正式验收与复现](docs/reach-closeout-20261228.md) · [关键实验权重清单](docs/data/reach/checkpoints/manifest.json) · [已停止的其他架构探索](docs/retired-experiments-20261228.md)

## 运行

在仓库根目录测试引擎并复核权重与逐局成绩。校验脚本只用 Python 标准库。

```sh
cargo test --manifest-path engine/Cargo.toml
cargo build --locked --release --manifest-path engine/Cargo.toml --example learn
uv run --no-project python training/check_baselines.py
```

桌面端进入 `desktop/` 后运行 `npm ci` 和 `npm run tauri dev`。

[开发计划](PLAN.md) · [无搜索训练](docs/phase3-training.md) · [0-Roll 搜索](docs/phase5a.md) · [辅助训练对照](docs/phase5a3.md)
