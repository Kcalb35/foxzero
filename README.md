# FoxZero

《聪明绝顶》（Ganz Schön Clever）单人 AI。Rust 负责规则、模拟与搜索，PyTorch 从零自玩训练，桌面端使用 Tauri 和 React。

## 冻结基线

同一批 10,000 局验证，关闭探索。桌面端使用 V74 + 0-Roll。

| 策略 | 权重 | 平均终分 | 超过 280 分 |
|---|---|---:|---:|
| 无搜索 | [V68](desktop/src-tauri/b3align-s101-V68.bin) | 287.30 | 72.44% |
| 0-Roll | [V74](models/zero-roll-s101-V74.bin) | 292.33 | 77.30% |

0-Roll 展开当前可见的选骰与奖励，遇到下次掷骰时用网络估值，终局直接计分。

## 搜索优化结项

V74 与搜索后端冻结。INT16 可选推理，单线程 0-Roll 约 19–21 μs/步、1-Roll 5 万节点约 3–4 ms/步、8 线程自玩约 36–37 局/s；桌面默认 FP32 + 0-Roll。见[阶段总结、正负试验及 benchmark](docs/search-optimization.md)。

## 运行

在仓库根目录测试引擎并复核权重与逐局成绩。校验脚本只用 Python 标准库。

```sh
cargo test --manifest-path engine/Cargo.toml
cargo build --locked --release --manifest-path engine/Cargo.toml --example learn
uv run --no-project python training/check_baselines.py
```

桌面端进入 `desktop/` 后运行 `npm ci` 和 `npm run tauri dev`。

[开发计划](PLAN.md) · [无搜索训练](docs/phase3-training.md) · [0-Roll 搜索](docs/phase5a.md) · [辅助训练对照](docs/phase5a3.md)
