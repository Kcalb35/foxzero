# FoxZero

《聪明绝顶》（Ganz Schön Clever）单人 AI、高性能 Rust 引擎与可玩桌面端。

- [开发计划](PLAN.md)
- [仓库约定](AGENTS.md)
- [阶段 2 基线报告](docs/phase2-baseline.md)
- [阶段 3 训练报告（固化配方）](docs/phase3-training.md)

## 当前成果

已完成 **阶段 1（规则与回放）→ 阶段 1.5（桌面端）→ 阶段 2（高速模拟与随机基线）→ 阶段 3（`A0-160` 端到端从零自玩训练）**，并将当前最佳无搜索模型 **`V68`** 部署至桌面端。

| 策略 / 模型 | 评测集 | 平均终分 | `>280` 占比 | 范围 `[min, max]` | P50 / P95 | 开局偏差 | 决策延迟 |
|---|---|---:|---:|---:|---:|---:|---:|
| 均匀随机基线 | 1,000,000 局（`0..1M`） | `75.93` | — | `[18, 219]` | `74 / —` | — | — |
| **`A0-160 V68`（无搜索）** | 固定验证集 10,000 局（`9M`） | **`287.30`** | **`72.44%`** | `[110, 331]` | `293 / 320` | `-1.53` | `1.49 μs` |
| **`A0-160 V68`（无搜索）** | 独立保留测试 20,000 局（`2,100M`） | **`286.26`** | **`70.84%`** | `[77, 330]` | `292 / 320` | **`-0.48`** | `1.62 μs` |

- **模拟吞吐**（Ryzen 5 5600G，12 线程，默认 `--release`）：`2,637,952` 局/秒（约 `75.5M` 决策/秒）。
- **端到端训练成本**（GTX 1660 SUPER，GPU，`75` 代 / `415 万` 局自玩）：**`11 分 28 秒`**，峰值显存 `1.26 GiB`。
- **桌面端复盘**：内置 `V68` 模型与 4 局精选复盘（`110 / 330 / 330 / 331` 分），无搜索实时推荐与自动演示。

![A0-160 V1–V75 训练看板](docs/phase3-training-progress.png)

## 固化训练配方（`A0-160`）

网络结构保持极简：`160 → 128 ReLU → 32 ReLU → 1`（`A0160v01`，24,769 参数，96.8 KiB FP32）。

1. **阶段一（`V1–V40`，建立表征）**：`V1` 全随机冷启动（100k 局 / 5 epoch），`V2–V4` `ε=15%`，`V5–V11` `ε=10%`，`V12–V40` `ε=5%`（50k 局 / 3 epoch，`lr=1e-3`）。
2. **切换保护（`V40 → V41`）**：从 `V36–V40` 中选择验证均分最高代作为起始权重与采样策略，清空回放池并重建 `AdamW`。
3. **阶段二（`V41–V75`，消除未来探索偏差）**：切换为 `50%` 纯贪心 + `50%` 单步随机非贪心偏离（偏离后全程贪心，`max_choice=40`，60k 局 / 3 epoch），学习率按 `3e-4`（10 代）→ `1e-4`（15 代）→ `3e-5`（10 代）退火。
4. **防神经元死亡**：每代训练前将输出偏置 `b3` 按混合训练集（前 98%）平均残差平移，并对全部 `.bias` 参数关闭 `weight_decay`；第二层死神经元压制在 `5–6/32`，第一层 `6/128`。

## 目录结构

```text
engine/     Rust 核心规则、状态编码/推理 (a0.rs)、高速模拟与 CLI (examples/learn.rs)
training/   固化端到端训练脚本 (train.py)、报表绘图 (report.py)、一致率校验 (verify.py)
desktop/    Tauri 2 + React + TypeScript 桌面端，内置 V68 权重与 4 局复盘
docs/       官方规则、阶段 2/3 报告、训练曲线与逐代 CSV
```

## 快速开始

### 1. Rust 引擎测试与构建

```powershell
cargo test --manifest-path engine/Cargo.toml --all-targets
cargo build --release --manifest-path engine/Cargo.toml --example learn
```

### 2. 端到端 GPU 训练、报告与校验

依赖见 [requirements-training.txt](requirements-training.txt)（用 `uv` 管理 `.venv`；GPU 需安装对应 CUDA 版 `torch`）。

```powershell
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
# 从零训练 75 代（支持加 --resume 断点续训）
.venv/Scripts/python training/train.py runs/v75_s101_b3align --until 75 --train-seed 101 --seed-base 1000000000 --device cuda
# 生成报告 CSV 与曲线 PNG
.venv/Scripts/python training/report.py runs/v75_s101_b3align docs/phase3-training 75
# 候选级 Rust / PyTorch 一致性校验
.venv/Scripts/python training/verify.py runs/v75_s101_b3align 1 40 68 75
```

### 3. 桌面端构建与测试

```powershell
npm --prefix desktop run build
cargo test --manifest-path desktop/src-tauri/Cargo.toml
cargo build --release --manifest-path desktop/src-tauri/Cargo.toml --features custom-protocol
```

构建产物位于 `desktop/src-tauri/target/release/FoxZero.exe`。
