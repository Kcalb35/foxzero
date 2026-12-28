# 100 ms · V68 逐轮淘汰 6 掷与 V74 原版 1-roll

> 归档说明（2026-12-28）：本方向已经停止。保留本文、统计结论和图示；原始数据、模型和专用脚本已按要求清理。文中旧的路径、命令、哈希及当时状态仅为历史记录，参见 [旧实验索引](retired-experiments-20261228.md)。

[统计表与图](data/halving1000/results.md) · 逐局配对（原始附件已清理）

V68 均分 298.948，V74 均分 298.085。两者均未稳定超过 300。V68 减 V74 为 +0.863，95% 区间 [−0.645, +2.371]，无法确认领先。上一轮 256 局未并入。

沿用[逐轮淘汰实验](halving68.md)的模型、INT16、12 线程和 100 ms 单步时限。无探索，独立开发种子 9220000–9220999，按轮次、主被动、掷骰序号及颜色对齐，独立搜索流以 95000000 加局号初始化。每批 120 局，末批 40 局，交替运行顺序。两组各 1000 个种子校验通过，全程约 696.5 秒。95% 区间按样本均值 ±1.96 倍标准误，策略差按同局相减。时限包括强制动作的实际耗时统计，系统负载会影响复跑结果。未使用正式测试集。

~~~powershell
cargo build --release --offline --manifest-path engine/Cargo.toml --example paired_rollout
.venv/Scripts/python.exe training/halving1000.py docs/data/halving1000-repeat
.venv/Scripts/python.exe training/halving1000_report.py docs/data/halving1000-repeat
~~~
