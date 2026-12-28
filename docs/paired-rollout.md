# V68 配对续局与原始 1-roll

> 归档说明（2026-12-28）：本方向已经停止。保留本文、统计结论和图示；原始数据、模型和专用脚本已按要求清理。文中旧的路径、命令、哈希及当时状态仅为历史记录，参见 [旧实验索引](retired-experiments-20261228.md)。

本机 Windows，Ryzen 5 5600G，Rust release，8 线程并行不同对局，每次决策单线程。所有方法均使用 INT16，关闭探索。未训练或修改权重，未使用正式测试集。

- V68 为 desktop/src-tauri/b3align-s101-V68.bin。每个根动作先执行一次确定性转移，再按 V68 贪心继续。深度统计未来实际掷骰次数，包含重掷和被动掷骰。抵达下一掷前且奖励清空时用 V68 预测终分，提前结束和 Full 使用真实终分。999 表示 Full。模拟中不再嵌套搜索，实际每步重新规划。
- 同组根动作共享模拟随机数，按轮次、主被动、根后该阶段掷骰序号及颜色对齐。未来随机数在掷骰时生成，策略只能读取可见状态。各动作等量采样，超时丢弃未完成组，零完整组回退贪心，末轮被动只走一组。表中组数按多选根平均，包含接近终局的廉价续局，不能代表开局的样本量。
- 对照为原引擎完整 Expectimax，分别用 V68 和 models/zero-roll-s101-V74.bin，首批未完成回退各自的精确 0-roll。每次决策只使用一份权重。Rollout-1 的后续动作按贪心执行，原版 1-roll 则完整求解确定性子树。计时上限相同，单选直接执行，实耗包括单选。原始 CSV 中 over 为逐步正超时纳秒之和。
- pilot 从 9170000 起，各档共用种子前缀。按 10 ms 档最佳续局深度冻结后在 9180000 起的 1024 局 confirm 复核。另取 9190000 起 256 局 extra 探索更高预算。搜索流以 95000000 加局号独立初始化，实际环境按 GameStreams 分离。区间为均值或逐局配对差 ±1.96 倍标准误。计时模式受负载影响，各配置顺序运行，区间未包含选优或重复计时波动。各档样本量不同，跨档点估计不能直接解释成预算收益。

![不同深度的初筛均分](data/rollout68/depth.png)

[完整配对表](data/rollout68/results.md) · [逐局数据](data/rollout68/)

## 复现

在仓库根目录使用新输出目录。引擎测试共 45 项通过。

~~~powershell
cargo test --manifest-path engine/Cargo.toml
cargo build --release --offline --manifest-path engine/Cargo.toml --example paired_rollout
.venv/Scripts/python.exe training/paired_rollout.py docs/data/rollout68-repeat
.venv/Scripts/python.exe training/rollout_report.py docs/data/rollout68-repeat
~~~
## 结论

所有实测均分均低于 300。5 ms 初筛的三掷 298.66 分为选型结果。10 ms 独立复核六掷 295.37 分，对同权重 1-roll 为 +0.82 [−0.77, +2.41]，对 V74 1-roll 为 −1.51 [−3.05, +0.03]。30 ms 六掷 297.57 分，十二掷 296.13 分。尚无充分证据替换原策略。短预算下全局续走退化明显，后续宜逐轮记录有效样本量和配对分差方差。
