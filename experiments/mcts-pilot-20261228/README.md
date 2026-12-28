# V74：MCTS 与 1-Roll Expectimax 初轮配对验证（2026-12-28）

目标：冻结 V74，比较同一未来掷骰深度、5 万动作节点和 5 ms 时间预算。仅新增 engine/examples/mcts_compare.rs、experiments/mcts-pilot-20261228/bench.py 与本报告。不修改原引擎、训练入口、模型及固定测试集。

## 口径

- Ryzen 5 5600G / Windows、单线程、标准 Rust Release、INT16 V74，关闭探索。开发验证种子 9001000–9001127（128 局），独立搜索种子 = 环境种子 + 72000000；按轮次、阶段、掷骰序号、颜色对齐环境流，模拟骰面只使用搜索 RNG。8 局小测另用 9008000–9008007。
- 现有 Expectimax 搜索一次未来掷骰，完整 0-Roll 后备；每个已完成样本批才更新。MCTS 原型同为最多一次模拟掷骰，chance 节点按真实规则抽样；决策节点展开所有合法动作，以 V74 后状态值作一次虚拟访问，UCT C=15，备份实值均值，根选访问次数最大（同分按均值、原动作顺序）。终局计精确分；下次掷骰边界以同一 V74 估值。MCTS 不读取环境 PRNG 或未来真实骰面。无搜索预算控制的强制动作与原版一致。
- MCTS nodes 为动作子节点初始化与已有动作边访问总数，掷骰另计；Expectimax nodes 为原版统计，包括命中与基础 0-Roll，预算可能在枚举完成时提前停止或越界。节点工作的成本不同，不能仅凭节点数判断资源。时间包含整次决策、树释放；按全部决策加权均值，含强制动作。逐局配对均值 ±1.96 SE（未作多重比较校正），固定时间档不要求动作可逐位复现。MCTS 目前未共享 NNUE accumulator、跨掷骰估值缓存和全局状态置换表，比较的是当前原型实现而非理论最优算法。
- 128 局按 32 局一批，交替执行四种搜索策略，统一用原规则引擎；逐步断言合法动作且终局确实完成。完整 640 条逐局数据合并为 [paired-results.csv](paired-results.csv)，20 批原始耗时见 [batch-timing.csv](batch-timing.csv)。旧分批文件在历史提交 a76e573；复测输出写入 ignored engine/target/mcts-pilot。

| 策略 | 终分均值 | vs 0-Roll 配对差 ±95% 半宽 | ms/step | 动作节点/step | throws/step | eval 请求/step |
|---|---:|---:|---:|---:|---:|---:|
| 0-Roll | 294.203 | 0 | .021 | 184 | 0 | 74.5 |
| Expectimax 50k | 296.695 | +2.492 ±4.262 | 3.482 | 45515 | 2225 | 34964 |
| MCTS 50k | 295.328 | +1.125 ±4.019 | 11.459 | 49275 | 8027 | 34015 |
| Expectimax 5ms | 296.602 | +2.398 ±4.018 | 4.515 | 66248 | 3259 | 50616 |
| MCTS 5ms | 294.336 | +0.133 ±4.411 | 5.043 | 27659 | 4209 | 13954 |

配对 MCTS−Expectimax：50k -1.367 ±4.654，5ms -2.266 ±4.500。均不显著。该版本 MCTS 50k 实际决策时间 3.29×，5ms 中处理的动作节点只有 Expectimax 41.75%。当前未观察到实用优势，现有 Expectimax 保持默认。后续若想继续，优先降低 MCTS 的 chance 分支与前向代价，或比较 progressive widening / 多骰深度、同时间预算，不根据本批反复调参后仍宣称独立验证。

## 复现

在仓库根：
    cargo build --offline --release --manifest-path engine/Cargo.toml --example mcts_compare
    .venv/Scripts/python.exe -B experiments/mcts-pilot-20261228/bench.py 9001000 128 1
脚本在 target 下保护同名运行目录不覆盖；可使用新开发种子。
