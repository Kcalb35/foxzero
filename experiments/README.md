# 搜索优化实验索引

本阶段完成，不再维护初筛/消融一次性脚本。当前目录保存可直接复测的入口、正式结果和完整历史证据，所有原脚本（含失败版本）与 MCTS 分批输出已提交到 [a76e573](https://github.com/Kcalb35/foxzero/tree/a76e573d0710811eecaa8ecaf6406b8d236e36ee/experiments)。可用 Git 查阅，例如 git show a76e573:experiments/opt-round2/ab_por.py。旧命令需对应当时源码，不能对现版本直接应用旧补丁。

| 入口或数据 | 用途 |
|---|---|
| benchmark.py | 复测最终标准 Release，输出在 ignored engine/target/benchmark-* |
| benchmarks/20261228/ | 结项单线程、8线程 benchmark 逐局 CSV、汇总与实际 learn 记录 |
| opt-round2/ | 精确 pre-round2 源码、最终 PGO/Release 复验脚本、汇总和12份完整消融日志 |
| mcts-pilot-20261228/ | 独立原型和配对基准；合并后的逐局/批耗时数据；复测输出在 target |
| nnue/、search-profile/、search-speed/ | 历史测量、报告与结果 |
| ../docs/data/phase5b/ | 历史训练、预算评测数据与图表 |

先阅读 [结项结论](../docs/search-optimization.md)。正常用户入口不依赖实验脚本。V74、训练数据、检查点和保留测试集不改动。
