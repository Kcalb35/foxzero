# 2026-12-28：旧架构探索归档

当前研发主线是 [REACH 风险感知模型](reach-closeout-20261228.md)。其他试验已经结束，为保持仓库整洁，保留方法、正负结果、图表和报告；销毁其逐局/逐样本原始数据、未采用的模型及实验专用脚本，不把它们混入活动代码。历史文档里的配置、命令、哈希和原始路径属于当时的实验记录，不表示文件仍在现行工作树中。

| 方向 | 结论 / 报告 |
|---|---|
| Q0 监督近似、残差近似 | [Q0](q0-supervised.md) · [Afterstate residual](afterstate-residual.md)：可提速，但纯近似低于精确 V74。 |
| Dueling DQN | [先导](dueling-dqn.md) · [扩大规模](dueling-dqn-scale.md)：约 270 分，未超越 V74 基线。 |
| 共享 afterstate Actor-Critic 与 DQN | [PPO](afterstate-ppo.md) · [DQN](afterstate-dueling.md)：结构改进有效，DQN 最佳独立约 272.53；仍低于强基线。 |
| 多步 TD/狐狸延迟奖励 | [总体阶段总结](research-review-20261228.md)：三步使首狐更早，但未证实终分优于等成本单步。 |
| 将 DQN 用于 1-roll 的叶评估 | [1-roll 对照](dqn-expectimax-pilot.md)：速度提升但实际得分明显降低。 |
| 分项辅助头与扩大网络 | [辅助头](aux75.md) · [256/64](wide75.md) · [512/128](large75.md) · [Leaky ReLU](leaky256-v1.md)：按报告记录正负结果，均不作为当前风险主线。 |
| 搜索/价值诊断 | [Rollout 配对](paired-rollout.md) · [6 掷淘汰](halving68.md) · [100ms](halving1000.md) · [低分尾部](tail1000.md) · [价值诊断](value-diagnostic.md) · [标量叶节点](scalar-leaf.md)：历史性能与失败机制保留供参考。 |

已提交的原始 V68/V74 基线引擎、冻结权重、基线验收及此前正式结项的搜索 benchmark 保留，用于同规则比较。REACH 的 TD 与 Fork 是同一网络的两种配方，保留相应核心代码、评测、历史权重、训练/失败诊断和可继续训练的本地 runs。历史 REACH002 使用的 V74 D70–D74 训练输入属于主线可复现依赖，仅保留这五批所需的 .rows/.scores/.json，不保留其余 V74 旧运行数据。无新增训练；桌面软件保持冻结 TD V35 + 1-roll。
