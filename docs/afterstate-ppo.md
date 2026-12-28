# FoxZero：Afterstate-conditioned Actor-Critic + PPO 先导试验

> 归档说明（2026-12-28）：本方向已经停止。保留本文、统计结论和图示；原始数据、模型和专用脚本已按要求清理。文中旧的路径、命令、哈希及当时状态仅为历史记录，参见 [旧实验索引](retired-experiments-20261228.md)。

2026-12-28；Ryzen 5 5600G / GTX 1660 SUPER，Rust Release + PyTorch CUDA。目标：验证共享状态主干、候选动作差分和 PPO 是否能够提高样本效率，不使用任何既有模型教师、不加0-roll/搜索，不更换桌面默认策略。

## 架构与信息边界

- 当前状态160维，状态主干160→128→64，Critic 64→1 输出期望剩余分/100。合法动作逐个用规则精确执行一个确定性动作（含自动结算），停在随机掷骰之前；状态差分 Δx = encode(afterstate)−encode(s)，保留与基础 A0160v01 相同的缩放，Δscore/100 为规则准确计算的一步得分；无真实未来随机骰面信息、无树递归。
- 对每个合法候选：共享 delta encoder 160→16，再拼接64维状态特征、16维动作差分特征和1维精确即时得分变化，80+1→32→1 输出logit。实际Rust/PyTorch实现将第一层状态/动作/奖励分量线性相加以复用状态分支，等价于拼接；**34,162参数**。同一动作评分头共享参数。最多26合法动作槽位，Actor softmax仅包含合法候选。
- 从随机参数开始，初始 Actor 输出权重增益.01使策略近似均匀；训练按policy概率采样，环境和策略随机数独立。生成1000完整游戏/批，冻结当时Actor。每局奖励=原计分函数的增量，所有actual奖励之和严格等于最终总分。每条经验记录当前可见状态、全部合法动作差分及即时分、选中动作、Rust旧logp和Critic值、真实奖励及终局。无需经验回放。
- PPO Clip=.2，AdamW lr=.0003、weight decay 1e−4，GAE(γ=1,λ=.95)，Critic MSE加权.5，entropy .01，batch1024，四次epoch（近似KL> .03时提前停），梯度模长.5。策略优势在多选择局面归一化，单一合法动作仅有Critic学习。初始100k之后从同一检查点续训2万局并将λ=.99、entropy=.03，故改变两个因素，不能单独归因。所有训练种子从4300100000开始，开发验证9000000–9009999，选型前1000局；新确认9020000–9029999，未触碰发布保留测试集。Actor/Critic与Rust/PyTorch在真实局面交叉核验最大输出误差2e−5以下、logp差1e−6以下；原规则和搜索45项测试通过。
- 贪心评估取合法最大logit而不是Q。单独部署评估入口跳过softmax，10k逐局分数、决策数、初始预测及候选数完全相同。

## 实测

| 累计训练局数 | 1,000局开发评估均分 | 抽样策略均分（末批1k） |
|---:|---:|---:|
| 0 | 88.71 | — |
| 10k | 153.75 | 129.88 |
| 20k | 195.92 | 177.74 |
| 40k | 230.82 | 221.82 |
| 60k | 237.90 | 232.94 |
| 100k | 241.96 | 240.65 |
| 120k | 242.90 | 239.45 |

![PPO学习曲线及Critic估分](data/afterstate-ppo/learning.png)

| 策略 | 同开发10k平均分 | 单线程决策耗时 | 核心墙钟 |
|---|---:|---:|---:|
| PPO 20k | 196.1708 | 4.04μs | 26.95s |
| DQN 20k（4倍回放） | 137.2834 | 1.21μs | 29.36s |
| PPO 100k（91k最佳） | 241.6868 | 4.40μs | 144.15s |
| DQN 100k（基础） | 164.5339 | 1.32μs | 44.69s |
| PPO 120k（116k最佳，跳过softmax） | **244.0099** | 4.32μs | 174.74s |
| DQN 500k（4倍回放+CUDA Graph） | 248.2762 | — | 181.8s |
| DQN 1.5m（冻结候选权重平均） | 270.637 | 1.54μs | 711.5s（含负分支） |
| V74 greedy（既有） | 283.0552 | 5.20μs | — |

100k生成3,816,722 actual transitions 和24,364,041 candidate features，15,760次更新；20k参数调整分支新增811,889 actual transitions 和5,365,952 candidate features，3,324次更新；核心训练及评估循环175秒（不含Python/GPU启动和末端独立评估）。初期PPO比DQN在相近20k训练局/核心用时表现显著更高，但不同网络结构、更新算法及训练种子混杂，不能单独归因PPO。10万局PPO样本效率优势明显但墙钟不如CUDA Graph DQN，后期平台约240；延长回报、提高熵后升至244，不能认为已打破平台。

最终最佳检查点116k，冻结候选 `runs/afterstate-ppo-explore-20261228/candidate-244.bin`（ACD160v1；不兼容旧A0160v01）。新全独立1万局均分 **243.841±0.567**（95% CI），中位248，最高315；初始Critic预计236.06，决策4.32μs。采样策略（同开发1万局）均分240.04，初始估分236.08，差−3.96；贪心均分244.01，差−7.93，因此Critic对训练用随机策略估值与贪心策略数值不同，不应直接认为是DQN式估计错误。与既有DQN270同开发种子配对差−26.627±0.743。未达到270或280，不能替换既有V74，不盲目扩大。

建议：留存PPO架构作为可训练对照，下一阶段若继续，应在相同Afterstate-Conditioned网络主干上比较 PPO 与 Double DQN，而不是把早期优势全归于 PPO；另外考察候选动作得分差分的共享特征容量和更稳定的长程回报，实测同训练时间、同参数量、同独立验证棋力。

## 重现

```powershell
cargo build --offline --release --manifest-path engine/Cargo.toml --example afterstate_ppo
.venv/Scripts/python.exe -B training/afterstate_ppo.py runs/afterstate-ppo-20261228 --games 20000
.venv/Scripts/python.exe -B training/afterstate_ppo.py runs/afterstate-ppo-20261228 --games 100000 --resume
.venv/Scripts/python.exe -B training/afterstate_ppo_fork.py runs/afterstate-ppo-explore-20261228 --games 120000 --entropy 0.03 --lam 0.99
cargo build --offline --release --manifest-path engine/Cargo.toml --example afterstate_ppo_greedy
.venv/Scripts/python.exe -B training/afterstate_ppo_report.py
```

新复现使用独立运行目录（fork/report中父目录匹配对应实验）。完整逐批状态/动作原始数据、actor快照、模型/优化器/RNG检查点及逐局评估日志保留于ignored runs。报告及曲线、聚合指标、模型哈希、逐局确认数据见 [data/afterstate-ppo](data/afterstate-ppo)。模型SHA256 fe312b7c49fdc878c4ce4e9ab9268696829d4f02ef7c5fefe60082c5ebc7ecba。未提交推送。
