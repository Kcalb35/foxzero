# REACH：以超过 280 分为目标的风险感知策略（2026-12-28 阶段结项）

## 1. 目标与验收口径

用户目标是严格超过 280 分（281 分起）的概率达到 99%，均分尽量高，交互不明显等待。280 分本身算失败。该目标不同于此前单纯最大化平均终分的 V74/DQN。不把开发集最佳、理论可达性或小批量试验误认为 99% 已实现。当前是阶段收尾，不追加训练，不修改规则。

## 2. 原理与信息边界

- 单一网络以 settled chance boundary（可见动作及奖励结算完毕，尚未产生下一次随机骰面）为输入。256→128→64→32→8，共 43,496 个参数，FP32/AVX2；输入按 16 缩放，输出为终分均值和七个严格超阈值（170、220、260、280、290、300、310）的 logit。
- 效用 U=E[S]+premium·P(S>280)，交互参数 premium=800。它提升低尾稳定性，但有限 premium 并非严格字典序优化，也不保证真实胜率最大。
- 规则派生的宽松终局可达性：枚举 9,932 种理想化终局布局（最小付费动作数 24/25/26 分别对应 7/396/9,529 种），放宽奖励顺序与未来骰面限制，跟踪剩余动作、奖励、颜色缺口及橙紫积分损失。完整布局集合给必要条件；64 个代表布局提供 margin 特征。LIVE=0 仅表示在该宽松上界下亦不可达，LIVE=1 不表示有高概率能完成。狐狸分等于狐狸数乘五色最低分，是弱项放大机制。
- 0-roll 精确展开所有当前可见的合法选择到终局或下一随机边界，状态去重；1-roll 按效用筛选至多 6 个不同边界，每个候选最多 96 个合成投掷样本，深度 1，节点预算 36,000，prior=4，endgame=0。不同候选共享合成骰面；按样本 6/18/54/96 分批淘汰；小非被动骰池若 6^k≤96 则完全枚举。缓存跨同一真实投掷内的动作，真实投掷/历史修改时失效。
- 每次决策只有一个模型。规则约束、输入结构、效用和搜索预算是人工设计的归纳偏置；没有手写选骰偏好，没有人类牌谱。REACH001 随机初始化；REACH002 重新编码历史 V74 自玩实际终分（五代共 30 万局，非教师动作标签），后续新自玩；TD、Fork 继续自玩已有检查点。最新分支不是完全重新随机初始化。
- 环境、训练探索、合成搜索各自独立随机流；实际骰面按环境种子、轮次、主动/被动、掷骰次数及颜色对齐。模型和搜索不读取未来真实骰面。风险输出用真终分的严格阈值指示，終局 280 与 281 有单元测试。运行断言要求已观察到的成功局从未被 LIVE 判死，但不构成对全部可能状态的形式化证明。

## 3. 四个训练阶段（已结束）

| 阶段 | 代数 | 数据局数 | 新自玩 | 最佳检查点 | 2500 局开发达标率 | 均分 | 累计阶段用时 |
|---|---:|---:|---:|---|---:|---:|---:|
| REACH001 | 38 | 780,000 | 780,000 | V37 | 76.88% | 288.45 | 607.1 s |
| REACH002 | 30 | 725,000 | 425,000 | V29 | 81.84% | 291.33 | 716.1 s |
| REACH002 TD | 60 | 1,320,000 | 1,320,000 | V59 | 89.52% | 295.11 | 1571.6 s |
| REACH002 Fork | 27 | 378,000 | 378,000 | V15 | 88.60% | 294.48 | 811.9 s |

合计 3,203,000 数据局，其中 2,903,000 新自玩；训练分支之间有承接与历史数据，不把它们视为完全独立随机起点的受控比较。各代开发评测使用无探索，seed=14000000000 起的 2,500 局；训练使用各自不重叠的 seed 范围（base + generation×1,000,000），样本按完整局划分 98/2%。逐代 premium 变化，表中无新增 1-roll 搜索，不是统一 premium 的架构消融。

TD：从 reach2/V22.pt 开始，lambda=.65，risk=.75，每代 22k 局，replay 60/25/15，实际终分 MSE 加阈值 BCE、额外 280 BCE，冻结网络后用同一局后续边界做 lambda-return。共 29,040,119 条边界记录、27,313 个优化步骤；V60 收尾 89.16%、295.24。Fork：从 reach-td/V22.pt 开始，lambda=.55，risk=.9，fork=30%，pair_weight=.55，每代 14k；同时对两个竞争边界用同一组合成骰面生成配对辅助目标，不修改实际游戏轨迹。共 8,890,505 条边界记录、8,568 次优化；V27 收尾 88.48%、294.01。V28 的 D28.csv/.rows/.pairs 均为 0 字节，无 V28 检查点或完成指标；不纳入统计。保留原目录，训练脚本恢复时自动隔离中断文件。此轮不续训。

环境：Windows，GTX 1660 SUPER，PyTorch 2.16.0+cu132，CUDA 13.2。逐轮配置、样本、步数、误差、吞吐量、对照置信区间和图像由原 reach_report.py 导出：
[REACH001](data/reach/reach1/training.png) /
[REACH002](data/reach/reach2/training.png) /
[TD](data/reach/reach-td/training.png) /
[Fork](data/reach/reach-fork/training.png)。
对应目录保存 config.json、history.jsonl、metrics.csv、paired.csv.gz、summary.json。关键二进制权重与 SHA-256 见 [checkpoints/manifest.json](data/reach/checkpoints/manifest.json)。原始模型与可续训的 .pt 检查点、D/E 数据继续留在 runs/ 各目录，本次未重跑训练。配置内 command（最初的 --until）与 history 共同确定已完成的代数；如需续训使用 --resume --until N（N 大于已完成代数）。

## 4. 已有搜索实验与正负结果

下列均为开发试验，首先按同组种子比较，不跨组把小差异当成显著增益。

- 384 局早期对照：一层 88.54%、296.159 分、5.59 ms/步；更深三层 84.38%、291.622 分、14.20 ms/步。没有深层搜索收益，停止盲扩。原始记录 [earlysearch](data/reach/earlysearch/)。
- 768 局停止规则试验：相同一层搜索 89.58%、295.742 分；最后主动投掷的 reroll stopping-value（接受最优效用 vs 再掷期望）89.32%、296.068 分，耗时增加；premium=1500 为 90.10%、294.553 分，均分下降，未证明更优稳定配置。原始记录 [stop-pilot](data/reach/stop-pilot/)。
- 1600 局配对 (seed=14000300000)：V74+0-roll 78.44%、292.712 分；TD V35 无附加随机搜索 87.875%、293.907 分；V35 默认预算 90.75%、295.941 分、6.245 ms/步，配对提高 12.31 个百分点（95% CI [10.15,14.48]），均分 +3.229 [1.923,4.534]；Fork V6 同预算 90.125%、295.679 分；更重配置 width8/samples180/nodes60000/premium2000 为 89.44%、294.651 分、9.576 ms/步。因此大的预算、较高 premium、Fork 并非单调提升。原始记录 [td-search](data/reach/td-search/)。
- V35 的 148 个失败局：52 个 <250、55 个 250–269、41 个 270–280。成功局平均 300.52 分，失败局 250.99 分，两组狐狸平均分分别 114.55/80.76，差 33.79 分，占两组终分差约 68.2%；纯紫最低 47、纯绿最低 36、纯橙最低 28、纯黄最低 23，另有并列。134 个失败局直到最后观测边界仍未被宽松 LIVE 判死，另 14 个到第六轮才首次判死。这指向末端资源不足、颜色瓶颈，以及狐狸乘法放大风险，但终局相关性不证明因果；LIVE 未判死不代表实际能救回。

## 5. 本次收尾：重新编译、统一预算选择

当前源代码重新编译后，原 V35 前 800 局逐局终分及最终各色状态、首次判死轮次全部一致（0/800 不匹配）。cargo test 44+8=52 项通过；release 下 reach/paired examples 成功编译。没有训练。

同 seed=14000300000 起 800 局（已有 1600 局的子集，开发选择而非测试），统一 5 线程、premium=800、width=6、samples=96、depth=1、nodes=36000、prior=4、endgame=0：

| 候选 | 严格 >280 | 均分 | ms/步 |
|---|---:|---:|---:|
| TD V35 | 90.875% | 296.576 | 4.081 |
| 原桌面模型 TD V22 | 90.375% | 295.803 | 4.265 |
| TD V59 | 90.250% | 296.180 | 4.265 |
| Fork V15 | 91.750% | 296.290 | 4.377 |
| Fork V27 | 89.625% | 296.189 | 4.302 |

选择规则：成功率优先，均分用作平局次序。选定 Fork V15。相对 V35 的开发集配对达标率差 +0.875 pp，95% CI [-1.331,+3.081]，并无显著优势；只是当期候选，不能宣称 Fork 全面优于 TD。独立测试在选定之前不看成绩，后续不按测试集调参。原始记录 [closeout-dev](data/reach/reach-closeout-dev-20261228/)。

## 6. 复现与文件索引

从仓库根目录运行：
```powershell
cargo test --locked --manifest-path engine/Cargo.toml
cargo build --locked --release --manifest-path engine/Cargo.toml --target-dir engine/target/reach-closeout --example reach --example paired
.\.venv\Scripts\python.exe training/reach_report.py docs/data/reach/v74.csv runs/reach-td runs/reach-fork
.\.venv\Scripts\python.exe training/reach_closeout.py runs/earlysearch runs/stop-pilot runs/td-search runs/reach-closeout-dev-20261228 runs/reach-closeout-test-20261228
```

评测严格关闭探索且独立合成骰面；原始逐局 CSV 以 gzip 无损压缩，完整每局分数、每步耗时与终局盘面均保留。JSON 含命令、模型哈希、样本数、Wilson 置信区间、配对均分差、时间分位数；新的独立评测另含可执行文件哈希。training/reach_eval.py 支持显式指定同次编译的 baseline examples；旧调用默认路径仍兼容。

## 7. 未解决的研究问题（不是当前收尾的完成条件）

1. 99% 尚待达成且是否可由当前规则/策略实现没有严格证明，不能为满足目标而改成 ≥280 或挑种子。
2. 下一次研究优先做逐机会的失败反事实诊断：记录末端真实可见状态、reroll/extras 储备、各色未完成布局 margin、接受/拒绝期望差。区分真实坏骰、前期过度依赖某个骰面、网络校准错误和宽度/采样淘汰导致的误选。原 Astra 临近额度结束曾观察到多数失败局在末段用完 reroll，但现有终局 CSV 不保留逐步储备，所以该观察不是本记录已复验的统计结论。
3. 若要继续，先验证同一状态下的配对反事实反而是否能在更早识别单点依赖、保留备用奖励；有实质收益再训练更好的风险/资源价值。避免直接继续加深搜索、调高 premium 或无目标长训。下一次调参必须更换独立保留种子。
4. 规则派生必要条件与抽样搜索还不能给逐局最优证明，也不等同完全无先验系统；代码与权重本身尚有显式游戏规则表示。

## 8. 2000 局预先选定候选的独立配对验收

seed=24000000000 起 2000 局，独立 search=98000000000；固定第 5 节预算、5 线程，均无探索，V74 使用同次编译的 0-roll 对照。预先选定 Fork V15，V35 是历史参考。

| 策略 | >280 局数 | >280 (Wilson 95% CI) | 均分 | <250 局数 | 平均 ms | P99 ms |
|---|---:|---:|---:|---:|---:|---:|
| V74 + 0-roll | 1543 | 77.15% [75.26,78.94] | 292.666 | 124 | 0.0514 | 0.883 |
| Fork V15 | 1819 | 90.95% [89.61,92.13] | 295.630 | 76 | 4.330 | 28.174 |
| TD V35 | 1841 | 92.05% [90.78,93.16] | 296.059 | 49 | 4.128 | 26.566 |

Fork V15 相对 V74 严格达标率 +13.80 pp [11.83,15.77]，均分 +2.964 [1.804,4.123]；V35 为 +14.90 pp [12.91,16.89]，均分 +3.393 [2.248,4.538]。V35 vs Fork V15 为 +1.10 pp [-0.33,2.53]、+0.430 分 [-0.407,1.266]，差值未达统计显著。V35 的低尾（5% 分位 270 vs 258.95）、平均耗时及 P99 均较好，决策上更偏向 V35。与历史 1600 局证据方向一致。此处将该批测试作为发布决策辅助比较，不再将它称为最终冻结 V35 的无偏验收；重新取独立 seed=25000000000 测试冻结 V35，不调搜索超参数或重训。V15 的预先选定测试成绩仍完整报告。

此次候选比较的数据：[closeout-test](data/reach/reach-closeout-test-20261228/)。
复现（新目录名避免覆盖已有结果）：

```powershell
.\.venv\Scripts\python.exe training/reach_eval.py runs/reach-closeout-dev-repro 'v35,docs/data/reach/checkpoints/reach-td-V35.bin,800,6,96,1,36000,4' 'desktop,docs/data/reach/checkpoints/reach-td-V22.bin,800,6,96,1,36000,4' 'td59,docs/data/reach/checkpoints/reach-td-V59.bin,800,6,96,1,36000,4' 'fork15,docs/data/reach/checkpoints/reach-fork-V15.bin,800,6,96,1,36000,4' 'fork27,docs/data/reach/checkpoints/reach-fork-V27.bin,800,6,96,1,36000,4' --examples engine/target/reach-closeout/release/examples --threads 5 --seed 14000300000 --games 800 --skip-v74
.\.venv\Scripts\python.exe training/reach_eval.py runs/reach-closeout-test-repro 'selected,docs/data/reach/checkpoints/reach-fork-V15.bin,800,6,96,1,36000,4' 'v35,docs/data/reach/checkpoints/reach-td-V35.bin,800,6,96,1,36000,4' --examples engine/target/reach-closeout/release/examples --baseline-examples engine/target/reach-closeout/release/examples --threads 5 --seed 24000000000 --search 98000000000 --games 2000
```

## 9. 冻结发布候选 V35：最终保留集验收

在决定发布 V35 后固定权重和 INTERACTIVE 参数。已将 models/reach-280.bin 指向 TD V35，SHA-256 f2457b1b055cc4a824e48842250e0760d46daacc9146985977c05ee1adf4e657；旧 TD V22 权重保留在其版本化实验记录中。独立环境 seed=25000000000…25000001999、合成搜索 seed=98500000000，5 线程，与第 8 节不重叠；无探索。此后不按测试结果调参。

| 指标 | V74 + 0-roll | 冻结 TD V35 + 1-roll |
|---|---:|---:|
| 严格 >280 | 1530/2000 = 76.50% | 1784/2000 = **89.20%** |
| Wilson 95% CI | [74.59%,78.31%] | [87.76%,90.49%] |
| 平均终分 | 291.736 | **294.451** |
| 终分标准差 | 26.629 | 21.441 |
| 5% 分位 | 238 | 258 |
| <250 分局数 | 142 | 81 |
| 平均每决策耗时 | 0.0495 ms | 4.232 ms |
| P99 决策耗时 | 0.863 ms | 27.907 ms |
| 最大决策耗时 | 11.809 ms | 83.508 ms |

逐局配对：成功率 +12.70 pp [10.67,14.73]（挽救 358 局，丢失 104 局），均分 +2.716 [1.477,3.954]；V35 的 87,592 次决策无一次超过 100 ms，P95=19.344 ms，P99.9=39.224 ms。该计时为同机器 5 线程批量引擎决策时间，不等于 GUI 总响应时间。该最终新批次表现低于另一批 92.05%，应同时记录：两个各 2,000 局的 V35 结果为 92.05%/89.20%，描述性合并 3625/4000=90.625%，但先前一批参与了发布候选选择，不能当作额外无偏最终验收。最后一批单侧 95% Wilson 下界 88.01%，离 99% 目标仍远。不得只挑最好 92.05% 对外宣称达标。

失败局 216 个，其中 195 个一直未被宽松上界判死，1 个第 5 轮、20 个第 6 轮才判死。详细盘面与颜色诊断见 [release/failure-summary.json](data/reach/reach-closeout-release-20261228/failure-summary.json)。今后研究重点仍是提前识别颜色瓶颈和 reroll/extras 资源分配，而非盲增搜索与训练规模。此次仅冻结一个经验证更好的阶段版本。

最终复现：
```powershell
.\.venv\Scripts\python.exe training/reach_eval.py runs/reach-closeout-release-repro 'desktop,models/reach-280.bin,800,6,96,1,36000,4' --examples engine/target/reach-closeout/release/examples --baseline-examples engine/target/reach-closeout/release/examples --threads 5 --seed 25000000000 --search 98500000000 --games 2000
.\.venv\Scripts\python.exe training/reach_closeout.py runs/reach-closeout-release-20261228
```

原始逐局与元数据：[release](data/reach/reach-closeout-release-20261228/)。此时未提交/推送 Git；此前大量其他架构实验也在同工作树，不能把它们混入本次提交而不审查。

### 桌面交付状态

最终 V35 已嵌入桌面 release 源码与二进制。npm run build（TypeScript 检查+Vite）通过，cargo test --locked --release --manifest-path desktop/src-tauri/Cargo.toml 的 2 项测试全部通过：10 局完整自动演示逐步核对推荐、概率、终分期望及合法动作，20 局历史回放/续接一致性。cargo build --locked --release --manifest-path desktop/src-tauri/Cargo.toml --features custom-protocol 成功。引擎另有 52 项测试全过；共 54 项。唯一编译警告是 layout.rs 的 plans 字段未读，不影响构建。未启动 GUI 或修改用户正在运行的进程；命令行引擎结果与桌面接口一致性已测试，但没有人工实玩验证。

### 旧架构清理（结项后）

遵循用户新决定：以 >280 的概率价值为研发主线，只保留旧方法的文档、结论、图和已冻结的基线工程。删除无关试验脚本、未采用模型、原始轨迹/训练输入及编译缓存，共 59,941 文件、192.86 GiB。REACH 的完整训练/评测数据及历史 D70–D74（30 万自玩）导入依赖保留；参见 [旧实验索引](retired-experiments-20261228.md)。不删除 REACH 自身的 TD 或 Fork 训练选项，也不改变冻结 V35 权重。

清理后复验：Rust 41 项单元测试 + 8 项集成测试全部通过；移除的三项只属于已退役实验。V68/V74 之前的 10,000 局冻结逐局哈希全等（均分 287.2980/292.3293）；V35 最终评测前 128 局终分及各色终局盘面、判死标志全部一致（0 个差异）。TypeScript/Vite 与桌面两个自动演示/回放测试通过，权重 SHA-256 不变。无训练或新性能选型。
