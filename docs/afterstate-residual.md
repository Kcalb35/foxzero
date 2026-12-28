# Afterstate Residual Network 首轮（2026-12-28）

> 归档说明（2026-12-28）：本方向已经停止。保留本文、统计结论和图示；原始数据、模型和专用脚本已按要求清理。文中旧的路径、命令、哈希及当时状态仅为历史记录，参见 [旧实验索引](retired-experiments-20261228.md)。

目标：固定 V74 与原精确 0-Roll，不重新做强化学习，学习未到掷骰边界的确定性搜索残差。独立实验；没有更改正式引擎、默认模型或 1-Roll。

## 方法与数据

Q0(s,a)=W(T(s,a))。对动作执行后的 child，若终局则使用规则精确终分，若已到下一实际掷骰则固定 V74 的估值；否则 W(child)=V74(child)+Delta_theta(child)。标签均为冻结 V74 FP32 通过现有 Search::decide 得到的全合法动作精确有限 0-Roll 值。没有读取未来环境骰面或外部教师。生成时每个多选局面以8%概率随机从合法动作探索；只保留至少一个未结算 child 的候选组，精确边界仍保留对应 base/target 以监督相对排序。

- 20,000 局，环境种子 4100100000–4100119999，与上一轮 Q₀ 标签相同；6线程，6.980s。837,579 个多选局面中 554,791 个含未结算候选（66.24%）；保留 3,668,215 个动作候选，1,688,407 个未结算、1,979,808 个精确。全部边界/终局标签与 V74/真值的差绝对值 <0.001 分。
- 固定 179B 记录：seed u64、step u16、exact u8、160维特征、base f32、Q标签 f32；按整局 seed 切分训练/留出 499,247/55,544 组。已省略完全精确的组，所以条件组的指标不可与前次 Dueling 全组留出指标直接等同。
- Delta 网络 160→128→32→1（24,769参数），主干从 V74 暖启动，输出层零初始化；原 V74 独立冻结。Loss：未结算候选 Δ 残差 MSE + 0.006 soft-target 排序 CE（2分温度）+ 0.10 soft 期望遗憾（分数/100）。AdamW，batch1024候选组，lr7e−4→7e−5 cosine，seed101，20轮，GTX1660 SUPER CUDA 总约55.70s。best epoch13 按留出动作遗憾选择。
- 零残差基线未结算候选 RMSE 7.033、含未结算候选组遗憾0.531、最优命中85.68%；最佳残差网变为 RMSE5.972、遗憾0.334、命中88.52%。Rust/PyTorch 对16条记录的残差预测最大绝对误差5.74e−6分。

## 原始一万局同种子验证

单线程标准 Release、V74 FP32、开发验证种子9000000–9009999、关闭探索，终局及掷骰直接边界精确处理。直接 residual 为每个合法候选一次 V74 估值，若 child 未结算再做一次 Δ 估值。强制动作直接执行（基线 exact 0-roll 保留其原处理）。

| 策略 | 平均终分 | μs/步 | 相对精确0-Roll配对差及95%半宽 |
|---|---:|---:|---:|
| V74 greedy | 283.0552 | 5.2046 | −9.2741 ±0.6165 |
| Afterstate Residual | 287.7526 | 7.6575 | −4.5767 ±0.5418 |
| V74 精确0-Roll | 292.3293 | 45.4335 | 0 |

Residual 相对 greedy +4.6974 分，恢复约50.6%的 greedy→0-roll 棋力差；相对精确搜索提速5.93倍，但仍不能替换精确模型。平均 Δ 前向仅2.197次/决策。512局在残差自身诱导状态上审计：Q RMSE2.6155、价值遗憾0.15169分/多选局面、最优93%（92.36%含同分）；不同策略访问分布不可直接混同。

## 轻量精确回退

开发子集9003000–9004999（2,000局）同局 V74 精确0-roll均分292.6425。所有回退均无额外手写策略分；使用现有精确搜索估值。backup1 对未结算 child 展开一层，再用 residual 预测尾部；late 仅最后一轮被动精确搜索；round6 最后一轮全精确；small1=late + 对合法动作≤2的未结算 child 进行精确搜索；small2=small1 + Extras≤1且无pending的 child；near=late + 对预测最佳分1.5分内的未结算候选精确复核，均非严格全局最优证明。

| 策略 | 均分 | μs/步 | 配对差 ±95%半宽 |
|---|---:|---:|---:|
| backup1 | 290.147 | 20.352 | −2.495 ±0.930 |
| late | 289.893 | 5.689 | −2.750 ±1.151 |
| round6 | 291.399 | 18.222 | −1.244 ±1.055 |
| small1 | 290.240 | 9.005 | −2.403 ±1.105 |
| small2 | 290.948 | 22.396 | −1.695 ±0.962 |
| near | 291.365 | 22.618 | −1.278 ±0.820 |

另8,000局（9000000–9002999、9005000–9009999），未参与上述回退策略初筛，交错复测（该开发集未用于训练标签）：

| 策略 | 均分 | μs/步 | 配对差及95% CI |
|---|---:|---:|---|
| 精确0-roll | 292.2510 | 48.0289 | 0 |
| late | 289.1364 | 8.5293 | −3.1146 [−3.7027,−2.5265] |
| small1 | 289.3870 | 9.5613 | −2.8640 [−3.4457,−2.2823] |

small1 提速5.02倍、延迟−80.09%，但低2.86分且未达到预设290分；late 提速5.63倍、更快但多0.25分损失。初筛的290.24分未被独立复测复制。整体比纯 Dueling Q0 (270.25分、1.56μs) 更接近精确搜索；与旧 Q0 Top-2 (291.65分、30.40μs) 相比则是速度/棋力不同折中，不能宣称全面优势。

## 复现及下一步

    cargo build --offline --release --manifest-path engine/Cargo.toml --example afterstate_residual
    mkdir runs/afterstate-residual-repro
    engine/target/release/examples/afterstate_residual.exe generate models/zero-roll-s101-V74.bin runs/afterstate-residual-repro 4100100000 20000 6 8
    .venv/Scripts/python.exe -B training/afterstate_residual.py runs/afterstate-residual-repro --epochs 20 --batch 1024
    .venv/Scripts/python.exe -B training/afterstate_eval.py runs/afterstate-residual-repro 9000000 10000

原数据、最佳残差 bin/pt、训练及逐局评测在 ignored runs/afterstate-residual-20261228。注意 best-delta.bin 是**残差**（使用A0导出格式），不能作为V74的独立替代值网络。其他策略用 afterstate_residual eval MODEL DELTA FIRST N THREADS MODE。聚合记录在 docs/data/afterstate-residual。

下一阶段优先将轻量 residual 作为 1-roll 内部搜索的候选方案，小样本同5ms/节点预算测端到端收益（不能从 standalone 0-roll 提速直接推算；1-roll 内部树结构/缓存不同），或研究共享 V74 主干、直接 W 训练/轻量 residual 特征。暂不改默认模型，未开启长训。
