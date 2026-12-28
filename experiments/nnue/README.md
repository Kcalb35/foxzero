# 整数 NNUE 与估值缓存：历史试验

历史试验：早期实验代码保存在 [a76e573 的 experiments/nnue](https://github.com/Kcalb35/foxzero/tree/a76e573d0710811eecaa8ecaf6406b8d236e36ee/experiments/nnue)，以下复现命令针对当时的源码。当前正式估值缓存为 16,384 槽、8,192 个 2 路 bucket，512 KiB；历史报告中的 32,768 槽为当时基线。

## 正式引擎用法

1-Roll 当前在首次分析时分配 16,384 项估值缓存（2 路、512 KiB），随 Search 实例释放。只缓存同一模型的非终局分数。实际掷骰后 reset 清理确定性搜索表，纯估值可跨掷骰保留。调试改骰、回放跳转后应清除旧分析。单独的 Greedy 和 0-Roll 无需分配该表。

```powershell
cargo build --release --manifest-path engine/Cargo.toml --example expectimax --example learn
engine/target/release/examples/expectimax.exe models/zero-roll-s101-V74.bin 9001712 64 8 50000nodes 81001712 --int16
```

expectimax 支持 --no-roll-cache 做对照。默认精度为 FP32。Rust 调用 Model::into_int16()，expectimax、learn 和 training/train.py 传 --int16 可选择整数推理，要求 x86-64 AVX2 且权重满足累加范围。不支持时显式报错。Python 训练的该选项作用于自玩和验证，梯度更新和权重文件仍为 FP32。续训需保持推理选项一致。正式引擎使用 engine/src/nnue.rs，以下历史实验使用独立副本。

# V74 整数 NNUE 试验

Windows x86-64 AVX2，Rust release，单线程。仅在 engine/target/nnue-lab 构建副本。仓库根目录依次运行以下命令，原始逐局 CSV 在副本目录。bench 使用 build 生成的 expectimax，audit 使用单独开启全量重算断言的 audit。不要在副本中自行重新编译计时程序。

```powershell
.venv/Scripts/python.exe experiments/nnue/build.py
.venv/Scripts/python.exe experiments/nnue/bench.py
.venv/Scripts/python.exe experiments/nnue/audit.py
```

同一 models/zero-roll-s101-V74.bin 在加载时量化，无训练。每个搜索实例保存上一叶子的 160 个输入和 128 个 INT16 累加值，按特征差更新，尺度 1024。第二层按输出通道缩放，分别采用 16 位或 8 位范围，两者都用 i16 存储、AVX2 madd 和 i32 累加。输出层 i64 累加，返回分值时转回浮点。仅用于 V74 引擎合法输入。加载时检查累加上界。

验证环境种子从 9000000 开始，搜索种子从 81000000 开始。关闭探索。9 组循环轮换三种实现，0-Roll 每组 200 局，1-Roll 每组 4 局、每步 10000 节点。时间取总决策时间除以总步数。分差按同种子配对，95% 区间为均值 ± 1.96 个标准误。

|搜索|精度|局数|微秒/步|均分|相对 FP32 配对差及区间|
|---|---|---:|---:|---:|---|
|0|FP32|1800|55.14|291.34|基线|
|0|16|1800|34.63|291.81|+0.48 [-0.25,1.20]|
|0|8|1800|34.72|291.31|-0.02 [-0.96,0.91]|
|1|FP32|36|3190.68|291.61|基线|
|1|16|36|1850.94|291.08|-0.53 [-1.42,0.36]|
|1|8|36|1857.92|294.17|+2.56 [-2.51,7.62]|

另沿 FP32 的 1800 局轨迹复核。两种整数增量结果均与各自从零累加逐位一致。553316 个候选相对 FP32 的平均绝对差为 0.217 和 0.292 分。78460 次多选决策分别改变 1064 和 1621 次。小样本无法证明棋力等效。未启用保留测试集。
## 统一速度复测

依次运行 `.venv/Scripts/python.exe experiments/nnue/speed.py` 和 `.venv/Scripts/python.exe experiments/nnue/layers.py`。前者重建实验副本，后者在该副本上插桩。不要并发运行。单线程 Ryzen 5 5600G，V74，Release，6 组轮换。old 为当前搜索搭配旧 AVX 推理，fp 为正式可执行文件，int 为实验版 INT16。种子沿用上文起点。逐局 CSV 在 engine/target/nnue-lab/speed。speed-results.txt 列依次为模式、版本、局数、决策数、每步平均纳秒、节点、估值、掷骰、回退比例、完成采样目标、均分、相对 fp 配对分差、95% 区间半宽。计时模式受调度影响，短测只用于性能分析。

layers 使用正式 FP32 的 0-Roll 轨迹，每 1024 个真实叶子分别循环测量，保持输入顺序，末尾不足一批舍弃。输出列依次是特征编码、旧整网、正式第一层、正式整网、整数第一层、整数整网的总纳秒以及样本数。第二层与输出合计按差值估算，批内重放的缓存条件与完整搜索不同。整数第一层的偏置在第二层入口加入。

```
53839300 837384600 393122500 734952100 42814700 254226700 1662976
57658800 872274000 420181900 805857400 44394700 268492500 1741824
56537600 919423600 343029500 622980800 43897200 267752100 1692672
```
## INT16 与跨掷骰缓存联合实验

在仓库根目录依次运行 `.venv/Scripts/python.exe -B experiments/nnue/cache_bench.py` 和 `.venv/Scripts/python.exe -B experiments/nnue/cache_multi.py`。独立副本与逐局 CSV 位于 engine/target/nnue-cache。单线程环境种子从 9000000 开始，搜索种子从 81000000 开始。8 线程从 9001712 和 81001712 开始。均为 V74 验证，关闭探索，四组轮换，32,768 项直接映射表按线程每局重建，命中时核对完整归一化状态。只复用模型分数，终局仍走计分。两种基线使用同一程序关闭缓存槽位。

cache-results.txt 前 12 行依次是预算、版本、局数、决策数、每步平均纳秒、节点、估值请求、缓存命中、模拟掷骰、回退率、总命中率、均分、相对同精度无缓存的配对差与 95% 区间半宽。末 4 行为 8 线程 5 万节点的版本、局数、决策数、平均毫秒/步、命中率、均分和局/秒。按引擎墙钟计吞吐，包含每组 16 局的尾部等待。固定节点时逐局断言除耗时和缓存命中外各字段一致。10ms 模式仅用于速度观察，按时中断会改变轨迹。
