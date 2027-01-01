# 第 20 轮 · 外部时序图模型恢复训练预算

在第 17 轮的同一查询、同一负例和同一严格历史上，比较第 17 轮四个冻结方法、第 19 轮三个固定训练步数基线及第 20 轮三个新检查点系列。每个外部配置独立训练 5 个种子，每个检查点在两套候选上完整测评。运行前方案见 [PLAN.md](PLAN.md)。

## 对应哪些作者设置

| 模型和数据 | 训练范围与批量 | 验证与停止 |
|---|---|---|
| [CRAFT / CRAFT-R](https://github.com/luyi256/CRAFT/tree/81590a78dddf1f0f589bc710fec2effd83f6cd5a) 全部 14 图 | 全训练集每轮打乱，逐图批量 200 或 400，BPR | 逐批 AP 等权，严格提高才保存，最多 200 轮，耐心 15 |
| [DyGLib](https://github.com/yule-BUAA/DyGLib/tree/3aacc36b94b8d2d8293d70a74fdf6d39089b4163) 的五张小图 | 新节点预留后按时间遍历训练流，批量 200，BCE | AP 和 ROC-AUC 的批均值都不下降才更新，最多 100 轮，耐心 20 |
| [DyGLib_TGB](https://github.com/yule-BUAA/DyGLib_TGB/tree/fc2af7e09e132133a1e45602927ffedb69b6ab1b) 的 review、coin、flight | 完整训练集按时间遍历，批量 200，BCE | 所有原始验证事件及官方 v2 负例的 MRR 不下降才更新，最多 100 轮，耐心 20 |
| [TGB-Seq 示例](https://github.com/TGB-Seq/TGB-Seq/tree/c1ee801ea4301c2f944f5b3da10cbc5310fa4f68/examples) 的六张图 | 全训练集按时间遍历，GoogleLocal 批量 200，其余 400，BCE | AP 和 ROC-AUC 的批均值都不下降才更新，最多 50 轮，耐心 5 |

所有模型均为 Adam，学习率 0.0001，权重衰减 0。每轮完整验证，仅取最终选中权重做两套测试。作者程序里与模型选择无关的中间测试及分组验证不参与本轮流程。训练数据与验证范围由第 17 轮既有数据集切分边界确定。小图保留 70/15/15 时间分位切分。图间训练量、负例利用和可用的选模标签不同。

- CRAFT 的网络直接使用官方源文件，启动前校验 SHA-256。逐图结构、丢弃率、批量来自[论文表 8](https://proceedings.neurips.cc/paper_files/paper/2025/file/036912a83bdbb1fd792baf6532f102d8-Paper-Conference.pdf#page=27)。BPR、位置和时间间隔编码、两层输出头及随机打乱沿用官方 README 命令，验证采用命令默认的单负例 AP。R 多一个最近 K 条交互内重复计数编码。两种版本都在所有图上训练。
- DyGFormer 的小图配置来自 [DyGLib 的 load_best_configs](https://github.com/yule-BUAA/DyGLib/blob/3aacc36b94b8d2d8293d70a74fdf6d39089b4163/utils/load_configs.py)，保留源和目标分端的动态补齐、各 50 维的四通道、100 维时间特征、两层两头。按作者随机种子 2020 从训练截止后出现的两端节点里抽取全图节点总数的 10%，去掉涉及这些节点的训练边与训练历史。验证和测试沿用原始全流的严格历史。TGB 配置用作者发布的对应扩展。TGB-Seq 使用[基准论文的批量与逐图参数](https://proceedings.iclr.cc/paper_files/paper/2025/file/db5ca61dbc08cf5143c05ad2d1b0b2ca-Paper-Conference.pdf#page=20)及示例仓库早停，补齐时两端共用最大宽度。Taobao 和 WikiLink 缺少可核实的 DyGFormer 逐图最佳值，使用 DyGLib 默认的长度 32、块长 1、dropout 0.1。
- 统一只用交互历史。额外节点、边属性输入为零。每条训练正例搭配一个来自相应训练目标去重表的随机负例。五个小图的 CRAFT 训练和验证排除同刻双向邻居。训练通过 GPU 均匀抽样和碰撞时重抽实现，和原生 CPU 伪随机序列有差异。验证单负例逐条复核作者采样器，保留代码允许的随机重合。TGB 使用测试流相同的节点编号，按原事件顺序恢复重复三元组，未对验证负例重新抽样。
- 实现使用 FP32、允许 TF32，采用 CUDA Graph 和批量历史寻址。CRAFT 词表至少十万行时，Adam 在下次访问一行前补齐之前所有零梯度步对其权重和矩的影响，验证及保存前补齐全表。DyGFormer 的原始小图 UCI 用常规实现，其余使用相同结构和检查点的优化实现。训练及验证的动态补齐宽度按逻辑批计算，正负例各自考虑。测试时同一逻辑批内所有候选共享补齐规则，正例没有单独待遇。分块打分不改变这一宽度。

## 从现有缓存复现

在项目根目录执行。需有 `LP_ROOT` 中第 7、15、16、17、19 轮的历史、切分、训练、排名和审计缓存，以及第 19 轮 vendor 和依赖环境。GPU 环境为 Python 3.10、PyTorch 2.4.0+cu121、NumPy 2.2.6、SciPy 1.15.3、nvcc 12.6、RTX A6000。图和 PDF 使用另一个带 ReportLab 的 Python、fontconfig、Liberation Sans、Droid Sans Fallback、DejaVu Sans 和 pdftoppm。

```bash
set -euo pipefail
: "${LP_ROOT:?Set LP_ROOT to the external experiment directory}"
export LP_ROOT PYTHON="${PYTHON:-python3}" PLOT_PYTHON=/usr/bin/python3
export PYTHONPATH="$LP_ROOT/vendor/TGB:$LP_ROOT/vendor/TGB-Seq:$LP_ROOT/.deps${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_OFFLINE=1
./round20/run.sh prepare
LP_TEST_CUDA=1 CUDA_VISIBLE_DEVICES=0 ./run_tests.sh
GPUS="0 1 2 3 4 5 6 7" ./round20/run.sh sweep
./round20/run.sh finish
```

- `all` 依次完成 prepare、sweep 和 finish，不重复单测。单独的 `report` 核验全量输入、逐步早停、排名文件、候选指纹、配对区间和 CPU 抽查。单独的 `export` 生成静态报告、图和压缩包。执行 finish 包含上述 report 和 export，最终成稿会写到仓库根目录的 ROUND20.md 与外部实验目录。
- `./round20/run.sh status` 打印进度，`watch` 每 120 秒刷新 `$LP_ROOT/runs/round20/PROGRESS.md`。进度表只展示已有 5 个完整种子的逐图均值。单个方法可以用 `"$PYTHON" -m round20.report --partial craft_r` 检查完整子集，三种方法齐备的子集用 `--partial joint`。这些结果不能当作 14 图等权主表。
- GPU 分配上限取启动时空闲显存的 76% 和 30 GiB 的较小值。全局队列和每个种子各有锁。中断后可重新运行 sweep，已完成的跳过，训练完成的模型直接重评，训练未完的从最近的轮次持久化点继续。更改算法、配置或输入后请使用新的输出位置。单种子快速检查可用 `CUDA_VISIBLE_DEVICES=0 "$PYTHON" -m round20.experiment UCI craft 0 --smoke`，其输出在单独的 smoke 目录。

## 结果表

每种模型使用第 17 轮的同一测试三元组与候选 ID，严格读取过去的历史。首位为独占第一，排名按并列平均，图内按原始事件计权。跨图按同编号种子先等权再计算五种子均值与样本标准差。重采样沿用每图有放回抽种子与时间块共 10,000 次的规则，方法共享索引。各组只统计有对应事件的图。区间以当前图和已训练模型为条件，未校正多重比较。

`panel=uniform/original` 分别为统一 100 负例与原始候选。`method=flow_counts` 是完整融合，`r19_` 开头的外部方法为第 19 轮排名，其余同名方法代表第 20 轮。`comparison=flow_counts-craft` 为完整融合减新 CRAFT，`craft-r19_craft` 为新 CRAFT 减旧 CRAFT。空分组保留空值。

- seeds.csv、contrasts.csv、corrections.csv 给出逐图结果、全部 45 个配对比较和相对 PPR 的首位变化。
- coverage.csv、training.csv、epochs.csv 给出完成情况、实际训练预算和每轮的验证、选模、早停数据。
- audit.csv 包含两轮共 840 份外部排名的核对信息，replay.csv 是针对第 20 轮 420 份排名的 CPU 抽查。
- review.csv 为 tgbl-review 原始候选的事后诊断。两轮各两种 CRAFT 方法各五个种子，逐条重放检查点并核对排名，再按历史目标资格分解 MRR 差异。首次生成该表需要一张 GPU，默认设备 0，可设置环境变量 GPU。该诊断不参与训练与模型选择。

压缩包只包含汇总表、报告、图和说明，解压后执行 `sha256sum -c SHA256SUMS` 复核。检查点、源数据和逐事件排名不打包。
