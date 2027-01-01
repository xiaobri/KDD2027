# 第 19 轮 · 外部时序链路预测基线

## 研究问题

相同的测试查询、负例、历史截止时间和评测指标下，第 17 轮完整融合与 CRAFT、CRAFT-R、DyGFormer 各相差多少？主表采用 14 图等权。统一 100 负例与原始候选单独汇总。前者作为主要比较，后者衡量换回数据集原始候选时的变化。事先方案见 `PLAN.md`。本轮所有图在此前研究中使用过。

### 代码与适配

- CRAFT 与 CRAFT-R 直接从 [作者实现](https://github.com/luyi256/CRAFT/tree/81590a78dddf1f0f589bc710fec2effd83f6cd5a) 载入，运行前校验两个源文件的 SHA-256。使用[论文附录表 8](https://proceedings.neurips.cc/paper_files/paper/2025/file/036912a83bdbb1fd792baf6532f102d8-Paper-Conference.pdf#page=27)的逐图邻居数、层数、宽度和 dropout。保留位置编码和目标最近交互间隔，开启两层输出头，使用 BPR。R 仅额外加入候选在最近 K 条源节点历史中的出现次数编码。两版本都在所有图上训练。按外部实现预分配节点编号范围，历史及梯度只来自协议允许的记录。两部图的源节点历史仅包含目标节点，嵌入表使用目标编号区间。所有有效 ID 均从 1 开始，0 专用于补齐。
- DyGFormer 以 [DyGLib 的实现](https://github.com/yule-BUAA/DyGLib/tree/3aacc36b94b8d2d8293d70a74fdf6d39089b4163) 为参照，保留四个通道、可学习时间编码、双端邻居共现、两层两头 Transformer 和 MergeLayer。没有附加节点、边文本或属性输入，各用 172 维零向量。每侧为自身加最近 31 条历史，左对齐，右补零到 32 个位置，固定两块，每块 16 个位置，通道宽度 32，时间特征 100 维，dropout 0.1。该设置与作者按图配置及批内动态补齐有差异。批量实现复用源序列，通过 CUDA 核计算共现和小规模注意力。用官方相同参数对照前向和梯度。训练损失为正负例二元交叉熵。
- 两个模型族都按双向邻接序列读取历史，保留每条事件和同一时刻的原事件顺序，自环写入两次。每个查询只使用时间严格小于它的交互。测试期间可用此前已发生的验证和测试事件。按整数时钟确定历史，先求时间差再转为浮点秒数，避免直接用浮点绝对时间判定同刻。Reddit 的索引保留毫秒精度。
- 所有外部模型沿用第 17 轮的 70 组训练图与种子组合。每图每个种子的训练正例、负例池、训练尾段和候选保持一致。保持外部模型的一正一负损失，分别用种子 1900–1904 按行打乱负例列，每轮取其中一个，12 轮不重复。两类负例在缓存中按来源排列，不能简单取前十二列。每轮另打乱训练行。单图每轮 131,072 条，tgbl-coin 与 tgbl-flight 各 262,144 条，批量 512 或 1024，每轮 256 步，Adam 学习率 0.0001，12 轮共 3,072 步。第 17 轮的 Sum8 在训练时使用整份列表，优化器和学习率计划也不同。训练正例数与更新步数相同，负例计算量、参数量和运算量不同。
- 每轮在第 17 轮训练尾段校准列表上计算 MRR，选最高的检查点，同分选早。模型在两套测试候选上共享检查点，不使用原验证集或测试集调参。张量使用 FP32，GPU 矩阵乘允许 TF32。训练用 CUDA Graph 减少启动开销。没有混合精度损失缩放或测试时再训练。配置表中的 `config.batch` 为 CRAFT 论文的原始批量，`training.csv` 顶层 `batch` 为本轮实际批量。
- 训练策略、外部模型可用的附加属性及序列配置会影响比较。表格用于对比本项目的统一协议下的实现，不能代替原论文完整调参结果。

### 评测

原始候选中 9 图使用已有发布文件，其余 Wikipedia、Reddit、LastFM、UCI、Flights 五图沿用本地按 CRAFT 规则重放的文件。原始 tgbl-coin、tgbl-flight 每个正例有 20 个负例，其余为 100 个。统一候选使用第 16 轮种子 1601 的历史池 100 负例。每套 16,838,707 份列表，对 TGB 重复三元组恢复权重后为 22,190,087 条事件。两套共享正例。严格保持候选顺序与重复位置。正例名次为 1 加上高分负例数，再加同分负例数的一半。Hits@1 为独占第一，Hits@10 为该名次不超过 10。沿用第 17 轮按有向节点对判定的首次与重复组。

各图先按事件权重汇总，同编号种子跨图等权，再计算五个种子的均值与样本标准差。无事件的组保留空值。每图独立有放回抽取 5 个种子和原数目的非空时间块，所有方法共享索引。按测试首条时间戳为起点取最近整日，tgbl-coin 按 6 小时向下取整。共 10,000 次配对重采样，取 2.5% 与 97.5% 分位数，未校正多重比较。区间不含重新抽取图和候选的变异。

## 从已有缓存复现

在项目根目录运行，基于第 17 轮提交 `1569f2b`、本轮目录和绘图所用的 `round18/figures.py`。沿用之前各轮的外部实验目录 `LP_ROOT`，需要原始事件、测试面板、第 17 轮训练行和负例、校准数据、排名、切分及审计文件。结果压缩包不含原始数据、第三方仓库或检查点。本次使用 Python 3.10、PyTorch 2.4.0+cu121、NumPy 2.2.6、SciPy 1.15.3、g++、nvcc 12.6 和 RTX A6000。绘图另用系统 Python 的 ReportLab、Liberation Sans、fontconfig 和 pdftoppm。

```bash
set -euo pipefail
: "${LP_ROOT:?Set LP_ROOT to the external experiment root}"
export LP_ROOT PYTHON="${PYTHON:-python3}" PLOT_PYTHON=/usr/bin/python3
export PYTHONPATH="$LP_ROOT/vendor/TGB:$LP_ROOT/vendor/TGB-Seq:$LP_ROOT/.deps${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_OFFLINE=1
./round19/run.sh sources
LP_TEST_CUDA=1 CUDA_VISIBLE_DEVICES=0 ./run_tests.sh
./round19/run.sh prepare
GPUS="0 1 2 3 4 5 6 7" ./round19/run.sh sweep
./round19/run.sh report
./round19/run.sh figures
```

`./round19/run.sh all` 串联上述五个阶段，单元测试另行执行。输出在 `$LP_ROOT/runs/round19`。每卡一个进程，按卡上可用显存和图规模选取任务。PyTorch 显存分配上限取 12 GiB 与进程启动时空闲显存 70% 的较小值。可缩减 `GPUS`，默认卡 0。调度器按估算的任务量优先调度大型任务。单图检查可执行 `CUDA_VISIBLE_DEVICES=0 "$PYTHON" -m round19.experiment UCI craft 0 --smoke`，检查输出隔离到 smoke 目录。正式实验去掉 `--smoke`。每个种子的完成标记在检查点重载验证和两套排名写入后生成。相同协议下再次运行 `sweep` 可接续未完成的训练或重放已选检查点。更改任何算法、数据、训练预算后应使用独立实验目录。

## 事后诊断

主实验开始后发现 WikiLink 上固定正例行的目标覆盖率很低，故在独立目录追加了 CRAFT 五种子敏感性实验。主表保持原计划和原结果。使用 `GPU=0 ./round19/run.sh diagnostic` 单独复现。多卡时也可依次执行 `"$PYTHON" -m round19.fresh prepare`、按种子分卡执行 `CUDA_VISIBLE_DEVICES=0 "$PYTHON" -m round19.fresh run --seed 0`（各卡替换对应编号及种子），五份完成后再运行 `"$PYTHON" -m round19.fresh export`。额外调用第 7 轮已构建的训练负例采样器。

首次训练轮的行与负例沿用主实验。第二轮起继续使用种子 1207 的随机数序列，从同一段训练前缀每轮重新无放回抽取 131,072 行，每轮间允许重复。沿用第 17 轮负例池构造与按列抽取方法，新增行配套重新生成候选。更新数、学习率、参数初始化、校准列表和两套完整测试候选保持固定。该比较同时改变了训练事件和负例的覆盖范围，不能单独识别目标覆盖率的因果作用。压缩包中的汇总表包括此额外诊断，`all` 只执行主实验阶段。

## 阅读结果包

`panel=uniform` 和 `original` 分别表示统一和原始候选。`graph=all14` 与 `without_taobao` 分别表示全图和去掉 Taobao 的等权汇总。`group=all/first/repeat` 对应全量、首次与重复交互。主比较在 `contrasts.csv` 中筛选 `comparison=flow_counts-craft`、`flow_counts-craft_r`、`flow_counts-dygformer`，正值表示完整融合领先。其他对照 `ppr`、`sum8`、`fixed` 也使用第 17 轮原排名。

| 文件 | 行数 | 用途 |
|---|---:|---|
| seeds.csv | 2,016 | 每个方法的逐种子结果、均值及标准差 |
| contrasts.csv | 6,048 | 21 对方法的差值、置信区间、正差值图数与种子对数 |
| corrections.csv | 3,456 | 对 PPR 的首位纠正和破坏、名次升降与持平事件数 |
| coverage.csv | 42 | 逐图逐模型的种子和双面板覆盖 |
| audit.csv | 420 | 每个排名文件的独立直方图复算与候选指纹 |
| training.csv | 210 | 训练预算、最佳轮次、参数量、运行秒数、显存分配峰值、上游版本和检查点摘要 |
| epochs.csv | 2,520 | 每一轮的损失、训练尾段 MRR 与更新步数 |
| targets.csv | 14 | 训练行的正目标覆盖率及三个测试目标子集的事件数 |
| target_scores.csv | 336 | 按测试正目标是否出现在训练正例中分组的逐种子 MRR，探索性分析 |
| wikilink_fresh.csv | 12 | WikiLink CRAFT 固定行与每轮重新抽行的五种子结果、均值及配对区间 |
| replay.csv | 420 | 每个排名文件抽取 64 份等间隔列表，用 CPU FP32 重新打分，列出和 GPU 排名的差异 |

`training.csv` 的耗时涵盖该次任务的模型初始化、训练、选模和评测，不计公用缓存预处理。断点恢复时计本次恢复后的耗时。GPU 存在其他作业与并行调度，各方法没有统一的空闲卡计时条件。目标覆盖表仅统计作为正目标的记录。sampled 指入选为训练正例，prefix_only 指前缀里出现过但未入选，new_target 指在拟合前缀中从未作为目标。三组均可能以负例或历史邻居身份影响模型。首位转移计数按全部事件直接汇总，种子均值可能为小数。空组不能当零分。

`figures/` 包含矢量 PDF 与 300 dpi PNG。实验报告为本轮静态成稿，重新计算结果需同步核对报告内容。将正式 `ROUND19.pdf` 与带相对插图的 `ROUND19.md` 放在输出根目录后，执行 `./round19/run.sh package` 生成包含十一张汇总表、说明、报告、图和校验清单的压缩包。解压后可运行 `sha256sum -c SHA256SUMS`。
