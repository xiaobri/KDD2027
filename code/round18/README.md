# 第 18 轮 · 末跳特征消融、等参数对照与 PPR 分组

实验结论见 `ROUND18.md`，运行前确定的比较见 `PLAN.md`。以第 17 轮的 70 个 Sum8 检查点及候选分数为固定输入。本轮只重拟合训练尾段校准器，保留原始候选与统一 100 负例两套评测。每套均恢复 22,190,087 条事件的权重。两套结果共享正例，不能当成两份独立样本。

## 从哪里看起

- 主比较在 `contrasts.csv` 中取 `graph=all14`、`panel=uniform`、`group=all`、`metric=mrr`、`comparison=full-matched`。所有差值均为前者减后者。改为 `panel=original` 查看原始候选。改为 `graph=without_taobao` 查看剔除 Taobao 的敏感性。
- A0–A10 的字段顺序为 `ppr`、`sum8`、`fixed`、`base`、`margin`、`flow`、`counts`、`no_flow`、`no_margin`、`matched`、`full`。A5 去掉历史计数，A6 去掉全部末跳特征，A7 保留保护分差、去掉存留比例和多样性，A8 只去掉保护分差。A9、A10 各拟合 25 个系数。
- `first`、`repeat` 按有向节点对在严格历史中是否出现划分。`low`、`mid`、`high` 使用各图训练尾段 PPR 前两名相对分差的四分位点分组，`zero` 为整份列表的 PPR 都为零。两个维度分别切分同一批事件。空组分数留空。
- 指标在图内按事件加权，跨图对组内有事件的图等权。`sd` 为五种子样本标准差。`low` 和 `high` 两列为 10,000 次种子与时间块配对重采样的双侧 95% 区间端点，未校正多重比较。`graphs_up` 和 `seed_pairs_up` 分别表示正差值图数和正差值的图与种子组合数。

## 复现环境

从代码仓库根目录运行，基于第 17 轮提交 `1569f2b` 和本轮的 `round18/` 目录。需要完整外部实验根目录 `LP_ROOT`，其中包含先前使用的事件与候选、计数、PPR、时间、Sum8 分数、切分、检查点和第 17 轮排名。保留第 17 轮所依赖的更早各轮目录。结果 ZIP 仅用于查阅汇总和校验，逐事件输入与模型文件保留在本地。

本次使用 Python 3.10.20、PyTorch 2.4.0+cu121、NumPy 2.2.6、SciPy 1.15.3 和八张 RTX A6000。沿用仓库已有的 TGB、TGB-Seq 和 CUDA 环境，测试使用已构建的项目依赖。绘图可单独使用安装了 ReportLab 的 Python，并需 fontconfig、Liberation Sans 和 Poppler 的 pdftoppm。

```bash
set -euo pipefail
: "${LP_ROOT:?Set LP_ROOT to the existing external experiment directory}"
export LP_ROOT PYTHON="${PYTHON:-python3}"
export PYTHONPATH="$LP_ROOT/vendor/TGB:$LP_ROOT/vendor/TGB-Seq:$LP_ROOT/.deps${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_OFFLINE=1
CUDA_VISIBLE_DEVICES=0 LP_TEST_CUDA=1 ./run_tests.sh
GPUS="0 1 2 3 4 5 6 7" ./round18/run.sh all
PLOT_PYTHON=/usr/bin/python3 ./round18/run.sh figures
./round18/run.sh package
```

`all` 按顺序执行以下三步，也可用阶段名分别运行。工作文件、日志和结果写到 `$LP_ROOT/runs/round18/`，本次约 1.9 GiB。重新运行会替换对应阶段的第 18 轮结果。变更特征或数据时先隔离输出，并从受影响的最早步骤重新计算。

1. `fit` 检查切分、缓存、候选顺序与检查点，重新选择固定混合的权重，逐图逐种子拟合八种校准器。A10 重新求解并核对目标值后按第 17 轮系数打分。`fits.csv` 中 A10 的系数和优化诊断来自第 17 轮，`refit_loss` 与 `refit_max_coef_diff` 记录本轮复拟合。CPU 再核对权重、目标值和梯度。
2. `rank` 读取两套冻结分数并分批计算全部方法的平均名次。全量核对四个共享方法，每图每套另取 256 份列表用 CPU 验算所有方法。磁盘上的 `*_rank2.npy` 存储两倍名次，三个维度依次为列表、种子、方法。`*_group.npy` 中 0–3 对应低、中、高、全零。
3. `report` 生成或更新分块统计，导出主表和两份事后分析表，随后独立核对排名和主表。只改统计代码时可先用 `"$PYTHON" -m round18.report` 强制重建所有分块，再运行 `./round18/run.sh report`。

每个 GPU 进程只看见一张卡。PyTorch 显存上限取 12 GiB 和进程启动时可用显存的 70% 中较小者，拟合要求至少 6 GiB 空闲。可缩小 `GPUS` 列表，或用 `BATCH` 调低打分批量，默认 8192。单图排查可依次运行 `CUDA_VISIBLE_DEVICES=0 "$PYTHON" -m round18.fit UCI` 和 `CUDA_VISIBLE_DEVICES=0 "$PYTHON" -m round18.rank UCI`。正式导出需全部 14 图。

## 结果清单

| 文件 | 数据行 | 内容 |
|---|---:|---|
| seeds.csv | 7,392 | 各图、两种跨图汇总、两套候选、七组、三个指标与 11 种方法的种子分数和均值 |
| contrasts.csv | 36,960 | 55 对模型的种子差、均值、区间和方向统计 |
| corrections.csv | 13,440 | 各方法相对 PPR 的首位纠正、破坏、净变化和名次变化。跨图直接汇总事件，seed=mean 为五种子均值 |
| splits.csv | 14 | 切分边界、样本数、采样种子、输入摘要、分差阈值 |
| fits.csv | 560 | 校准参数、固定混合权重、检查点摘要和优化诊断 |
| checks.csv | 28 | 两套候选的列表数、事件数、分组覆盖与独立排名抽查数 |
| audit.csv | 28 | 共享排名检查数、首次与重复事件数、候选与输出摘要 |
| event_weighted.csv | 924 | 事后按全部事件加权的分数，含去掉 Taobao 的结果 |
| interactions.csv | 128 | 事后比较低组增量减高组增量，按同一组种子和时间块配对计算 MRR 区间 |

`figures` 从 CSV 生成三张矢量 PDF 和对应 300 dpi PNG。`package` 再次执行主表审计后生成 `round18-results.zip`。报告为本次实验的静态文档，打包优先使用结果目录内的带图 Markdown 和 PDF，缺少带图稿时采用仓库的 Markdown。重新计算数值后需要同步检查报告文字与图表。解压后在结果包根目录运行 `sha256sum -c SHA256SUMS` 即可核验每个文件。
