# 主表对照与复核

[论文第 4 页表 1](../paper/main.pdf#page=4) 对比了 14 张共同图上的 MRR。[逐图 CSV](https://github.com/xiaobri/KDD2027/releases/download/round39-v2/published-comparison.csv) 保留原始精度、跨论文差值、本地对照和各图最优方法。这里的“已有最佳”只覆盖下面两篇工作的主表，不代表全部公开文献或实时榜单。

- [Yi 等，NeurIPS 2025，表 2、3](https://proceedings.neurips.cc/paper_files/paper/2025/file/036912a83bdbb1fd792baf6532f102d8-Paper-Conference.pdf#page=8) 共有 17 张图。取交集时排除 ML-20M、mooc 和 tgbl-comment。前七张图使用 CRAFT，后七张图使用 CRAFT-R。计算每张图的论文最优值时纳入所有已报告方法，包括 SGNN-HN 和 DyGFormer。
- [Fei 等，表 1、2](https://arxiv.org/pdf/2610.38385v2#page=6) 复用 Yi 等的基线，并提供 Window-based PPR 和 Time-decay PPR。数值固定于 arXiv v2。[OpenReview](https://openreview.net/forum?id=f9ys7RS1iT) 将稿件标注为 ICLR 2027 Conference Submission。
- 本项目使用同一个 Last-Hop 模型（A10），每张图先对五个种子取均值，再对 14 张图等权平均。只与原候选协议对照。统一负采样结果另见正文表 2。没有根据测试成绩在 SUM8 和 Last-Hop 之间切换。

## 逐图结果

下表采用 0 到 1 的 MRR，PDF 主表采用 MRR × 100。差值按两篇论文的显示精度计算。已有最佳列先在每张图取两篇主表中最高的 MRR。两篇复用同一组基线，不能算作独立重复实验。

| 图 | CRAFT 或 R | Window PPR | Decay PPR | 已有最佳 | 取得最佳的方法 | 本地 Decay PPR | SUM8 | Last-Hop | 相对已有最佳 |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| GoogleLocal | 0.6235 | 0.6589 | 0.6589 | 0.6589 | 两种 PPR | 0.6790 | 0.4784 | 0.6992 | +0.0403 |
| Yelp | 0.7269 | 0.7131 | 0.7228 | 0.7269 | CRAFT | 0.7357 | 0.6607 | 0.7579 | +0.0310 |
| Taobao | 0.7068 | 0.7060 | 0.7181 | 0.7181 | Decay PPR | 0.7202 | 0.6400 | 0.7687 | +0.0506 |
| YouTube | 0.5892 | 0.6751 | 0.7056 | 0.7056 | Decay PPR | 0.7056 | 0.6911 | 0.7411 | +0.0355 |
| Flickr | 0.6234 | 0.7046 | 0.7193 | 0.7193 | Decay PPR | 0.7193 | 0.7449 | 0.7651 | +0.0458 |
| WikiLink | 0.7548 | 0.8616 | 0.8616 | 0.8616 | 两种 PPR | 0.8616 | 0.7753 | 0.8749 | +0.0133 |
| tgbl-review | 0.4177 | 0.2820 | 0.3703 | 0.4177 | CRAFT | 0.3839 | 0.5620 | 0.5402 | +0.1225 |
| Wikipedia | 0.8825 | 0.8601 | 0.8917 | 0.8917 | Decay PPR | 0.8917 | 0.9076 | 0.9106 | +0.0189 |
| Reddit | 0.8933 | 0.8944 | 0.8961 | 0.8961 | Decay PPR | 0.8961 | 0.8901 | 0.9004 | +0.0043 |
| LastFM | 0.5521 | 0.4485 | 0.4666 | 0.5521 | CRAFT-R | 0.4666 | 0.6117 | 0.6126 | +0.0605 |
| UCI | 0.7511 | 0.7154 | 0.7880 | 0.7880 | Decay PPR | 0.7881 | 0.7694 | 0.7917 | +0.0037 |
| Flights | 0.8316 | 0.8569 | 0.8615 | 0.8615 | Decay PPR | 0.8615 | 0.7275 | 0.8650 | +0.0035 |
| tgbl-coin | 0.8847 | 0.7903 | 0.8129 | 0.8847 | CRAFT-R | 0.8257 | 0.8991 | 0.8685 | −0.0162 |
| tgbl-flight | 0.9139 | 0.8925 | 0.8945 | 0.9139 | CRAFT-R | 0.8945 | 0.9231 | 0.9139 | 0.0000 |
| **宏平均** | **0.725107** | **0.718529** | **0.740564** | **0.756864** | 按图取最佳 | **0.744968** | **0.734369** | **0.786403** | **+0.029539** |

宏平均用舍入前的本地结果和原文公开的数值计算。Last-Hop 在 12 张图上高于已有最佳，tgbl-flight 按原文精度持平，tgbl-coin 低于 CRAFT-R。这个计数只比较均值，没有做跨论文显著性检验。三张 TGB 图上 SUM8 单独使用均强于 Last-Hop。

## 为什么要区分原文值和本地值

1. 原文 CRAFT-R 在 tgbl-coin 为 0.8847，本地验证选模后为 0.7490。原文 CRAFT 在 tgbl-review 为 0.4177，本地为 0.2262。当前证据不足以把差异归因于某一个因素。评估模块贡献应优先使用同候选、同历史的本地对照。
2. 九张图使用发布的候选，另五张图按 CRAFT 规则在本地重建。Fei 等在 GoogleLocal 按 256 个事件、在 Yelp、Taobao 和 tgbl-coin 按 2,048 个事件刷新，并扩展到时间戳末尾。本地逐时间戳刷新。在 tgbl-review 上区分源和目标的编号后，PPR 从 0.383938 变为 0.370325。
3. [独立 PPR 复核记录](https://github.com/xiaobri/KDD2027/releases/download/round39-v2/ppr-replay.csv) 的 paper_comparison_mrr 列采用论文刷新频率，并在 tgbl-review 分开节点编号。14 张图有 13 张与原文一致到四位小数。UCI 为 0.788105，原文为 0.7880。original_strict 列对应主表本地 PPR。
4. 以本地原候选和严格历史为准，Last-Hop 在 14 张图上都高于本地 CRAFT、CRAFT-R 和 Decay PPR。相对本地 Decay PPR 的平均增益为 0.041435。相对于等容量统计对照 A9 的增益为 0.001621，后者更适合衡量末跳特征的独立贡献。DyGFormer 的 tgbl-flight 验证选模结果缺失，涉及它的宏平均限于 13 张图。

[复核步骤与数据格式](README.md#checking-table-1)
