"""Generate the Chinese report from audited CSVs, only after all jobs finish."""
from __future__ import annotations
import csv
import json
from pathlib import Path
import re
from statistics import mean, median

from round20 import OUT

PANELS = {"uniform": "统一", "original": "原始"}
EXT = {"craft": "CRAFT", "craft_r": "CRAFT-R", "dygformer": "DyGFormer"}
FULL = 'flow_counts'
MAIN = {'ppr': 'PPR', 'sum8': 'Sum8', 'fixed': '固定融合', FULL: '完整融合'}
ALL, MINUS = 'all14', 'without_taobao'
U, O = PANELS


def read(stem: str, root: Path = OUT) -> list[dict]:
    with (root / (stem+'.csv')).open(newline='') as f:
        return list(csv.DictReader(f))


def fmt(x) -> str:
    return f'{float(x):.6f}' if x != '' else '—'


def plus(x) -> str:
    return f'{float(x):+.6f}'.replace('-', '−') if x != '' else '—'


def interval(row: dict) -> str:
    return '['+plus(row['low'])+', '+plus(row['high'])+']'


def table(head: list, rows: list) -> str:
    assert all(len(r) == len(head) for r in rows)
    return '\n'.join('| '+' | '.join(map(str, r))+' |' for r in
                     [head, ['---']+['---:']*(len(head)-1), *rows])


def report(root: Path = OUT) -> str:
    def keyed(stem: str, field: str) -> dict:
        fields = ['graph','panel','group','metric',field]
        values = read(stem, root)
        data = {tuple(r[k] for k in fields): r for r in values}
        if len(data) != len(values):
            raise ValueError("Duplicate in "+stem)
        return data

    scores = keyed('seeds','method')
    diffs = keyed('contrasts','comparison')
    graphs = list(dict.fromkeys(k[0] for k in scores if k[0] not in (ALL, MINUS)))
    train = read('training', root)
    replay = read('replay', root)
    audit = [r for r in read('audit', root) if r['method'] in EXT]
    if (len(graphs), len(train), len(replay), len(audit)) != (14, 210, 420, 420):
        raise ValueError('Incomplete experiment')

    def s(m, p=U, g=ALL, h='all', k='mrr'):
        return scores[g, p, h, k, m]

    def score(*args):
        return float(s(*args)['mean'])

    def val(*args):
        return fmt(s(*args)['mean'])

    def pm(*args):
        a = s(*args)
        return fmt(a['mean'])+' ± '+fmt(a['sd'])

    def c(a, b, p=U, g=ALL, h='all', k='mrr'):
        return diffs[g,p,h,k,a+'-'+b]

    def diff(*args):
        return plus(c(*args)['delta'])

    def old(m):
        return 'r19_'+m

    def best(p, g=ALL, h='all'):
        return max(EXT, key=lambda m:score(m,p,g,h))

    def up(p):
        return sum(score(FULL,p,g) > score(best(p,g),p,g) for g in graphs)

    def weighted(m,p):
        rows = [s(m,p,g) for g in graphs]
        return sum(float(r['mean'])*int(r['events']) for r in rows)/sum(int(r['events']) for r in rows)

    def rows(m, g=None):
        return [t for t in train if t['method']==m and (g is None or t['graph']==g)]

    def config(m,g):
        return json.loads(rows(m,g)[0]['config'])

    doc = []

    def write(t):
        doc.append(t.strip())

    def tab(head, body):
        write(table(head, body))

    def image(stem, caption):
        write(f"![{caption}](figures/{stem}.png)")

    def summary(a, b, p):
        v = c(a,b,p)
        return [plus(v['delta']), interval(v), f"{v['graphs_up']}/14", f"{v['seed_pairs_up']}/70"]

    def headline(p):
        m = best(p)
        gap = c(FULL, m, p)
        return (f"**{PANELS[p]}候选**　完整融合 MRR 为 {val(FULL,p)}，"
                f"平均 MRR 最高的外部模型是 {EXT[m]}，达到 {val(m,p)}。"
                f"完整融合减该模型的差值为 {plus(gap['delta'])}，配对 95% 区间为 {interval(gap)}。"
                f"按每张图的五种子均值，完整融合在 {up(p)}/14 张图上同时超过三种外部方法。")

    write("""
# 恢复外部模型训练预算后的链路预测比较

## 01　核心结果与解释范围

第 20 轮　·　14 张图　·　每个外部方法 5 个种子　·　210 个新模型　·　420 份测试排名
""")
    for p in PANELS:
        write(headline(p))
    tab(["候选","方法","R19 MRR","R20 MRR","新减旧","完整减 R20","胜出图数"],
        [[PANELS[p], EXT[m], val(old(m),p),val(m,p),diff(m,old(m),p),diff(FULL,m,p),
          f"{c(FULL,m,p)['graphs_up']}/14"] for p in PANELS for m in EXT])
    write("> 末列表示完整融合相对该外部模型胜出的图数。按全精度计算差值，直接相减显示值可能有末位差异。")
    write(f"""
### 训练预算改变了什么

统一候选下，三种外部模型合计 42 个图与模型组合中，{sum(int(c(m,old(m))['graphs_up']) for m in EXT)} 个的五种子均值高于第 19 轮。完整融合和另外三个内部对照直接复用第 17 轮的排名，分数没有重新拟合。完整融合相对固定融合在统一和原始候选下分别变化 {diff(FULL,'fixed',U)} 和 {diff(FULL,'fixed',O)}。

### 公平比较的边界

本轮控制测试查询、候选、历史截止、事件权重和统计方法。外部模型使用作者或对应基准的训练与验证规则，完整融合继续只用训练集尾段校准。外部方法因此有额外的验证标签可用于选模。两轮的差值包含训练数据、负例、模型配置、优化步数与选模规则等共同变化，不能把差距全部归因于某个模块。

本轮统一只输入交互历史。Taobao 和 WikiLink 的 DyGFormer 没有可核实的逐图最优配置，采用 DyGLib 默认值。第 3 节列出适配项和版本。报告支持给定协议下的比较，不能由此断言在所有原生设置中达到最优。
""")

    write("""
## 02　评测设计与数据覆盖

### 测试协议与第 17 轮一致

两套候选各有 16,838,707 个列表，按重复三元组恢复权重后各为 22,190,087 条事件。每个外部检查点在两套完整候选上分别打分，保留原顺序和重复位置。真实目标加负例构成一个排序问题。

统一候选在严格更早的目标池内等概率无放回抽取 100 个负例，同源同刻所有正目标都排除，采样种子为 1601。原始候选中，6 张 TGB-Seq 和 3 张 TGB 图采用发布文件。Wikipedia、Reddit、LastFM、UCI、Flights 沿用已按 CRAFT 规则重放的候选。tgbl-coin 与 tgbl-flight 有 20 个原始负例，其余图有 100 个。

交互历史截止于查询时刻之前。更早的验证和测试正事件在后续预测中可见，同一时刻的事件彼此不可见。外部模型读取双向邻接历史，同刻沿用原始行顺序，自环保留两条邻接记录。Reddit 保留毫秒时间边界，先按整数时钟相减再换算成秒。候选和正例共享统一节点编号，0 用于填充。

### 每轮训练和验证正例

下表列的是实际输入的事件条数。CRAFT 与 CRAFT-R 共用同一份训练流。DyGFormer 在原五张小图上沿用新节点保留规则。测试列给出解压后的事件数。
""")
    def counts(g):
        a, d = rows('craft',g)[0], rows('dygformer',g)[0]
        return [g, *[f"{int(x):,}" for x in (a['n_train'],d['n_train'],a['n_val'],a['events'])],
                a['batch']]
    tab(["图","CRAFT 训练","DyGFormer 训练","验证","测试","批量"],[counts(g) for g in graphs])
    write("""
> 五张小图按照时间分位点 70% 和 85% 划分。其余采用对应基准的原始划分。完整模型沿用训练尾段校准的既有结果。所有比较中的原始事件、查询行、负例和参考排名均对照第 17 轮指纹。
""")
    write("""
## 03　模型配置和作者实现的对应关系

### CRAFT 与 CRAFT-R

沿用 [CRAFT 官方模型](https://github.com/luyi256/CRAFT/tree/81590a78dddf1f0f589bc710fec2effd83f6cd5a) 81590a7，按 [NeurIPS 2025 附表 8](https://proceedings.neurips.cc/paper_files/paper/2025/file/036912a83bdbb1fd792baf6532f102d8-Paper-Conference.pdf#page=27) 选择邻居数 K、维度 D、交叉注意力层数和丢弃率。共同使用两头、位置编码、候选最近交互时间间隔及两层输出头。R 版额外编码目标在 K 条源历史中的出现次数。本轮在所有图都跑两个版本，分别报告，不按测试结果切换。

### DyGFormer

使用 [DyGLib](https://github.com/yule-BUAA/DyGLib/tree/3aacc36b94b8d2d8293d70a74fdf6d39089b4163) 3aacc36、[DyGLib_TGB](https://github.com/yule-BUAA/DyGLib_TGB/tree/fc2af7e09e132133a1e45602927ffedb69b6ab1b) fc2af7e、[TGB-Seq](https://github.com/TGB-Seq/TGB-Seq/tree/c1ee801ea4301c2f944f5b3da10cbc5310fa4f68/examples) c1ee801 及 [ICLR 2025 表 8、9](https://proceedings.iclr.cc/paper_files/paper/2025/file/db5ca61dbc08cf5143c05ad2d1b0b2ca-Paper-Conference.pdf#page=20)。序列上限 L 含自身，块长 P。四通道各 50 维，时间编码 100 维，两层两头 Transformer。第 19 轮采用 L=32、P=16、通道宽度 32，本轮每端最多 32 块。节点和边原始属性通道分别传入 172 维零向量。

### 逐图超参数

前三项丢弃率按 CRAFT 的隐藏层、注意力、嵌入排列。最后两列属于 DyGFormer。
""")
    def hyper(g):
        x = config('craft',g)['model']
        y = config('dygformer',g)['model']
        drop = ' / '.join(str(x[k+'_dropout']) for k in ('hidden','attn','emb'))
        return [g,x['length'],x['dim'],x['layers'],drop,f"{y['length']} / {y['patch']}",y['dropout']]
    tab(["图","K","D","层数","三项丢弃率","L / P","丢弃率"],[hyper(g) for g in graphs])
    write("""
按批动态右补齐。TGB-Seq 的两端共用最大长度，其余图分端计算。训练和验证保持作者分别处理正负例的长度规则。两套最终测试在同一逻辑批内给所有候选相同的上下文宽度，以避免仅因正例位置不同而改变填充。拆分显存所需的微批时宽度不变。

> Taobao、WikiLink 的 L=32、P=1、丢弃率 0.1 来自上游通用默认设置。作者没有给出这两张图的逐图最优值。无额外属性输入、原始事件时间精度与固定测试协议均为与第 17 和 19 轮对齐的选择。
""")
    write("""
## 04　训练、选模与统计推断

### 恢复发布的训练流程
""")
    tab(["实现","训练顺序","上限","耐心","验证指标","存档条件"],[
        ["CRAFT 系列","逐轮打乱",200,15,"批均 AP","严格提高"],
        ["DyGFormer 小图","按时间",100,20,"批均 AP、AUC","两者均不降"],
        ["DyGFormer TGB","按时间",100,20,"官方验证 MRR","不下降"],
        ["DyGFormer TGB-Seq","按时间",50,5,"批均 AP、AUC","两者均不降"]])
    write("""
所有外部模型使用 Adam，学习率 0.0001，无权重衰减。每个正例从训练目标去重表均匀抽一个负例，保留原源节点，尾批照常使用。CRAFT 采用 BPR，五张小图排除同源同刻双向邻居，整批源节点都没有历史时沿用作者的跳过逻辑。DyGFormer 使用二元交叉熵。其小图训练从训练截止后仍出现的节点中按种子 2020 预留全图节点数的 10%，删除相关训练事件及对应历史。验证和测试可用全部严格历史。

CRAFT 的公开命令默认按 AP 选模，未启用可选的多负例 MRR。验证单负例从全图目标词表抽取，CRAFT 采样种子为 1，DyGFormer 为 0。小图 CRAFT 仍排除碰撞。其余场景保留作者采样器可能产生的正负重合。固定验证样本逐条与上游比对。三张 TGB 图的 DyGFormer 每轮合计评估 14,251,215 条验证事件对应的官方列表，tgbl-review 有 100 个负例，其余两图各有 20 个。验证使用 sigmoid 概率，最终测试沿用第 19 轮的原始分数。

第 19 轮每个外部模型只训练 12 轮共 3,072 步，正例限于拟合前缀的固定抽样行，负例从已有列表逐轮轮换，以训练尾段 MRR 选择轮次。第 20 轮重新初始化并按上述规则训练，GPU 随机数流保持采样分布和种子约定，训练样本顺序不要求与作者程序逐位一致。

### 排名与不确定性

名次为 1 加严格高分负例数，再加同分负例数的一半。MRR 取名次倒数均值，Hits@1 要求独占第一，Hits@10 为平均名次不超过 10。图内按事件加权。每个同编号种子先跨图等权，再取五种子均值和样本标准差。

每张图有放回抽取 5 个种子和该组原有数量的非空时间块，所有方法共用索引。时间从首条测试时间戳起按最近整日划分，tgbl-coin 按 6 小时向下取整。按原事件权重合并选中块，再跨图等权，重复 10,000 次取 2.5% 和 97.5% 分位。配对仅表示方法共享图、种子编号和时间块。两轮未强制共享所有随机抽样。

> 区间以这些图、候选和训练结果为条件，未重新抽图，未校正多重比较。两套候选共享正例。70 个种子对不能视为 70 个独立数据集。原验证数据的可见性与消耗的计算量并未统一。
""")

    write("""
## 05　总体性能

图中为第 17 轮冻结的四个内部方法与第 20 轮的三个外部模型。各列独立判断优劣。主指标为 MRR，命中率检验同一模型在首位和前十位的表现。表中 ± 后为五个种子间标准差。
""")
    image('overall','图 1　同一评测任务下七种方法的图等权结果，Full model 表示完整融合。')
    tab(["候选","指标","完整融合",*EXT.values()],
        [[PANELS[p], label, *[pm(m,p,ALL,'all',k) for m in (FULL,*EXT)]]
         for p in PANELS for k,label in [('mrr','MRR'),('hits1','Hits@1'),('hits10','Hits@10')]])
    write("三个外部模型的第 19 轮和第 20 轮命中率，以及全部 45 对方法的配对区间，均收录在结果表中。")
    for i,p in enumerate(PANELS):
        write(f"""
## 0{i+6}　{PANELS[p]}候选的逐图 MRR

每行按五种子平均。末列为完整融合减去该图中均值最高的第 20 轮外部方法。最高一列仅作描述。末行先对每种模型分别跨图等权，再选择均值最高的外部模型。正式比较对每个固定方法分别计算。
""")
        def graphrow(g):
            winner = best(p,g)
            return [g if g!=ALL else '14 图',*[val(m,p,g) for m in ('ppr',FULL,*EXT)],
                    EXT[winner],diff(FULL,winner,p,g)]
        tab(["图","PPR","完整融合",*EXT.values(),"外部最高","差值"],
            [graphrow(g) for g in [*graphs, ALL]])
        write("### 哪些图仍需改进")
        other = [g for g in graphs if score(FULL,p,g) <= score(best(p,g),p,g)]
        gaps = {g:score(FULL,p,g) - score(best(p,g),p,g) for g in graphs}
        worst, largest = min(gaps,key=gaps.get), max(gaps,key=gaps.get)
        cases = "完整融合未超过最佳外部方法的图包括 "+"、".join(other)+"。" if other else ""
        write(f"完整融合在 {up(p)}/14 张图上同时领先三种外部方法。{cases}相对各图最佳外部模型，最小差值出现在 {worst}（{plus(gaps[worst])}），最大差值出现在 {largest}（{plus(gaps[largest])}）。")
        write("### 与第 17 轮内部对照的距离")
        tab(["对照","对照 MRR","完整减对照","配对 95% 区间","胜出图数","胜出种子对"],
            [[MAIN[m],val(m,p),*summary(FULL,m,p)] for m in ('ppr','sum8','fixed')])
        write("> PPR 单独评估历史信号。Sum8 是第 17 轮冻结的时序网络。固定融合使用统一的混合权重。完整融合进一步结合末跳、计数与保护分差等信息。该表分离了外部排名和相对自身已有分支的增量。")
    write("""
## 08　完整融合与第 20 轮的逐图差值

每种外部方法固定比较，点在零的右侧表示完整融合均值更高。两套候选的横轴都用 0.001 MRR 为单位。表中胜出图数与胜出种子对按差值符号统计。
""")
    image("per_graph","图 2　完整融合减去三种外部方法的逐图 MRR 差值及配对 95% 区间。")
    tab(["候选","对照","完整减外部","配对 95% 区间","胜出图数","胜出种子对"],
        [[PANELS[p],EXT[m],*summary(FULL,m,p)] for p in PANELS for m in EXT])
    write("""
## 09　同一外部模型改变训练方案后的变化

图和表均为第 20 轮减第 19 轮。正值表示恢复训练配置后 MRR 较高。横向比较时应特别注意，DyGFormer 还改变了每侧分块数、各通道维度与补齐方式。
""")
    image("changes","图 3　每张图的 MRR 变化，数值以 0.001 为单位。统一和原始候选分别计算。")
    tab(["候选","模型","新减旧","配对 95% 区间","提高图数","提高种子对"],
        [[PANELS[p],EXT[m],*summary(m,old(m),p)] for p in PANELS for m in EXT])
    write("""
## 10　哪些图对训练方案更敏感

同一行内每个模型两列分别表示统一和原始候选下的新减旧 MRR，正负方向独立记录。两套测试任务复用同一检查点。
""")
    tab(["图", *[f"{EXT[m]} · {PANELS[p]}" for m in EXT for p in PANELS]],
        [[g,*[diff(m,old(m),p,g) for m in EXT for p in PANELS]] for g in graphs])
    for m in EXT:
        shifts = {g:score(m,U,g)-score(old(m),U,g) for g in graphs}
        lo,hi = min(shifts,key=shifts.get),max(shifts,key=shifts.get)
        write(f"**{EXT[m]}**　统一候选下的最大变化值为 {hi} 的 {plus(shifts[hi])}，最小值为 {lo} 的 {plus(shifts[lo])}。")
    write("### UCI 上的种子差异")
    write("CRAFT 在统一候选上的五种子标准差为 0.162822。种子 1、3 分别选中第 17、12 轮，MRR 为 0.390255、0.369223。另三个种子选中第 136 至 186 轮，MRR 均超过 0.675。验证 AP 也分成两组。五个种子均按同一规则保留，不能据此推断延长等待一定能挽回低分种子。")
    write("### WikiLink 专项核对")
    tab(["模型","R19 统一","R20 统一","R19 原始","R20 原始","原始差值"],
        [[EXT[m],*[val(a,p,'WikiLink') for p in PANELS for a in (old(m),m)],
          diff(m,old(m),O,'WikiLink')] for m in EXT])
    write(f"第 19 轮 CRAFT 每轮仅见 131,072 条固定 WikiLink 正例，涉及 74,920 个正目标。额外的逐轮重抽实验原始候选为 0.367491。新方案使用全部 27,635,253 条训练事件，结果为 {val('craft',O,'WikiLink')}。[CRAFT 原论文表 2](https://proceedings.neurips.cc/paper_files/paper/2025/file/036912a83bdbb1fd792baf6532f102d8-Paper-Conference.pdf#page=8) 为 0.7548。文献值仅用于量级核对，未混入本轮统计。")

    write("""
## 11　首次交互、重复交互与重复编码

按有向源目标对在严格历史中是否已经出现判断首次或重复。反向或同刻事件不计入重复。首次组覆盖 14 图。GoogleLocal、Flickr、YouTube 和 WikiLink 没有重复测试交互，重复组跨其余 10 张图等权。两组分母不同。
""")
    image("repeats","图 4　首次和重复组的图等权 MRR 以及完整融合减第 20 轮外部模型的差值。")
    write("### 第 20 轮 CRAFT-R 减 CRAFT 的变化")
    tab(["候选","分组","CRAFT","CRAFT-R","差值","配对 95% 区间","提高图数"],
        [[PANELS[p],hname,val('craft',p,ALL,h),val('craft_r',p,ALL,h),
          plus(r['delta']),interval(r),f"{r['graphs_up']}/{r['graphs']}"]
         for p in PANELS for h,hname in [('first','首次'),('repeat','重复'),('all','全部')]
         for r in [c('craft_r','craft',p,ALL,h)]])
    write("> R 版多了重复次数的编码和相应的输出参数。即使正目标属于首次交互，负例中也可能出现历史重复目标。")
    write("""
## 12　换候选和改变图权重后是否稳定

### 去掉 Taobao

Taobao 测试事件大多集中在一个时间块，去掉该图可检查总体差值对它的依赖。下表先报告每张图权重相同的差值和去掉 Taobao 后的结果。最后一列直接按事件数加权，测试事件较多的图权重较高。所有差值均为完整融合减第 20 轮外部模型。
""")
    tab(["候选","对照","图等权","去 Taobao","去 Taobao 区间","事件加权"],
        [[PANELS[p],EXT[m],diff(FULL,m,p),diff(FULL,m,p,MINUS),interval(c(FULL,m,p,MINUS)),
          plus(weighted(FULL,p)-weighted(m,p))] for p in PANELS for m in EXT])
    write("### 原始候选减统一候选")
    tab(["图或范围","完整融合",*EXT.values()],
        [[g if g!=ALL else '14 图',*[plus(score(m,O,g)-score(m,U,g)) for m in (FULL,*EXT)]]
         for g in [ALL,'tgbl-review','tgbl-coin','tgbl-flight','Reddit','YouTube','Flickr']])
    write("""
两套候选的正测试事件相同。tgbl-coin 和 tgbl-flight 的原始候选数量更少，另外 12 图虽维持 100 个负例，采样分布和重复项仍有差异。表中差值反映同一检查点面对不同候选的变化。

### 逐图区间
""")
    def signs(m, p):
        plus_n = sum(float(c(FULL,m,p,g)['low'])>0 for g in graphs)
        neg_n = sum(float(c(FULL,m,p,g)['high'])<0 for g in graphs)
        return [PANELS[p],EXT[m],plus_n,14-plus_n-neg_n,neg_n]
    tab(["候选","对照","区间全正","包含零","区间全负"],
        [signs(m,p) for p in PANELS for m in EXT])
    write("> 区间全正表示该图中完整融合相对相应模型的区间下限高于零。逐图探索结果应与整体主指标和每图绝对分数共同阅读。")
    write("""
## 13　tgbl-review 的反向变化

观察到两套候选上的变化方向相反后，额外重放 CRAFT 和 CRAFT-R 两轮的原始候选打分。该分析不参与模型选择，不改变测试列表和主表结果。原图沿用第 17 轮编号，源和目标有 298,589 个数字 ID 重叠，未切换到两端独立编号。
""")
    g = 'tgbl-review'
    tab(["方法","候选","R19 MRR","R20 MRR","新减旧","配对 95% 区间"],
        [[EXT[m],PANELS[p],val(old(m),p,g),val(m,p,g),diff(m,old(m),p,g),
          interval(c(m,old(m),p,g))] for m in ('craft','craft_r') for p in PANELS])
    write("""
### 首位排名的影响

在原始候选上，CRAFT-R 五个种子的 MRR 全部下降。独占首位的比例从 0.185894 降至 0.072803。按原事件权重和种子等权统计，13.13% 的事件从首位跌落，仅 1.82% 从其他名次升到首位。跌落、升至首位和两轮均未独占第一的事件对 MRR 变化分别贡献 −0.096283、+0.012059 和 −0.017741。损失主要来自原先排在首位的事件。

### 从未作为目标出现的负例能否解释下降

原始候选中有 11,466,177 个负例位置在预测前从未作为目标出现，占 72,891,900 个位置的 15.73%。这些负例不符合统一候选的历史池条件。逐个负例核对其排名影响。负例得分高于正例记 1，持平记 0.5，其余记 0。下表的前两列比例按负例组内位置计算。
""")
    rev = read('review', root)
    def decomp(m, r):
        part = [x for x in rev if x['method']==m and int(x['round'])==r]
        if len(part)!=5:
            raise ValueError("Missing review replays")
        for a in part:
            trained = m if r==20 else old(m)
            if abs(float(s(trained,O,g)['seed_'+a['seed']])-float(a['mrr']))>1e-11:
                raise ValueError("Review MRR mismatch")
        win = [mean(float(a[k+'_win']) for a in part) for k in ('eligible','ineligible')]
        effects = ['—','—']
        if r == 20:
            terms = [mean(float(a[k+'_delta']) for a in part) for k in ('eligible','ineligible')]
            if abs(sum(terms)-float(c(m,old(m),O,g)['delta']))>1e-11:
                raise ValueError("Decomposition mismatch")
            effects = [plus(a) for a in terms]
        return [EXT[m]+' · R'+str(r),*[f"{a:.3%}" for a in win], *effects]
    tab(["方法","历史组胜率","无历史组胜率","历史组贡献","无历史组贡献"],
        [decomp(m,r) for m in ('craft','craft_r') for r in (19,20)])
    write("""
每个列表的名次为 1 加历史组的超越数 H，再加无历史组的超越数 N。对两轮同一个事件，倒数名次差可精确写成两项之和。历史项为旧 H 减新 H，再除以两轮名次的乘积。无历史项以同一公式替换为 N。表中末两列按事件权重汇总并对种子平均，相加等于原始候选下的 MRR 变化。

20 份检查点重放的全部名次与已保存排名一致。CRAFT-R 的历史组贡献为 −0.102798，无历史组贡献为 +0.000833。无历史负例略微抵消了损失。虽然两组负例的平均胜率均下降，损失集中在影响 MRR 最大的首位附近。该分解衡量两轮在原始候选内发生的相对次序变化，不能单独识别更换候选分布或重复编码的因果作用。
""")
    write("""
## 14　实际训练量与选模代价

### 轮数和停止原因

每个格子列出五种子的实际训练轮次中位数和选中轮次中位数。第 19 轮对所有外部模型固定训练 12 轮，每轮 256 步。各轮输入事件数差异很大，轮次本身不能代替更新次数。
""")
    def epochs(g, m):
        r = rows(m,g)
        return " / ".join(str(median(int(x[k]) for x in r)) for k in ('epochs','best_epoch'))
    tab(["图","CRAFT","CRAFT-R","DyGFormer","三者总步数"],
        [[g,*[epochs(g,m) for m in EXT],
          f"{sum(int(x['steps']) for x in train if x['graph']==g):,}"] for g in graphs])
    def budget(m):
        r = rows(m)
        n = sum(int(t['steps']) for t in r)
        limits = sum(t["stop"]=='limit' for t in r)
        return [EXT[m],70-limits,limits,f"{n:,}", f"{n/(70*3072):.1f}×",
                f"{max(int(t['peak_bytes']) for t in r)/2**30:.2f}"]
    tab(["方法","提前停止","达到上限","更新总数","相对旧步数","峰值 GiB"],
        [budget(m) for m in EXT])
    write(f"""
合计完成 {sum(int(t['epochs']) for t in train):,} 个训练轮次，{sum(int(t['steps']) for t in train):,} 次梯度更新。第 19 轮共 645,120 次更新。CRAFT 系列跳过 {sum(int(t['skipped']) for t in train):,} 个整批均无源历史的批次。训练和测试共使用八张 RTX A6000。峰值为单训练进程记录的 PyTorch 分配峰值，未统计多个进程的合计峰值。

共有 {sum(int(t['restarts']) for t in train)} 次训练从持久化进度恢复。时间记录随 GPU 的并行负载变化。第 20 轮早停需要每轮完整验证，尤其三张 TGB 图要反复对官方候选打分，训练步数不能直接代表耗时。
""")
    write("""
## 15　完整性审计和数值一致性

### 从候选到汇总表

检查每个已选模型、实际更新数、指标历史和首次满足停止条件的轮次。载入最佳权重后重算验证结果。逐一核对两套排名与候选文件的摘要，再用名次直方图独立计算 MRR、Hits@1 和 Hits@10。重算第 17、19 轮共享的所有汇总结果与配对区间，绝对误差容差为 0.00000000001。
""")
    def volume(p):
        rr = [r for r in audit if r['panel']==p]
        return [PANELS[p],len(rr), f"{sum(int(r['lists']) for r in rr):,}",
                f"{sum(int(r['lists'])*(int(r['negatives'])+1) for r in rr):,}"]
    tab(["候选","排名文件","重计模型及种子后的列表数","打分位置数"],[volume(p) for p in PANELS])
    write("""
### CPU 独立重放

每份测试排名按行号等间隔抽取 64 份列表，包含首尾。CPU 使用 FP32，独立二分查找严格历史，重新计算含所有负例的并列平均名次。DyGFormer 恢复抽中行所在逻辑批的补齐长度。表中末两列是抽查列表上 GPU 倒数名次减 CPU 倒数名次的均值和绝对值均值，未恢复重复事件权重。
""")
    def recheck(m):
        r = [a for a in replay if a["method"]==m]
        n = sum(int(a['lists']) for a in r)
        errs = sum(int(a['mismatched']) for a in r)
        return [EXT[m],f"{n:,}",errs,f"{1-errs/n:.2%}",f"{max(float(a['max_rank_diff']) for a in r):g}",
                plus(mean(float(a['mean_delta']) for a in r)),fmt(mean(float(a['mean_abs_delta']) for a in r))]
    tab(["方法","抽查","不同","一致率","最大名次差","均值","绝对值均值"],
        [recheck(m) for m in EXT])
    write(f"""
26,880 个抽查名次里有 {sum(int(t['mismatched']) for t in replay):,} 个与 GPU 不同。抽查不能保证未复算名次完全一致。正式结果使用原始 GPU 排名，所有差异保留在 replay.csv。

### 实现差异

模型权重为 FP32，GPU 允许 TF32 矩阵乘法。DyGFormer 使用批量共现和注意力实现，UCI 以外使用优化过的前反向计算。对照了官方同配置输出和梯度。CRAFT 大词表的 Adam 对暂未访问的行延迟计算零梯度更新，读取和验证前补齐。该实现仍更新动量和方差。GPU 计算及并行规约顺序会带来舍入差异。

训练负例均匀采样，五小图 CRAFT 用拒绝采样实现作者的同刻排除。随机数生成器、时间戳精度和计算顺序与原始代码可能产生不同的训练轨迹。公开程序中不参与选模的中间测试没有执行，以减少测试集访问。
""")

    write("""
## 16　投稿使用建议与结果索引

### 如何写入 ICME 稿件
""")
    for p in PANELS:
        pos = [EXT[m] for m in EXT if float(c(FULL,m,p)['low'])>0]
        neg = [EXT[m] for m in EXT if float(c(FULL,m,p)['high'])<0]
        cross = [x for x in EXT.values() if x not in pos+neg]
        msg = [prefix+"、".join(group) for prefix,group in [
            ("完整融合的配对差值区间全为正的对照有 ",pos),
            ("区间全为负的对照有 ",neg),("区间包含零的对照有 ",cross)] if group]
        write(f"**{PANELS[p]}候选**　"+"。".join(msg)+"。")
    write("""
保留两张互补的比较表。第 19 轮回答在固定训练行和更新步数下的差距，第 20 轮回答各方法按相应训练与选模流程能达到的成绩。应同时报告全图均值、逐图失利和协议敏感性。对已使用验证标签的方法和仅在训练尾段校准的完整融合明确标注可见范围。

为了支持机制主张，优先引用第 18 轮消融以及相对固定融合的增量。对来源于媒体平台的图，本轮研究的是历史交互预测，未测量视频、图片或文本输入的贡献。14 张图此前均已参与研究，不能把多轮查看同一批测试数据当作新样本泛化证据。

### 结果文件
""")
    tab(["文件","行数","内容"],[[stem+'.csv',f"{len(read(stem, root)):,}",description] for stem,description in [
        ('seeds','十个模型或训练配置的逐图、逐种子结果、均值与样本标准差'),
        ('contrasts','全部 45 对方法的差值、胜出数及配对区间'),
        ('corrections','相对 PPR 的首位纠正、破坏及名次升降事件数'),
        ('coverage','所有图和外部模型的完成情况'),
        ('training','每份新检查点的训练轮次、选模、显存、耗时与摘要'),
        ('epochs','逐轮损失、完整验证结果与选择决定'),
        ('audit','两轮外部方法、两套测试排名与候选核验'),
        ('replay','第 20 轮 CPU 与 GPU 独立重放差异'),('review','tgbl-review 两轮重放和负例分组的变化贡献')]])
    write("""
表中 flow_counts 为完整融合。r19_ 前缀表示第 19 轮。比较名按前者减后者解释。all14 为全图等权，without_taobao 为去除 Taobao 后的等权结果。空分组没有填零。

> 压缩包内含方案、说明、汇总表、报告、矢量图、300 dpi 位图和 SHA256SUMS。原数据、逐事件排名和模型权重保存在本机实验目录。作者代码版本与论文链接见第 3 节和 README.md。
""")
    return '\n\n'.join(doc)+'\n'


def publish() -> None:
    body = report()
    (OUT/'ROUND20.md').write_text(body)
    text = re.sub(r'^!\[(.*?)\]\(figures/(.*?)\)$',
                  r'> \1 图文件位于结果包的 `figures/\2`。',body,flags=re.M)
    Path(__file__).resolve().parents[1].joinpath('ROUND20.md').write_text(text)


if __name__ == '__main__':
    publish()
