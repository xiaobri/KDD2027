"""Build the verified local Markdown and standalone HTML reports from Round38 tables."""
import base64
import html
from pathlib import Path
import re

import numpy as np
import pandas as pd

root=Path(__file__).resolve().parents[1]
dest=root/'final'
def read(name):
    return pd.read_csv(dest/(name+'.csv'))
def score(a):return f'{a:.6f}'
def pct(a):return f'{a:.3%}'
def events(a):return f'{a:,.1f}'
def delta(a):return f'{a:+.6f}'
def esc(x):return html.escape(str(x))
md=[]
web=[]
nav=[]

def heading(level,title):
    md.append('#'*level+' '+title)
    if level==2:
        section='section-'+str(len(nav)+1)
        nav.append(f'<a href="#{section}">{esc(title)}</a>')
        web.append(f'<h2 id="{section}">{esc(title)}</h2>')
    else:
        web.append(f'<h{level}>{esc(title)}</h{level}>')

def para(text):
    md.append(text)
    web.append('<p>'+re.sub(r'\*\*(.+?)\*\*',r'<strong>\1</strong>',esc(text))+'</p>')

def table(cols,rows):
    rows=[[str(x) for x in r] for r in rows]
    assert all(len(r)==len(cols) for r in rows)
    md.append('\n'.join('| '+' | '.join(r)+' |' for r in [cols,['---']*len(cols),*rows]))
    web.append('<div class="wrap"><table><thead><tr>'+''.join('<th>'+esc(x)+'</th>' for x in cols)+
               '</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+esc(x)+'</td>' for x in r)+'</tr>' for r in rows)+'</tbody></table></div>')

def figure(stem,title):
    path=dest/(stem+'.png')
    md.append('!['+title+'](final/'+path.name+')')
    web.append('<img alt="'+title+'" src="data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode()+'">')

P=['original','uniform','period']
N=['原候选','统一候选','较早时段']
A=read('audit')
B=read('branch').query('graph=="all14"').set_index('panel')
D=read('paired').set_index(['panel','method','ref'])
G=read('groups').query('graph=="all14"').set_index(['panel','group','method'])
C=read('changes').query('graph=="all14"').set_index(['panel','method','ref'])
S=read('scores').set_index(['panel','graph','method'])
Q=read('rescue').query('graph=="all14"').set_index(['panel','group','label','method'])
M=read('models').set_index('method')
K=read('recheck')
U=read('distribution').set_index(['graph','split','feature'])
def s(p,m,g='all14'):return S.loc[p,g,m]
def mrr(p,m,g='all14'):return s(p,m,g).mrr
def diff(p,m,r='A10',g='all14'):return mrr(p,m,g)-mrr(p,r,g)
def d(p,m,r='A10'):return D.loc[p,m,r]
def by(p,k,m='A10'):return G.loc[p,k,m]
def se(m,p):return score(mrr(p,m))+' ± '+score(s(p,m).sd)
def ci(t):return f'[{delta(t.lo)}, {delta(t.hi)}]'
def amp(p,m,r='A10'):
    x=d(p,m,r)
    return f'{delta(x.delta)}（{int(x.graphs)}/14）'
def matrix(methods):
    rows=[]
    for name in methods:
        t=M.loc[name];n=str(int(t.coefficients)) if not t.frozen_coefficients else '冻25＋'+str(int(t.coefficients))
        rows.append([name,n,*[score(mrr(p,name)) for p in P[:2]],*[delta(diff(p,name)) for p in P[:2]]])
    table(['方法','系数','原 MRR','统一 MRR','原 ΔA10','统一 ΔA10'],rows)
def paired(pairs,panels=P[:2]):
    rows=[]
    for m,r in pairs:
        for p in panels:
            t=d(p,m,r)
            rows.append([N[P.index(p)],m+' − '+r,delta(t.delta),f'{int(t.graphs)}/14',f'{int(t.seeds)}/70',ci(t)])
    table(['候选或时段','比较','ΔMRR','胜图','胜种子对','配对 95% 区间'],rows)
def joint(m,r):
    return '、'.join(amp(p,m,r) for p in P[:2])
def gain(p,m,r):return delta(d(p,m,r).delta)
def stat(p,g,m):return by(p,g,m).mrr
def first_claim():
    return '，'.join(f'{n} {score(mrr(p,"TL"))}（{gain(p,"TL","A10")}，{int(d(p,"TL").graphs)}/14 图提升）' for n,p in zip(N,P))
heading(1,'Round 38　SUM8 与 PPR 的互补及转移证据')
para('**主检验未通过。** 统一候选上，新模型 directed 超过第 17 轮完整融合 A10，由 0.791493 提至 0.795072，12 张图改善。原候选上从 0.786403 降至 0.770412。对同为 57 个系数的普通统计对照，原候选只赢 7 张图，统一候选只赢 6 张。')
para('**融合的关键收益出现在两条分支都失手时。** 统一候选上，两条分支都未把正例单独排第一的查询占约四分之一。在这些查询上，A10 相对固定融合对总 MRR 贡献 +0.010215，超过全部查询的净增 +0.008841。')
para('**追加试验把 A10 冻结，再对转移证据扣除流行度并限制修正幅度。** TL 相对 A10 的结果按 MRR、增量及胜图数列出。'+first_claim()+'。统一候选上，TL 对等参数普通对照 TP 只赢 5 图，均值仅多 0.000017。追加方案是在看到部分测试结果后提出的。')
para('**研究决定。** 保留 A10 作为主参照。判断结构建模能否支撑论文，优先看同容量替换、跨图稳定性和较早时段复核。单个面板上的最高均值不足以证明独立贡献。本轮不再优化调度。')
heading(2,'01　实验边界与比较规则')
para('目标是在不改变基础预测器、评测候选和历史可见范围的条件下，回答三个问题。两条分支分别在哪些查询上占优？有向转移能否把互补变成更高的 MRR？把相同数量的权重给普通时间和分数特征后，结构信息还剩多少增量？')
table(['项目','锁定设置'],[
['样本','14 图，模型种子 0 至 4。两套面板共用正例和校准系数。'],
['原候选','保留发布或项目已有 CRAFT 列表。tgbl-flight、tgbl-coin 各 20 个负例，其余图各 100。'],
['统一候选','种子 1601。每行从严格历史目标池抽 100 个不同负例，排除同源同刻正目标。'],
['每套测试','16,838,707 个列表，按重复三元组还原为 22,190,087 次事件。图内按事件加权，14 图等权。'],
['训练','使用第 17 轮已训练的 SUM8 及其分数。每图每种子 3,072 步，未重训。PPR 沿用历史衰减与扩散参数。'],
['校准','训练前约 90% 拟合 SUM8，按完整时间戳切分。末段 94,208 个列表，每行 100 个负例，全部新增参数仅在该段拟合。'],
['指标','并列取平均名次，MRR 为名次倒数的均值。Hits@1 要求独占第一，Hits@10 要求平均名次不超过 10。']])
para('每套面板报告 5 条基线和 50 个新方案。主方案与 15 个配套对照在主实验前定义。另有 21 个跨源或受限修正方案和 13 个流行度校正相关方案。分数统一记六位小数，差值按未舍入的分数计算。')
para('**事先约定的判据。** directed 在两套协议上都要分别超过 A10 和 matched，每个比较至少赢 8 张图，并且按种子和时间块配对重抽的 95% 区间下界为正。更换方法或剔除失败图均不能改变该结论。计划见 PLAN.md，追加定义见 EXTRA.md 与 LIFT.md。')
para('**数据边界。** 测试时只读时间严格早于待预测事件的边，包含已经观察到的验证与测试事件。离线索引可包含将来记录，读取时二分截断，当前时间戳完全不可见。该基准在以往项目中多次使用，追加结果有选择偏差。')
heading(2,'02　单分支、固定融合与完整融合')
para('PPR 表示由图扩散得到的候选接近度，按列表归一化为 p。SUM8 将 8 条路径信息逐列求和，由训练好的神经网络给出候选分数，softmax 后得到 q。固定融合以 0.02 为步长，在训练尾段按 MRR 为每图每种子选定权重。PPR 总质量为零时回退到 SUM8。')
para('A10 在固定融合的对数概率上增加 25 项线性修正，包含分支概率、置信分差、候选新近性、保护分差、末跳存活率与多样性、历史计数及相关交互。A9 保留同样的参数量，用概率与候选分位数统计替代保护及末跳相关项。A9 是旧对照，matched 是本轮新对照。')
for p,n in zip(P[:2],N):
    heading(3,n)
    table(['方法','MRR ± 种子标准差','Hits@1','Hits@10'],[[m,se(m,p),score(s(p,m).hits1),score(s(p,m).hits10)] for m in ['ppr','sum8','fixed','A9','A10','directed','TL']])
table(['候选','逐图较强单分支','逐查询事后择优','至少一支命中首位','首位集合不相交','至少一支并列'],[
    [n,score(B.loc[p].best_branch),score(B.loc[p].oracle_mrr),pct(B.loc[p].oracle_hits1),pct(by(p,'leaders_separate').share),pct(B.loc[p].any_tie)]for p,n in zip(P[:2],N)])
para('逐图较强单分支先在每张图上取 PPR 与 SUM8 两个均值中较大者。逐查询事后择优知道正例名次，取两条分支倒数名次的较大者。它只约束原样选用某一支排序的策略。允许重新排序时，正例可能超过两条分支原先的名次。')
para('统一候选中，SUM8 正例名次更好的查询占 '+pct(by('uniform','sum_better').share)+'，PPR 更好的占 '+pct(by('uniform','ppr_better').share)+'，并列占 '+pct(by('uniform','rr_tie').share)+'。这解释了为什么即使 SUM8 单独的平均 MRR 较低，它仍能提供可用信息。')
heading(2,'03　互补在哪里转化为排序收益')
figure('complement','两条分支首位命中状态与融合增量')
para('把查询划分为四个互斥组，在每图每种子内累加该组的倒数名次差，再除以这张图的全部事件数。四项贡献可严格相加。各组条件均值分别取平均，受图间各组比例影响，不能直接用图表中两列宏均值相乘。')
table(['候选','双失手比例','固定融合救回','A10 救回','主方法救回','受限 TL 救回'],[
    [n,pct(by(p,'neither').share),*[pct(Q.loc[p,'all','neither',m].hits1) for m in ('fixed','A10','directed','TL')]] for p,n in zip(P[:2],N)])
para('救回率指在双失手查询中把正例排到独占首位的比例。两个分支都不命中时，直接选择其中任意一份原排序的 Hits@1 必为零。只要融合能救回其中一部分，就能定位到重排确实有用的查询。救回可能来自组合分数打破并列或其他候选晋升，不能单凭此表归因于新结构特征。')
para('进一步比较等参数替换。统一候选双失手组的首位救回率，directed 为 8.374%，matched 为 7.911%，优势只出现在 7 张图。TL 为 5.634%，TP 为 5.756%。这些结果区分了重新排序本身的价值与转移输入的额外贡献。')
heading(3,'可在预测时识别的条件')
rows=[]
for p,n in zip(P[:2],N):
    for k,t in [('leaders_overlap','首位集合相交'),('leaders_separate','首位集合分离'),('low','PPR 低分差'),('high','PPR 高分差'),('first','首次同向'),('repeat','同向重复')]:
        rows.append([n,t,int(by(p,k).graphs),pct(by(p,k).share),*[score(stat(p,k,m)) for m in ['ppr','sum8','A10','directed','TL']]])
table(['候选','条件','图','占比','PPR','SUM8','A10','主方法','TL'],rows)
para('PPR 分差为前两名分数之差除以第一名。低、高分差的界限分别是训练尾段每图 25% 与 75% 分位数，包含边界，零质量单列。首次与重复按严格历史同向边定义。占比包含所有图，条件分数仅平均有该组的图，因此重复组为 10 图。其他分组见 groups.csv。')
para('原候选上，首位分离的查询贡献了 A10 相对固定融合的 '+delta(by('original','leaders_separate').contribution-by('original','leaders_separate','fixed').contribution)+'，统一候选为 '+delta(by('uniform','leaders_separate').contribution-by('uniform','leaders_separate','fixed').contribution)+'。首位分离可直接观察，双失手依赖真实标签，两者不能等同。')
heading(2,'04　时序转移建模和等参数对照')
para('假设源 u 上一个时刻与目标 a 交互，现在对候选 v 排序。如果历史中有很多来源从 a 转向 v，且这些转移的时间尺度接近当前等待时间，v 可能获得单靠节点活跃度看不到的支持。为避免同刻事件互相泄漏，每个来源在每个不同时间戳只选目标哈希最小者作为下一时刻的锚点。')
para('历史事件 (u,v,t) 用 u 在上个不同时间戳的锚点 a 产生一条 a→v 转移，记录完成时间 t 和两事件间隔。预测时统计完成时间严格早于当前时刻的转移。主方案保留同源和自转移。同一转移同刻有多条记录时，主方案用原始行序最后一条的间隔，因此对这类历史并列仍有行序敏感性。')
table(['块','维度','组成和作用'],[
['H','8','目标入边与历史直连次数、最近年龄、前一不同时间的间隔、目标时间匹配度及直连标记。'],
['T','4','直连计数平方、两种年龄衰减、直连相邻时间间隔匹配度。'],
['P','4','PPR 与 SUM8 列表分位数、两概率之积及其平方根。'],
['C','4','最近直连后到当前时刻前的源发出量、目标接收量。两项分别取对数和倒数变换，缺失置零。'],
['O','4','正反转移计数的 log(1+c)、最近正向转移新鲜度、等待时间匹配度。'],
['U / R','4','U 取正反计数最大和最小值，以及两方向新鲜度和匹配度的最大值。R 保留计数，改用反向时间项。'],
['X','4','两分支概率平方、目标对数年龄的 log(1+x)、直连对数次数与目标对数次数的乘积。']])
para('时间以天为单位。记 ℓ(x)=log(1+x)，新鲜度为 1/(1+ℓ(年龄))。主方案的时间匹配度为 exp(−|ℓ(当前等待)−ℓ(最近转移用时)|)。无对应历史时相关量置零。')
para('主方法 H+C+O 每列都和候选级分歧 (q−p)/(q+p) 相乘，分母为零时取零。加上原有 25 项共 57 项。用训练尾段均值、标准差下限 0.05 标准化新增列，再截断到 ±6。固定融合对数概率作偏置，重拟合全部系数，优化平均列表负对数似然加 0.0005 倍系数平方和。')
para('matched 用 H+T+P，恰好同为 57 项。clock 用 H+C+P，ordered 用 H+T+O，分别替换转移或时钟。symmetric 与 reverse 替换 O。additive 去掉新交互项只余 41 项，不能单独作为容量公平的对照。全部替换均使用相同校准列表、偏置和正则。')
heading(2,'05　主检验与结构消融')
paired([('directed','A10'),('directed','matched'),('directed','clock'),('directed','ordered'),('directed','symmetric'),('directed','reverse'),('directed','additive')])
para('**对照的含义不同。** 对 A10 的比较同时改变了参数量和输入。对 matched 的比较检验新增结构和时钟整体能否超过普通统计。相对 clock 的差异把替换范围收窄到转移信息。相对 symmetric 或 reverse 的差异才涉及转移方向或时间方向。')
para('原候选的主方法对 A10 只在 '+str(int(d('original','directed').graphs))+' 张图改善，均值为负。两套候选上，主方法相对 matched 的配对区间都在零以上，但胜图数都不到 8。统一候选上，相对于 symmetric 的增量只有 '+gain('uniform','directed','symmetric')+'，去掉 LastFM 后为 '+delta(d('uniform','directed','symmetric').no_lastfm)+'。')
matrix(['history','matched','clock','ordered','directed','symmetric','reverse','no_history','clock_only','order_only','rich_plain','rich_order','rich_sym','additive','marginal','count_time'])
para('no_history 只保留 C 和 O，clock_only、order_only 为 H 分别加 C 或 O，marginal 为 T+P，count_time 为 H+T。rich_plain、rich_order、rich_sym 在 H+T+C+P 上分别加 X、O 或 U。统一候选中 ordered 略优于 directed，现有证据不支持把时钟 C 视为必要组件。')
heading(2,'06　逐图表现与负候选分布')
figure('primary','主方法相对 A10 的逐图 MRR 变化')
para('仅作为敏感性分析，去掉 tgbl-review 后，原候选主方法相对 A10 变为 '+delta(d('original','directed').no_review)+'。这一点表明均值对单图敏感，不能据此舍弃该图。UCI、tgbl-coin 和 tgbl-flight 也发生了协议间的增益变号。')
heading(3,'逐图 MRR 与同容量增量')
graphs=A.graph.tolist()
table(['图','原 A10','原主方法','原 Δ普通','统一 A10','统一主方法','统一 Δ普通'],[
    [g,*[v for p in P[:2] for v in (score(mrr(p,'A10',g)),score(mrr(p,'directed',g)),delta(diff(p,'directed','matched',g)))]] for g in graphs])
heading(3,'tgbl-review 上哪些输入发生了变化')
table(['诊断项','校准正例','校准负例','原正例','原负例','统一正例','统一负例'],[
    [label,*[fmt(U.loc['tgbl-review',p,k][v]) for p in ['cal','original','uniform'] for v in ['pos','neg']]]
    for k,label,fmt in [('seen','曾经直连',lambda a:f'{a:.4%}'),('target_log','平均对数入度',score),('transition','存在正向转移',pct),('other_source','存在跨源支持',pct)]])
para('每个列表先取负候选平均，再按事件权重求均值。原候选中的负例曾经直连的比例远高于正例，校准时则相反。统一候选更接近校准分布。原候选本图的 A10 为 '+score(mrr('original','A10','tgbl-review'))+'，只新增 H 并重拟合就降至 '+score(mrr('original','history','tgbl-review'))+'，directed 为 '+score(mrr('original','directed','tgbl-review'))+'。现象与历史特征失配一致，尚未通过单变量干预证明因果关系。')
heading(2,'07　追加一　跨来源的四个时间锚点')
para('主方案允许用来源自身的转移历史，有可能只是在识别重复行为。追加方案依次回看源最近四个不同时间戳的代表目标，对每个代表目标与候选，查找另一个来源最近完成的同向转移。并列时按来源哈希确定，找不到支持则该项为零。')
para('给定当前等待时长 w、其他来源上次转移用时 τ、该转移距今的时间 a，单个锚点证据 F 为 1 / [(1+log(1+a)) × (1+|log(w/τ)|)]。四个位置分别保留，与分支分歧交互后有八项。multi 在 H+T+C+P 上加入这些证据，连同 A10 特征整体重拟合，共 73 项。')
matrix(['rich_plain','multi','backward','bi','untimed','freshness','self_ok','intervening','extra_plain','extra_multi','extra_bi'])
para('backward 为反向，bi 为正反均值，untimed 只看是否存在，freshness 只看新鲜度，self_ok 允许同源，intervening 只记录转移是否晚于当前锚点。extra 系列额外保留 O，分别加普通 X、跨源 F 或双向均值。各自的普通替代与结构方案系数相同。')
paired([('multi','rich_plain'),('multi','bi'),('multi','self_ok'),('extra_multi','extra_plain')])
para('如果跨源证据具有独立价值，除了优于普通统计，还应能说明排除同源或保留时间对排序有何作用。multi 相对不看时间的 untimed 分别为 '+joint('multi','untimed')+'。相对已使用单锚点的 rich_order 为 '+joint('multi','rich_order')+'。不同对照检验不同机制。')
heading(2,'08　冻结原模型，限制新证据的改动')
para('第二种拟合方式冻结 A10 全部系数。用旧分数作为偏置，仅拟合一个四维证据块及其四个分歧交互，不额外标准化。拟合时优化未截断的列表似然，推理时将残差 r 变为 0.5 tanh(2r)。free_F 和 free_P 使用同一组拟合权重，直接加 r。')
para('**能保证的性质。** 任意两候选的附加分差绝对值小于等于 1，因此 A10 原分差严格大于 1 的候选对不会颠倒。这个界限约束对数分数的扰动，不能保证 MRR 不下降，尤其是原分数已十分接近时。')
matrix(['capped_P','capped_T','capped_F','capped_B','capped_U','capped_I','capped_A','capped_S','capped_J','free_F','free_P'])
para('P 和 T 分别是普通分数与时间对照。F、B、U、I、A、S、J 在本表分别指四锚点的跨源正向、反向、双向均值、存在指示、新鲜度、允许同源和锚点之后发生。此处 U 与主方法中的 U 输入不同。')
paired([('capped_F','A10'),('capped_F','capped_P'),('capped_F','capped_T'),('capped_F','capped_U'),('capped_F','free_F')])
para('tgbl-review 原候选上，capped_F、free_F、capped_T 相对 A10 分别为 '+ '、'.join(delta(diff('original',m,'A10','tgbl-review')) for m in ['capped_F','free_F','capped_T'])+'。与重拟合方案相比，冻结、输入与尺度均有变化，不能把全部恢复量归功于 tanh。截断本身的影响由 capped_F 和 free_F 的直接差值衡量。')
heading(2,'09　追加二　扣除节点流行度的转移证据')
para('热门目标可能从许多不同锚点收到转移。把严格历史中的 M 条转移起点保持不变，随机排列终点。若起点 a 出现 d_out(a) 次，目标 v 出现 d_in(v) 次，每条从 a 发出的边指向 v 的边际概率为 d_in(v)/M。由期望的线性性，随机计数的期望 E(a,v) = d_out(a) × d_in(v) / M，无需假设各条边独立。')
para('令 c 为实际转移数，L(a,v) = max{0, log(1+c) − log(1+E)}。没有转移时置零。该量只衡量超出随机配对参照的强度，不是显著性概率。参照固定了边际，未固定时间、来源或可见目标集合，不能将其解释为真实生成过程。')
para('使用正向 L、反向 L、正向 L 乘以新鲜度、正向 L 乘以等待相似度，连同分歧交互形成八项。TL 再加入普通时间 T 及其交互，用冻结 A10 加有界修正的方式拟合 16 项。用相同数量的普通 P、X、目标自身历史四项替换 L，分别得到 TP、TX、TH。')
matrix(['L','O','U','R','TL','TP','TX','TH','TO','TU','TR','TG','TG0'])
para('单字母 O 和 TO 使用第 04 节的原始转移。U、R 分别对 L 做正反对称化或反向处理，TU、TR 同时保留 T。TG 用两分支概率分布的总变差即一半绝对差之和缩放 L 块，TG0 同样缩放 P 块。PPR 无质量时门控为零。')
paired([('TL','A10'),('TL','capped_T'),('TL','TP'),('TL','TX'),('TL','TH'),('TL','TO'),('TL','TU'),('TG','TG0')])
figure('matched','普通时间和固定融合相同，比较扣除流行度的转移与等容量分数统计')
para('TL 相对 TP 的平均差是 '+joint('TL','TP')+'。即便某组的平均 MRR 较高，也要看是否源于少量图的大收益。把转移换成没有流行度修正的原始 O，TL 相对 TO 的差值为 '+joint('TL','TO')+'。后一对检验流行度校正方案整体相对原始转移的价值。它还改变了时间项与计数的乘法关系，未单独识别扣除流行度本身的作用。')
para('TL 在原候选的 55 条路线中图等权 MRR 最高。统一候选上，TL 对 TP 仅多 0.000017，配对区间跨零，去掉 LastFM 后为 −0.000229。对 TX 则低 0.000035。仅有相对 A10 的普遍提升，还无法排除普通统计也能带来同样收益。')
heading(2,'10　时间复核、跨图稳定性与误改')
para('较早时段位于训练结束后、正式测试开始前，只用统一候选。Flickr、LastFM、Reddit 和 YouTube 沿用第 25 轮剔除旧验证子集的事件，另 10 图沿用第 30 轮数据，合计 '+f'{int(A.period_lists.sum()):,}'+' 个列表。每条保留的事件行等权。该时段和测试不重叠，过去已经分析过，不能当作全新盲测。')
paired([('directed','A10'),('directed','matched'),('multi','rich_plain'),('capped_F','capped_T'),('TL','A10'),('TL','TP'),('TL','TX'),('TL','TO')],['period'])
para('TL 在较早时段超过 A10 的图数为 14，但只在 6 张图超过 TP。TX 为 '+score(mrr('period','TX'))+'，略高于 TL 的 '+score(mrr('period','TL'))+'。较早时段与正式统一候选上的增量方向可交叉参考，不能直接把两个时段的分数差归因于时间漂移。')
heading(3,'冻结修正的逐图变化')
table(['图','原 TL','原 ΔA10','原 ΔTP','统一 TL','统一 ΔA10','统一 ΔTP','早期 ΔA10'],[
    [g,*[v for p in P[:2] for v in (score(mrr(p,'TL',g)),delta(diff(p,'TL','A10',g)),delta(diff(p,'TL','TP',g)))],delta(diff('period','TL','A10',g))] for g in graphs])
heading(3,'更换时间片或去掉单图，结论是否改变')
rows=[]
for m,r in [('directed','A10'),('directed','matched'),('capped_F','capped_T'),('TL','A10'),('TL','TP'),('TL','TX'),('TL','TO')]:
    for p,n in zip(P[:2],N):
        t=d(p,m,r)
        rows.append([n,m+'−'+r,delta(t.delta),delta(t['sample']),delta(stat(p,'early',m)-stat(p,'early',r)),delta(stat(p,'late',m)-stat(p,'late',r)),delta(t.no_lastfm),delta(t.no_taobao)])
table(['候选','比较','全量','固定子集','前段','后段','去 LastFM','去 Taobao'],rows)
para('固定子集是第 21 轮保存的 1,599,648 个测试列表，按事件还原为 1,618,881 条。前后段在各图列表中点所处的完整时间戳切开。去单图只重算平均值，模型没有跨图迁移训练。')
heading(3,'提升有没有伴随新的首位错误')
table(['候选','对比 A10','救回首位','失去首位','正例名次变好','正例名次变差','净 ΔHits@1'],[
    [n,m,pct(t.gain_h1),pct(t.lose_h1),pct(t.rank_up),pct(t.rank_down),delta(t.gain_h1-t.lose_h1)] for p,n in zip(P[:2],N) for m in ('directed','capped_F','TL','TP','TX') for t in [C.loc[p,m,'A10']]])
para('统一候选下，TL 与 TP 的 MRR 很接近，但 TL 使 A10 原本正确的首位变错的比例约为 0.211%，TP 约为 0.369%。TL 救回的首位也更少，分别为 0.364% 与 0.504%。这是值得跟进的误改差异，尚未控制两者改动次数。')
para('表中分母为全部事件，首位得失指正例是否独占第一发生变化。不把错误第一换成另一错误第一计为救回或失去。不同方法的修改覆盖率和误改率未做强制匹配，不能由此断言同风险最优。')
heading(2,'11　统计可信度与复现审计')
para('第 17 轮口径的 10,000 次配对重抽在每图内同时重抽种子和非空时间块，所有方法共享索引。块以首个时间戳为原点按最近整日划分，tgbl-coin 按 6 小时向下取整。先按重抽事件权重汇总，再跨图等权。该区间针对固定的 14 张图。')
para('再独立重抽 14 张图 10,000 次，保持图内均值不变，估计结论对图选择的敏感性。表中种子列是五个同编号种子各自跨图增量的范围。70 个图种子组合共享图历史，不能当成 70 个独立数据集。探索性检验没有做多重比较校正。')
rows=[]
for m,r in [('directed','A10'),('directed','matched'),('multi','rich_plain'),('capped_F','capped_T'),('TL','A10'),('TL','TP'),('TL','TX'),('TL','TO')]:
    for p,n in zip(P[:2],N):
        t=d(p,m,r);v=[t[f'seed_{i}'] for i in range(5)]
        rows.append([n,m+'−'+r,delta(t['median']),f'{delta(min(v))} 至 {delta(max(v))}',f'[{delta(t.graph_lo)}, {delta(t.graph_hi)}]',int(t.all_seeds)])
table(['候选','比较','图中位数','五个种子的增量范围','图重抽 95% 区间','全胜图'],rows)
para('全胜图要求同一张图五个种子全部严格改善。主方法对 matched 两套协议的图重抽区间均跨零，虽然图内时间块与种子重抽的区间下界都为正。这两种不确定性回答不同问题。')
table(['设备','分配图','主拟合最大梯度','评分峰值显存'],[
    ['GPU '+str(k),'、'.join(x.graph),f'{x.main_grad.max():.2e}',f'{x[["main_peak","extra_peak","lift_peak"]].max().max()/2**30:.2f} GiB'] for k,x in A.groupby('gpu')])
para('显存是单个评分进程由 PyTorch 记录的峰值分配量，不包含并发作业、建模阶段或驱动开销。GPU 0、2、6 均参与三组评分。所有图检查点与训练尾段输入按历史记录核对摘要。两套面板五条基线的逐种子三项指标与第 18 轮一致，A10 与 A9 的原区间也可复现。')
para('三组评分逐行核对 A10，名次差异为零。每图每面板抽 128 个列表，用 CPU 另算平均名次，共 '+f'{int(K.rank_checks.sum()):,}'+' 个正例名次核对无差异。反转候选顺序后还原，最大分数误差为 '+f'{K.score_error.max():.2e}'+'。独立小图逐前缀枚举，核对同刻事件、未来隔离、毫秒转换、转移边际和跨源排除。')
para('最初的优化器达到迭代上限，正式权重统一换用固定初始曲率做变量变换，目标与惩罚不变。跨源开发版曾原地重排同刻转移，触发历史特征一致性检查，已改为独立副本，弃用试跑权重并重新拟合。各正式拟合最大绝对梯度均低于 0.00001。')
heading(2,'12　面向 KDD 2027 的取舍')
para('**可以支持的结论。** SUM8 和 PPR 在查询级存在互补。完整融合能修复一部分两个分支都未独占首位的案例。统一候选下，补充时序历史信息能提升多图平均 MRR。受限修正减轻了重拟合在部分原候选图上的退化。')
para('**目前不能证明**有向转移、跨来源证据或流行度校正分别提供了稳定且不可被普通统计替代的增益。TL 对 TP 的图胜数、对 TX 的时间复核及去单图敏感性说明，结构归因还不充分。当前结果也没有检验跨图零样本迁移或最新外部基线，不据此宣称达到最优。')
para('**下一项优先实验。** 把候选生成机制变化作为核心问题。训练尾段内以相同正例构造均匀、历史直连困难负例、活跃度匹配负例三种环境。固定候选数和模型容量，学习各环境都有效的残差。用同一环境训练的普通统计、同容量结构模型、以及保留流行度与时间的转移置换作对照。')
para('**先锁验证规则。** 以可观察的首位分离、历史直连比例和候选活跃度定义风险组。要求最差环境也优于普通统计，报告双失手救回与误改。测试前固定唯一方案，在新时间窗或未用于设计的数据上验证。双失手状态只用于构造训练标签与事后评估，不能作为推理输入。')
heading(3,'结果文件导读')
table(['文件或入口','内容'],[
['models.csv、scores.csv','55 条路线的参数量、图级成绩、五种子结果和两套面板。较早时段另有 53 条路线。'],
['paired.csv、graph_paired.csv','配对差值、置信区间、胜图和种子计数。另有逐图结果。'],
['groups.csv、rescue.csv、changes.csv','分支置信度、首位分歧、首次与重复、分组首位恢复和误改。'],
['distribution.csv、leave_one_out.csv','校准与测试候选分布，逐张剔除后的敏感性。'],
['audit.csv、recheck.csv、primary_gate.csv','协议、样本、求解、排名复核和主检验。'],
['make_report.sh、reproduce.sh','仅从归档统计重建报告，或在具有原缓存的独立目录从头重跑。']])
web.insert(next(i for i, block in enumerate(web) if block.startswith('<h2 ')),'<nav>'+''.join(nav)+'</nav>')
style="""nav{display:grid;grid-template-columns:repeat(auto-fit,minmax(265px,1fr));gap:4px 16px;padding:15px 22px;background:#edf7f6;border-radius:8px}nav a{font-size:14px;color:#126361;text-decoration:none}nav a:hover{text-decoration:underline}
body{margin:0;background:#f0f4f7;color:#193147;font:16px/1.85 system-ui,'Noto Sans CJK SC','Microsoft YaHei',sans-serif}
main{max-width:1160px;margin:24px auto;padding:40px clamp(16px,4vw,56px);background:white;border-radius:12px}
h1{font-size:clamp(24px,3.1vw,36px);line-height:1.4;border-bottom:3px solid #11756f;padding-bottom:.6em}
h2{margin-top:2.1em;border-top:1px solid #bdcad1;padding-top:.8em;font-size:23px}
h3{color:#225272;font-size:18px}strong{color:#096963}img{width:100%;height:auto;margin:12px auto}
.wrap{overflow:auto;margin:16px 0;border-radius:6px;border:1px solid #dbe4ec}table{min-width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:14px}
td,th{padding:.53em .73em;text-align:right;white-space:nowrap}th{background:#15374c;color:white}td:first-child,th:first-child{text-align:left}
tbody tr:nth-child(even){background:#f3f7f9}tbody tr:hover{background:#e3f5f2}
@media print{body{font-size:11pt;background:white}main{margin:0;padding:0}.wrap{overflow:visible}table{font-size:8pt}td,th{padding:.2em;white-space:normal}tr,img{break-inside:avoid}h2,h3{break-after:avoid}}"""
(root/'ROUND38.md').write_text('\n\n'.join(md)+'\n')
(root/'ROUND38.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Round 38 · 链路预测实验报告</title><style>'+style+'</style><main>'+'\n'.join(web)+'</main></html>')
print('Reports ready',len(md),'blocks')
