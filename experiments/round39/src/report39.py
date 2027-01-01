"""Build the verified local Markdown and standalone HTML reports from Round39 tables."""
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
S=read('scores').set_index(['graph','panel','method'])
G=read('groups').set_index(['graph','panel','method','group'])
D=read('contrasts').set_index(['panel','method','ref','metric'])
C=read('cases').set_index(['graph','panel'])
A=read('audit')
U=read('heldout').set_index('method')
X=read('changes').set_index(['graph','panel','method','ref'])
E=read('exposure').set_index(['graph','panel','method'])
O=read('rewiring').set_index(['graph','panel'])
W=read('switches').set_index(['graph','panel'])
graphnames=A.graph.tolist()
def g(p,m='A10',k='all',graph='all14'):return G.loc[graph,p,m,k]
def s(p,m='A10',graph='all14'):return S.loc[graph,p,m]
def d(p,m='A10',r='A9',k='mrr'):return D.loc[p,m,r,k]
def ci(t):return f'[{delta(t.lo)}, {delta(t.hi)}]'
def graph_ci(t):return f'[{delta(t.graph_lo)}, {delta(t.graph_hi)}]'
def wins(t):return f'{int(t.graphs)}/14'
def short(x):return f'{x:.2%}'
def change(p,m,r,graph='all14'):return s(p,m,graph).mrr-s(p,r,graph).mrr
def results(pairs,panels=3,metric='mrr'):
    rows=[]
    for m,r in pairs:
        for p,n in zip(P[:panels],N):
            t=d(p,m,r,metric)
            rows.append([n,m+' − '+r,delta(t.delta),wins(t),int(t.seeds),ci(t)])
    table(['候选或时段','比较','差值','胜图','胜种子对','95% 配对区间'],rows)
def scores(arms,panels=3):
    table(['方案',*N[:panels],'原 ΔA10','统一 ΔA10'],[[m,*[score(s(p,m).mrr) for p in P[:panels]],*[delta(change(p,m,'A10')) for p in P[:2]]] for m in arms])
def groupdiff(p,k):
    return g(p,'A10',k).rr_mass-g(p,'A9',k).rr_mass
def frac(p):
    return groupdiff(p,'blocked')/d(p).delta
heading(1,'Round 39　何时调节融合权重也无济于事？')
para('**研究结论。** 即使每条查询都可以事后选最有利的混合权重，仍有约四分之一的查询无法让真实目标独占首位。在统一候选的双失手查询中，理想标量混合至多救回 1.56%，A10 实际救回 4.84%。无法混合到首位的查询贡献了 A10 相对等参数普通对照 A9 的 93.54% 净 MRR 增益。')
para('**结构证据。** 两套完整评测上，A10 相对 A9 的 MRR 分别高 0.001621 和 0.002247。保持容量、候选与两条分支分数不变，将末跳信息在相近候选之间置换后重新拟合，A10 仍分别高 0.002332 和 0.002658，胜 11 图和 13 图。')
para('**适用边界。** 三环境等权训练在特意加入历史困难负例的时间留出段提升 0.058554，但原候选和统一候选均回落。建议以原 A10 解释候选重排，将多环境结果用于界定适用条件。')
para('**推荐阅读。** 先看第 01 节的真实反例和第 02 节的判据，再看第 04 至 06 节的分解与反事实对照。第 12 节列出可写入论文的结论与仍需验证的主张。')
heading(2,'01　一个真实的排序反例')
figure('case','LastFM 真实候选对在标量混合与 A10 中的分差')
case=C.loc['LastFM','original']
para('在 LastFM 原候选上，源节点 178 的真实目标是 1953，候选 1774 在两条分支上都得到更高分。无论选择哪条分支，或者对整张列表使用多少比例的线性混合，1774 都排在 1953 前面。')
table(['目标','PPR 列表概率 p','SUM8 列表概率 q','身份'],[[1953,score(case.p0),score(case.q0),'正例'],[1774,score(case.p1),score(case.q1),'竞争候选']])
para('在不重拟合的 A10 中，去掉与末跳相关的六项后，这一对的分差为 '+delta(case.without)+'。保护分差贡献 '+delta(case.protected)+'，存活率与多样性连同交互贡献 '+delta(case.routes)+'，最终为 '+delta(case.margin)+'。这是固定参数下的逐项求和。独立重拟合的 A9 把正例排第二，三次结构置换重拟合也都排第二。')
para('复核入口为 cases.csv，图 LastFM，种子 0，列表下标 3315，原始事件下标 1102452，竞争候选列 76，均从零开始。示例在看过结果后按两支同时严格落后、A10 独占首位和对照未命中等条件筛选，仅说明存在性。')
heading(2,'02　标量混合的表达边界')
para('**问题定义。** 对查询 (u,t) 的候选集，令 p 为归一化 PPR 质量，q 为 SUM8 的 softmax 概率，y 为正例。若 PPR 总质量为零，原固定融合回退到 q。允许混合权重 λ 随查询任意变化，甚至允许知道 y。给每个候选 v 打分 (1−λ)pᵥ + λqᵥ，其中 0 ≤ λ ≤ 1。')
para('**判据。** 对每个竞争者 j 记 a=p_y−p_j，b=q_y−q_j。正例独占首位当且仅当所有 a+λ(b−a)>0 同时成立。下表给出每个竞争者对 λ 的限制。')
table(['条件','对可行权重的限制'],[
['a>0 且 b>0','两个端点都占优，不限制权重。'],
['a≤0 且 b≤0','没有可行权重，两个端点都相等时也不能独占首位。'],
['a≤0 且 b>0','必须严格大于 a/(a−b)。'],
['a>0 且 b≤0','必须严格小于 a/(a−b)。']])
para('**证明。** 两候选分差是 λ 的一次函数。异号或某一端为零时，在唯一零点的优势侧严格为正。取所有下界与 0 的最大值 L、所有上界与 1 的最小值 U。若不存在第二种竞争者且 L<U，取区间中点就满足全部约束。若 L≥U，由于所有候选间的胜出要求均为严格不等式，不存在可行解。扫描一次列表即可完成判断。')
para('**更强的特例。** 若存在候选 j 在 p 和 q 上同时不低于正例，任何对两坐标分别单调不减、且只读取这两个分数的公共打分函数，都不能令正例单独胜过 j。其余没有可行权重的查询可能是多个竞争者分别要求相反的权重。对这种情况，只能排除标量凸混合。')
para('**边界。** 判据不约束非单调打分、每个候选使用不同权重或引入额外信息的方法。A9 也具有部分这种能力。不能由某些查询被救回推断 A10 的平均 Hits@1 超过知道答案的权重选择器，更不能由此单独证明末跳机制。')
heading(2,'03　沿用原模型和两套完整协议')
para('保持第 17 轮原有 SUM8、PPR、固定权重与完整融合器，复用第 38 轮锁定列表。所有比较均使用相同的正例、负例及顺序。每一轮新增学习只读原训练集末段。没有重新训练两条基础分支，也没有根据测试成绩替换主模型。')
table(['项目','实现'],[
['规模','14 张图，模型种子 0 至 4。每套 16,838,707 个列表，对重复三元组恢复权重后为 22,190,087 次事件。'],
['原候选','发布或项目已有的 CRAFT 候选，tgbl-coin、tgbl-flight 各 20 个负例，其余各 100。保留重复负例。'],
['统一候选','种子 1601。每行从严格历史目标中无放回抽取 100 个负例，排除同源同刻正例。'],
['时间顺序','训练前约 90% 拟合 SUM8，训练末段 94,208 条列表用于校准。所有历史特征只使用严格更早时间戳。'],
['时间复核','训练与测试之间 1,606,705 条统一列表。4 图沿用第 25 轮排除旧验证子集的时段，其他 10 图沿用第 30 轮。该段在旧项目中已分析过。'],
['指标','正例并列取平均名次，MRR 取名次倒数均值。Hits@1 要求独占第一。先在图内按事件次数加权，再平均种子和图。']])
para('**模型。** SUM8 汇总 8 条路径记录并用已训练神经网络评分，PPR 根据历史图扩散得到结构接近度。固定融合由训练尾段每图每种子选择一个 λ。A10 以固定融合对数概率为偏置，对每个候选增加 25 项线性修正。')
para('以候选扩散质量 m、最大末跳贡献 l、各末跳贡献平方和 s 表示结构证据。存活率为 1−l/m，多样性为 1−s/m²，m 为零时均置零。保护分差为扣掉 l 后与最强其他候选的质量差，除以列表最大质量。三项及其与 (q−p)/(q+p) 的交互共六项。')
para('A9 与 A10 共享其余 19 项，包括分支分数、普通分差、历史计数和年龄信息。A9 将上述六项换成两条分支的分位数、概率乘积及其分歧交互。两者都有 25 个线性系数，正则、输入列表和固定融合偏置相同。')
heading(2,'04　原模型在什么地方赢得分数')
figure('decomposition','A10 相对 A9 的 MRR 增量按可行性严格分解')
para('对每个图种子对，将单条查询的倒数名次差乘以所属组的指示量与事件权重，再除以全部事件权重。最后对种子与图取等权平均。两组相加严格还原总差值，表内数字独立四舍五入。')
table(['候选或时段','A9 MRR','A10 MRR','无法混合组贡献','其余贡献','净增'],[
    [n,score(s(p,'A9').mrr),score(s(p).mrr),delta(groupdiff(p,'blocked')),delta(d(p).delta-groupdiff(p,'blocked')),delta(d(p).delta)] for p,n in zip(P,N)])
para('原候选中，这组对净增的贡献率为 '+short(frac('original'))+'，其余查询带来负贡献，因此比例可超过 100%。较早时段贡献方向一致。可行性由正例标签决定，只用于事后解释，不能作为线上路由条件。')
heading(3,'分支与主模型的直接比较')
for p,n in zip(P,N):
    rows=[]
    for m in ['ppr','sum8','fixed','A9','A10']:
        t=s(p,m)
        rows.append([m,score(t.mrr),score(t.sd),score(t.h1),score(t.h10),pct(t.blocked_h1)])
    table([n,'MRR','种子标准差','Hits@1','Hits@10','不可混合且命中'],rows)
para('最后一列的分母是所有查询的事件权重。单支或固定融合在该组理论上不能独占首位，实际也均为零。该组的 MRR 增量还计入从第十名提升到第二名等未到第一的名次变化。')
heading(2,'05　区分救回、牺牲与可表达性')
rows=[]
for p,n in zip(P,N):
    for lab,k in [('至少一支命中','any_hit'),('双失手但可混合','mixable'),('同一对手支配','dominated'),('多个对手约束冲突','hull')]:
        t=g(p,'A10',k)
        rows.append([n,lab,pct(t.share),pct(t.hr),pct(t.hit_mass),delta(groupdiff(p,k))])
table(['候选或时段','互斥分组','事件占比','组内 A10 H@1','对总 H@1 贡献','ΔMRR 贡献'],rows)
para('H@1 为 Hits@1。图内条件率的宏平均与全图占比的乘积不一定等于总体贡献，后者直接逐图按全量分母计算。支配包括两支取值均相同的对手。只保留同一对手在两支都严格更高时，A10 救回量仍分别占全部事件的 '+ '、'.join(pct(g(p,'A10','strict_dom').hit_mass) for p in P)+'。')
heading(3,'知道答案的混合权重能救回多少双失手查询')
recovery=read('recovery').query('graph=="all14"').set_index(['panel','method'])
rc=read('recovery_contrasts').set_index(['panel','method','metric'])
rows=[]
for p,n in zip(P,N):
    b=recovery.loc[p,'A10']
    a=recovery.loc[p,'A9']
    t=rc.loc[p,'A10','model_minus_scalar_miss_h1_mass']
    rows.append([n,short(b.scalar_on_miss),short(a.model_on_miss),short(b.model_on_miss),f'{b.factor:.2f} 倍',f'{int(t.wins)}/14',short(b.scalar_overall),short(b.model_overall)])
table(['候选或时段','理想混合','A9','A10','A10 比混合','胜图','全量理想混合','全量 A10'],rows)
para('这是根据预先定义的分组追加的汇总。前三列数值仅计算两支均未独占首位的查询。先把每图的全部事件权重归一到 1，再用双失手且命中的总权重除以双失手总权重。理想混合逐条读取答案并选择最有利的 λ，恰好能救回所有可混合的双失手查询。A10 全程不读取答案。')
para('在统一候选的双失手组中，约 98.44% 无法靠调整权重登顶。A10 的救回率为理想混合的 3.09 倍，A9 也超过理想混合。这个差距说明候选级重排具有表达优势。最右两列给出全量 Hits@1，知道答案的混合仍然更高。')
para('将双失手救回数之差除以所有事件数，A10 相对理想混合在原候选和统一候选分别多 0.772 和 0.831 个百分点。按图重抽的 95% 区间分别为 [0.293, 1.298] 和 [0.349, 1.357] 个百分点。详见 recovery.csv 与 recovery_contrasts.csv。')
heading(3,'不可混合组新增的首位命中')
results([('A10','A9'),('A10','refit'),('A10','tight')],metric='blocked_h1')
para('此处差值为不可混合且命中的全图事件占比之差，refit 和 tight 是下一节的两个结构置换对照。A10 对 A9 的双面板增益成立。对更细分层置换，两个全量面板区间均跨零。因此不能将不可混合组内的每一个救回都归因于末跳特征。')
table(['候选或时段','A9 未中→A10 命中','A9 命中→A10 未中','净 ΔHits@1','正例名次改善','名次退步'],[
    [n,pct(v.H1up),pct(v.H1down),delta(v.H1up-v.H1down),pct(v.rank_up),pct(v.rank_down)]for p,n in zip(P,N) for v in [X.loc['all14',p,'A10','A9']]])
para('能提升双失手组的命中率，不代表所有查询的平均指标都会提高。同时统计新增正确和新增错误，可以避免把扩大改动范围误认为方法变好。')
heading(2,'06　结构与候选的对应关系是否重要')
figure('controls','A10 对等容量普通统计、置换重拟合和更细分层置换的配对比较')
para('**干预。** 每条查询内部，保持候选及其 p、q、历史计数、年龄不变。把末跳最大贡献占比与平方占比视为一对，按目标 ID 的固定哈希排序后在组内循环移位。用接收者原质量重建保护分差，同时替换存活率和多样性。三种哈希次序分别打分，先计算指标再取均值。')
table(['对照','控制条件'],[
['perm','按 PPR 质量相差不到 2 倍的对数区间分组，零质量单列，固定原 A10 权重。'],
['refit','同 perm，但校准段也执行相同规则，并重新拟合全部 25 项。'],
['tight','固定源节点自身、无末跳及零质量目标。按 PPR 的 2 倍区间与 SUM8 概率的 4 倍区间交叉分层。只改变推理输入，属于追加检验。'],
['broad','只区分正质量与零质量，使用一个哈希次序。用于观察宽松置换的上限风险。']])
results([('A10','A9'),('A10','perm'),('A10','refit'),('A10','tight')])
para('**最有力的证据是重新拟合后仍然存在差距。** 原候选高 '+score(d('original','A10','refit').delta)+'，统一候选高 '+score(d('uniform','A10','refit').delta)+'，较早时段高 '+score(d('period','A10','refit').delta)+'。它控制了特征列数和重新适应的机会。置换改变了特征的联合分布，不能据此声称结构干预是物理删边实验或已识别图生成机制中的因果效应。')
table(['面板','干预','列表任一候选受影响','正例受影响','A10 ΔMRR'],[
    [n,k,pct(E.loc['all14',p,k].affected),pct(E.loc['all14',p,k].positive),delta(d(p,'A10',k).delta)]for p,n in zip(P[:2],N) for k in ['broad','perm','tight']])
para('对 A9 的容量匹配比较与结构置换回答不同问题。A9 给普通统计同样的学习预算。置换保留原特征形式，破坏候选与证据的关联。两者共同支持末跳信息作为整体有用，但没有单独证明三项中的每一项均不可替代。')
heading(2,'07　逐图复核与跨图不确定性')
table(['图','原 A10','原 ΔA9','原 Δ置换重拟合','统一 A10','统一 ΔA9','统一 Δ置换重拟合'],[
    [name,*[z for p in P[:2] for z in [score(s(p,'A10',name).mrr),delta(change(p,'A10','A9',name)),delta(change(p,'A10','refit',name))]]] for name in graphnames])
para('Taobao 是 A10 相对 A9 和置换重拟合对照增益最大的图。剔除后两种对照的图等权平均增量仍为正，不过原候选对 A9 的优势已缩小到 0.000266。下表中“去最大图”分别按每项对比剔除贡献最大的单图。')
table(['候选','对照','图中位差','去最大图','去 LastFM','图重抽区间'],[
    [n,r,delta(v['median']),delta(v.worst_without_best),delta(v.no_LastFM),graph_ci(v)] for p,n in zip(P,N) for r in ['A9','refit','tight'] for v in [d(p,'A10',r)]])
para('对 A9 的原候选图重抽区间跨零。因此可以报告当前 14 图上配对检验成立，不宜表述为对未知数据集普遍成立。相对 refit 和 tight 的图重抽区间在两套正式协议上均为正。')
heading(3,'单项删除能说明什么')
results([('A10','no_flow'),('A10','no_margin')],2)
para('no_flow 仅移除存活率与多样性相关四列，no_margin 仅移除保护分差相关两列。原候选上去掉存活率与多样性后，完整模型只赢 6 图。两套正式协议下单独移除保护分差的配对区间均跨零。主文宜将六列作为一组讨论。')
heading(2,'08　候选分布偏移与多环境学习')
para('只改变校准列表中的部分负例，正例和列表长度保持不变。所有新增候选均来自严格历史，排除同源同刻正例和原列表候选。真实回放 SUM8、PPR 与历史计数，未改动位置的输出与既有缓存核对。')
table(['环境','构造方式'],[
['U　均匀','沿用第 17 轮的 100 个不同负例。'],
['H　历史困难','在前 10 个负例位置最多换入 10 个最近曾与该源交互的不同目标。若不足则保留其余原负例。'],
['D　活跃度匹配','从历史目标池有放回抽 320 次后去重，排除 H 新目标。按与正例的历史入度对数差选 10 个，替换第 11 到 20 个负例。只在构造训练或诊断列表时使用标签。']])
F=read('calibration').query('graph=="all14"').set_index('env')
table(['环境','平均替换数','负例有直连','每表直连数 K','双失手率','稳健损失权重'],[
    [k,f'{v.injected:.2f}',pct(v.seen),f'{v.k:.2f}',pct(v.miss),pct(v.alpha)] for k in 'UHD' for v in [F.loc[k]]])
para('双失手指两条分支都未独占首位。入度采用 log(1+入度)，D 所替换 10 个位置与正例之间的平均绝对对数差从 '+score(F.loc['U'].gap)+' 降到 '+score(F.loc['D'].gap)+'。K 统计整个候选列表，包含可能有历史直连的正例。')
heading(3,'三类损失和一个有界修正')
para('pool 等权平均三环境列表负对数似然。robust 对每个环境计算相对原 A10 的损失差 r_e，再用 τ log[Σ exp(r_e/τ)/3] 近似最坏相对差，τ=0.02。各模型另加 0.0005 倍参数平方和。此损失关注相对原模型的退步程度，并不等同于最大化最低环境 MRR。')
para('rescue 将训练中双失手列表的损失加权到四倍，环境内重新归一。both 同时使用双失手加权和稳健目标。local 冻结 A10，仅让两支均未排到首位的候选获得额外修正。用六项结构或六项普通统计拟合未截断残差 r，推理时加 0.5 tanh(2r)。只使用可观察候选的相对分数，不读取测试标签。')
para('full 指结构六项，plain 指同数量分数统计。pool、robust、rescue、both 各拟合 25 项。local 两个版本均冻结 25 项，再加入 6 项。所有候选在同一列表内按其特征处理。')
scores(['A10','pool_full','pool_plain','robust_full','robust_plain','rescue_full','rescue_plain','both_full','both_plain','local_full','local_plain'])
para('对历史困难环境最有效的等权训练，在两套正式面板均低于 A10。原因之一在于环境偏好冲突。稳健目标对 H 的平均权重较低，允许放弃大量 H 改善，换取 U、D 与原模型更接近。权重表是优化终点的梯度权重，不能当作真实线上环境比例。')
heading(2,'09　时间留出压力测试与误改代价')
para('为控制训练与验证环境一致造成的乐观偏差，每图另在校准期约 75% 位置按完整时间戳切开。仅用前段重选 λ、重拟合 U 基线及新增校准器，用后段 26,862 条事件在 U、H、D 下分别评分。这里的 U_full 不是使用完整校准期的 A10。该验证未用来更新正式参数。')
def hold(ms):
    table(['方法','U','H','D','三者平均','最差环境','胜图'],[[m,*[score(t[k]) for k in ['U','H','D','avg','worst']],int(t.worst_wins)] for m in ms for t in [U.loc[m]]])
hold(['U_full','U_plain','pool_full','pool_plain','robust_full','robust_plain','rescue_full','both_full','local_full'])
para('最差环境先对每图五个种子取平均，再取这张图三环境最低 MRR，最后等权平均。胜图是该指标超过 U_full 的图数。pool_full 的最差环境均值从 0.561108 提到 0.617322，13 图改善。H 的 MRR 增加 0.058554，U 和 D 分别下降 0.005576 和 0.006656。')
para('在 H 环境中，pool_full 相对 pool_plain 平均高 0.015255，8 图占优，图重抽区间约为 [−0.000060, +0.036761]。改善最坏环境的主要证据来自训练分布的改变，对结构项单独贡献仍需谨慎。')
heading(3,'只奖励救回会发生什么')
table(['面板','方法','不可混合且命中','新增命中','破坏原命中','净 ΔH@1','ΔMRR'],[
    [n,m,pct(s(p,m).blocked_h1),pct(t.H1up),pct(t.H1down),delta(t.H1up-t.H1down),delta(change(p,m,'A10'))] for p,n in zip(P,N) for m in ['pool_full','robust_full','rescue_full','local_full'] for t in [X.loc['all14',p,m,'A10']]])
para('统一候选下，rescue_full 在不可混合组对总首位命中的贡献从 1.062% 提到 3.646%，但总体 MRR 从 0.791493 降到 0.753646。一个能救回更多错例的训练目标也可能破坏更多原本正确的判断。论文应同时给出两侧结果。')
heading(2,'10　可观察的候选切换条件')
para('**计数下界。** 令 K 表示列表中与当前源在严格历史上曾有同向直连的候选位置数。标签只标记一个正例，去掉它最多减去 1，所以历史直连负例数 B 必满足 max(0,K−1) ≤ B ≤ K。K≥2 保证至少有一个这样的标注负例。这是对采样位置的保证，真实世界中未标注的真边仍可能存在。')
para('gate2 在 K≥2 时用 pool_full，其余用 A10。gate1 放宽为 K≥1，gate_plain 使用同等参数的 A9 与 pool_plain，gate_robust 改用 robust_full。gate_ratio 要求 H 中该 K 的训练频数还高于 U。random2 以 gate2 同样覆盖率随机切换，表中给出期望指标。切换方法需要存两套系数，不等同于单一 A10 的容量。')
table(['候选或时段','K≥1','K≥2','确有历史负例','K≥1 的误触发','频数切换','尾部切换'],[
    [n,*[pct(t[k]) for k in ['gate1','gate2','known_negative','false_single','ratio','tail']]]for p,n in zip(P,N) for t in [W.loc['all14',p]]])
para('各比例以所有查询为分母。K≥1 的误触发指唯一历史直连是正例。LastFM 上即使仅使用均匀负例，也经常出现 K≥2。追加的尾部切换要求 K≥2，且 U 中至少同样大的计数频率经加一平滑后不超过 1%。该规则在查看初步结果后增加，不提供时序漂移下的误差上界。')
scores(['gate1','gate2','gate_plain','gate_robust','gate_ratio','random2','tail_full','tail_robust','tail_plain'])
hold(['gate1','gate2','gate_plain','gate_robust','gate_ratio','tail_full','tail_robust','tail_plain'])
para('gate2 能收回一部分等权训练在 U 上损失的 MRR，但在两套正式协议上仍低于 A10。tail_robust 统一候选只多约 0.000004，区间跨零，原候选仍下降。没有足够证据用这些开关替代原模型。')
heading(2,'11　图级反事实、统计与复现检查')
para('**单分量检验。** 当 PPR 与 SUM8 各有唯一首位且预测不同，检查 PPR 首位扣除最大末跳质量后是否仍严格超过第二名。固定其他质量时，这相当于考察对最大一个末跳分量的依赖。数值上要求差值超过首位质量的 10⁻¹² 倍。')
para('同图同种子内按 PPR 相对分差 20 格、两首选的 SUM8 logit 差步长 1、PPR 首位目标历史入度对数步长 2 分层。每层按两组较小事件数加权，保留每个种子都有至少 100 对的图。再去掉 PPR 选中源自身的案例，控制重启质量的影响。')
B=read('certificate').query('target=="PPR" and scheme=="main"')
table(['候选','范围','图','未通过时命中','通过时命中','差值','图重抽区间'],[
    [N[P.index(t.panel)],'全部' if t.scope=='cert' else '排除自身',t.graphs,pct(t.rate0),pct(t.rate1),delta(t.difference),ci(t)] for t in B.itertuples()])
para('通过单分量检验的组平均更常命中，但图重抽区间跨零，不能声称该规则普适。较粗、较细分箱和逐图覆盖详见 certificate.csv 与 certificate_graph.csv。')
heading(3,'对第 38 轮 TL 的独立图级干预')
para('TL 是另一条实验线。对来源当前目标与上个时间戳代表目标形成的有向转移，保持完成时间和终点不变，在同刻随机交换起点及其起始时间。每个可见前缀的入度、出度与转移完成时间分布保持不变。使用三组固定种子，分别冻结原 TL 或在置换图上重拟合其 16 项修正。基础 A10 不变。')
results([('TL','shuf'),('TL','retrain')],2)
para('每图先计算改变起点的转移比例再平均，约为 '+pct(O.loc['all14','original'].changed)+'。LastFM 仅有 '+pct(O.loc['LastFM','original'].changed)+'，tgbl-review 为 '+pct(O.loc['tgbl-review','original'].changed)+'。稀疏时间戳下多数转移无法参与置换。TL 对重新拟合的置换图仅高约 0.000039 和 0.000056，适合附录。此项检验不能用来证明 A10 的末跳特征机制。')
heading(3,'统计与复现')
para('正式比较沿用第 17 轮配对重抽。每图有放回抽五个种子及与非空时间块数相同的块，保留事件权重。以首事件为参考取最近整日，tgbl-coin 按 6 小时向下取整。所有方法共享索引，重复 10,000 次，取 2.5% 和 97.5% 分位。另以图为单位重抽 10,000 次。留出压力测试只用图重抽。种子对数是方向性描述，不视为 70 个独立数据集。')
para('PLAN.md 约定，两套正式协议都需至少 8 图胜出且种子时间块配对区间下界大于零才称稳定。A10 对 A9 的 MRR、不可混合组新增首位、A10 对置换重拟合的 MRR 达到该标准。该标准不消除重复使用基准和多重比较偏差。附加检验与主检验分开，所有区间均未做多重比较校正。')
table(['GPU','负责图','模型拟合最大梯度','评分进程峰值'],[[k,'、'.join(x.graph),f'{x.max_gradient.max():.2e}',f'{x.peak.max()/2**30:.2f} GiB']for k,x in A.groupby('gpu')])
para('GPU 峰值为主评分进程分配的张量显存，不含并发任务。两面板逐行复核八条原方法的名次，及 TL 计算中的两条原名次，均无差异。另用 CPU 核对 448,000 个名次，改用混合赔率比较 17,920 个可行性标签，并检查反转候选顺序后的分数。最大分数误差 '+f'{A.permutation_max.max():.2e}'+'。')
para('最初回放 SUM8 因 TF32 配置不同触发断言，恢复第 17 轮配置后通过。6 图原候选共有 55,183 份列表包含重复负例，正例均未重复。置换时固定所有重复位置后，重算受影响的反事实列，原候选顺序和事件权重不变。原 A10、A9 与多环境方法均不受影响。')
heading(2,'12　KDD 论文主张与边界')
para('**推荐主问题。** 结构扩散与时间预测经常把同一个错误目标排在正例前。此时怎样利用每个候选获得结构支持的方式，让被两条分支共同低估的真实目标重新进入首位？')
para('**贡献一　可检验的表达边界。** 给出任意查询级标量凸混合能否独占首位的线性扫描判据，再把同一对手共同支配与不同对手约束冲突区分开。数学判据直接来自线性不等式。论文价值取决于能否用它解释真实数据上的排序变化。')
para('**贡献二　候选级结构证据。** 以 A10 为原型，讨论总扩散质量、末跳集中程度和保护分差如何共同影响排序。用等系数替换、相近分数分层置换及重拟合检验候选和结构证据的对应关系。把 LastFM 的实例作为解释，把全量结果作为证据。')
para('**贡献三　得失分解与适用条件。** 用不可混合组的净 MRR 贡献、救回首位与破坏首位的比例解释平均分。历史困难负例的压力测试揭示，改变训练环境可以显著改善最差环境，同时降低常规评测的排序质量。')
para('**不宜声称。** 没有证据表明这些新训练方案普遍超过 A10。分层置换不是完整的因果干预。已有结果不能证明每个末跳特征都独立有效，或证明优于任意非线性融合。本轮未更新外部强基线或系统检索相关工作，因此不单独给出最新 SOTA、首创性或录用率结论。')
para('**投稿前优先补强。** 固定唯一模型，在一段未参与开发的未来数据上复核。加入一个能读取两条分支分数、分差、计数且具有非线性表达能力的候选级基线，区分非单调重排本身与末跳信息的额外贡献。')
table(['文件','用途'],[
['PAPER_NOTE.md','英文摘要、方法命题、主结果和写作边界。'],
['scores.csv、contrasts.csv、by_graph.csv','图和种子结果、区间、全图及去单图比较。'],
['groups.csv、changes.csv、cases.csv','可行性分解、首位及名次得失、真实案例。'],
['heldout.csv、calibration.csv、switches.csv','多环境拟合、时间留出和切换范围。'],
['exposure.csv、rewiring.csv、audit.csv','置换覆盖、图级干预及一致性检查。']])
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
(root/'ROUND39.md').write_text('\n\n'.join(md)+'\n')
(root/'ROUND39.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Round 39 · 链路预测实验报告</title><style>'+style+'</style><main>'+'\n'.join(web)+'</main></html>')
print('Reports ready',len(md),'blocks')
