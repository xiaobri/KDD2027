"""Standalone charts of MRR and paired differences for Round39."""
from pathlib import Path
from svg39 import out,box,text,line,dot,ink,green,red,neutral,sub,png
import numpy as np
import pandas as pd
dest=Path(__file__).resolve().parents[1]/'final'
def read(s):return pd.read_csv(dest/(s+'.csv'))
blue='#315c94'
sky='#e1eefa'
tint='#e1f4ed'
def begin(k,t,st):
    out.clear()
    out.append('<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="922" viewBox="0 0 1280 922"><g font-family="Noto Sans CJK SC,Noto Sans CJK JP,sans-serif">')
    box(0,0,1280,922,'#f3f7fa')
    text(43,43,'ROUND 39    /    '+k+'    /    时序链路预测',17,green,True)
    text(43,88,t,32,ink,True)
    text(43,126,st,18,sub)
def finish(stem):
    out.append('</g></svg>')
    f=dest/(stem+'.svg')
    f.write_text('\n'.join(out))
    png(f)
def card(x,y,w,h,label,big,subline,color=green):
    box(x,y,w,h,'white',12)
    text(x+20,y+31,label,17,sub)
    text(x+20,y+75,big,32,color,True)
    text(x+20,y+106,subline,16,ink)
orange='#a85d1e'
def con(x):return f'{x:+.6f}'
def pct(x):return f'{x:.2%}'
N=['原候选','统一候选','较早时段']
P=['original','uniform','period']
S=read('scores').query('graph=="all14"').set_index(['panel','method'])
D=read('contrasts').set_index(['panel','method','ref','metric'])
G=read('groups').query('graph=="all14"').set_index(['panel','method','group'])
C=read('cases').set_index(['graph','panel'])
t=C.loc['LastFM','original']
begin('01    表达能力','两个分支都更偏爱错误目标，怎么办？','LastFM   /   原候选   /   种子 0   /   列表 3315。分数取自真实预测，图中只展示正例和一个竞争对手。')
box(40,154,600,705,'white',14);box(658,154,582,705,'white',14)
text(70,205,'任意标量混合都无法翻转这一对',23,ink,True)
text(70,242,'候选分数 = (1 − λ) × PPR + λ × SUM8',18,sub)
def tx(v):return 126+v*458
def ty(v):return 730-v*1960
for j in range(5):
    v=j*.05
    y=ty(v)
    text(109,y+6,f'{v:.2f}',16,sub,False,'end')
    line(125,y,584,y)
for k in range(5):
    v=k*.25
    text(tx(v),761,str(v),16,sub,False,'middle')
line(125,305,125,730,sub)
for p,q,c,n in [(t.p1,t.q1,red,'目标 1774'),(t.p0,t.q0,green,'正例 1953')]:
    line(tx(0),ty(p),tx(1),ty(q),c,4)
    dot(tx(0),ty(p),6,c);dot(tx(1),ty(q),6,c)
    u=.45
    text(tx(u),ty(p*(1-u)+q*u)+(-25 if c==red else 43),n,19,c,True,'middle')
text(125,808,'仅 PPR',18,sub,True)
text(584,808,'仅 SUM8',18,sub,True,'end')
text(684,205,'A10 如何改变分数差',23,ink,True)
text(684,242,'正值表示正例占优。单位为校准器分数差。',18,sub)
rows=[('固定混合的对数偏置',t.offset),('分支分数等普通项',t.score),('历史计数',t.counts),('保护分差',t.protected),('存活率与多样性',t.routes),('最终分差',t.margin)]
for j,(name,v) in enumerate(rows):
    y=322+j*86
    c=green if v>0 else red
    if j==5:line(680,y-50,1210,y-50,neutral,2)
    text(686,y,name,17,ink,j>=3)
    line(982,y-27,982,y+12,sub)
    box(min(982,982+v*940),y-20,abs(v*940),25,c,3)
    text(1212,y,con(v),18,c,True,'end')
text(682,823,'A9 排第 2，A10 排第 1。',20,green,True)
text(45,895,'案例依据分数支配与排名变化事后筛选，用于说明机制。总体频率与平均收益见全量统计。',17,sub)
finish('case')
begin('02    归因','A10 对等参数 A9 的收益来自哪里？','按正例能否通过任意标量混合独占首位分解。两组贡献之和等于总体 MRR 增量。')
for j,p in enumerate(P):
    y=158+j*233
    box(42,y,1196,212,'white',12)
    a=G.loc[p,'A10','blocked'];b=G.loc[p,'A9','blocked']
    v=a.rr_mass-b.rr_mass
    full=D.loc[p,'A10','A9','mrr'].delta
    text(68,y+41,N[j],24,ink,True)
    text(68,y+89,'无法混合到首位的查询',17,sub)
    text(68,y+137,pct(a.share),32,ink,True)
    for i,(label,value) in enumerate([('无法混合到首位',v),('其余查询',full-v),('合计',full)]):
        yy=y+50+i*58
        text(374,yy,label,18,ink,i==2)
        xx=640
        line(xx,yy-24,xx,yy+12,sub)
        w=value*174000
        color=blue if i==2 else (green if value>0 else red)
        box(xx+min(w,0),yy-19,max(1,abs(w)),25,color,3)
        text(1204,yy,con(value),20,color,True,'end')
text(45,889,'贡献以每图全部事件为分母，再对 14 张图等权平均。组别根据真实标签确定，只供分析。',17,sub)
finish('decomposition')
begin('03    反事实检验','保留同样的参数量，打乱结构信息的对应关系','A10 相对各对照的 MRR 差。点是 14 图等权均值，横线为种子和时间块的 95% 配对区间。')
box(40,162,1200,681,'white',14)
def px(v):return 363+v*127000
for n in range(5):
    x=px(n/1000)
    line(x,240,x,780,neutral)
    text(x,806,f'{n/1000:.3f}',15,sub,False,'middle')
text(70,208,'对照',17,sub,True);text(1087,208,'ΔMRR',17,sub,True,'end');text(1201,208,'提升图数',17,sub,True,'end')
for j,(r,k) in enumerate([('A9','普通统计替换'),('refit','置换后重新拟合'),('tight','更细分层置换')]):
    for i,p in enumerate(P):
        y=271+j*180+i*51
        a=D.loc[p,'A10',r,'mrr']
        if not i:text(65,y,k,18,ink,True)
        text(307,y,N[i],17,sub,False,'end')
        c=[blue,green,orange][i]
        line(px(a.lo),y-6,px(a.hi),y-6,c,3)
        dot(px(a.delta),y-6,7,c)
        text(1087,y,con(a.delta),18,c,True,'end')
        text(1200,y,f'{int(a.graphs)} / 14',17,ink,False,'end')
text(45,892,'更细分层置换固定了模型参数，并限制 PPR 与 SUM8 的分数范围。该检验不代表在原图上删边重算。',17,sub)
finish('controls')
