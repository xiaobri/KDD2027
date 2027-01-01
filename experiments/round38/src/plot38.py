"""Standalone charts of MRR and paired differences for Round38."""
from pathlib import Path
from svg38 import out,box,text,line,dot,ink,green,red,neutral,sub,png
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
    text(43,43,'ROUND 38    /    '+k+'    /    时序链路预测',17,green,True)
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
def pct(x):return f'{100*x:.1f}%'
def delta(x):return f'{x:+.6f}'
def sign(x):return green if x>0 else red if x<0 else sub
allg=read('groups').query('graph=="all14"').set_index(['panel','group','method'])
scores=read('scores').query('graph=="all14"').set_index(['panel','method'])
draw=read('paired').set_index(['panel','method','ref'])
gp=read('graph_paired')
def contrast(p,m,r='A10'):return draw.loc[p,m,r]
panels=['original','uniform']
begin('01   分支互补','两条分支同时失手时，融合模型还能找回多少收益？','按正例是否独占首位分组。右侧为各组对 A10 相对固定融合的 MRR 差值贡献，四项之和等于总体差值。')
for k,p in enumerate(panels):
    y=158+k*355
    box(40,y,1200,334,'white',15)
    text(66,y+39,('原候选','统一候选')[k],24,ink,True)
    text(370,y+39,'查询占比',17,sub,True,'end')
    text(605,y+39,'组内 MRR 变化',17,sub,True,'end')
    text(1010,y+39,'对总 MRR 的贡献',17,sub,True,'end')
    for i,(v,label) in enumerate([('both_hit1','均命中首位'),('ppr_only','仅 PPR'),('sum_only','仅 SUM8'),('neither','均未命中首位')]):
        Y=y+85+54*i
        t=allg.loc[p,v,'A10'];u=allg.loc[p,v,'fixed']
        diff=t.contribution-u.contribution
        text(66,Y,label,19,ink,i==3)
        text(370,Y,pct(t.share),19,sub,False,'end')
        text(605,Y,delta(t.mrr-u.mrr),19,sign(t.mrr-u.mrr),True,'end')
        w=diff*29200
        line(760,Y-23,760,Y+10,sub)
        box(760+min(w,0),Y-17,max(abs(w),1),21,sign(diff),3)
        text(1200,Y,delta(diff),20,sign(diff),True,'end')
    line(64,y+275,1210,y+275)
    text(66,y+309,'合计',18,ink,True)
    text(1200,y+309,delta(contrast(p,'A10','fixed').delta),21,green,True,'end')
text(45,895,'分组使用真实标签，仅用于解释。对总 MRR 的贡献在每张图内计算，再对 14 张图等权平均。',17,sub)
finish('complement')
def graphfig(m,r,stem,number,title,subtitle):
    a=gp[(gp.method==m)&(gp.ref==r)&gp.panel.isin(panels)].pivot(index='graph',columns='panel',values='delta').sort_values('uniform',ascending=False)
    mx=max(abs(a.uniform).max(),abs(a.original).max()) if m!='directed' else .0161
    mx=max(mx,.00001)
    begin(number,title,subtitle)
    box(40,158,1200,685,'white',15)
    for col,p in enumerate(panels):
        x=[411,898][col]
        text(x,195,['原候选','统一候选'][col],19,ink,True,'middle')
        text(x+291,195,'ΔMRR',17,sub,True,'end')
        line(x,212,x,787,sub)
        for j,(g,row) in enumerate(a.iterrows()):
            Y=236+j*40
            if not col:text(62,Y,g,18,ink,g in ('LastFM','tgbl-review'))
            z=row[p];w=np.clip(z/mx,-1,1)*157
            box(x+min(w,0),Y-16,max(abs(w),1),19,sign(z),3)
            text(x+291,Y,delta(z),18,sign(z),True,'end')
        line(62,790,1218,790)
        c=contrast(p,m,r)
        text(x,824,f'{int(c.graphs)} / 14 图提升',18,sub,True,'middle')
        text(x+291,824,delta(c.delta),19,sign(c.delta),True,'end')
    text(62,824,'图等权',18,ink,True)
    text(43,886,'正值表示增益，负值表示退化。'+('tgbl-review 原候选降幅超出横轴，条形在 −0.0161 截断，数字保留实际值。' if m=='directed' else '两个面板使用相同的条形比例。每张图先对 5 个种子取平均。'),17,sub)
    finish(stem)
graphfig('directed','A10','primary','02   主检验','主方法在两种候选集上的表现不同','以第 17 轮完整融合 A10 为基准。排序仅用于展示，按统一候选的 MRR 增量降序排列。')
graphfig('TL','TP','matched','03   等参数对照','扣除流行度后，转移证据能否超过分数统计？','TL 和 TP 冻结相同的 A10，保留相同的普通时间项。二者各拟合 16 个权重，只替换其中 8 项。')
