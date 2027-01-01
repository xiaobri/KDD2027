"""Portable print companion to the detailed Markdown. Requires system PyCairo & Pango."""
from pathlib import Path
import html
import csv
import math
import sys
import re
import os

import cairo
import gi
gi.require_version('Pango','1.0')
gi.require_version('PangoCairo','1.0')
from gi.repository import Pango, PangoCairo

ROOT=Path(__file__).resolve().parents[1]
W,H=820,1160
LEFT=52
TOP=78
BOTTOM=1083
BODY=W-2*LEFT
DEPTH=BOTTOM-TOP
INK='#142f45'
SUB='#466279'
GREEN='#087768'
BLUE='#235e8e'
WHITE='#ffffff'
EDGE='#d2e0e8'
SOFT='#edf6f7'
SNOW='#f4f7fa'
FONT='Noto Sans CJK SC'
def tint(hex):
    return [int(hex[1+i:3+i],16)/255 for i in [0,2,4]]


def box(x,y,w,h,color):
    c.set_source_rgb(*tint(color))
    c.rectangle(x,y,w,h)
    c.fill()


def text(s,pt=14,bold=False,color=INK,width=None,align='left',leading=0):
    layout=PangoCairo.create_layout(c)
    f=Pango.FontDescription()
    f.set_family(FONT)
    f.set_absolute_size(round(pt*Pango.SCALE))
    if bold:f.set_weight(Pango.Weight.BOLD)
    layout.set_font_description(f)
    layout.set_spacing(int(leading*Pango.SCALE))
    markup=re.sub(r'\*\*(.+?)\*\*',lambda x:'<span foreground="'+GREEN+'" weight="bold">'+x[1]+'</span>',html.escape(s,quote=False))
    layout.set_markup(markup,-1)
    if width is not None:
        layout.set_width(int(width*Pango.SCALE))
        layout.set_wrap(Pango.WrapMode.WORD_CHAR)
        layout.set_alignment({'left':Pango.Alignment.LEFT,'center':Pango.Alignment.CENTER,'right':Pango.Alignment.RIGHT}[align])
    w,h=layout.get_pixel_size()
    def paint(x,y):
        c.set_source_rgb(*tint(color))
        c.move_to(x,y)
        PangoCairo.show_layout(c,layout)
    return w,h,paint


def draw(s,x,y,pt=14,bold=False,color=INK,width=None,align='left',leading=0):
    a=text(s,pt,bold,color,width,align,leading)
    a[-1](x,y)
    return a[1]


def layout_table(s):
    rows=[list(map(str.strip,ln.strip().strip('|').split('|'))) for i,ln in enumerate(s.splitlines()) if i!=1]
    assert len(set(map(len,rows)))==1
    for pt in [13,12.5,12,11.5,11]:
        widths=[max(text(v,pt,j==0)[0] for j,v in enumerate(col))+16 for col in zip(*rows)]
        if sum(widths)<=BODY:break
    if sum(widths)>BODY:
        # Long file names can wrap. Numerical fields stay in the same row.
        spare=BODY
        chosen=[0]*len(widths)
        for n,k in enumerate(sorted(range(len(widths)),key=widths.__getitem__)):
            chosen[k]=min(widths[k],spare/(len(widths)-n))
            spare-=chosen[k]
        widths=chosen
    else:
        widths=[v+(BODY-sum(widths))/len(widths) for v in widths]
    all_fields=[]
    for i,r in enumerate(rows):
        parts=[]
        for j,value in enumerate(r):
            al='left' if not j or len(r)<=3 else 'right'
            field=text(value,pt,i==0 or not j,WHITE if i==0 else INK,widths[j]-12,al,1)
            parts.append(field)
            assert field[0]<=widths[j]-8,(value,field[0],widths[j])
        size=max(p[1] for p in parts)+(11 if not i else 8)
        all_fields.append((size,parts))
    h=sum(v for v,_ in all_fields)
    def paint(y):
        for i,(v,fields) in enumerate(all_fields):
            box(LEFT,y,BODY,v,INK if not i else SNOW if i%2 else WHITE)
            x=LEFT
            for width,(_,fh,f) in zip(widths,fields):
                f(x+6,y+.5*(v-fh))
                x+=width
            y+=v
        box(LEFT,y-1,BODY,1,EDGE)
    return h,paint


def block(s):
    if s.startswith('## '):
        nb,title=s[3:].split('　',1)
        def paint(y):
            box(LEFT,y+4,38,32,GREEN)
            draw(nb,LEFT,y+6,17,True,WHITE,38,'center')
            draw(title,LEFT+52,y-1,23,True,INK)
        return 'title',43,paint
    if s.startswith('### '):
        return 'sub',32,lambda y:draw(s[4:],LEFT,y,17,True,BLUE)
    if s.startswith('!['):
        img=cairo.ImageSurface.create_from_png(str(ROOT/s.split('](')[1][:-1]))
        scale=BODY/img.get_width()
        h=img.get_height()*scale
        def paint(y):
            c.save()
            c.translate(LEFT,y)
            c.scale(scale,scale)
            c.set_source_surface(img,0,0)
            c.paint()
            c.restore()
        return 'figure',math.ceil(h),paint
    if s.startswith('| '):
        h,f=layout_table(s)
        return 'table',h,f
    _,h,f=text(s,14.2,width=BODY,leading=4)
    return 'para',h,lambda y:f(LEFT,y)


def partition(chunks):
    # Optimize whitespace while keeping headings and tables intact.
    n=len(chunks)
    scores=[1e30]*(n+1)
    ends=[None]*n
    scores[-1]=0
    for i in range(n-1,-1,-1):
        h=0
        for j in range(i,n):
            kind,dh,_=chunks[j]
            h+=dh+(0 if i==j else 21 if kind=='title' else 13)
            if h>DEPTH:break
            if kind in ['title','sub']:continue
            cost=50+180*((DEPTH-h)/DEPTH)**2*(.40 if j==n-1 else 1.)
            if j+1<n and chunks[j+1][0]=='title':cost-=16
            if j+1<n and chunks[j+1][0]=='sub':cost-=6
            if j==i:cost+=15
            if cost+scores[j+1]<scores[i]:
                scores[i]=cost+scores[j+1]
                ends[i]=j+1
    i=0
    pages=[]
    while i<n:
        assert ends[i] is not None,(i,chunks[i][0:2])
        pages.append((i,ends[i]))
        i=ends[i]
    return pages


def frame(idx,total,topic):
    box(LEFT,34,15,15,GREEN)
    draw('ROUND 39    /    TEMPORAL LINK PREDICTION',LEFT+24,31,12,True,GREEN)
    draw(topic,LEFT,30,12,True,SUB,BODY,'right')
    box(LEFT,59,BODY,1,EDGE)
    box(LEFT,1101,BODY,1,EDGE)
    draw('14 张图     /     5 个种子     /     双候选面板',LEFT,1112,12,False,SUB)
    draw(f'{idx:02d}   /   {total:02d}',LEFT,1112,12,True,INK,BODY,'right')


def cover(lead,links,total):
    box(0,0,W,229,INK)
    box(LEFT,46,47,5,'#52c9b5')
    draw('ROUND 39    /    时序链路预测实验报告',LEFT,65,16,True,'#a9eee3')
    draw(lead[0].split('　',1)[1],LEFT,104,34,True,WHITE)
    draw('KDD 2027 研究评估    ·    14 张图    ·    5 个种子    ·    GPU 0、2、6',LEFT,177,15,False,'#d7e8f0')
    y=262
    for s in lead[1:]:
        h=draw(s,LEFT,y,15,False,INK,BODY,'left',6)
        y+=h+23
    assert y<=815,y
    y=max(y+12,760)
    box(LEFT,y,BODY,1,EDGE)
    draw('阅读索引',LEFT,y+16,18,True,GREEN)
    y+=64
    for j,(section,page) in enumerate(links):
        x=LEFT+(j//6)*369
        yy=y+39*(j%6)
        nb,title=section[3:].split('　',1)
        draw(nb,x,yy,13,True,GREEN)
        size=13
        while text(title,size,True)[0]>278:size-=.25
        draw(title,x+31,yy,size,True)
        draw(f'{page:02d}',x+311,yy,13,False,SUB,30,'right')
        box(x,yy+29,339,.75,EDGE)
    draw('LINK PREDICTION     /     RESEARCH REPORT',LEFT,1112,12,True,GREEN)
    draw(f'01   /   {total:02d}',LEFT,1112,12,True,INK,BODY,'right')


def render(md,path):
    global c
    surface=cairo.PDFSurface(str(path),595.2,842.)
    c=cairo.Context(surface)
    c.scale(595.2/W,842/H)
    parts=md.strip().split('\n\n')
    first=next(i for i,x in enumerate(parts) if x.startswith('## '))
    body=parts[first:]
    chunks=[block(s) for s in body]
    pages=partition(chunks)
    links=[(body[i],page) for page,(start,stop) in enumerate(pages,2)
           for i in range(start,stop) if body[i].startswith('## ')]
    assert len(links)==12
    cover(parts[:first],links,len(pages)+1)
    c.show_page()
    topic=''
    for idx,(start,end) in enumerate(pages,2):
        if body[start].startswith('## '):topic=body[start][3:]
        frame(idx,len(pages)+1,topic)
        y=TOP
        for k in range(start,end):
            kind,h,f=chunks[k]
            if kind=='title':topic=body[k][3:]
            if k!=start:y+=21 if kind=='title' else 13
            f(y)
            y+=h
        assert y<=BOTTOM+1
        c.show_page()
    surface.finish()
    print('Rendered',len(pages)+1,'A4 pages')


if __name__=='__main__':
    render((ROOT/'ROUND39.md').read_text(),ROOT/'ROUND39.pdf')
