"""Generate the two paired forest plots from the verified data."""
import ctypes as c
from html import escape
from audit import OUT, table

rows=table(OUT/'contrasts.csv')
labels={'all14':'14 图合并','complete8':'8 图全量','media4':'4 图媒体与社交','without_Taobao':'去除 Taobao'}
names=['all14','without_Taobao','complete8','media4','GoogleLocal','Wikipedia','Reddit','UCI',
       'Flights','YouTube','Flickr','LastFM','Yelp','Taobao','WikiLink','tgbl-review','tgbl-coin','tgbl-flight']
S='#183047'
T='#526378'
out=[]

def box(x,y,w,h,fill):
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}"/>')

def text(x,y,label,size=16,col=S,anchor='start',bold=False):
    out.append(f'<text x="{x}" y="{y}" fill="{col}" font-size="{size}" font-weight="{700 if bold else 400}" text-anchor="{anchor}">{escape(label)}</text>')

def line(x,y,xx,yy,color,width=1):
    out.append(f'<path stroke="{color}" stroke-width="{width}" d="M{x:.2f} {y} L{xx:.2f} {yy}"/>')

def draw(panel,title):
    out.clear()
    out.append('<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="922" viewBox="0 0 1280 922"><g font-family="Noto Sans CJK SC, Noto Sans CJK JP, sans-serif">')
    box(0,0,1280,922,'#ffffff')
    text(32,46,'Round 21    |    '+title,28,bold=True)
    text(32,82,'图等权 MRR 差值 × 1,000     ·     横线为配对重采样 95% 区间     ·     右侧为新模型得分更高',17,T)
    text(32,128,'比较范围',18,bold=True)
    text(179,128,'覆盖',16,T)
    for x,lab in [(506,'新模型 B13 − 原完整模型 B4'),(1001,'新模型 B13 − 等参数旧特征 B14')]:
        text(x,128,lab,18,S,'middle',True)
    y=lambda i:194+i*36
    for j,n in enumerate(names):
        cy=y(j)
        box(18,cy-17,1240,35,'#edf4fa' if j<4 else ('#f6f8fb' if j%2==0 else '#ffffff'))
        text(32,cy+6,labels.get(n,n),16,S,'start',j<4)
        text(179,cy+6,['混合','混合','全量','全量'][j] if j<4 else ('全量' if j<12 else '抽样'),14,T)
    off=[]
    for center,key,number in [(459,'B13-B4',723),(954,'B13-B14',1218)]:
        for t in [-3,-2,-1,0,1,2,3]:
            x=center+t*66
            line(x,174,x,824,'#8d9cad' if not t else '#d9e2eb',1.6 if not t else 1.)
            text(x,163,(f'{t:+d}' if t else '0'),14,T,'middle')
        text(number,163,'点估计',14,T,'end')
        for j,n in enumerate(names):
            cy=y(j)
            row=next(r for r in rows if r['graph']==n and r['panel']==panel and r['contrast']==key)
            avg,lo,hi=(float(row[k])*1000 for k in ('mean','lo','hi'))
            color='#076d69' if avg>=0 else '#b14a28'
            clamp=lambda a:max(-3.0,min(3.0,a))
            x1,x2=center+66*clamp(lo),center+66*clamp(hi)
            out.append(f'<g><title>{n}   {avg:+.4f} [{lo:+.4f}, {hi:+.4f}]</title>')
            line(x1,cy,x2,cy,color,2.1)
            for x,v,d in [(x1,lo,1),(x2,hi,-1)]:
                if abs(v)>3.0:
                    for h in (-5,5):line(x,cy,x+d*7,cy+h,color,2)
                    off.append((n,key,v))
                else:line(x,cy-4,x,cy+4,color,1.6)
            out.append(f'<circle cx="{center+66*avg:.2f}" cy="{cy}" r="5.1" fill="{color}" stroke="white" stroke-width="1"/>')
            text(number,cy+6,f'{avg:+.3f}',16,color,'end',j<4)
            out.append('</g>')
    assert all(n=='Taobao' for n,_,_ in off),off
    note='    '.join(('左图' if key=='B13-B4' else '右图')+('下限' if v<0 else '上限')+f' {v:+.3f}' for _,key,v in off)
    text(32,861,'每图 5 个种子。6 张大图各抽 16,384 份候选列表。区间以固定抽样和既有图为条件。',16,T)
    text(32,894,('箭头表示 Taobao 的区间超出横轴范围。'+note if off else '横轴单位 1 相当于原始 MRR 差值 0.001。')+'    媒体与社交组含 YouTube、Flickr、LastFM、Reddit。',15,T)
    out.append('</g></svg>')
    path=OUT/('paired_'+panel+'.svg')
    path.write_text('\n'.join(out))
    print(path.name,off)

def png(path):
    # Optional native rendering, no plotting packages required.
    lib=c.CDLL('librsvg-2.so.2')
    cairo=c.CDLL('libcairo.so.2')
    def fn(l,n,r,*a):
        f=getattr(l,n)
        f.argtypes=a
        f.restype=r
        return f
    P,I,S=c.c_void_p,c.c_int,c.c_char_p
    handle=fn(lib,'rsvg_handle_new_from_file',P,S,P)(str(path).encode(),None)
    assert handle
    canvas=fn(cairo,'cairo_image_surface_create',P,I,I,I)(0,1920,1383)
    cr=fn(cairo,'cairo_create',P,P)(canvas)
    fn(cairo,'cairo_scale',None,P,c.c_double,c.c_double)(cr,1.5,1.5)
    assert fn(lib,'rsvg_handle_render_cairo',I,P,P)(handle,cr)
    assert fn(cairo,'cairo_surface_write_to_png',I,P,S)(canvas,str(path.with_suffix('.png')).encode())==0
    fn(cairo,'cairo_destroy',None,P)(cr)
    fn(cairo,'cairo_surface_destroy',None,P)(canvas)
    fn(lib,'g_object_unref',None,P)(handle)

if __name__=='__main__':
    for p,t in [('uniform','统一 100 负例'),('original','原候选')]:
        draw(p,t)
        png(OUT/('paired_'+p+'.svg'))
