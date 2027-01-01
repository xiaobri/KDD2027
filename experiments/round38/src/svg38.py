"""SVG primitives adapted from the local Round22 plotting helper."""
from pathlib import Path
from html import escape
import ctypes as c
import pandas as pd

DEST=Path(__file__).resolve().parents[1]/'final'
ink='#162f44'
sub='#516378'
neutral='#dbe5ed'
green='#0b786e'
red='#b74425'
out=[]


def box(x,y,w,h,color,r=0):
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}" rx="{r}"/>')


def text(x,y,label,size=16,color=ink,bold=False,align='start'):
    out.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{align}" fill="{color}" font-weight="{700 if bold else 400}">{escape(str(label))}</text>')


def line(x,y,u,v,color=neutral,width=1):
    out.append(f'<path d="M{x} {y} L{u} {v}" stroke="{color}" stroke-width="{width}"/>')


def dot(x,y,r,color):
    out.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{color}"/>')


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
