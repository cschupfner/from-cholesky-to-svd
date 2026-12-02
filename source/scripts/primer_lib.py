import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle, FancyArrowPatch, Circle
plt.rcParams.update({"mathtext.fontset":"cm","font.family":"DejaVu Sans"})
BG="#0b1d3a"; PANEL="#eef3fa"; NAVY="#1f4e79"; ACC="#d9822b"; GREEN="#2e7d32"; GREY="#6b7280"
INK="#111827"; FILL="#9cc0e6"; FILL2="#c9dbef"
W,H=672,318; X1,X2=22,714; Y1,Y2=365,25
T=dict(color=INK,va="center")
fig=ax=None

def start(title):
    global fig,ax
    fig=plt.figure(figsize=(14.08,7.68),dpi=150); fig.patch.set_facecolor(BG)
    ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,1408); ax.set_ylim(0,768); ax.axis("off")
    ax.text(704,728,title,color="white",fontsize=24,fontweight="bold",ha="center",va="center")
    return fig,ax

def panel(x,y,num,title,w=W,h=H):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0,rounding_size=18",fc=PANEL,ec="#7fa7d6",lw=2))
    ax.add_patch(FancyBboxPatch((x,y+h-48),w,48,boxstyle="round,pad=0,rounding_size=18",fc=NAVY,ec="none"))
    ax.add_patch(Rectangle((x,y+h-48),w,20,fc=NAVY,ec="none"))
    ax.add_patch(Circle((x+30,y+h-24),15,fc="white",ec="none"))
    ax.text(x+30,y+h-24,str(num),color=NAVY,fontsize=15,fontweight="bold",ha="center",va="center")
    ax.text(x+56,y+h-24,title,color="white",fontsize=15,fontweight="bold",va="center")

def txt(x,y,s,fs=13,**kw):
    d=dict(T); d.update(kw); ax.text(x,y,s,fontsize=fs,**d)

def matrix(x,y,M,label,fs=14,cw=40,rh=26,color=INK):
    ax.text(x,y,label+" =",fontsize=fs+1,va="center",color=color)
    x0=x+len(label)*11+34; n=len(M); m=len(M[0]); h=n*rh
    tt=np.linspace(-1,1,50)
    ax.plot(x0+6*(tt**2)-2,y+tt*h/2,color=color,lw=1.6)
    xr=x0+m*cw+12
    ax.plot(xr-6*(tt**2)+2,y+tt*h/2,color=color,lw=1.6)
    for i,row in enumerate(M):
        for j,v in enumerate(row):
            ax.text(x0+(j+1)*cw,y+h/2-rh/2-i*rh,str(v).replace("-","−"),fontsize=fs,ha="right",va="center",color=color)

def block(x,y,w,h,kind,label=None,fs=18,sub=None):
    """matrix glyph: (x,y)=lower-left. kind: full, lower, upper, diag, ortho, perm"""
    ax.add_patch(Rectangle((x,y),w,h,fc="white" if kind!="full" else FILL2,ec=NAVY,lw=2,zorder=2))
    if kind=="lower": ax.add_patch(Polygon([(x,y+h),(x,y),(x+w,y)],fc=FILL,ec="none",zorder=2))
    if kind=="upper": ax.add_patch(Polygon([(x,y+h),(x+w,y+h),(x+w,y)],fc=FILL,ec="none",zorder=2))
    if kind in("lower","upper","diag"):
        k=min(w,h); ax.plot([x,x+k],[y+h,y+h-k],color=ACC,lw=3.5 if kind=="diag" else 2.5,zorder=3)
    if kind=="ortho":
        for i in range(1,6): ax.plot([x+i*w/6]*2,[y,y+h],color=FILL,lw=4,zorder=2)
    if kind=="perm":
        n=4; 
        for i,j in enumerate([1,0,3,2]): ax.add_patch(Rectangle((x+j*w/n+3,y+h-(i+1)*h/n+3),w/n-6,h/n-6,fc=FILL,ec="none",zorder=3))
    ax.add_patch(Rectangle((x,y),w,h,fc="none",ec=NAVY,lw=2,zorder=4))
    if label: ax.text(x+w/2,y+h/2,label,fontsize=fs,ha="center",va="center",color=NAVY,zorder=5,
                      bbox=dict(fc="white",ec="none",alpha=.75,pad=1) if kind in("ortho","perm") else None)
    if sub: ax.text(x+w/2,y-16,sub,fontsize=10.5,ha="center",va="center",color=GREY)

def arrow(p,q,color=ACC,lw=3,hw=7,hl=12):
    ax.add_patch(FancyArrowPatch(p,q,arrowstyle=f"-|>,head_width={hw},head_length={hl}",color=color,lw=lw,zorder=6))

def inset(x,y,w,h):
    """axes placed at canvas pixel coords (lower-left x,y, size w,h)"""
    a=fig.add_axes([x/1408,y/768,w/1408,h/768]); a.set_facecolor("none")
    for s in a.spines.values(): s.set_visible(False)
    a.set_xticks([]); a.set_yticks([]); return a

def ellipse_pts(S,cx=0,cy=0,r=1.0,n=300):
    t=np.linspace(0,2*np.pi,n); E=np.linalg.cholesky(S)@np.vstack([np.cos(t),np.sin(t)])*r
    return E[0]+cx,E[1]+cy

def save(path):
    fig.savefig(path,dpi=150,facecolor=BG); plt.close(fig); print("saved",path)
