import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle, FancyArrowPatch, Circle
plt.rcParams.update({"mathtext.fontset":"cm","font.family":"DejaVu Sans"})
BG="#0b1d3a"; PANEL="#eef3fa"; NAVY="#1f4e79"; ACC="#d9822b"; GREEN="#2e7d32"; GREY="#6b7280"
fig=plt.figure(figsize=(14.08,7.68),dpi=150); fig.patch.set_facecolor(BG)
ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,1408); ax.set_ylim(0,768); ax.axis("off")
ax.text(704,728,"UNDERSTANDING THE CHOLESKY DECOMPOSITION: A PRIMER",color="white",
        fontsize=24,fontweight="bold",ha="center",va="center")

def matrix(x,y,M,label,fs=14,cw=40,rh=26,color="#111827"):
    """draw label = (matrix) with entries right-aligned; (x,y) = left-centre"""
    ax.text(x,y,label+" =",fontsize=fs+1,va="center",color=color)
    x0=x+len(label)*11+34; n=len(M); m=len(M[0]); h=n*rh
    tt=np.linspace(-1,1,50)
    ax.plot(x0+6*(tt**2)-6+4,y+tt*h/2,color=color,lw=1.6)
    xr=x0+m*cw+12
    ax.plot(xr-6*(tt**2)+6-4,y+tt*h/2,color=color,lw=1.6)
    for i,row in enumerate(M):
        for j,v in enumerate(row):
            ax.text(x0+(j+1)*cw,y+h/2-rh/2-i*rh,str(v).replace("-","\u2212"),fontsize=fs,ha="right",va="center",color=color)

def panel(x,y,w,h,num,title):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0,rounding_size=18",fc=PANEL,ec="#7fa7d6",lw=2))
    ax.add_patch(FancyBboxPatch((x,y+h-48),w,48,boxstyle="round,pad=0,rounding_size=18",fc=NAVY,ec="none"))
    ax.add_patch(Rectangle((x,y+h-48),w,20,fc=NAVY,ec="none"))
    ax.add_patch(Circle((x+30,y+h-24),15,fc="white",ec="none"))
    ax.text(x+30,y+h-24,str(num),color=NAVY,fontsize=15,fontweight="bold",ha="center",va="center")
    ax.text(x+56,y+h-24,title,color="white",fontsize=15,fontweight="bold",va="center")
W,H=672,318; X1,X2=22,714; Y1,Y2=365,25
panel(X1,Y1,W,H,1,"MOTIVATION: WHY FACTOR SPD MATRICES?")
panel(X2,Y1,W,H,2,r"DEFINITION & STRUCTURE:  $A = LL^{\top}$")
panel(X1,Y2,W,H,3,"GEOMETRIC INTUITION: SPHERE → ELLIPSOID")
panel(X2,Y2,W,H,4,"RUNNING EXAMPLE: STEP BY STEP")
T=dict(color="#111827",va="center")
# ---- panel 1
x0,y0=X1+30,Y1+H-80
ax.text(x0,y0,r"Solve $A\mathbf{x}=\mathbf{b}$ fast, where $A$ is SPD:",fontsize=14,**T)
ax.text(x0+10,y0-36,r"•  symmetric:  $A = A^{\top}$",fontsize=13.5,**T)
ax.text(x0+10,y0-66,r"•  positive definite:  $\mathbf{x}^{\top}\!A\,\mathbf{x} > 0$ for all $\mathbf{x}\neq\mathbf{0}$",fontsize=13.5,**T)
ax.text(x0,y0-104,"Where SPD matrices come from:",fontsize=12.5,color=NAVY,fontweight="bold",va="center")
ax.text(x0+10,y0-130,r"covariances $\Sigma$,  Gram matrices $X^{\top}X$,",fontsize=12.5,**T)
ax.text(x0+10,y0-154,r"kernel matrices $K+\sigma^2 I$,  convex Hessians,  PDEs",fontsize=12.5,**T)
# bar chart flops
bx,by=X1+500,Y1+60; bw=50; sc=100
for i,(lab,val,c) in enumerate([("LU",2/3,GREY),("Cholesky",1/3,ACC)]):
    ax.add_patch(Rectangle((bx+i*90,by),bw,val*sc*1.5,fc=c,ec="none"))
    ax.text(bx+i*90+bw/2,by+val*sc*1.5+14,[r"$\frac{2}{3}n^3$",r"$\frac{1}{3}n^3$"][i],ha="center",fontsize=14,color="#111827")
    ax.text(bx+i*90+bw/2,by-14,lab,ha="center",fontsize=11.5,color="#111827")
ax.text(bx+70,by+165,"cost (flops)",ha="center",fontsize=11.5,color=GREY)
ax.text(x0,Y1+38,"Half the work of LU · no pivoting · one factor to store\nfails exactly when A is not SPD  →  a cheap SPD test",fontsize=11,color=NAVY,va="center",linespacing=1.5)
# ---- panel 2: matrix shapes
cy=Y1+170; s=120
def sq(x,fc):
    ax.add_patch(Rectangle((x,cy-s/2),s,s,fc=fc,ec=NAVY,lw=2))
def tri(x,lower,fc):
    pts=[(x,cy+s/2),(x,cy-s/2),(x+s,cy-s/2)] if lower else [(x,cy+s/2),(x+s,cy+s/2),(x+s,cy-s/2)]
    ax.add_patch(Rectangle((x,cy-s/2),s,s,fc="white",ec=NAVY,lw=2))
    ax.add_patch(Polygon(pts,fc=fc,ec=NAVY,lw=1.5))
    ax.plot([x,x+s],[cy+s/2,cy-s/2],color=ACC,lw=3.5)  # diagonal
xa=X2+60; sq(xa,"#c9dbef"); ax.text(xa+s/2,cy,r"$A$",fontsize=30,ha="center",va="center",color=NAVY)
ax.text(xa+s+32,cy,"=",fontsize=30,ha="center",va="center",color=NAVY)
xl=xa+s+64; tri(xl,True,"#9cc0e6"); ax.text(xl+s*0.3,cy-s*0.22,r"$L$",fontsize=26,ha="center",va="center",color=NAVY)
xt=xl+s+30; tri(xt,False,"#9cc0e6"); ax.text(xt+s*0.7,cy+s*0.22,r"$L^{\top}$",fontsize=24,ha="center",va="center",color=NAVY)
ax.text(xa+s/2,cy-s/2-22,"symmetric, SPD",ha="center",fontsize=11,color=GREY)
ax.text(xl+s/2,cy-s/2-22,"lower triangular",ha="center",fontsize=11,color=GREY)
ax.text(xt+s/2,cy-s/2-22,"its transpose",ha="center",fontsize=11,color=GREY)
ax.text(xt+s+28,cy+38,"diagonal",fontsize=11.5,color=ACC,fontweight="bold")
ax.text(xt+s+28,cy+12,r"$\ell_{ii} > 0$",fontsize=15,color=ACC)
ax.text(xt+s+28,cy-26,"unique for\nevery SPD A",fontsize=11.5,color="#111827",linespacing=1.4,va="center")
ax.text(X2+W/2,Y1+42,r"Entry by entry:   $a_{ij}=\sum_{k\leq \min(i,j)}\ \ell_{ik}\,\ell_{jk}$   (row $i$ of $L$ · row $j$ of $L$)",fontsize=13,ha="center",color=NAVY)
# ---- panel 3 geometry
t=np.linspace(0,2*np.pi,300); A=np.array([[4.,2.4],[2.4,2.25]]); L=np.linalg.cholesky(A)
c1=(X1+130,Y2+150); r=62
ax.plot(c1[0]+r*np.cos(t),c1[1]+r*np.sin(t),color=NAVY,lw=3); ax.fill(c1[0]+r*np.cos(t),c1[1]+r*np.sin(t),color="#c9dbef")
rng=np.random.default_rng(3); Z=rng.standard_normal((2,500))
E=L@np.vstack([np.cos(t),np.sin(t)])*31; c2=(X1+420,Y2+150)
ax.scatter(c2[0]+(L@Z)[0]*31*0.55,c2[1]+(L@Z)[1]*31*0.55,s=3,color=GREY,alpha=.35,lw=0)
ax.plot(c2[0]+E[0],c2[1]+E[1],color=NAVY,lw=3)
ax.add_patch(FancyArrowPatch((c1[0]+r+25,c1[1]),(c2[0]-85,c2[1]),arrowstyle="-|>,head_width=7,head_length=12",color=ACC,lw=3.5))
ax.text((c1[0]+r+25+c2[0]-85)/2,c1[1]+24,r"$\mathbf{x}=L\mathbf{y}$",fontsize=17,ha="center",color=ACC)
ax.add_patch(FancyArrowPatch((c2[0]-85,c2[1]-40),(c1[0]+r+25,c1[1]-40),arrowstyle="-|>,head_width=5,head_length=10",color=GREEN,lw=2.2))
ax.text((c1[0]+r+25+c2[0]-85)/2,c1[1]-72,r"$\mathbf{y}=L^{-1}\mathbf{x}$"+"\n(whitening)",fontsize=12.5,ha="center",va="center",color=GREEN,linespacing=1.3)
ax.text(c1[0],Y2+H-80,"unit sphere",ha="center",fontsize=12.5,fontweight="bold",color=NAVY)
ax.text(c1[0],Y2+52,r"$\mathbf{y}^{\top}\mathbf{y}=1$",ha="center",fontsize=15,color="#111827")
ax.text(c2[0],Y2+H-80,"ellipsoid",ha="center",fontsize=12.5,fontweight="bold",color=NAVY)
ax.text(c2[0],Y2+52,r"$\mathbf{x}^{\top}A^{-1}\mathbf{x}=1$",ha="center",fontsize=15,color="#111827")
ax.text(X1+W-20,Y2+150,r"$\mathbf{y}\sim\mathcal{N}(\mathbf{0},I)$"+"\n"+r"$\Downarrow$"+"\n"+r"$L\mathbf{y}\sim\mathcal{N}(\mathbf{0},A)$",
        ha="right",va="center",fontsize=13.5,color="#111827",linespacing=1.6)
ax.text(X1+W-75,Y2+225,"sampling",ha="center",fontsize=11.5,color=GREY)
# ---- panel 4 example
x4=X2+28; y4=Y2+H-95
matrix(x4,y4-10,[[4,12,-16],[12,37,-43],[-16,-43,98]],"A")
steps=[r"$\ell_{11}=\sqrt{4}=2$",
       r"$\ell_{21}=12/2=6,\quad \ell_{31}=-16/2=-8$",
       r"$\ell_{22}=\sqrt{37-6^2}=1$",
       r"$\ell_{32}=(-43-(-8)(6))/1=5$",
       r"$\ell_{33}=\sqrt{98-(-8)^2-5^2}=\sqrt{9}=3$"]
for i,st in enumerate(steps):
    yy=Y2+H-78-i*34
    ax.add_patch(Circle((X2+300,yy),12,fc=NAVY,ec="none"))
    ax.text(X2+300,yy,str(i+1),color="white",fontsize=10.5,fontweight="bold",ha="center",va="center")
    ax.text(X2+322,yy,st,fontsize=13.5,va="center",color="#111827")
ax.add_patch(FancyBboxPatch((x4,Y2+20),250,108,boxstyle="round,pad=0,rounding_size=10",fc="white",ec=ACC,lw=2.5))
matrix(x4+30,Y2+74,[[2,0,0],[6,1,0],[-8,5,3]],"L",fs=14.5)
ax.text(X2+300,Y2+48,"Verify:  $LL^{\\top}=A$  ✓    pivots 4, 1, 9 > 0\n⇒  A is SPD,   $\\det A=(2\\cdot1\\cdot3)^2=36$",fontsize=12.5,va="center",color=NAVY,linespacing=1.55)
fig.savefig("fig/overview.png",dpi=150,facecolor=BG); print("done")
