import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from mpl_toolkits.mplot3d import proj3d
from scipy.stats import ortho_group
plt.rcParams.update({"font.family":"serif","mathtext.fontset":"cm","font.size":9})
BLUE="#1f4e79"; ORANGE="#d9822b"; GREEN="#2e7d32"; GREY="#8a8a8a"; RED="#b03a2e"
fig=plt.figure(figsize=(9.2,3.5))

# (a) block structure of U
ax=fig.add_axes([0.0,0.08,0.27,0.80]); ax.set_xlim(0,10); ax.set_ylim(0,10); ax.axis("off")
n=6  # V occupies the first 6 of 10 coordinates
blocks=[(0,10-n,n,n,"$T$","kept:\nthe shadow",BLUE,.22),(n,10-n,10-n,n,"$B$","flows into $V$",GREY,.10),
        (0,0,n,10-n,"$C$","leaks out of $V$",RED,.18),(n,0,10-n,10-n,"$D$","",GREY,.10)]
for x0,y0,w,h,lab,sub,col,a in blocks:
    ax.add_patch(Rectangle((x0,y0),w,h,facecolor=col,alpha=a,edgecolor="k",lw=.8))
    ax.text(x0+w/2,y0+h/2+(0.5 if sub else 0),lab,ha="center",va="center",fontsize=15,color=col if col!=GREY else "k")
    if sub: ax.text(x0+w/2,y0+h/2-0.9,sub,ha="center",va="center",fontsize=7.5)
ax.text(n/2,10.35,"$n$ (inside $V$)",ha="center",fontsize=8); ax.text(n+(10-n)/2,10.35,"$N-n$",ha="center",fontsize=8)
ax.text(-0.35,10-n/2,"$n$",ha="right",va="center",fontsize=8); ax.text(-0.35,(10-n)/2,"$N-n$",ha="right",va="center",fontsize=8)
ax.text(5,-0.9,r"$U$ orthogonal ($N\times N$),  $T=$ its $n\times n$ corner",ha="center",fontsize=8.5)
ax.set_title("(a) the rotation $U$ in block form",fontsize=9.5,pad=14)

# (b) rotate, then project back: Tx stays, Cx leaks
ax=fig.add_axes([0.27,0.02,0.37,0.92],projection="3d")
g=np.linspace(-1.2,1.2,2); X,Y=np.meshgrid(g,g); ax.plot_surface(X,Y,0*X,color=BLUE,alpha=.08,edgecolor="none")
th=np.radians(65); R=np.array([[1,0,0],[0,np.cos(th),-np.sin(th)],[0,np.sin(th),np.cos(th)]])
x=np.array([0.55,0.85,0]); Ux=R@x; Tx=np.array([Ux[0],Ux[1],0])
def arr(a,b,col,lw=2,ls="-"):
    ax.plot([a[0],b[0]],[a[1],b[1]],[a[2],b[2]],color=col,lw=lw,ls=ls)
    ax.scatter(*b,color=col,s=14)
arr([0,0,0],x,BLUE); arr([0,0,0],Ux,GREY); arr([0,0,0],Tx,ORANGE); arr(Tx,Ux,RED,1.6,"--")
t=np.linspace(0,2*np.pi,200); ax.plot(np.cos(t),np.sin(t),0*t,color=GREY,lw=.5,ls=":")
ax.text(*(x+[0.05,0.05,0.0]),r"$\mathbf{x}\in V$",color=BLUE,fontsize=9)
ax.text(*(Ux+[0.05,0,0.05]),r"$U\mathbf{x}$",color="k",fontsize=9)
ax.text(*(Tx+[-0.2,-0.75,0.0]),r"$T\mathbf{x}$ (shadow)",color=ORANGE,fontsize=9)
ax.text(*((Tx+Ux)/2+[0.06,0,0]),r"$C\mathbf{x}$ (leak)",color=RED,fontsize=9)
ax.text(1.0,-1.25,0,"$V$",color=BLUE,fontsize=11)
ax.set_xlim(-1.1,1.1); ax.set_ylim(-1.1,1.1); ax.set_zlim(-0.2,1.0); ax.view_init(18,-60)
for a in (ax.xaxis,ax.yaxis,ax.zaxis): a.set_ticklabels([]); a.pane.fill=False; a.pane.set_edgecolor("#eeeeee")
ax.set_title(r"(b) rotate, then project: $\|T\mathbf{x}\|^2+\|C\mathbf{x}\|^2=\|\mathbf{x}\|^2$",fontsize=9.5,pad=0)

# (c) eigenvalues of T: on the circle = stays in V, inside = leaks
ax=fig.add_axes([0.71,0.12,0.29,0.74])
tt=np.linspace(0,2*np.pi,300); ax.plot(np.cos(tt),np.sin(tt),color=GREY,lw=.8,ls="--")
rng=np.random.default_rng(7)
for k in range(40):
    U=ortho_group.rvs(7,random_state=rng); ev=np.linalg.eigvals(U[:4,:4])
    ax.scatter(ev.real,ev.imag,s=5,color=GREY,alpha=.45,label="random $U$ ($n=4$, $N=7$)" if k==0 else None)
# structured example: one rotation plane inside V, one meeting V in a line
def rot(a): return np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
U=np.eye(5); U[:2,:2]=rot(0.9); U[2:4,2:4]=rot(2.3)    # V = first 3 coordinates
ev=np.linalg.eigvals(U[:3,:3])
on=ev[np.isclose(abs(ev),1)]; ins=ev[~np.isclose(abs(ev),1)]
ax.scatter(on.real,on.imag,s=45,color=BLUE,zorder=3,label=r"plane inside $V$: $e^{\pm i\theta}$")
ax.scatter(ins.real,ins.imag,s=45,color=RED,marker="s",zorder=3,label=r"plane meets $V$ in a line: $\cos\theta$")
ax.annotate("a flip:\n$\\cos 2.3<0$",(ins.real[0],0),(-1.0,-0.62),fontsize=7.5,arrowprops=dict(arrowstyle="->",lw=.6))
ax.axhline(0,color=GREY,lw=.4); ax.axvline(0,color=GREY,lw=.4)
ax.set_aspect("equal"); ax.set_xlim(-1.15,1.15); ax.set_ylim(-1.15,1.15); ax.set_xlabel("Re"); ax.set_ylabel("Im")
ax.legend(fontsize=6.5,loc="upper center",bbox_to_anchor=(0.5,-0.18),frameon=False,ncol=1)
ax.set_title("(c) eigenvalues of the shadow $T$",fontsize=9.5)
fig.savefig("fig/shadow_blocks.pdf",bbox_inches="tight")
