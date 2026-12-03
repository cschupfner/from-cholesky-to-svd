import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as Rot
plt.rcParams.update({"font.family":"serif","mathtext.fontset":"cm","font.size":9})
BLUE="#1f4e79"; ORANGE="#d9822b"; GREEN="#2e7d32"; GREY="#8a8a8a"; RED="#b03a2e"
t=np.linspace(0,2*np.pi,300); C=np.vstack([np.cos(t),np.sin(t),0*t])
fig=plt.figure(figsize=(8.6,7.2))

def style3d(ax,title):
    ax.set_title(title,fontsize=9.5,pad=0)
    for a in (ax.xaxis,ax.yaxis,ax.zaxis):
        a.set_ticklabels([]); a.pane.fill=False; a.pane.set_edgecolor("#dddddd")
    ax.set_xlabel("$x_1$",labelpad=-12); ax.set_ylabel("$x_2$",labelpad=-12); ax.set_zlabel("$x_3$",labelpad=-12)

# (a) orthogonal shadow of a tilted circle: shrink by cos(theta)
th=np.radians(55)
ax=fig.add_subplot(2,2,1,projection="3d")
Rt=Rot.from_rotvec([th,0,0]).as_matrix(); T=Rt@C
ax.plot(*T,color=BLUE,lw=1.8,label="tilted circle")
ax.plot(T[0],T[1],0*t-0.0,color=ORANGE,lw=1.8,label=r"shadow: semi-axes $1,\ \cos\theta$")
for k in range(0,300,25): ax.plot([T[0,k]]*2,[T[1,k]]*2,[T[2,k],0],color=GREY,lw=.5,ls=":")
ax.plot(C[0],C[1],0*t,color=GREY,lw=.6,ls="--")
ax.set_xlim(-1.2,1.2);ax.set_ylim(-1.2,1.2);ax.set_zlim(-1,1); ax.view_init(22,-58)
style3d(ax,"(a) light straight down: the shadow shrinks"); ax.legend(fontsize=7,loc="upper left",frameon=False)

# (b) oblique cut of the cylinder of light rays: stretch by 1/cos(theta)
ax=fig.add_subplot(2,2,2,projection="3d")
z=np.linspace(-1.3,1.3,2)
for k in range(0,300,20): ax.plot([C[0,k]]*2,[C[1,k]]*2,z,color=GREY,lw=.5)
ax.plot(C[0],C[1],0*t,color=BLUE,lw=1.8,label="circle")
E=np.vstack([C[0],C[1],np.tan(th)*C[1]])
ax.plot(*E,color=ORANGE,lw=1.8,label=r"oblique cut: semi-axes $1,\ 1/\cos\theta$")
ax.set_xlim(-1.2,1.2);ax.set_ylim(-1.2,1.2);ax.set_zlim(-1.5,1.5); ax.view_init(18,-58)
style3d(ax,"(b) slanted plane through parallel rays: it stretches"); ax.legend(fontsize=7,loc="upper left",frameon=False)

# (c) Apollonius: one cone (side view), three cuts, and the curves they give
ax=fig.add_subplot(2,2,3)
ax.set_title("(c) light from a point: Apollonius' three sections",fontsize=9.5)
L=2.0
ax.fill([-L,0,L],[L,0,L],color=GREY,alpha=.10); ax.fill([-L,0,L],[-L,0,-L],color=GREY,alpha=.10)
ax.plot([-L,L],[-L,L],color=GREY,lw=1); ax.plot([-L,L],[L,-L],color=GREY,lw=1)
ax.plot(0,0,"o",color="k",ms=3); ax.text(-0.12,0.0,"apex\n(light)",fontsize=7,va="center",ha="right")
def seg(xx,yy,col):
    ax.plot(xx,yy,color=col,lw=.7,alpha=.45)
    inside=np.abs(yy)>=np.abs(xx)-1e-9
    ax.plot(np.where(inside,xx,np.nan),np.where(inside,yy,np.nan),color=col,lw=2.2)
x=np.linspace(-2,2,2001)
seg(x,0.4*x+1.2,BLUE); seg(x,1.0*x-0.7,GREEN); seg(0.28*x-0.25,x,RED)
ax.text(-1.95,0.55,"ellipse",color=BLUE,fontsize=8); ax.text(0.55,-0.45,"parabola",color=GREEN,fontsize=8,rotation=45)
ax.text(-0.15,-1.95,"hyperbola",color=RED,fontsize=8,ha="right")
ax.set_xlim(-2.1,3.6); ax.set_ylim(-2.1,2.1); ax.set_aspect("equal"); ax.axis("off")
ax.text(-2.05,-2.35,"side view: cutting planes seen edge-on",fontsize=7,color=GREY)
ins=ax.inset_axes([0.70,0.58,0.32,0.40]); u=np.linspace(-1.6,1.6,200)
ins.plot(np.cos(t)*0.9,np.sin(t)*0.55,color=BLUE); ins.plot(u,u**2/2.5-0.4,color=GREEN)
v=np.linspace(-1.2,1.2,200); ins.plot(np.cosh(v)*0.5,np.sinh(v),color=RED); ins.plot(-np.cosh(v)*0.5,np.sinh(v),color=RED)
ins.set_xlim(-1.7,1.7); ins.set_ylim(-1.6,1.6); ins.set_aspect("equal"); ins.set_xticks([]); ins.set_yticks([])

ax.text(2.15,-0.45,"élleipsis: falls short\nparabolé: matches\nhyperbolé: exceeds",fontsize=7.5,va="top")

# (d) eigenvalues of a compressed 3D rotation as the axis tilts
ax=fig.add_subplot(2,2,4)
ax.plot(np.cos(t),np.sin(t),color=GREY,lw=.6,ls="--")
th1=1.0; als=np.linspace(0,90,91); ev=[]
for a in als:
    al=np.radians(a); n=np.array([np.sin(al),0,np.cos(al)])
    B=Rot.from_rotvec(th1*n).as_matrix()[:2,:2]; ev.append(np.linalg.eigvals(B))
ev=np.array(ev)
sc=ax.scatter(ev[:,0].real,ev[:,0].imag,c=als,cmap="viridis",s=10); ax.scatter(ev[:,1].real,ev[:,1].imag,c=als,cmap="viridis",s=10)
ax.annotate(r"axis $=x_3$: rotation, $e^{\pm i\theta}$",(np.cos(th1),np.sin(th1)),(-1.05,0.45),fontsize=7.5,arrowprops=dict(arrowstyle="->",lw=.6))
ax.annotate(r"axis in the plane: real, $1$ and $\cos\theta$",(np.cos(th1),0),(-0.95,-0.35),fontsize=7.5,arrowprops=dict(arrowstyle="->",lw=.6))
ax.plot([1],[0],"o",color=RED,ms=3)
cb=fig.colorbar(sc,ax=ax,fraction=.04,pad=.02); cb.set_label(r"tilt of the axis from $x_3$ (degrees)",fontsize=7.5)
ax.axhline(0,color=GREY,lw=.5); ax.axvline(0,color=GREY,lw=.5)
ax.set_aspect("equal"); ax.set_xlim(-1.1,1.15); ax.set_ylim(-1.1,1.1)
ax.set_title(r"(d) eigenvalues of the $2\times2$ shadow of a 3D rotation ($\theta=1$)",fontsize=9.5)
ax.set_xlabel("Re"); ax.set_ylabel("Im")
fig.tight_layout(); fig.savefig("fig/shadows_sections.pdf",bbox_inches="tight")
