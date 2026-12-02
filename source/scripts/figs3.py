import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"serif","mathtext.fontset":"cm","font.size":10,
                     "axes.spines.top":False,"axes.spines.right":False})
BLUE="#1f4e79"; ORANGE="#d9822b"; GREY="#8a8a8a"; GREEN="#2e7d32"; FILL="#dbe7f3"; RED="#b03a2e"
t=np.linspace(0,2*np.pi,400); C=np.vstack([np.cos(t),np.sin(t)])
A=np.array([[1.,1],[0,1]]); U,s,Vt=np.linalg.svd(A); V=Vt.T
def setup(a,lim=2.1,title=None):
    a.set_aspect("equal"); a.set_xlim(-lim,lim); a.set_ylim(-lim,lim)
    a.axhline(0,color="k",lw=.3); a.axvline(0,color="k",lw=.3); a.tick_params(labelsize=7)
    if title: a.set_title(title,fontsize=9.5)
def arr(a,v,c,lab=None,off=(0.08,0.08),lw=1.8):
    a.annotate("",xy=v,xytext=(0,0),arrowprops=dict(arrowstyle="-|>",color=c,lw=lw))
    if lab: a.text(v[0]+off[0],v[1]+off[1],lab,color=c,fontsize=9.5)

# ---------- Fig A: two Gram matrices, two ellipsoids
fig,ax=plt.subplots(1,4,figsize=(7.6,2.35))
Ein=V@np.diag(1/s)@C          # {x : x^T A^T A x = 1}
a=ax[0]; setup(a,title=r"input: $\mathbf{x}^{\top}\!A^{\top}\!A\,\mathbf{x}=1$")
a.fill(*Ein,color=FILL); a.plot(*Ein,color=BLUE,lw=1.8); a.plot(*C,color=GREY,lw=.8,ls="--")
arr(a,V[:,0]/s[0],ORANGE,r"$\mathbf{v}_1/\sigma_1$",(.1,.05)); arr(a,V[:,1]/s[1],GREEN,r"$\mathbf{v}_2/\sigma_2$",(-.3,.25))
a=ax[1]; setup(a,title=r"image under $A$: unit circle")
a.fill(*C,color=FILL); a.plot(*C,color=BLUE,lw=1.8)
arr(a,U[:,0],ORANGE,r"$\mathbf{u}_1$"); arr(a,U[:,1],GREEN,r"$\mathbf{u}_2$",(.05,-.3))
a=ax[2]; setup(a,title="unit circle")
a.fill(*C,color=FILL); a.plot(*C,color=BLUE,lw=1.8)
arr(a,V[:,0],ORANGE,r"$\mathbf{v}_1$"); arr(a,V[:,1],GREEN,r"$\mathbf{v}_2$",(.05,-.3))
Eout=A@C
a=ax[3]; setup(a,title=r"output: the $AA^{\top}$ ellipse")
a.fill(*Eout,color=FILL); a.plot(*Eout,color=BLUE,lw=1.8); a.plot(*C,color=GREY,lw=.8,ls="--")
arr(a,s[0]*U[:,0],ORANGE,r"$\sigma_1\mathbf{u}_1$",(-.2,.2)); arr(a,s[1]*U[:,1],GREEN,r"$\sigma_2\mathbf{u}_2$",(-.75,.12))
fig.text(.27,.02,r"$A^{\top}A$: precision form, input space",ha="center",fontsize=9.5,color=BLUE)
fig.text(.75,.02,r"$AA^{\top}$: covariance form, output space",ha="center",fontsize=9.5,color=BLUE)
fig.add_artist(plt.Line2D([.503,.503],[.1,.92],color=GREY,lw=.8,ls=":"))
fig.tight_layout(rect=(0,.07,1,1)); fig.savefig("fig/gram_two_ellipses.pdf"); plt.close()

# ---------- Fig B
fig,ax=plt.subplots(1,3,figsize=(7.4,3.0))
a=ax[0]; setup(a,2.0,"shear: eigen vs. singular")
a.plot(*C,color=GREY,lw=.8,ls="--"); a.fill(*(A@C),color=FILL); a.plot(*(A@C),color=BLUE,lw=1.6)
a.plot([-2,2],[0,0],color=RED,lw=2.4,alpha=.85)
a.text(-1.95,-1.85,"red: the only eigendirection\n"+r"($\lambda_1=\lambda_2=1$)",color=RED,fontsize=8)
arr(a,s[0]*U[:,0],ORANGE); arr(a,s[1]*U[:,1],GREEN)
a.text(.2,1.55,r"$\sigma_1=1.618$",color=ORANGE,fontsize=9); a.text(-1.95,1.55,r"$\sigma_2=0.618$",color=GREEN,fontsize=9)
a=ax[1]; a.set_aspect("equal"); a.set_xlim(-1.3,1.9); a.set_ylim(-1.6,1.6); a.axhline(0,color="k",lw=.3); a.axvline(0,color="k",lw=.3); a.tick_params(labelsize=7)
a.set_title("Gram = lengths and angles",fontsize=9.5)
arr(a,A[:,0],BLUE,r"$\mathbf{a}_1$",(.0,-.28),lw=2.2); arr(a,A[:,1],ORANGE,r"$\mathbf{a}_2$",(.05,.05),lw=2.2)
th=np.linspace(0,np.pi/4,30); a.plot(.45*np.cos(th),.45*np.sin(th),color=GREY,lw=1); a.text(.5,.12,r"$45^\circ$",fontsize=8.5,color=GREY)
a.text(-1.25,-.62,r"$G_{ij}=\mathbf{a}_i^{\top}\mathbf{a}_j$",fontsize=10)
a.text(-1.25,-.98,r"$G_{11}=1,\ G_{12}=1,\ G_{22}=2$",fontsize=9)
a.text(-1.25,-1.38,r"$\cos\angle(\mathbf{a}_1,\mathbf{a}_2)=1/\sqrt{2}$",fontsize=9)
B=np.array([[1.,2],[0.5,1]]); a=ax[2]; setup(a,2.6,"rank 1: PSD, not PD")
a.plot(*C,color=GREY,lw=.8,ls="--"); a.plot(*(B@C),color=BLUE,lw=3.2)
n=np.array([2.,-1])/np.sqrt(5); a.plot([-2.4*n[0],2.4*n[0]],[-2.4*n[1],2.4*n[1]],color=RED,lw=1.6,ls="--")
a.text(-2.5,-2.4,r"red: $\ker A=\ker A^{\top}\!A$",color=RED,fontsize=8.5)
a.text(-2.5,2.0,"blue: circle → segment",color=BLUE,fontsize=8.5)
fig.tight_layout(); fig.savefig("fig/gram_views.pdf"); plt.close()
print("ok")
