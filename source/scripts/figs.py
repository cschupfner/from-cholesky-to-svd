import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"serif","mathtext.fontset":"cm","font.size":10,
                     "axes.spines.top":False,"axes.spines.right":False})
BLUE="#1f4e79"; ORANGE="#d9822b"; GREY="#8a8a8a"; GREEN="#2e7d32"
rng=np.random.default_rng(0)
t=np.linspace(0,2*np.pi,400); circ=np.vstack([np.cos(t),np.sin(t)])

# ---- Fig 1: Cholesky geometry
A=np.array([[4.,2.4],[2.4,2.25]]); L=np.linalg.cholesky(A)
Y=rng.standard_normal((2,1500)); X=L@Y
fig,ax=plt.subplots(1,2,figsize=(7.2,3.3))
for a,(P,pts,title) in zip(ax,[(circ,Y,r"$\mathbf{y}\sim\mathcal{N}(\mathbf{0},I)$,  $\mathbf{y}^\top\mathbf{y}=1$"),
                               (L@circ,X,r"$\mathbf{x}=L\mathbf{y}\sim\mathcal{N}(\mathbf{0},A)$,  $\mathbf{x}^\top A^{-1}\mathbf{x}=1$")]):
    a.scatter(*pts,s=3,alpha=.18,color=GREY,lw=0)
    a.plot(*P,color=BLUE,lw=2)
    a.set_aspect("equal"); a.set_xlim(-5,5); a.set_ylim(-4,4); a.set_title(title,fontsize=10)
    a.axhline(0,color="k",lw=.4); a.axvline(0,color="k",lw=.4)
for e,c,lab in [(np.array([1,0]),ORANGE,r"$\mathbf{e}_1$"),(np.array([0,1]),GREEN,r"$\mathbf{e}_2$")]:
    ax[0].annotate("",xy=e,xytext=(0,0),arrowprops=dict(arrowstyle="-|>",color=c,lw=2))
    ax[0].text(*(e*1.25+[.05,.05]),lab,color=c)
    Le=L@e
    ax[1].annotate("",xy=Le,xytext=(0,0),arrowprops=dict(arrowstyle="-|>",color=c,lw=2))
    ax[1].text(*(Le+([.15,.1] if Le[1]<1.2 else [-1.1,.25])),lab.replace("$\\mathbf","$L\\mathbf"),color=c)
fig.text(.5,.5,r"$\longrightarrow$"+"\n"+r"$L$",ha="center",va="center",fontsize=16)
fig.tight_layout(w_pad=4); fig.savefig("fig/chol_geometry.pdf"); plt.close()

# ---- Fig SVD geometry: A=[[3,0],[4,5]]
A=np.array([[3.,0],[4,5]])
Vt=np.array([[1,1],[1,-1]])/np.sqrt(2); U=np.array([[1,3],[3,-1]])/np.sqrt(10); s=np.array([np.sqrt(45),np.sqrt(5)])
assert np.allclose(U@np.diag(s)@Vt,A)
stages=[(np.eye(2),r"unit circle"),(Vt,r"after $V^\top$ (rotate/reflect)"),
        (np.diag(s)@Vt,r"after $\Sigma$ (scale axes)"),(U@np.diag(s)@Vt,r"after $U$: $A\mathbf{x}$")]
fig,ax=plt.subplots(1,4,figsize=(7.6,2.3))
v1,v2=Vt[0],Vt[1]
for a,(M,title) in zip(ax,stages):
    P=M@circ; a.plot(*P,color=BLUE,lw=1.8); a.fill(*P,color=BLUE,alpha=.07)
    for v,c in [(v1,ORANGE),(v2,GREEN)]:
        w=M@v; a.annotate("",xy=w,xytext=(0,0),arrowprops=dict(arrowstyle="-|>",color=c,lw=1.8))
    lim=7.5 if a is not ax[0] and a is not ax[1] else 1.6
    a.set_xlim(-lim,lim); a.set_ylim(-lim,lim); a.set_aspect("equal"); a.set_title(title,fontsize=9)
    a.axhline(0,color="k",lw=.3); a.axvline(0,color="k",lw=.3); a.tick_params(labelsize=7)
ax[0].text(.75,.8,r"$\mathbf{v}_1$",color=ORANGE); ax[0].text(.75,-.95,r"$\mathbf{v}_2$",color=GREEN)
ax[3].text(2.4,6.0,r"$\sigma_1\mathbf{u}_1$",color=ORANGE); ax[3].text(1.8,-2.2,r"$\sigma_2\mathbf{u}_2$",color=GREEN)
fig.tight_layout(); fig.savefig("fig/svd_geometry.pdf"); plt.close()

# ---- Fig low rank: synthetic image
n=200; x=np.linspace(-1,1,n); Xg,Yg=np.meshgrid(x,x)
img=(np.exp(-((Xg-.3)**2+(Yg+.2)**2)*8)+.6*((np.abs(Xg+.45)<.25)&(np.abs(Yg-.4)<.3))
     +.5*(np.hypot(Xg+.2,Yg+.45)<.22)+.25*np.sin(6*Xg)*np.cos(4*Yg)+.4*((Yg-Xg>.55)&(Yg-Xg<.65)))
U,s,Vt=np.linalg.svd(img)
fig=plt.figure(figsize=(7.4,2.35)); gs=fig.add_gridspec(1,5,width_ratios=[1,1,1,1,1.5])
for i,k in enumerate([1,5,20,None]):
    a=fig.add_subplot(gs[i]); M=img if k is None else (U[:,:k]*s[:k])@Vt[:k]
    a.imshow(M,cmap="cividis"); a.set_xticks([]); a.set_yticks([])
    for sp in a.spines.values(): sp.set_visible(True)
    if k is None: a.set_title("original (rank %d)"%np.linalg.matrix_rank(img),fontsize=9)
    else:
        err=np.linalg.norm(img-M)/np.linalg.norm(img)
        a.set_title(f"rank {k}\nrel. error {err:.1%}",fontsize=9)
a=fig.add_subplot(gs[4]); a.semilogy(np.arange(1,61),s[:60],"o",ms=2.5,color=BLUE)
a.set_xlabel(r"index $i$",fontsize=9); a.set_title(r"singular values $\sigma_i$",fontsize=9); a.tick_params(labelsize=7)
fig.tight_layout(); fig.savefig("fig/lowrank.pdf"); plt.close()
print("ok", s[:3])
