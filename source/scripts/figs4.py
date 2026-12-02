import numpy as np, matplotlib, scipy.linalg as sla
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys; sys.path.insert(0,"../code")
from large_scale import cg, pivoted_cholesky, woodbury_precond
plt.rcParams.update({"font.family":"serif","mathtext.fontset":"cm","font.size":10,
                     "axes.spines.top":False,"axes.spines.right":False})
BLUE="#1f4e79"; ORANGE="#d9822b"; GREY="#8a8a8a"; GREEN="#2e7d32"; RED="#b03a2e"; LIGHT="#9cc0e6"

# --- Fig: steepest descent vs CG on ellipse contours
th=np.deg2rad(30); Q=np.array([[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]])
A=Q@np.diag([1.,12.])@Q.T; b=np.array([0.,0.]); x0=Q@np.array([-2.6,0.32])
def sd(x,n):
    P=[x.copy()]
    for _ in range(n):
        r=-(A@x); a=(r@r)/(r@A@r); x=x+a*r; P.append(x.copy())
    return np.array(P)
def cgpath(x):
    P=[x.copy()]; r=-(A@x); p=r.copy()
    for _ in range(2):
        a=(r@r)/(p@A@p); x=x+a*p; P.append(x.copy()); rn=r-a*(A@p); p=rn+(rn@rn)/(r@r)*p; r=rn
    return np.array(P)
g=np.linspace(-3,3,300); Xg,Yg=np.meshgrid(g,g); F=0.5*(A[0,0]*Xg**2+2*A[0,1]*Xg*Yg+A[1,1]*Yg**2)
fig,ax=plt.subplots(1,2,figsize=(7.2,3.3))
for a,(P,c,t) in zip(ax,[(sd(x0,14),RED,"steepest descent: zig-zag"),(cgpath(x0),GREEN,"conjugate gradients: 2 steps in 2-D")]):
    a.contour(Xg,Yg,F,levels=np.geomspace(.05,40,12),colors=[GREY],linewidths=.7)
    a.plot(*P.T,"o-",color=c,ms=3.5,lw=1.6); a.plot(0,0,"k*",ms=9)
    a.set_aspect("equal"); a.set_xlim(-3,3); a.set_ylim(-2.2,2.2); a.set_title(t,fontsize=10); a.tick_params(labelsize=7)
fig.tight_layout(); fig.savefig("fig/cg_vs_sd.pdf"); plt.close()

# --- kernel problem
rng=np.random.default_rng(0); X=np.sort(rng.uniform(0,10,2000))
K=np.exp(-0.5*(X[:,None]-X[None,:])**2/0.5**2); s2=1e-2; An=K+s2*np.eye(len(X)); bb=rng.standard_normal(len(X))
res={}
_,res["none"]=cg(lambda v:An@v,bb,tol=1e-10,maxiter=400)
for k in (5,20,50):
    L,_=pivoted_cholesky(K,k); _,res[k]=cg(lambda v:An@v,bb,tol=1e-10,precond=woodbury_precond(L,s2))
kap=np.linalg.cond(An); it=np.arange(0,160)
bound=2*((np.sqrt(kap)-1)/(np.sqrt(kap)+1))**it*np.sqrt(kap)   # residual-norm version (loose)
fig,ax=plt.subplots(1,2,figsize=(7.4,3.0))
a=ax[0]
for key,c in [("none",GREY),(5,LIGHT),(20,BLUE),(50,ORANGE)]:
    h=res[key]; a.semilogy(h/h[0],color=c,lw=2,label="no preconditioner" if key=="none" else f"pivoted Cholesky, $k={key}$")
a.set_xlabel("CG iteration"); a.set_ylabel("relative residual"); a.legend(fontsize=7.5,frameon=False,loc="upper right"); a.set_xlim(0,150); a.set_ylim(1e-11,2)
a.set_title(r"$(K+\sigma^2 I)\mathbf{x}=\mathbf{b}$,  $n=2000$,  $\kappa\approx2.5\cdot10^4$",fontsize=9.5)
a=ax[1]; lam=np.sort(np.linalg.eigvalsh(K))[::-1]; ks=np.arange(1,81)
opt=[lam[k:].sum() for k in ks]; pc=[]
for k in ks:
    L,_=pivoted_cholesky(K,k); pc.append(np.trace(K)-np.sum(L**2))
a.semilogy(ks,np.maximum(pc,1e-14),color=ORANGE,lw=2,label="pivoted Cholesky")
a.semilogy(ks,np.maximum(opt,1e-14),color=BLUE,lw=2,ls="--",label="best possible (eigen)")
a.set_xlabel("rank $k$"); a.set_ylabel(r"trace error $\mathrm{tr}(K-K_k)$"); a.legend(fontsize=8,frameon=False)
a.set_title("low-rank approximation of $K$",fontsize=9.5)
fig.tight_layout(); fig.savefig("fig/cg_kernel.pdf"); plt.close()
print({k:len(v)-1 for k,v in res.items()}, "kappa",kap)

# --- Fig: sparse fill-in (arrowhead)
n=12; Aw=np.eye(n)*n; Aw[0,:]=1; Aw[:,0]=1; Aw[0,0]=n
P=np.arange(n)[::-1]; Ar=Aw[np.ix_(P,P)]
fig,ax=plt.subplots(1,4,figsize=(7.4,2.1))
for a,M,t in zip(ax,[Aw,np.linalg.cholesky(Aw),Ar,np.linalg.cholesky(Ar)],
                 [r"$A$ (arrow first)",r"$L$: complete fill-in",r"$PAP^{\top}$ (arrow last)",r"$L$: no fill-in"]):
    a.spy(np.abs(M)>1e-12,markersize=4.2,color=BLUE); a.set_xticks([]); a.set_yticks([]); a.set_title(t,fontsize=9)
fig.tight_layout(); fig.savefig("fig/fillin.pdf"); plt.close()
print("nnz",(np.abs(np.linalg.cholesky(Aw))>1e-12).sum(),(np.abs(np.linalg.cholesky(Ar))>1e-12).sum())
