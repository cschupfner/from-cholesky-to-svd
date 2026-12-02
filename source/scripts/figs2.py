import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.linalg import expm, cholesky
exec(open("../code/spd_riemann.py").read().split("S1 = np.diag")[0])
plt.rcParams.update({"font.family":"serif","mathtext.fontset":"cm","font.size":10,
                     "axes.spines.top":False,"axes.spines.right":False})
BLUE="#1f4e79"; ORANGE="#d9822b"; GREY="#8a8a8a"; GREEN="#2e7d32"; RED="#b03a2e"
t=np.linspace(0,2*np.pi,500); C=np.vstack([np.cos(t),np.sin(t)])
def ell(S,r=1.0): return np.linalg.cholesky(S)@C*r
def setup(a,lim):
    a.set_aspect("equal"); a.set_xlim(-lim,lim); a.set_ylim(-lim,lim)
    a.axhline(0,color="k",lw=.3); a.axvline(0,color="k",lw=.3); a.tick_params(labelsize=7)

# ---- Fig: covariance vs precision addition
th=np.pi/6; Q=np.array([[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]])
S1=Q@np.diag([6.,0.6])@Q.T; S2=np.diag([0.8,3.0])
A1,A2=np.linalg.inv(S1),np.linalg.inv(S2)
fig,ax=plt.subplots(1,2,figsize=(7.2,3.4))
a=ax[0]; setup(a,3.6)
a.plot(*ell(S1),color=BLUE,lw=1.6,label=r"$\Sigma_1$"); a.plot(*ell(S2),color=GREEN,lw=1.6,label=r"$\Sigma_2$")
a.plot(*ell(S1+S2),color=ORANGE,lw=2.2,label=r"$\Sigma_1+\Sigma_2$")
a.set_title("covariances add: $\\mathbf{x}_1+\\mathbf{x}_2$\n(independent sum, sum of kernels)",fontsize=9.5)
a.legend(fontsize=8,loc="lower right",frameon=False)
a=ax[1]; setup(a,3.6)
g=np.linspace(-3.6,3.6,500); Xg,Yg=np.meshgrid(g,g); P=np.stack([Xg,Yg])
q=lambda A: np.einsum("i...,ij,j...->...",P,A,P)
inter=(q(A1)<=1)&(q(A2)<=1)
a.contourf(Xg,Yg,inter.astype(float),levels=[.5,1.5],colors=["#d9e6f2"])
a.plot(*ell(S1),color=BLUE,lw=1.6,label=r"$E_1$"); a.plot(*ell(S2),color=GREEN,lw=1.6,label=r"$E_2$")
Ssum=np.linalg.inv(A1+A2)
a.plot(*ell(Ssum),color=ORANGE,lw=2.2,label=r"$\mathbf{y}^\top(A_1{+}A_2)\mathbf{y}\leq1$")
a.plot(*ell(Ssum,np.sqrt(2)),color=ORANGE,lw=1.4,ls="--",label=r"$\mathbf{y}^\top(A_1{+}A_2)\mathbf{y}\leq2$")
a.set_title("precisions add: inside the intersection\n(Bayesian update, combining evidence)",fontsize=9.5)
a.legend(fontsize=7.2,loc="lower right",frameon=False)
fig.tight_layout(); fig.savefig("fig/cov_prec.pdf"); plt.close()

# ---- Fig: Bayesian update 2D
S0=np.array([[2.,1],[1,2]]); m0=np.zeros(2); Sp=np.array([[2,1],[1,5]])/3; mp=np.array([2.,1])
fig,a=plt.subplots(figsize=(3.6,3.3)); setup(a,4.2)
for r,al in [(1,1),(2,.45)]:
    a.plot(*(ell(S0,r)+m0[:,None]),color=GREY,lw=1.5,alpha=al)
    a.plot(*(ell(Sp,r)+mp[:,None]),color=BLUE,lw=1.8,alpha=al)
a.axvspan(3-1,3+1,color=ORANGE,alpha=.12); a.axvline(3,color=ORANGE,lw=1.5)
a.plot(*m0,"o",color=GREY,ms=4); a.plot(*mp,"o",color=BLUE,ms=4)
a.annotate("",xy=mp,xytext=m0,arrowprops=dict(arrowstyle="-|>",color=BLUE,lw=1.2))
a.text(-3.9,3.6,"prior",color=GREY,fontsize=9); a.text(-3.9,3.1,"posterior",color=BLUE,fontsize=9)
a.text(3.1,-3.9,r"$y=x_1+\varepsilon=3$",color=ORANGE,fontsize=9)
a.set_xlabel("$x_1$"); a.set_ylabel("$x_2$")
fig.tight_layout(); fig.savefig("fig/bayes.pdf"); plt.close()

# ---- Fig: PCA & ridge
rng=np.random.default_rng(4)
th=np.deg2rad(30); Q=np.array([[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]])
X=rng.standard_normal((200,2))*np.array([2.0,0.6])@Q.T; X-=X.mean(0)
U,s,Vt=np.linalg.svd(X,full_matrices=False)
beta_true=np.array([1.,1.5]); y=X@beta_true+0.7*rng.standard_normal(200)
fig,ax=plt.subplots(1,2,figsize=(7.2,3.4))
a=ax[0]; setup(a,5.5)
a.scatter(*X.T,s=5,color=GREY,alpha=.5,lw=0)
Sx=X.T@X/len(X); a.plot(*ell(Sx,2),color=BLUE,lw=1.8)
v1=Vt[0]; proj=np.outer(X@v1,v1)
for p,q_ in list(zip(X,proj))[:40]: a.plot([p[0],q_[0]],[p[1],q_[1]],color=ORANGE,lw=.8,alpha=.8)
a.plot([-5*v1[0],5*v1[0]],[-5*v1[1],5*v1[1]],color=ORANGE,lw=1.6)
sd=s/np.sqrt(len(X))
for i,c in [(0,ORANGE),(1,GREEN)]:
    a.annotate("",xy=2*sd[i]*Vt[i]*(1 if Vt[i][0]>0 else -1),xytext=(0,0),arrowprops=dict(arrowstyle="-|>",color=c,lw=2))
a.text(1.2,3.6,r"$\sigma_1\mathbf{v}_1$: PC 1",color=ORANGE,fontsize=9)
w=2*sd[1]*Vt[1]*(1 if Vt[1][0]>0 else -1); a.text(w[0]+.2,w[1]-.5,r"$\sigma_2\mathbf{v}_2$",color=GREEN,fontsize=9)
a.set_title("PCA: project onto the long axis",fontsize=9.5)
a=ax[1]
b_ols=np.linalg.lstsq(X,y,rcond=None)[0]
g1=np.linspace(-1,2.8,300); g2=np.linspace(-1.4,3.4,300); B1,B2=np.meshgrid(g1,g2)
Bs=np.stack([B1,B2],-1); res=((Bs@X.T)-y)**2
loss=res.sum(-1)
a.contour(B1,B2,loss,levels=np.min(loss)+np.array([20,80,200,450,800]),colors=[GREY],linewidths=.8)
lams=np.logspace(-1,4.5,200)
path=np.array([Vt.T@((s/(s**2+l))*(U.T@y)) for l in lams])
a.plot(*path.T,color=BLUE,lw=2); a.plot(*b_ols,"o",color=BLUE,ms=5); a.plot(0,0,"ko",ms=3)
for l in [30,300]:
    b=Vt.T@((s/(s**2+l))*(U.T@y)); a.plot(*b,"o",color=ORANGE,ms=4); a.text(b[0]+.08,b[1]-.05,fr"$\lambda={l}$",fontsize=8,color=ORANGE)
a.text(b_ols[0]+.08,b_ols[1]+.08,"OLS",fontsize=9,color=BLUE)
a.annotate("",xy=b_ols+0.9*Vt[1]*np.sign(Vt[1]@b_ols),xytext=b_ols,arrowprops=dict(arrowstyle="-",color=GREEN,lw=1,ls="--"))
a.set_aspect("equal"); a.set_xlim(-1,2.8); a.set_ylim(-1.4,3.4); a.axhline(0,color="k",lw=.3); a.axvline(0,color="k",lw=.3)
a.set_xlabel(r"$\beta_1$"); a.set_ylabel(r"$\beta_2$"); a.tick_params(labelsize=7)
a.set_title("ridge: shrink most along short data axes",fontsize=9.5)
fig.tight_layout(); fig.savefig("fig/pca_ridge.pdf"); plt.close()
print("ols",b_ols,"s",s, "Vt",Vt)

# ---- Fig: swelling (Euclidean vs geodesic interpolation)
S1=np.diag([4.0,0.25]); th=np.pi/2.2; Q=np.array([[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]]); S2=Q@S1@Q.T
ts=np.linspace(0,1,7)
fig=plt.figure(figsize=(7.4,3.2)); gs=fig.add_gridspec(2,2,width_ratios=[3.2,1.2],hspace=.15)
for row,(name,f) in enumerate([("Euclidean  $(1-t)\\Sigma_1+t\\Sigma_2$",lambda t:(1-t)*S1+t*S2),
                               ("affine-invariant geodesic  $\\gamma(t)$",lambda t:geodesic(S1,S2,t))]):
    a=fig.add_subplot(gs[row,0])
    for i,tt in enumerate(ts):
        E=ell(f(tt))*0.42; a.plot(E[0]+i*1.6,E[1],color=plt.cm.cividis(0.15+0.7*tt),lw=1.8)
    a.set_aspect("equal"); a.axis("off"); a.set_xlim(-1.1,10.7); a.set_ylim(-.95,.95)
    a.text(-1.1,1.0,name,fontsize=9.5,color=BLUE)
a=fig.add_subplot(gs[:,1]); tt=np.linspace(0,1,100)
a.plot(tt,[np.linalg.det((1-x)*S1+x*S2) for x in tt],color=ORANGE,lw=2,label="Euclidean")
a.plot(tt,[np.linalg.det(geodesic(S1,S2,x)) for x in tt],color=BLUE,lw=2,label="geodesic")
a.set_xlabel("$t$"); a.set_title(r"$\det$ along the path",fontsize=9.5); a.legend(fontsize=8,frameon=False)
fig.subplots_adjust(left=.02,right=.98,top=.9,bottom=.15,wspace=.25)
fig.savefig("fig/swelling.pdf"); plt.close()

# ---- Fig: natural gradient convergence
th=np.deg2rad(25); Q=np.array([[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]])
Shat=Q@np.diag([4.0,0.04])@Q.T; S0=np.eye(2); T=40
def run(step):
    S=S0.copy(); d=[riemann_dist(S,Shat)]
    for k in range(T):
        S=step(S)
        try: d.append(riemann_dist(S,Shat))
        except Exception: d.append(np.nan); break
    return np.array(d)
def egd(eta):
    def f(S):
        Si=np.linalg.inv(S); G=0.5*Si@(S-Shat)@Si; return S-eta*G
    return f
curves=[("Euclidean GD, $\\eta=0.005$",run(egd(0.005)),GREY,"-"),
        ("natural GD, additive, $\\eta=0.5$",run(lambda S:nat_grad_step(S,Shat,0.5)),GREEN,"-"),
        ("natural GD, additive, $\\eta=1$",run(lambda S:nat_grad_step(S,Shat,1.0)),ORANGE,"-"),
        ("natural GD, geodesic, $\\eta=1$",run(lambda S:nat_grad_step(S,Shat,1.0,True)),BLUE,"-")]
fig,a=plt.subplots(figsize=(6.4,2.8))
for lab,d,c,ls in curves:
    d=np.maximum(d,1e-16); a.semilogy(np.arange(len(d)),d,ls,color=c,lw=2,label=lab,marker="o" if len(d)<5 or "eta=1$" in lab and "additive" in lab else None,ms=4)
a.set_xlabel("iteration"); a.set_ylabel(r"$d_R(\Sigma_t,\hat S)$"); a.set_ylim(1e-16,10)
a.legend(fontsize=8,frameon=False,loc="center right"); fig.tight_layout(); fig.savefig("fig/ngd.pdf"); plt.close()
for lab,d,_,_ in curves: print(lab, d[:6], d[-1])
# Euclidean with larger step leaves the cone?
S=S0.copy()
for k in range(50):
    S=egd(0.02)(S)
    if np.linalg.eigvalsh(S).min()<=0: print("eta=0.02 leaves cone at iter",k+1); break
