import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"serif","mathtext.fontset":"cm","font.size":10,
                     "axes.spines.top":False,"axes.spines.right":False})
BLUE="#1f4e79"; ORANGE="#d9822b"; GREEN="#2e7d32"; GREY="#8a8a8a"; RED="#b03a2e"
LOG2=np.log(2)
rng=np.random.default_rng(3); X=np.sort(rng.uniform(0,8,25)); y=np.sin(X)+0.3*np.sin(3*X)+0.1*rng.standard_normal(25)
def Kf(ell): return np.exp(-0.5*(X[:,None]-X[None,:])**2/ell**2)+0.01*np.eye(25)
def preq(ell):
    L=np.linalg.cholesky(Kf(ell)); z=np.linalg.solve(L,y); s=np.diag(L)
    return (0.5*np.log(2*np.pi*s**2)+0.5*z**2)/LOG2 + np.log2(100), z, s, L
fig,ax=plt.subplots(1,3,figsize=(7.6,2.7),gridspec_kw=dict(width_ratios=[1.25,1.1,1.1]))
# (a) one-step-ahead predictions
b,z,s,L=preq(0.83); m=y-z*s
a=ax[0]; a.errorbar(X,m,yerr=2*s,fmt="none",ecolor=BLUE,alpha=.6,lw=1.2,capsize=1.5)
a.plot(X,m,"_",color=BLUE,ms=7,mew=1.5,label="prediction from the past")
a.plot(X,y,"o",color=ORANGE,ms=3.5,label="observed $y_k$")
a.set_xlabel("$x$ (data arrive left to right)"); a.set_ylim(-3.2,3.2); a.legend(fontsize=7,frameon=False,loc="lower left")
a.set_title(r"one-step-ahead: mean $\pm2\ell_{kk}$",fontsize=9.5)
# (b) cumulative bits for three lengthscales
a=ax[1]
for ell,c,lab in [(0.15,RED,r"$\ell=0.15$ (too flexible)"),(0.83,BLUE,r"$\ell=0.83$ (best)"),(3.0,GREY,r"$\ell=3$ (too rigid)")]:
    bb=preq(ell)[0]; a.plot(np.arange(1,26),np.cumsum(bb),color=c,lw=2,label=f"{lab}: {bb.sum():.0f} bits")
a.set_xlabel("observations transmitted"); a.set_ylabel("cumulative bits"); a.legend(fontsize=7,frameon=False,loc="upper left")
a.set_title("prequential code length",fontsize=9.5)
# (c) MDL rank selection
r2=np.random.default_rng(1); N,d=500,80
Xd=r2.standard_normal((N,5))@r2.standard_normal((5,d))+0.3*r2.standard_normal((N,d))
sv=np.linalg.svd(Xd,compute_uv=False); ks=np.arange(0,16)
data_bits=np.array([0.5*N*d*np.log2(np.sum(sv[k:]**2)/(N*d)) for k in ks])
model_bits=np.array([k*(N+d+1)*0.5*np.log2(N*d) for k in ks])
tot=data_bits+model_bits; data_bits-=data_bits.min(); tot-=tot.min()
a=ax[2]; a.plot(ks,tot/1e3,"o-",color=BLUE,ms=3.5,lw=2,label="total")
a.plot(ks,model_bits/1e3,"--",color=ORANGE,label="model bits"); a.plot(ks,data_bits/1e3,":",color=GREEN,lw=2,label="residual bits")
kbest=ks[np.argmin(tot)]; a.axvline(kbest,color=GREY,lw=.8); a.text(kbest+.3,a.get_ylim()[1]*.8 if False else max(tot/1e3)*.85,f"MDL: k = {kbest}",fontsize=8.5,color=BLUE)
a.set_xlabel("rank $k$"); a.set_ylabel("kbit (relative)"); a.legend(fontsize=7,frameon=False,loc="upper right")
a.set_title("two-part code picks the rank",fontsize=9.5)
fig.tight_layout(); fig.savefig("fig/info_prequential.pdf"); plt.close()
print("best rank",kbest, {e:round(preq(e)[0].sum(),1) for e in (0.15,0.83,3.0)})
