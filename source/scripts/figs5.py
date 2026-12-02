import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
exec(open("../code/gp.py").read())
plt.rcParams.update({"font.family":"serif","mathtext.fontset":"cm","font.size":10,
                     "axes.spines.top":False,"axes.spines.right":False})
BLUE="#1f4e79"; ORANGE="#d9822b"; GREY="#8a8a8a"; LIGHT="#c9dbef"
sd=np.sqrt(np.maximum(np.diag(cov),0))
fig,ax=plt.subplots(1,2,figsize=(7.4,2.9),gridspec_kw=dict(width_ratios=[2.1,1]))
a=ax[0]; a.fill_between(Xs,mean-2*sd,mean+2*sd,color=LIGHT,label=r"mean $\pm2$ sd")
for i in range(3): a.plot(Xs,samples[:,i],color=GREY,lw=.8,alpha=.8,label="posterior samples" if i==0 else None)
a.plot(Xs,f(Xs),"k--",lw=1,label="true $f$"); a.plot(Xs,mean,color=BLUE,lw=2,label="posterior mean")
a.plot(X,y,"o",color=ORANGE,ms=4,label="data"); a.legend(fontsize=7.5,frameon=False,ncol=3,loc="lower left")
a.set_ylim(-2.6,2.2); a.set_xlabel("$x$"); a.set_title(f"GP posterior, lengthscale $\\ell={ell:.2f}$",fontsize=10)
a=ax[1]; a.plot(ells,lmls,color=BLUE,lw=2); a.axvline(ell,color=ORANGE,ls="--")
a.set_ylim(max(min(lmls),-60),max(lmls)+5); a.set_xlabel(r"lengthscale $\ell$"); a.set_title("log marginal likelihood",fontsize=10)
fig.tight_layout(); fig.savefig("fig/gp.pdf"); plt.close(); print("ok")
