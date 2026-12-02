import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"serif","mathtext.fontset":"cm","font.size":10,
                     "axes.spines.top":False,"axes.spines.right":False})
BLUE="#1f4e79"; ORANGE="#d9822b"; GREEN="#2e7d32"; GREY="#8a8a8a"
A=np.array([[3.,0],[4,5]]); th=np.linspace(0,2*np.pi,400)
V=np.vstack([np.cos(th),np.sin(th)]); AV=A@V; nrm=np.linalg.norm(AV,axis=0)
cm=plt.cm.viridis
fig,ax=plt.subplots(1,3,figsize=(7.6,2.6),gridspec_kw=dict(width_ratios=[1,1.35,1.5]))
a=ax[0]; a.scatter(*V,c=th,cmap=cm,s=4); a.set_aspect("equal"); a.set_xlim(-1.4,1.4); a.set_ylim(-1.4,1.4)
v1=np.array([1,1])/np.sqrt(2); v2=np.array([-1,1])/np.sqrt(2)
for v,c,l in [(v1,ORANGE,r"$\mathbf{v}_1$"),(v2,GREEN,r"$\mathbf{v}_2$")]:
    a.annotate("",v,(0,0),arrowprops=dict(arrowstyle="-|>",color=c,lw=2)); a.text(*(v*1.25),l,color=c,ha="center")
a.set_title(r"inputs $\mathbf{v}(\theta)$",fontsize=9.5); a.tick_params(labelsize=7)
a=ax[1]; a.scatter(*AV,c=th,cmap=cm,s=4); a.set_aspect("equal"); a.set_xlim(-7.5,7.5); a.set_ylim(-7.5,7.5)
for v,c,l in [(v1,ORANGE,r"$A\mathbf{v}_1=\sigma_1\mathbf{u}_1$"),(v2,GREEN,r"$A\mathbf{v}_2$")]:
    w=A@v; a.annotate("",w,(0,0),arrowprops=dict(arrowstyle="-|>",color=c,lw=2))
a.text(-7,6.3,r"$A\mathbf{v}_1=\sigma_1\mathbf{u}_1$",color=ORANGE,fontsize=9); a.text(-7,5.0,r"$A\mathbf{v}_2=\sigma_2\mathbf{u}_2$",color=GREEN,fontsize=9)
a.set_title(r"outputs $A\mathbf{v}(\theta)$: an ellipse",fontsize=9.5); a.tick_params(labelsize=7)
a=ax[2]; a.scatter(np.degrees(th),nrm,c=th,cmap=cm,s=4)
s=np.linalg.svd(A,compute_uv=False)
a.axhline(s[0],color=ORANGE,ls="--",lw=1); a.axhline(s[1],color=GREEN,ls="--",lw=1)
a.text(365,s[0],r"$\sigma_1=3\sqrt{5}$",color=ORANGE,va="center",fontsize=9); a.text(365,s[1],r"$\sigma_2=\sqrt{5}$",color=GREEN,va="center",fontsize=9)
for d in (45,225): a.axvline(d,color=ORANGE,lw=.8,alpha=.6)
for d in (135,315): a.axvline(d,color=GREEN,lw=.8,alpha=.6)
a.set_xticks([0,90,180,270,360]); a.set_xlabel(r"$\theta$ (degrees)"); a.set_title(r"stretch $\Vert A\mathbf{v}(\theta)\Vert$",fontsize=9.5); a.tick_params(labelsize=7)
a.set_xlim(0,360)
fig.tight_layout(); fig.savefig("fig/svd_sweep.pdf"); plt.close()
print(nrm.max(), s[0], np.degrees(th[np.argmax(nrm)]))
