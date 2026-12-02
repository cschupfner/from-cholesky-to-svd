import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"serif","mathtext.fontset":"cm","font.size":10})
ALG,GEO,PROB,NUM="#1f4e79","#2e7d32","#d9822b","#6a3d9a"; GREY="#8a8a8a"; FILL="#e6eef7"
A=np.array([[2.,1],[1,2]]); L=np.linalg.cholesky(A)
t=np.linspace(0,2*np.pi,400); C=np.vstack([np.cos(t),np.sin(t)])
fig,ax=plt.subplots(1,4,figsize=(7.6,2.45))
# 1 algebra
a=ax[0]; a.axis("off"); a.set_xlim(0,1); a.set_ylim(0,1)
a.set_title("ALGEBRA",color=ALG,fontsize=9.5,fontweight="bold")
a.text(.18,.80,r"$A=$",ha="center",va="center",fontsize=12)
a.text(.36,.80,"(",ha="center",va="center",fontsize=30,fontweight="light"); a.text(.72,.80,")",ha="center",va="center",fontsize=30,fontweight="light")
for (xx,yy,v) in [(.47,.86,"2"),(.61,.86,"1"),(.47,.73,"1"),(.61,.73,"2")]: a.text(xx,yy,v,ha="center",va="center",fontsize=11)
a.text(.5,.60,r"$=LL^{\top},\ \ L=\begin{bmatrix}\sqrt{2}&0\\ \end{bmatrix}$" if False else r"$=LL^{\top}$,  $\ell_{11}=\sqrt{2}$",ha="center",fontsize=10)
a.text(.5,.47,r"$\ell_{21}=1/\sqrt{2},\ \ \ell_{22}=\sqrt{3/2}$",ha="center",fontsize=10)
a.text(.5,.28,r"$=V\Lambda V^{\top},\ \ \Lambda=\mathrm{diag}(3,\,1)$",ha="center",fontsize=10)
a.text(.5,.10,"pivots 2, 3/2 > 0: SPD",ha="center",fontsize=9,color=ALG)
# 2 geometry
a=ax[1]; a.plot(*C,"--",color=GREY,lw=.8); E=L@C; a.fill(*E,color=FILL); a.plot(*E,color=GEO,lw=2)
v1=np.array([1,1])/np.sqrt(2); v2=np.array([1,-1])/np.sqrt(2)
a.annotate("",np.sqrt(3)*v1,(0,0),arrowprops=dict(arrowstyle="-|>",color=GEO,lw=1.8)); a.annotate("",v2,(0,0),arrowprops=dict(arrowstyle="-|>",color=GEO,lw=1.8))
a.text(1.05,1.45,r"$\sqrt{3}\,\mathbf{v}_1$",color=GEO,fontsize=9); a.text(.75,-.95,r"$\mathbf{v}_2$",color=GEO,fontsize=9)
a.set_title("GEOMETRY",color=GEO,fontsize=9.5,fontweight="bold"); a.text(0,-2.1,r"$L$: circle $\to\ \mathbf{x}^{\top}\!A^{-1}\mathbf{x}=1$",ha="center",fontsize=8.5)
# 3 probability
rng=np.random.default_rng(1); Z=L@rng.standard_normal((2,700))
a=ax[2]; a.scatter(*Z,s=2,color=GREY,alpha=.45)
for r,al in [(1,1),(2,.5)]: a.plot(*(L@C*r),color=PROB,lw=1.8,alpha=al)
a.set_title("PROBABILITY",color=PROB,fontsize=9.5,fontweight="bold"); a.text(0,-3.75,r"$\mathbf{x}=L\mathbf{z},\ \ \mathbf{z}\sim\mathcal{N}(\mathbf{0},I)$"+"\n"+r"$\Rightarrow\ \mathbf{x}\sim\mathcal{N}(\mathbf{0},A)$",ha="center",va="top",fontsize=9,linespacing=1.4)
# 4 number theory
a=ax[3]; g=np.arange(-2,3); X,Y=np.meshgrid(g,g); a.plot(X,Y,".",color=GREY,ms=3)
Ep=np.linalg.cholesky(np.linalg.inv(A))@C*np.sqrt(2); a.plot(*Ep,color=NUM,lw=2)
pts=np.array([(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0)]); a.plot(*pts.T,"o",color=NUM,ms=5.5)
hexo=pts[[5,4,2,0,1,3,5]]; a.plot(*hexo.T,color=NUM,lw=.7,alpha=.5)
a.set_title("NUMBER THEORY",color=NUM,fontsize=9.5,fontweight="bold"); a.text(0,-2.55,r"$2x^2+2xy+2y^2=2$: six points",ha="center",fontsize=8.5)
for a,lim in zip(ax[1:],[2.0,3.1,2.0]):
    a.set_aspect("equal"); a.set_xlim(-lim,lim); a.set_ylim(-lim,lim); a.set_xticks([]); a.set_yticks([])
    for s_ in a.spines.values(): s_.set_color("#cccccc")
fig.tight_layout(w_pad=1.2); fig.savefig("fig/four_lenses.pdf"); plt.close(); print("ok")
