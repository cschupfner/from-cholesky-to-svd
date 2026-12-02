from primer_lib import *
import sys; sys.path.insert(0,"../code")
fig,ax=start("LARGE-SCALE METHODS FOR SPD SYSTEMS: A PRIMER")
panel(X1,Y1,1,"WHEN n³ IS TOO MUCH")
panel(X2,Y1,2,"CONJUGATE GRADIENTS")
panel(X1,Y2,3,"PIVOTED CHOLESKY: LOW RANK")
panel(X2,Y2,4,"PRECONDITIONING")
# ---- 1 table
rows=[("n","memory","dense Cholesky"),("10³","8 MB",r"$3\cdot10^{8}$ flops"),("10⁴","800 MB",r"$3\cdot10^{11}$ flops"),
      ("10⁵","80 GB",r"$3\cdot10^{14}$ flops"),("10⁶","8 TB",r"$3\cdot10^{17}$ flops")]
for i,r in enumerate(rows):
    yy=Y1+H-85-i*36; bold="bold" if i==0 else "normal"; c=NAVY if i==0 else (INK if i<3 else "#7a1f3d")
    txt(X1+50,yy,r[0],13.5,color=c,fontweight=bold); txt(X1+150,yy,r[1],13.5,color=c,fontweight=bold); txt(X1+300,yy,r[2],13.5,color=c,fontweight=bold)
ax.plot([X1+40,X1+470],[Y1+H-103]*2,color=NAVY,lw=1)
txt(X1+500,Y1+H-90,"Way out:",13,color=ACC,fontweight="bold")
txt(X1+500,Y1+H-120,"never form",12.5); txt(X1+500,Y1+H-143,"or factor A;",12.5)
txt(X1+500,Y1+H-175,"only compute",12.5); txt(X1+500,Y1+H-198,r"products $A\mathbf{v}$",12.5)
txt(X1+40,Y1+38,"dense: memory O(n²), work O(n³)  ·  iterative: O(n²) or less per step",12,color=NAVY)
# ---- 2 SD vs CG insets
th=np.deg2rad(30); Q=np.array([[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]]); A=Q@np.diag([1.,12.])@Q.T
x0=Q@np.array([-2.6,0.32])
def sd(x,n):
    P=[x.copy()]
    for _ in range(n): r=-(A@x); a=(r@r)/(r@A@r); x=x+a*r; P.append(x.copy())
    return np.array(P)
def cgp(x):
    P=[x.copy()]; r=-(A@x); p=r.copy()
    for _ in range(2):
        a=(r@r)/(p@A@p); x=x+a*p; P.append(x.copy()); rn=r-a*(A@p); p=rn+(rn@rn)/(r@r)*p; r=rn
    return np.array(P)
g=np.linspace(-3,3,200); Xg,Yg=np.meshgrid(g,g); F=0.5*(A[0,0]*Xg**2+2*A[0,1]*Xg*Yg+A[1,1]*Yg**2)
for i,(P,c,lab) in enumerate([(sd(x0,14),"#b03a2e","steepest descent"),(cgp(x0),GREEN,"CG: n steps in n-D")]):
    a=inset(X2+20+i*215,Y1+70,205,170)
    a.contour(Xg,Yg,F,levels=np.geomspace(.05,40,10),colors=[GREY],linewidths=.7)
    a.plot(*P.T,"o-",color=c,ms=3,lw=1.8); a.plot(0,0,"k*",ms=8); a.set_xlim(-3,3); a.set_ylim(-2,2)
    txt(X2+122+i*215,Y1+55,lab,12,ha="center",color=c,fontweight="bold")
txt(X2+460,Y1+H-90,"relative error after k steps",11.5,color=NAVY)
txt(X2+460,Y1+H-125,r"$\leq 2\left(\frac{\sqrt{\kappa}-1}{\sqrt{\kappa}+1}\right)^{k}$",16)
txt(X2+460,Y1+H-170,r"depends on $\sqrt{\kappa}$, not $\kappa$",12.5)
txt(X2+460,Y1+H-200,"(steepest descent: κ)",11.5,color=GREY)
txt(X2+460,Y1+50,"measured in the A-norm,\ni.e. on the ellipses",11.5,color=GREY,linespacing=1.3)
# ---- 3 low rank glyph + curve
x=X1+40; yb=Y2+120
block(x,yb,120,120,"full",r"$K$",22); txt(x+140,yb+60,"≈",26,color=NAVY)
block(x+175,yb,32,120,"full",None); txt(x+191,yb-18,r"$L_k$",14,ha="center",color=NAVY)
block(x+220,yb+88,120,32,"full",None); txt(x+280,yb+70,r"$L_k^{\top}$",14,ha="center",color=NAVY)
txt(X1+40,Y2+72,r"greedy: pivot on the largest remaining diagonal",12.5)
txt(X1+40,Y2+44,r"cost $O(nk^2)$, reads only $k$ columns of $K$",12.5,color=ACC)
from large_scale import pivoted_cholesky
rng=np.random.default_rng(0); Xp=np.sort(rng.uniform(0,10,600)); Kp=np.exp(-0.5*(Xp[:,None]-Xp[None,:])**2/0.25)
lam=np.sort(np.linalg.eigvalsh(Kp))[::-1]; ks=np.arange(1,61)
pc=[np.trace(Kp)-np.sum(pivoted_cholesky(Kp,k)[0]**2) for k in ks]
a=inset(X1+430,Y2+110,220,135); a.semilogy(ks,np.maximum(pc,1e-13),color=ACC,lw=2.2); a.semilogy(ks,np.maximum([lam[k:].sum() for k in ks],1e-13),"--",color=NAVY,lw=2)
a.spines["bottom"].set_visible(True); a.spines["left"].set_visible(True); a.set_yticks([]); a.minorticks_off(); a.set_xticks([0,30,60]); a.tick_params(labelsize=9)
txt(X1+540,Y2+H-72,"error vs rank k (log)",11.5,ha="center",color=GREY)
txt(X1+448,Y2+150,"pivoted Cholesky",11,color=ACC); txt(X1+448,Y2+128,"optimum (eigen)",11,color=NAVY)
# ---- 4 bars
a=inset(X2+60,Y2+50,300,190)
vals=[131,105,28,2]; labs=["none","k=5","k=20","k=50"]
a.bar(range(4),vals,color=[GREY,"#9cc0e6",NAVY,ACC],width=.6)
for i,v in enumerate(vals): a.text(i,v+4,str(v),ha="center",fontsize=12)
a.set_xticks(range(4)); a.set_xticklabels(labs,fontsize=11.5); a.set_yticks([]); a.spines["bottom"].set_visible(True); a.set_ylim(0,150)
txt(X2+210,Y2+H-72,"CG iterations to 10⁻¹⁰",12,ha="center",color=GREY)
txt(X2+400,Y2+H-95,r"solve $P^{-1}A\mathbf{x}=P^{-1}\mathbf{b}$",13.5)
txt(X2+400,Y2+H-135,r"$P=L_kL_k^{\top}+\sigma^2 I$",14,color=ACC)
txt(X2+400,Y2+H-170,"applied in O(nk)",12.5); txt(X2+400,Y2+H-195,"by Woodbury",12.5)
txt(X2+400,Y2+60,"kernel system, n = 2000\nκ ≈ 2.5·10⁴",11.5,color=GREY,linespacing=1.3)
save("fig/primer6.png")
