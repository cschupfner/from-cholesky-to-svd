from primer_lib import *
start("THE FAMILY OF MATRIX DECOMPOSITIONS: A PRIMER")
panel(X1,Y1,1,"THE IDEA: FACTOR INTO SIMPLE PIECES")
panel(X2,Y1,2,r"ELIMINATION:  $PA=LU$  AND  $LDL^{\top}$")
panel(X1,Y2,3,"ORTHOGONAL FACTORIZATIONS")
panel(X2,Y2,4,"COST vs GENERALITY")
# ---- 1
x0=X1+40; yb=Y1+115; s=96
block(x0,yb,s,s,"lower",None); txt(x0+s/2,yb-22,"triangular",12,ha="center",color=NAVY,fontweight="bold")
block(x0+215,yb,s,s,"ortho",r"$Q$",22); txt(x0+215+s/2,yb-22,"orthogonal",12,ha="center",color=NAVY,fontweight="bold")
block(x0+430,yb,s,s,"diag",None); txt(x0+430+s/2,yb-22,"diagonal",12,ha="center",color=NAVY,fontweight="bold")
txt(x0+s/2,yb-50,"solve by substitution\n$O(n^2)$",11.5,ha="center",linespacing=1.4)
txt(x0+215+s/2,yb-50,r"$Q^{\top}Q=I$, keeps lengths"+"\ninverse = transpose",11.5,ha="center",linespacing=1.4)
txt(x0+430+s/2,yb-50,"scales each axis\ninverse is trivial",11.5,ha="center",linespacing=1.4)
txt(X1+W/2,Y1+H-78,"Every factorization trades one hard matrix for a product of easy ones.",12.5,ha="center",color=NAVY)
# ---- 2
xa=X2+40; yb=Y1+150; s=92
block(xa,yb,s,s,"perm",r"$P$",20); txt(xa+s+12,yb+s/2,r"$A$",24,color=NAVY)
txt(xa+s+60,yb+s/2,"=",26,color=NAVY)
block(xa+s+90,yb,s,s,"lower",None); txt(xa+s+90+s*0.3,yb+s*0.25,r"$L$",22,color=NAVY)
block(xa+2*s+100,yb,s,s,"upper",None); txt(xa+2*s+100+s*0.7,yb+s*0.75,r"$U$",22,color=NAVY)
txt(xa,yb-30,"row swaps keep every multiplier  $|\\ell_{ij}|\\leq 1$  →  stable in practice",12)
txt(xa,yb-62,r"Symmetric $A$:  $A=\tilde L D\tilde L^{\top}$, no square roots;",12.5)
txt(xa,yb-90,r"running example:  $D=\mathrm{diag}(4,1,9)$ = the Cholesky pivots",12.5)
txt(xa+3*s+130,yb+s-10,"any square,\nnonsingular A",12,color=GREY,linespacing=1.4)
txt(xa+3*s+130,yb+15,r"$\frac{2}{3}n^3$ flops",14,color=ACC)
# ---- 3
xq=X1+75; yb=Y2+150; 
block(xq,yb-20,70,120,"ortho",r"$Q$",20); txt(xq-58,yb+40,r"$X=$",18,color=NAVY)
block(xq+80,yb+30,70,70,"upper",None); txt(xq+80+50,yb+85,r"$R$",16,color=NAVY)
txt(xq,yb-55,r"least squares: $R\boldsymbol{\beta}=Q^{\top}\mathbf{y}$",12.5)
txt(xq,yb-82,r"$R^{\top}R=X^{\top}X$  (Cholesky, never forming $X^{\top}X$)",11.5,color=NAVY)
xe=X1+360
block(xe,yb,80,80,"ortho",r"$V$",18); block(xe+90,yb,80,80,"diag",None); txt(xe+90+55,yb+30,r"$\Lambda$",18,color=NAVY)
block(xe+180,yb,80,80,"ortho",r"$V^{\!\top}$",16)
txt(xe,yb+105,r"symmetric:  $A=V\Lambda V^{\top}$,  $\lambda_i\in\mathbb{R}$",12.5)
txt(xe,yb-30,r"general square:  Schur $A=QTQ^{*}$",12.5)
txt(xe,yb-57,r"($T$ upper triangular)",11.5,color=GREY)
# ---- 4 bar chart
a=inset(X2+60,Y2+45,560,180)
names=["Cholesky","LDLᵀ","LU","QR","sym. eig","SVD"]; vals=[1/3,1/3,2/3,4/3,9,21]
cols=[ACC,ACC,NAVY,NAVY,NAVY,"#7a1f3d"]
a.bar(range(6),vals,color=cols,width=.62); a.set_yscale("log"); a.set_ylim(0.2,60); a.set_yticks([]); a.minorticks_off(); a.tick_params(axis="x",length=0)
for i,v in enumerate(vals): a.text(i,v*1.25,["⅓","⅓","⅔","4/3","≈9","≈21"][i]+" n³",ha="center",fontsize=11.5,color=INK)
a.set_xticks(range(6)); a.set_xticklabels(names,fontsize=11.5)
a.spines["bottom"].set_visible(True)
txt(X2+W/2,Y2+H-72,"← needs more structure, cheaper          works for more matrices, costlier →",12,ha="center",color=GREY)
txt(X2+W-30,Y2+30,"(log scale)",10.5,ha="right",color=GREY)
save("fig/primer2.png")
