from primer_lib import *
fig,ax=start("THE SINGULAR VALUE DECOMPOSITION: A PRIMER")
panel(X1,Y1,1,r"EVERY MATRIX:  $A=U\Sigma V^{\top}$")
panel(X2,Y1,2,"GEOMETRY: ROTATE, STRETCH, ROTATE")
panel(X1,Y2,3,"WHAT THE SVD REVEALS")
panel(X2,Y2,4,"BEST LOW-RANK APPROXIMATION")
# ---- 1  shapes for tall m x n
x=X1+40; yb=Y1+120
block(x,yb,80,130,"full",r"$A$",22,sub=r"$m\times n$")
txt(x+100,yb+65,"=",26,color=NAVY)
block(x+130,yb,130,130,"ortho",r"$U$",20,sub=r"$m\times m$")
ax.add_patch(Rectangle((x+275,yb),80,130,fc="white",ec=NAVY,lw=2))
ax.plot([x+275,x+355],[yb+130,yb+50],color=ACC,lw=3.5); txt(x+330,yb+100,r"$\Sigma$",20,color=NAVY)
txt(x+315,yb-16,r"$m\times n$",10.5,ha="center",color=GREY)
block(x+370,yb+50,80,80,"ortho",r"$V^{\!\top}$",18,sub=r"$n\times n$")
txt(x+468,yb+108,"no assumptions:",12,color=NAVY,fontweight="bold")
txt(x+468,yb+80,"any shape,",12.5); txt(x+468,yb+55,"any rank",12.5)
txt(x+468,yb+20,r"$\sigma_1\geq\sigma_2\geq\cdots\geq 0$",13.5,color=ACC)
txt(X1+W/2,Y1+42,r"$A=\sum_{i=1}^{r}\ \sigma_i\,\mathbf{u}_i\mathbf{v}_i^{\top}$   :   a sum of rank-one layers, ordered by importance",13,ha="center",color=NAVY)
# ---- 2  four mini plots
A=np.array([[3.,0],[4,5]]); Vt=np.array([[1,1],[1,-1]])/np.sqrt(2); U=np.array([[1,3],[3,-1]])/np.sqrt(10)
s=np.array([np.sqrt(45),np.sqrt(5)]); t=np.linspace(0,2*np.pi,300); C=np.vstack([np.cos(t),np.sin(t)])
stages=[(np.eye(2),"unit circle"),(Vt,r"$V^{\top}$"),(np.diag(s)@Vt,r"$\Sigma V^{\top}$"),(A,r"$U\Sigma V^{\top}=A$")]
for i,(M,lab) in enumerate(stages):
    a=inset(X2+25+i*162,Y1+60,140,175)
    P=M@C; a.fill(*P,color=FILL2); a.plot(*P,color=NAVY,lw=2)
    for v,c in [(Vt[0],ACC),(Vt[1],GREEN)]:
        w=M@v; a.annotate("",xy=w,xytext=(0,0),arrowprops=dict(arrowstyle="-|>",color=c,lw=2))
    lim=1.5 if i<2 else 7.3; a.set_xlim(-lim,lim); a.set_ylim(-lim*1.25,lim*1.25); a.set_aspect("equal")
    a.axhline(0,color="k",lw=.4); a.axvline(0,color="k",lw=.4)
    txt(X2+95+i*162,Y1+45,lab,13,ha="center",color=NAVY)
    if i<3: arrow((X2+155+i*162,Y1+150),(X2+185+i*162,Y1+150),lw=2.5,hw=5,hl=9)
txt(X2+W/2,Y1+H-72,r"$A\mathbf{v}_i=\sigma_i\mathbf{u}_i$:  the unit sphere always becomes an ellipsoid",13,ha="center",color=NAVY)
# ---- 3 table
rows=[("rank",r"number of $\sigma_i>0$"),("norm",r"$\Vert A\Vert_2=\sigma_1$,   $\Vert A\Vert_F^2=\sum\sigma_i^2$"),
      ("condition",r"$\kappa_2(A)=\sigma_1/\sigma_n$"),("pseudoinverse",r"$A^{+}=V\Sigma^{+}U^{\top}$: min-norm least squares"),
      ("subspaces",r"all four fundamental subspaces from $U$, $V$")]
for i,(k,v) in enumerate(rows):
    yy=Y2+H-80-i*41
    txt(X1+40,yy,k,13,color=NAVY,fontweight="bold"); txt(X1+210,yy,v,13.5)
txt(X1+40,Y2+32,r"example  $A=\left[\!\begin{smallmatrix}3&0\\4&5\end{smallmatrix}\!\right]$" if False else r"example: $\sigma_1=3\sqrt{5},\ \sigma_2=\sqrt{5}$  ⇒  $\kappa_2=3$,  $|\det A|=15$",12.5,color=ACC)
# ---- 4 decay + thumbnails
a=inset(X2+40,Y2+55,240,185)
rng=np.random.default_rng(0); sv=np.r_[40*np.exp(-np.arange(12)/2.2)+1.2]
a.bar(range(1,13),sv,color=[ACC]*3+[GREY]*9,width=.7); a.set_xticks([1,3,6,9,12]); a.tick_params(labelsize=10)
a.spines["bottom"].set_visible(True); a.set_xlabel(r"$i$",fontsize=12); a.set_title(r"singular values $\sigma_i$",fontsize=12)
txt(X2+310,Y2+H-90,r"keep the top $k$ layers:",13,color=NAVY,fontweight="bold")
txt(X2+310,Y2+H-125,r"$A_k=\sum_{i\leq k}\sigma_i\mathbf{u}_i\mathbf{v}_i^{\top}$",15)
txt(X2+310,Y2+H-165,r"error $\Vert A-A_k\Vert_2=\sigma_{k+1}$",13.5)
txt(X2+310,Y2+H-195,"no rank-k matrix does better",12,color=GREY)
txt(X2+310,Y2+50,"compression · denoising · PCA\nrecommender systems · latent semantics",12,color=ACC,linespacing=1.5)
save("fig/primer3.png")
