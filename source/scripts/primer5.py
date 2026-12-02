from primer_lib import *
import primer_lib as P
exec(open("../code/spd_riemann.py").read().split("S1 = np.diag")[0])
fig,ax=start("THE RIEMANNIAN GEOMETRY OF THE SPD CONE: A PRIMER")
panel(X1,Y1,1,r"THE CONE OF $2\times2$ SPD MATRICES")
panel(X2,Y1,2,"THE AFFINE-INVARIANT (FISHER) METRIC")
panel(X1,Y2,3,"GEODESICS AND THE GEOMETRIC MEAN")
panel(X2,Y2,4,"NATURAL GRADIENT DESCENT")
# ---- 1: 3D cone  u=(a+c)/2 > sqrt(v^2+b^2), v=(a-c)/2
a3=fig.add_axes([ (X1+10)/1408,(Y1+8)/768,330/1408,270/768],projection="3d"); a3.set_facecolor("none")
r=np.linspace(0,1,30); ph=np.linspace(0,2*np.pi,60); R_,PH=np.meshgrid(r,ph)
a3.plot_surface(R_*np.cos(PH),R_*np.sin(PH),R_,color=FILL,alpha=.35,lw=0)
a3.plot(np.cos(ph),np.sin(ph),np.ones_like(ph),color=NAVY,lw=1.5)
def coords(S): a,b,c=S[0,0],S[0,1],S[1,1]; return np.array([(a-c)/2,b,(a+c)/2])
S1=np.diag([0.95,0.05]); th=np.pi/2.3; Q=np.array([[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]]); S2=Q@S1@Q.T
ts=np.linspace(0,1,40)
E=np.array([coords((1-t)*S1+t*S2) for t in ts]); G=np.array([coords(geodesic(S1,S2,t)) for t in ts])
a3.plot(*E.T,color=ACC,lw=2.5); a3.plot(*G.T,color=GREEN,lw=2.5)
for S in (S1,S2): a3.scatter(*coords(S),color=NAVY,s=30)
a3.view_init(elev=14,azim=-62); a3.set_axis_off(); a3.set_box_aspect((1,1,1.05))
xt=X1+340
txt(xt,Y1+H-85,r"$\begin{pmatrix}a&b\\b&c\end{pmatrix}\succ0 \iff a+c>0,\ ac>b^2$" if False else r"SPD  ⇔  $a>0,\ ac>b^2$",13.5)
txt(xt,Y1+H-118,"surface = singular matrices",12.5,color=GREY)
txt(xt,Y1+H-160,"straight line: det swells midway",12.5,color=ACC)
txt(xt,Y1+H-188,"geodesic: det interpolates",12.5,color=GREEN)
txt(xt,Y1+H-212,r"geometrically, $\det_1^{1-t}\det_2^{\,t}$",12.5,color=GREEN)
txt(xt,Y1+42,"the boundary sits at\ninfinite distance",12.5,color=NAVY,linespacing=1.35)
# ---- 2
xt=X2+30
txt(xt,Y1+H-90,r"$g_\Sigma(V,W)=\frac{1}{2}\,\mathrm{tr}\left(\Sigma^{-1}V\,\Sigma^{-1}W\right)$",17)
txt(xt,Y1+H-135,r"= Fisher information of $\mathcal{N}(\mathbf{0},\Sigma)$",13)
txt(xt,Y1+H-175,r"invariant under $\Sigma\mapsto M\Sigma M^{\top}$ for every invertible $M$",13)
a=inset(X2+40,Y1+20,140,95); x,y=ellipse_pts(np.array([[3,1.2],[1.2,.8]])); a.fill(x,y,color=FILL2); a.plot(x,y,color=NAVY,lw=2)
a.set_xlim(-2.2,2.2); a.set_ylim(-1.5,1.5); a.set_aspect("equal")
arrow((X2+195,Y1+68),(X2+265,Y1+68),lw=2.5,hw=5,hl=9); txt(X2+230,Y1+92,r"$L^{-1}$",13,ha="center",color=ACC)
a=inset(X2+270,Y1+20,140,95); x,y=ellipse_pts(np.eye(2)); a.fill(x,y,color=FILL2); a.plot(x,y,color=NAVY,lw=2)
a.set_xlim(-2.2,2.2); a.set_ylim(-1.5,1.5); a.set_aspect("equal")
txt(X2+430,Y1+80,"whiten to the identity,",12.5,color=NAVY); txt(X2+430,Y1+55,"then measure as usual",12.5,color=NAVY)
# ---- 3
txt(X1+30,Y2+H-85,r"$\gamma(t)=L\,(L^{-1}\Sigma_2L^{-\top})^{t}\,L^{\top}$,   $\Sigma_1=LL^{\top}$",15)
S1b=np.diag([4.,.25]); th=np.pi/2.2; Q=np.array([[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]]); S2b=Q@S1b@Q.T
for row,(lab,f,c) in enumerate([("Euclidean",lambda t:(1-t)*S1b+t*S2b,ACC),("geodesic",lambda t:geodesic(S1b,S2b,t),GREEN)]):
    yy=Y2+H-150-row*75
    txt(X1+30,yy,lab,12.5,color=c,fontweight="bold")
    for i,t in enumerate(np.linspace(0,1,5)):
        x,y=ellipse_pts(f(t),X1+175+i*92,yy,r=17); ax.plot(x,y,color=c if 0<i<4 else NAVY,lw=2)
txt(X1+30,Y2+42,r"midpoint $\Sigma_1\#\Sigma_2$:  $\det=\sqrt{\det\Sigma_1\det\Sigma_2}$,  no swelling",13,color=NAVY)
# ---- 4 convergence mini plot
th=np.deg2rad(25); Q=np.array([[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]]); Sh=Q@np.diag([4.0,0.04])@Q.T
def run(step,T=25):
    S=np.eye(2); d=[riemann_dist(S,Sh)]
    for k in range(T): S=step(S); d.append(riemann_dist(S,Sh))
    return np.maximum(np.array(d),1e-16)
def egd(S):
    Si=np.linalg.inv(S); return S-0.005*0.5*Si@(S-Sh)@Si
a=inset(X2+345,Y2+40,300,185)
for d,c in [(run(egd),GREY),(run(lambda S:nat_grad_step(S,Sh,0.5)),FILL),(run(lambda S:nat_grad_step(S,Sh,1.0,True)),GREEN),(run(lambda S:nat_grad_step(S,Sh,1.0)),ACC)]:
    a.semilogy(d,color=c,lw=2.4)
a.spines["bottom"].set_visible(True); a.spines["left"].set_visible(True); a.set_yticks([]); a.minorticks_off(); a.set_xticks([0,10,20]); a.tick_params(labelsize=9)
txt(X2+495,Y2+H-72,r"distance to optimum (log)",11,ha="center",color=GREY)
xt=X2+30
txt(xt,Y2+H-90,r"$\widetilde\nabla\mathcal{L}=2\,\Sigma\,\mathrm{sym}(\nabla\mathcal{L})\,\Sigma$",15)
txt(xt,Y2+H-135,r"Gaussian MLE:  $\widetilde\nabla\mathcal{L}=\Sigma-\hat S$",13)
txt(xt,Y2+H-175,"Euclidean GD",12,color=GREY,fontweight="bold")
txt(xt,Y2+H-200,"natural, additive η=0.5",12,color="#5b8fc9",fontweight="bold")
txt(xt,Y2+H-225,"natural, geodesic η=1",12,color=GREEN,fontweight="bold")
txt(xt,Y2+H-250,"natural, additive η=1",12,color=ACC,fontweight="bold")
txt(xt,Y2+38,"(one step: Fisher scoring)",11,color=GREY)
save("fig/primer5.png")
