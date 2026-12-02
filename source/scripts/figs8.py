import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"serif","mathtext.fontset":"cm","font.size":10,
                     "axes.spines.top":False,"axes.spines.right":False})
BLUE="#1f4e79"; ORANGE="#d9822b"; GREEN="#2e7d32"; GREY="#8a8a8a"; RED="#b03a2e"
t=np.linspace(0,2*np.pi,500); C=np.vstack([np.cos(t),np.sin(t)])
G=np.array([[5.,8],[8,13]])
# ---- Fig NT1: circle in disguise
fig,ax=plt.subplots(1,3,figsize=(7.6,2.7))
a=ax[0]; Ei=np.linalg.cholesky(np.linalg.inv(G))@C
g=np.arange(-5,6); X,Y=np.meshgrid(g,g); a.plot(X,Y,".",color=GREY,ms=2.5)
a.plot(*Ei,color=BLUE,lw=1.8)
for p in [(-2,1),(2,-1),(3,-2),(-3,2)]: a.plot(*p,"o",color=ORANGE,ms=5)
a.set_aspect("equal"); a.set_xlim(-4.5,4.5); a.set_ylim(-3,3); a.set_title(r"$5x^2+16xy+13y^2=1$",fontsize=9.5); a.tick_params(labelsize=7)
a=ax[1]; pts=np.array([[i,j] for i in range(-4,5) for j in range(-4,5)]).T
a.plot(*pts,".",color=GREY,ms=4)
for v,c,l in [((2,1),BLUE,r"$\mathbf{b}_1$"),((3,2),BLUE,r"$\mathbf{b}_2$"),((1,0),ORANGE,r"$\mathbf{e}_1$"),((0,1),ORANGE,r"$\mathbf{e}_2$")]:
    a.annotate("",v,(0,0),arrowprops=dict(arrowstyle="-|>",color=c,lw=1.8)); a.text(v[0]+.12,v[1]+.12,l,color=c,fontsize=9)
a.set_aspect("equal"); a.set_xlim(-1,3.8); a.set_ylim(-1,3); a.set_title("same lattice, two bases",fontsize=9.5); a.tick_params(labelsize=7)
a=ax[2]; a.plot(X,Y,".",color=GREY,ms=2.5); a.plot(*C,color=GREEN,lw=1.8)
for p in [(1,0),(-1,0),(0,1),(0,-1)]: a.plot(*p,"o",color=ORANGE,ms=5)
a.set_aspect("equal"); a.set_xlim(-3,3); a.set_ylim(-2,2); a.set_title(r"after reduction: $x^2+y^2=1$",fontsize=9.5); a.tick_params(labelsize=7)
fig.tight_layout(); fig.savefig("fig/nt_disguise.pdf"); plt.close()
# ---- Fig NT2: Minkowski for p=13
p,m=13,5
fig,a=plt.subplots(figsize=(3.6,3.4))
L=[(x,y) for x in range(-9,10) for y in range(-9,10) if (y-m*x)%p==0]
r=np.sqrt(2*p); a.fill(r*np.cos(t),r*np.sin(t),color="#dbe7f3"); a.plot(r*np.cos(t),r*np.sin(t),color=BLUE,lw=1.5)
a.plot(np.sqrt(p)*np.cos(t),np.sqrt(p)*np.sin(t),"--",color=ORANGE,lw=1)
a.plot(*np.array(L).T,"o",color="#333333",ms=3.5,zorder=2)
for q in [(2,-3),(3,2),(-2,3),(-3,-2)]: a.plot(*q,"o",color=ORANGE,ms=6,zorder=3)
a.add_patch(plt.Polygon([(0,0),(3,2),(5,-1),(2,-3)],fill=True,fc=GREEN,alpha=.25,ec=GREEN,lw=1.2,zorder=1))
a.text(3.3,2.4,r"$(3,2)$",color=ORANGE,fontsize=9); a.text(5.3,-6.2,"area 26π > 4·13",color=BLUE,fontsize=8.5)
a.set_aspect("equal"); a.set_xlim(-7,7); a.set_ylim(-7,7); a.tick_params(labelsize=7)
a.set_title(r"$\{(x,y): y\equiv5x \ \mathrm{mod}\ 13\}$",fontsize=9.5)
fig.tight_layout(); fig.savefig("fig/nt_minkowski.pdf"); plt.close()
# ---- Fig NT3: hyperbolas
fig,ax=plt.subplots(1,2,figsize=(7.2,2.9))
a=ax[0]; x=np.linspace(1,20,300); a.plot(x,np.sqrt((x**2-1)/2),color=BLUE,lw=1.8); a.plot(x,-np.sqrt((x**2-1)/2),color=BLUE,lw=1.8)
sol=[(1,0),(3,2),(17,12)]
for i,s_ in enumerate(sol):
    a.plot(*s_,"o",color=ORANGE,ms=6,zorder=3); a.text(s_[0]+.5 if i else 1.3,s_[1]-1.6 if i else -2.2,str(s_),fontsize=8.5,color=ORANGE)
    if i<2: a.annotate("",sol[i+1],s_,arrowprops=dict(arrowstyle="-|>",color=GREEN,lw=1.2,connectionstyle="arc3,rad=-0.25"))
a.text(0.5,12.6,r"$P=\begin{pmatrix}3&4\\2&3\end{pmatrix}$" if False else r"apply $P$: $(x,y)\mapsto(3x+4y,\,2x+3y)$",fontsize=8.5,color=GREEN)
a.set_xlim(0,20); a.set_ylim(-3,14); a.set_title(r"Pell: $x^2-2y^2=1$",fontsize=9.5); a.tick_params(labelsize=7)
a=ax[1]; n=5959; x=np.linspace(np.sqrt(n),100,400); a.plot(x,np.sqrt(x**2-n),color=BLUE,lw=1.8)
xs=np.arange(78,101); a.plot(xs,np.sqrt(xs**2-n),"|",color=GREY,ms=8)
a.plot(80,21,"o",color=ORANGE,ms=7,zorder=3); a.text(81,17,r"$(80,21)$: $5959=59\cdot101$",color=ORANGE,fontsize=8.5)
a.set_xlim(76,100); a.set_ylim(0,60); a.set_xlabel("$x$"); a.set_ylabel("$y$"); a.set_title(r"Fermat: $x^2-y^2=5959$",fontsize=9.5); a.tick_params(labelsize=7)
fig.tight_layout(); fig.savefig("fig/nt_hyperbola.pdf"); plt.close()
M=np.array([[-2,3],[1,-2]]); print("M^T G M =",(M.T@G@M).tolist())
