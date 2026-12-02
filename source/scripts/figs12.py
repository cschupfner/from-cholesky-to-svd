import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"serif","mathtext.fontset":"cm","font.size":10,
                     "axes.spines.top":False,"axes.spines.right":False})
BLUE="#1f4e79"; ORANGE="#d9822b"; GREEN="#2e7d32"; GREY="#8a8a8a"; RED="#b03a2e"
Sbb,Sba,Saa=4.0,3.0,4.0
S=Saa-Sba**2/Sbb                 # Schur complement = 1.75
L=np.linalg.cholesky(np.array([[Sbb,Sba],[Sba,Saa]]))
t=np.linspace(0,2*np.pi,400); E=L@np.vstack([np.cos(t),np.sin(t)])
xb0=1.6; ma=Sba/Sbb*xb0
fig,ax=plt.subplots(1,2,figsize=(7.4,3.0),gridspec_kw=dict(width_ratios=[1.25,1]))
a=ax[0]
a.fill(E[0],E[1],color=BLUE,alpha=.08); a.plot(E[0],E[1],color=BLUE,lw=1.6)
xs=np.linspace(-3.2,3.2,2); a.plot(xs,Sba/Sbb*xs,color=GREY,lw=1,ls="--")
a.text(-0.6,-3.05,"regression line $x_a=\\Sigma_{ab}\\Sigma_{bb}^{-1}x_b$",fontsize=7.5,color=GREY,ha="center")
# shadow on the x_a axis
X0=-3.0; sa=np.sqrt(Saa)
a.plot([X0,X0],[-sa,sa],color=ORANGE,lw=5,solid_capstyle="butt")
for s in (sa,-sa):
    i=np.argmin(abs(E[1]-s)); a.plot([X0,E[0,i]],[s,s],color=ORANGE,lw=.8,ls=":")
a.text(X0-0.05,2.2,"shadow $\\pm\\sqrt{\\Sigma_{aa}}$",color=ORANGE,fontsize=8.5,va="bottom")
# central slice and conditional slice
sc=np.sqrt(S)
a.plot([0,0],[-sc,sc],color=GREEN,lw=4,solid_capstyle="butt")
a.text(0.12,-0.25,"slice\n$\\pm\\sqrt{S}$",color=GREEN,fontsize=8.5)
a.axvline(xb0,color=RED,lw=.8,ls=":")
a.plot([xb0,xb0],[ma-sc,ma+sc],color=RED,lw=4,solid_capstyle="butt",alpha=.85)
a.plot(xb0,ma,"o",color=RED,ms=4)
a.text(xb0+0.12,ma-sc-0.15,"given $x_b$: same\nwidth, shifted mean",color=RED,fontsize=8,va="top")
a.set_xlim(-3.4,3.6); a.set_ylim(-3.3,3.1); a.set_aspect("equal")
a.set_xlabel("$x_b$ (observed)"); a.set_ylabel("$x_a$")
a.set_title("1-sd ellipse of $\\mathcal{N}(0,\\Sigma)$",fontsize=9.5)
b=ax[1]; y=np.linspace(-6,6,400)
g=lambda m,v: np.exp(-(y-m)**2/(2*v))/np.sqrt(2*np.pi*v)
b.plot(y,g(0,Saa),color=ORANGE,lw=2,label=f"marginal  $\\Sigma_{{aa}}={Saa:g}$")
b.plot(y,g(ma,S),color=RED,lw=2,label=f"conditional  $S={S:g}$")
b.set_xlabel("$x_a$"); b.set_yticks([]); b.spines["left"].set_visible(False)
b.legend(fontsize=7.5,frameon=False,loc="upper left")
b.set_title("shadow $\\geq$ slice: knowing $x_b$ narrows $x_a$",fontsize=9.5)
fig.tight_layout(); fig.savefig("fig/shadow_slice.pdf",bbox_inches="tight")
