import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"serif","mathtext.fontset":"cm","font.size":10})
BLUE="#1f4e79"; ORANGE="#d9822b"; GREY="#8a8a8a"; GREEN="#2e7d32"
# --- GW ring
h=0.5; phases=np.linspace(0,2*np.pi,9)[:-1][::2]  # 0, pi/2, pi, 3pi/2
phases=np.array([0,np.pi/2,np.pi,3*np.pi/2,2*np.pi]); labs=["0","π/2","π","3π/2","2π"]
n=16; th=np.linspace(0,2*np.pi,n,endpoint=False); ring=np.vstack([np.cos(th),np.sin(th)])
t=np.linspace(0,2*np.pi,300); C=np.vstack([np.cos(t),np.sin(t)])
Hp=np.array([[1,0],[0,-1.]]); Hx=np.array([[0,1],[1,0.]])
fig,ax=plt.subplots(2,5,figsize=(7.4,3.3))
for r,(Hm,name) in enumerate([(Hp,r"plus $h_+$"),(Hx,r"cross $h_\times$")]):
    for c,(ph,lab) in enumerate(zip(phases,labs)):
        a=ax[r,c]; M=np.eye(2)+0.5*h*np.cos(ph)*Hm
        a.plot(*C,color=GREY,lw=.6,ls="--"); a.plot(*(M@C),color=BLUE,lw=1.4)
        a.scatter(*(M@ring),s=9,color=ORANGE,zorder=3)
        a.set_xlim(-1.45,1.45); a.set_ylim(-1.45,1.45); a.set_aspect("equal"); a.axis("off")
        if r==0: a.set_title(r"$\omega t=$"+lab,fontsize=9.5)
    ax[r,0].text(-2.4,0,name,fontsize=10,rotation=90,va="center",ha="center",color=BLUE)
fig.tight_layout(); fig.savefig("fig/gw_ring.pdf"); plt.close()
# --- Schmidt bars
phi=(1+5**.5)/2
states=[("product\n$|0\\rangle|{+}\\rangle$",[1,0]),("$(|00\\rangle+|01\\rangle+|10\\rangle)/\\sqrt{3}$",[phi/3**.5,1/(phi*3**.5)]),("Bell\n$(|00\\rangle+|11\\rangle)/\\sqrt{2}$",[2**-.5,2**-.5])]
fig,ax=plt.subplots(1,3,figsize=(7.2,2.5),sharey=True)
for a,(lab,s) in zip(ax,states):
    s=np.array(s); p=s**2; S=abs(-(p[p>0]*np.log2(p[p>0])).sum())
    a.bar([1,2],s,color=[BLUE,ORANGE],width=.55); a.set_xticks([1,2]); a.set_xticklabels([r"$\sigma_1$",r"$\sigma_2$"])
    for i,v in enumerate(s): a.text(i+1,v+.03,f"{v:.3f}",ha="center",fontsize=8.5)
    a.set_title(lab,fontsize=9); a.set_ylim(0,1.3); a.text(1.5,1.18,f"S = {S:.3f} bit",ha="center",fontsize=9,color=GREEN)
    a.spines[["top","right"]].set_visible(False)
ax[0].set_ylabel("Schmidt coefficients")
fig.tight_layout(); fig.savefig("fig/schmidt.pdf"); plt.close(); print("ok")
