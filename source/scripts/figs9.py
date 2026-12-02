import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"serif","mathtext.fontset":"cm","font.size":10})
BLUE="#1f4e79"; ORANGE="#d9822b"; GREEN="#2e7d32"; GREY="#8a8a8a"; RED="#b03a2e"; FILL="#dbe7f3"
th=np.pi/6; Q=np.array([[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]])
R=lambda a: np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
t=np.linspace(0,2*np.pi,400); C=np.vstack([np.cos(t),np.sin(t)])
cases=[("1  stretch",Q@np.diag([2,.6])@Q.T,r"$\lambda=2,\ 0.6$"),
       ("2  reflection",Q@np.diag([1.5,-.7])@Q.T,r"$\lambda=1.5,\ -0.7$"),
       ("3  half-turn",Q@np.diag([-1.5,-.7])@Q.T,r"$\lambda=-1.5,\ -0.7$"),
       ("4  rotation by 60°",R(np.pi/3),r"$\lambda=e^{\pm i\pi/3}$ (complex)"),
       ("5  shear",np.array([[1.,1],[0,1]]),r"$\lambda=1,1$;  $\sigma=1.618,\,0.618$"),
       ("6  symmetric indefinite",np.array([[1.,2],[2,1]]),r"$\lambda=3,\ -1$")]
fig,axs=plt.subplots(2,3,figsize=(7.4,5.2))
for a,(name,M,lab) in zip(axs.flat,cases):
    lim=2.4
    if name.startswith("6"):
        g=np.linspace(-lim,lim,400); X,Y=np.meshgrid(g,g); F=M[0,0]*X**2+2*M[0,1]*X*Y+M[1,1]*Y**2
        a.contourf(X,Y,F,levels=[-50,0,50],colors=["#f6e3d3",FILL],alpha=.8)
        cs=a.contour(X,Y,F,levels=[-1,1],colors=[ORANGE,BLUE],linewidths=1.6)
        a.text(1.0,-2.15,r"$\mathbf{x}^\top\!A\mathbf{x}=-1$",color=ORANGE,fontsize=8); a.text(0.15,2.05,r"$\mathbf{x}^\top\!A\mathbf{x}=+1$",color=BLUE,fontsize=8)
    else:
        a.plot(*C,"--",color=GREY,lw=.7); P=M@C; a.fill(*P,color=FILL); a.plot(*P,color=BLUE,lw=1.6)
        for e,c in [((1,0),ORANGE),((0,1),GREEN)]:
            w=M@np.array(e,float); a.annotate("",w,(0,0),arrowprops=dict(arrowstyle="-|>",color=c,lw=1.8))
    lam,V=np.linalg.eig(M)
    for k in range(2):
        if abs(lam[k].imag)<1e-12:
            v=np.real(V[:,k]); v/=np.linalg.norm(v); a.plot([-lim*v[0],lim*v[0]],[-lim*v[1],lim*v[1]],color=RED,lw=1.1,alpha=.75)
    a.set_xlim(-lim,lim); a.set_ylim(-lim,lim); a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
    for s_ in a.spines.values(): s_.set_color("#cccccc")
    a.set_title(name,fontsize=10,color=BLUE); a.text(0,-2.75,lab,ha="center",fontsize=9)
fig.text(.5,.005,r"orange / green: images of $\mathbf{e}_1,\mathbf{e}_2$ (orientation)    red: real eigendirections    dashed: unit circle",ha="center",fontsize=8.5,color="#444444")
fig.tight_layout(rect=(0,.03,1,1),h_pad=2.2); fig.savefig("fig/eig_gallery.pdf"); plt.close(); print("ok")
