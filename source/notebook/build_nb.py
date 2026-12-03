import nbformat as nbf
nb = nbf.v4.new_notebook()
cells = []
def md(s): cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
def code(s): cells.append(nbf.v4.new_code_cell(s.strip("\n")))

# =====================================================================
md(r"""
# From Cholesky to the SVD — Companion Notebook

**Christian Schupfner** · Version 1.3, December 2026 · [github.com/cschupfner/from-cholesky-to-svd](https://github.com/cschupfner/from-cholesky-to-svd)

This notebook lets you compute, check and explore every part of the guide *From Cholesky to the SVD: Matrix Decompositions and the Geometry of SPD Matrices*: Cholesky from scratch, the SVD as the axes of an ellipse, Gram matrices, Gaussian conditioning, the SPD cone, large-scale methods and the outlooks. Read it alongside the PDF guide, [`From_Cholesky_to_the_SVD_Guide.pdf`](https://github.com/cschupfner/from-cholesky-to-svd/blob/main/From_Cholesky_to_the_SVD_Guide.pdf); section numbers in brackets, e.g. **[Guide §5]**, point to it.

*Code: MIT License. Drafted with the help of Claude (Anthropic); all worked examples and code were checked by running them.*

**How to use it**
- Run it **top to bottom** (Colab: *Runtime → Run all*). Everything needs only NumPy, SciPy, Matplotlib and ipywidgets, which Colab already has.
- 🎛️ cells contain **interactive widgets**: move the sliders.
- ✅ lines are **known-answer checks**. If you change something and a check turns ❌, you have learned something.
- ✏️ cells are **exercises**, matching the exercise list in Section 28 of the guide.

| Part | Topic | Guide |
|---|---|---|
| 1 | Cholesky from scratch | §1–8 |
| 2 | Geometry: square roots, colouring, whitening | §3 |
| 3 | The decomposition zoo | §9 |
| 4 | The SVD | §10–11 |
| 5 | Gram matrices | §12 |
| 6 | Geometry of SPD matrices | §13–16 |
| 7 | Riemannian geometry & natural gradient | §17–19 |
| 8 | Large-scale methods | §20–22 |
| 9 | Synthesis: Gaussian-process regression | §23 |
| 10 | Outlook: physics (Schmidt/SVD, gravitational waves) | §25 |
| 11 | Extra: quadratic forms and number theory | §26 |
| 12 | Outlook: entropy, compression and prediction | §24 |
""")

code(r"""
# ---- setup ------------------------------------------------------------
import time, numpy as np, scipy.linalg as sla
import matplotlib.pyplot as plt
from ipywidgets import interact, FloatSlider, IntSlider, FloatLogSlider, Dropdown, fixed
np.set_printoptions(precision=4, suppress=True)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 10})
BLUE, ORANGE, GREEN, GREY, RED = "#1f4e79", "#d9822b", "#2e7d32", "#8a8a8a", "#b03a2e"

CHECKS = {"passed": 0, "failed": 0}
def check(name, condition):
    # Known-answer check: prints a tick or a cross and counts the result.
    ok = bool(condition)
    CHECKS["passed" if ok else "failed"] += 1
    print(("✅ " if ok else "❌ ") + name)

T = np.linspace(0, 2 * np.pi, 400)
CIRCLE = np.vstack([np.cos(T), np.sin(T)])
def ellipse(S, center=(0, 0), r=1.0):
    # Points of {x : (x-c)^T S^-1 (x-c) = r^2}, drawn as L @ circle with S = L L^T.
    E = np.linalg.cholesky(S) @ CIRCLE * r
    return E[0] + center[0], E[1] + center[1]
def axes_equal(ax, lim):
    ax.set_aspect("equal"); ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.axhline(0, color="k", lw=.3); ax.axvline(0, color="k", lw=.3)

A_RUN = np.array([[4., 12, -16], [12, 37, -43], [-16, -43, 98]])   # the running example
print("setup done")
""")

# =====================================================================
md(r"""
---
## Part 1 — Cholesky from scratch **[Guide §1–8]**

Every SPD matrix factors uniquely as $A = LL^\top$ with $L$ lower triangular and $\ell_{ii}>0$. Column by column:

$$\ell_{jj}=\sqrt{a_{jj}-\textstyle\sum_{k<j}\ell_{jk}^2},\qquad
\ell_{ij}=\frac{1}{\ell_{jj}}\Bigl(a_{ij}-\textstyle\sum_{k<j}\ell_{ik}\ell_{jk}\Bigr)\quad(i>j).$$

The quantity under the square root is the **pivot**. All pivots are positive **exactly when** $A$ is SPD.
""")

code(r"""
def cholesky(A, verbose=False):
    # Column-oriented (Crout) Cholesky. Prints every step if verbose=True.
    n = len(A); L = np.zeros((n, n))
    for j in range(n):
        pivot = A[j, j] - np.sum(L[j, :j] ** 2)
        if verbose:
            print(f"column {j+1}: pivot = {A[j,j]:g} - {np.sum(L[j,:j]**2):g} = {pivot:g}")
        if pivot <= 0:
            raise ValueError(f"not positive definite: pivot {j+1} = {pivot:g}")
        L[j, j] = np.sqrt(pivot)
        for i in range(j + 1, n):
            L[i, j] = (A[i, j] - L[i, :j] @ L[j, :j]) / L[j, j]
            if verbose:
                print(f"   l[{i+1},{j+1}] = ({A[i,j]:g} - {L[i,:j] @ L[j,:j]:g}) / {L[j,j]:g} = {L[i,j]:g}")
    return L

L = cholesky(A_RUN, verbose=True)
print("\nL =\n", L)
check("L equals the hand computation [[2,0,0],[6,1,0],[-8,5,3]]",
      np.allclose(L, [[2, 0, 0], [6, 1, 0], [-8, 5, 3]]))
check("L L^T reproduces A", np.allclose(L @ L.T, A_RUN))
check("agrees with np.linalg.cholesky", np.allclose(L, np.linalg.cholesky(A_RUN)))
check("det A = (prod l_ii)^2 = 36", np.isclose(np.prod(np.diag(L)) ** 2, 36))
""")

md(r"""
### Solving $A\mathbf x=\mathbf b$ without ever inverting $A$
Forward substitution $L\mathbf y=\mathbf b$, then backward substitution $L^\top\mathbf x=\mathbf y$. The guide works out $\mathbf b=(1,2,3)^\top$ by hand **[Guide §5]**.
""")

code(r"""
def forward_sub(L, b):
    y = np.zeros_like(b, dtype=float)
    for i in range(len(b)):
        y[i] = (b[i] - L[i, :i] @ y[:i]) / L[i, i]
    return y

def backward_sub_T(L, y):                       # solves L^T x = y
    n = len(y); x = np.zeros(n)
    for i in reversed(range(n)):
        x[i] = (y[i] - L[i+1:, i] @ x[i+1:]) / L[i, i]
    return x

b = np.array([1., 2, 3])
y = forward_sub(L, b); x = backward_sub_T(L, y)
print("y =", y, "  x =", x)
check("y = (1/2, -1, 4) as in the guide", np.allclose(y, [0.5, -1, 4]))
check("x = (343/12, -23/3, 4/3) as in the guide", np.allclose(x, [343/12, -23/3, 4/3]))
check("A x = b", np.allclose(A_RUN @ x, b))
""")

md(r"""
### 🎛️ Where does positive definiteness end?
Only $a_{33}$ changes below. The third pivot is $a_{33}-(-8)^2-5^2=a_{33}-89$, so the matrix stops being SPD at $a_{33}=89$. Cholesky detects this, and the smallest eigenvalue crosses zero at the same point.
""")

code(r"""
def explore_a33(a33=98.0):
    A = A_RUN.copy(); A[2, 2] = a33
    lam_min = np.linalg.eigvalsh(A).min()
    try:
        L = cholesky(A)
        print(f"a33 = {a33:.1f}: pivots = {np.round(np.diag(L)**2, 3)} -> SPD,  "
              f"smallest eigenvalue = {lam_min:.4f}")
    except ValueError as e:
        print(f"a33 = {a33:.1f}: Cholesky FAILS ({e}),  smallest eigenvalue = {lam_min:.4f}")

interact(explore_a33, a33=FloatSlider(value=98, min=80, max=100, step=0.5));
""")

code(r"""
# known answers for the boundary
A = A_RUN.copy(); A[2, 2] = 89.0 + 1e-9
check("pivot 3 = a33 - 89 (just above the boundary)", np.isclose(np.diag(cholesky(A))[2] ** 2, 1e-9, atol=1e-7))
A[2, 2] = 88.9
try:
    cholesky(A); failed = False
except ValueError:
    failed = True
check("a33 = 88.9 is not SPD: Cholesky fails", failed and np.linalg.eigvalsh(A).min() < 0)
""")

md(r"""
### Library routines, log-determinant and jitter **[Guide §6–7]**
""")

code(r"""
from scipy.linalg import cho_factor, cho_solve
c = cho_factor(A_RUN, lower=True)
check("cho_solve gives the same x", np.allclose(cho_solve(c, b), x))
logdet = 2 * np.sum(np.log(np.diag(L)))
check("log det A = 2 sum log l_ii = log 36", np.isclose(logdet, np.log(36)))

def safe_cholesky(K, jitter=1e-10, tries=6):
    # Adds eps*I, increasing eps tenfold, until K + eps*I can be factored.
    I = np.eye(len(K))
    for t in range(tries):
        eps = 0.0 if t == 0 else jitter * 10 ** (t - 1)
        try:
            return np.linalg.cholesky(K + eps * I), eps
        except np.linalg.LinAlgError:
            continue
    raise np.linalg.LinAlgError("not positive definite")

Lj, eps = safe_cholesky(np.ones((3, 3)))     # PSD but singular
print("jitter used for the all-ones matrix:", eps)
check("jitter makes the singular all-ones matrix factorable", eps > 0)
""")

md(r"""
### ✏️ Exercises 1–2 **[Guide §28]**
1. Run Cholesky on $\begin{pmatrix}1&2\\2&1\end{pmatrix}$. At which pivot does it fail?
2. Factor $\begin{pmatrix}9&3&3\\3&5&1\\3&1&3\end{pmatrix}$ and compute $\det A$.
""")

code(r"""
# Exercise 1
try:
    cholesky(np.array([[1., 2], [2, 1]]), verbose=True)
except ValueError as e:
    print(e)
# Exercise 2
L2 = cholesky(np.array([[9., 3, 3], [3, 5, 1], [3, 1, 3]]))
print(L2)
check("Exercise 2: det = 72", np.isclose(np.prod(np.diag(L2)) ** 2, 72))
""")

# =====================================================================
md(r"""
---
## Part 2 — Geometry: square roots, colouring and whitening **[Guide §3]**

$L$ maps the unit circle onto the ellipse $\mathbf x^\top A^{-1}\mathbf x=1$, and $\mathcal N(\mathbf 0,I)$ samples onto $\mathcal N(\mathbf 0,A)$ samples (**colouring**). Solving $L\mathbf y=\mathbf x$ undoes this (**whitening**). The symmetric square root $A^{1/2}$ reaches the same ellipse but sends the unit vectors to different points.
""")

code(r"""
rng = np.random.default_rng(0)
Z = rng.standard_normal((2, 1500))

def explore_sqrt(a=4.0, b=2.4, c=2.25):
    S = np.array([[a, b], [b, c]])
    if a <= 0 or a * c - b * b <= 0:
        print(f"[[{a},{b}],[{b},{c}]] is NOT SPD (a*c - b^2 = {a*c-b*b:.2f}): Cholesky impossible"); return
    L = np.linalg.cholesky(S); R = sla.sqrtm(S).real
    X = L @ Z; W = sla.solve_triangular(L, X, lower=True)
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.6))
    for a_, M, title in [(ax[0], L, "Cholesky L (triangular)"), (ax[1], R, r"symmetric $A^{1/2}$")]:
        a_.scatter(*(M @ Z), s=2, color=GREY, alpha=.3)
        a_.plot(*(M @ CIRCLE), color=BLUE, lw=2)
        for e, col in [((1, 0), ORANGE), ((0, 1), GREEN)]:
            v = M @ np.array(e); a_.annotate("", v, (0, 0), arrowprops=dict(arrowstyle="-|>", color=col, lw=2))
        axes_equal(a_, 5); a_.set_title(title)
    ax[2].scatter(*W, s=2, color=GREY, alpha=.3); ax[2].plot(*CIRCLE, color=BLUE, lw=2)
    axes_equal(ax[2], 5); ax[2].set_title(r"whitened: $L^{-1}\mathbf{x}$")
    plt.tight_layout(); plt.show()
    print("sample covariance of coloured samples:\n", np.round(np.cov(X), 2), "\n(target A =", S.tolist(), ")")

interact(explore_sqrt, a=FloatSlider(value=4, min=0.2, max=6, step=0.1),
         b=FloatSlider(value=2.4, min=-4, max=4, step=0.1), c=FloatSlider(value=2.25, min=0.2, max=6, step=0.05));
""")

code(r"""
S = np.array([[4., 2.4], [2.4, 2.25]]); L = np.linalg.cholesky(S); R = sla.sqrtm(S).real
Q = np.linalg.solve(R, L)                   # L = A^{1/2} Q
check("both square roots satisfy M M^T = A", np.allclose(L @ L.T, S) and np.allclose(R @ R.T, S))
check("they differ by an orthogonal factor Q (Q^T Q = I)", np.allclose(Q.T @ Q, np.eye(2)))
Xs = L @ rng.standard_normal((2, 200_000))
check("coloured samples have covariance ≈ A", np.allclose(np.cov(Xs), S, atol=0.05))
""")

# =====================================================================
md(r"""
---
## Part 3 — The decomposition zoo **[Guide §9]**
LU, LDLᵀ, QR, eigen-, Schur and SVD, each checked for reconstruction and for its special structure.
""")

code(r"""
A = A_RUN
P, Lu, U = sla.lu(A)
check("LU: A = P L U, |multipliers| <= 1", np.allclose(P @ Lu @ U, A) and np.abs(Lu).max() <= 1 + 1e-12)

Lc = np.linalg.cholesky(A); d = np.diag(Lc) ** 2; Lt = Lc / np.diag(Lc)
check("LDL^T: D = diag(4, 1, 9) = the Cholesky pivots", np.allclose(d, [4, 1, 9]))
check("LDL^T: unit L = [[1,0,0],[3,1,0],[-4,5,1]]", np.allclose(Lt, [[1, 0, 0], [3, 1, 0], [-4, 5, 1]]))
Lb, Db, perm = sla.ldl(A)
check("scipy.linalg.ldl (Bunch-Kaufman) reconstructs A", np.allclose(Lb @ Db @ Lb.T, A))

X = np.array([[1., 1], [1, 2], [1, 3]]); Qx, Rx = np.linalg.qr(X)
check("QR meets Cholesky: |R| = chol(X^T X)^T", np.allclose(np.abs(Rx), np.linalg.cholesky(X.T @ X).T))

lam, V = np.linalg.eigh(A)
check("symmetric eigen: A = V diag(lam) V^T, V orthogonal",
      np.allclose(V @ np.diag(lam) @ V.T, A) and np.allclose(V.T @ V, np.eye(3)))
Tsch, Zsch = sla.schur(np.array([[0., -1], [1, 0]]), output="complex")
check("Schur form of a rotation has eigenvalues ±i on the diagonal", np.allclose(sorted(np.diag(Tsch).imag), [-1, 1]))
s = np.linalg.svd(A, compute_uv=False)
check("A is SPD, so its singular values = its eigenvalues", np.allclose(np.sort(s), lam))
""")

md(r"""
### 🎛️ What eigenvalues see: stretch, flip, rotate, shear **[Guide §9.5]**
Pick a case or type your own 2×2 matrix. Red lines are the real eigendirections, orange/green arrows are the images of $\mathbf e_1,\mathbf e_2$, and the readout compares eigenvalues with singular values.
""")

code(r"""
th6 = np.pi / 6; Q6 = np.array([[np.cos(th6), -np.sin(th6)], [np.sin(th6), np.cos(th6)]])
R60 = np.array([[np.cos(np.pi/3), -np.sin(np.pi/3)], [np.sin(np.pi/3), np.cos(np.pi/3)]])
GALLERY = {"1 stretch": Q6 @ np.diag([2, .6]) @ Q6.T, "2 reflection": Q6 @ np.diag([1.5, -.7]) @ Q6.T,
           "3 half-turn": Q6 @ np.diag([-1.5, -.7]) @ Q6.T, "4 rotation 60°": R60,
           "5 shear": np.array([[1., 1], [0, 1]]), "6 symmetric indefinite": np.array([[1., 2], [2, 1]])}

def show_map(M, title=""):
    lam, V = np.linalg.eig(M); s = np.linalg.svd(M, compute_uv=False)
    fig, ax = plt.subplots(figsize=(4.3, 4.3)); lim = max(2.4, 1.2 * s[0])
    ax.plot(*CIRCLE, "--", color=GREY, lw=.7); ax.fill(*(M @ CIRCLE), color="#dbe7f3"); ax.plot(*(M @ CIRCLE), color=BLUE)
    for e, col in [((1, 0), ORANGE), ((0, 1), GREEN)]:
        w = M @ np.array(e, float); ax.annotate("", w, (0, 0), arrowprops=dict(arrowstyle="-|>", color=col, lw=2))
    for k in range(2):
        if abs(lam[k].imag) < 1e-12:
            v = np.real(V[:, k]); v /= np.linalg.norm(v); ax.plot([-lim*v[0], lim*v[0]], [-lim*v[1], lim*v[1]], color=RED, lw=1)
    axes_equal(ax, lim); ax.set_title(title); plt.show()
    normal = np.allclose(M @ M.T, M.T @ M)
    print(f"eigenvalues {np.round(lam, 3)},  singular values {np.round(s, 3)},  det {np.linalg.det(M):.3f},  "
          f"{'normal: |lambda| = sigma' if normal else 'NOT normal: eigenvalues miss the shear'}")

def gallery(case="5 shear"):
    show_map(GALLERY[case], case)
interact(gallery, case=Dropdown(options=list(GALLERY), value="5 shear"));
""")

code(r"""
def any_matrix(a=1.0, b=1.0, c=0.0, d=1.0):
    show_map(np.array([[a, b], [c, d]]), f"[[{a}, {b}], [{c}, {d}]]")
interact(any_matrix, a=FloatSlider(value=1, min=-2, max=2, step=.1), b=FloatSlider(value=1, min=-2, max=2, step=.1),
         c=FloatSlider(value=0, min=-2, max=2, step=.1), d=FloatSlider(value=1, min=-2, max=2, step=.1));
""")

code(r"""
lam = {k: np.linalg.eigvals(M) for k, M in GALLERY.items()}
check("reflection: one negative eigenvalue, det < 0", (lam["2 reflection"].real < 0).sum() == 1 and np.linalg.det(GALLERY["2 reflection"]) < 0)
check("half-turn: two negative eigenvalues, det > 0", (lam["3 half-turn"].real < 0).sum() == 2 and np.linalg.det(GALLERY["3 half-turn"]) > 0)
check("diag(-1,-1) is exactly the rotation by 180°", np.allclose(-np.eye(2), [[np.cos(np.pi), -np.sin(np.pi)], [np.sin(np.pi), np.cos(np.pi)]]))
check("rotation by 60°: eigenvalues e^{±i pi/3}, arg = 60°", np.allclose(sorted(np.degrees(np.angle(lam["4 rotation 60°"]))), [-60, 60]))
check("shear: double eigenvalue 1 but sigma = golden ratio pair", np.allclose(lam["5 shear"], 1) and
      np.allclose(np.linalg.svd(GALLERY["5 shear"], compute_uv=False), [(1 + 5**.5) / 2, 2 / (1 + 5**.5)]))
check("for every gallery matrix: sigma_min <= |lambda| <= sigma_max",
      all(np.all((np.abs(np.linalg.eigvals(M)) >= np.linalg.svd(M, compute_uv=False).min() - 1e-12) &
                 (np.abs(np.linalg.eigvals(M)) <= np.linalg.svd(M, compute_uv=False).max() + 1e-12)) for M in GALLERY.values()))
""")

md(r"""
### 🎛️ Rotation lives in non-real eigenvalues **[Guide §9.5]**
Build $A = r\,P\,R(\theta)\,P^{-1}$ with a skew $P=\begin{pmatrix}1&s\\0&1\end{pmatrix}$ and apply it again and again to $\mathbf x_0=(1,0)$. The eigenvalues are always $r e^{\pm i\theta}$, whatever the skew. With $s=0$ the points turn on a circle (a normal matrix, $\sigma=|\lambda|$). With $s\neq0$ they turn on an **ellipse**: the same rotation, seen in a non-orthogonal basis, and now the singular values differ from $|\lambda|$. Purely imaginary eigenvalues are the case $\theta=90^\circ$.
""")

code(r"""
def rot_matrix(theta_deg, r=1.0, skew=0.0):
    t = np.deg2rad(theta_deg); P = np.array([[1., skew], [0, 1]])
    return r * P @ np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]) @ np.linalg.inv(P)

def rotation_demo(theta_deg=40, r=0.97, skew=0.8):
    A = rot_matrix(theta_deg, r, skew); lam = np.linalg.eigvals(A); s = np.linalg.svd(A, compute_uv=False)
    x = np.array([1., 0]); pts = [x]
    for _ in range(60):
        x = A @ x; pts.append(x)
    pts = np.array(pts).T
    P = np.array([[1., skew], [0, 1]]); ref = P @ CIRCLE * np.linalg.norm(np.linalg.solve(P, [1., 0]))
    fig, ax = plt.subplots(figsize=(4.6, 4.6))
    ax.plot(*ref, "--", color=GREY, lw=.8, label="orbit for r = 1")
    ax.plot(*pts, "-", color=BLUE, lw=.6, alpha=.5); ax.scatter(*pts, c=np.arange(pts.shape[1]), cmap="viridis", s=14, zorder=3)
    ax.plot(1, 0, "o", color=RED, ms=6, label="$x_0$")
    axes_equal(ax, 2.2); ax.legend(loc="upper right", fontsize=8); ax.set_title(f"θ = {theta_deg}°,  r = {r},  skew = {skew}"); plt.show()
    print(f"eigenvalues {np.round(lam, 3)}:  arg = ±{abs(np.degrees(np.angle(lam[0]))):.1f}°,  |λ| = {abs(lam[0]):.3f}")
    print(f"singular values {np.round(s, 3)}  ->  {'normal: σ = |λ|' if np.allclose(s, abs(lam[0])) else 'not normal: σ ≠ |λ| (the skew shows up only here)'}")
interact(rotation_demo, theta_deg=IntSlider(value=40, min=0, max=180, step=5),
         r=FloatSlider(value=.97, min=.8, max=1.05, step=.01), skew=FloatSlider(value=.8, min=-1.5, max=1.5, step=.1));
""")

code(r"""
for sk in [0.0, 0.8, -1.3]:
    lam = np.linalg.eigvals(rot_matrix(40, 0.9, sk))
    check(f"skew {sk:+.1f}: eigenvalues 0.9·e^(±40°i) regardless of skew",
          np.allclose(sorted(np.degrees(np.angle(lam))), [-40, 40]) and np.allclose(abs(lam), 0.9))
check("no skew (normal): both singular values = |λ| = 0.9", np.allclose(np.linalg.svd(rot_matrix(40, .9, 0), compute_uv=False), .9))
check("with skew: singular values differ from |λ|", not np.allclose(np.linalg.svd(rot_matrix(40, .9, .8), compute_uv=False), .9))
check("θ = 90°: purely imaginary eigenvalues ±0.9i", np.allclose(sorted(np.linalg.eigvals(rot_matrix(90, .9, .5)).imag), [-.9, .9])
      and np.allclose(np.linalg.eigvals(rot_matrix(90, .9, .5)).real, 0))
check("θ = 180°: the only rotation with real eigenvalues (−1, −1)", np.allclose(np.linalg.eigvals(rot_matrix(180)), -1))
c, sn = np.cos(.7), np.sin(.7); R3 = np.array([[c, -sn, 0], [sn, c, 0], [0, 0, 1]])
lam3, V3 = np.linalg.eig(R3); k1 = np.argmin(abs(lam3 - 1))
check("3D rotation: eigenvalue 1 with the axis as eigenvector, plus a pair e^(±0.7i)",
      np.isclose(lam3[k1], 1) and np.allclose(abs(V3[:, k1]), [0, 0, 1]) and np.allclose(sorted(np.angle(np.delete(lam3, k1))), [-.7, .7]))
""")

md(r"""
### 🎛️ Shadows of rotations, and Apollonius **[Guide §10.4, Figure 10]**
Take a 3D rotation by $\theta$ about an axis that is tilted by $\alpha$ from $x_3$ towards $x_1$, and look only at what it does inside the $x_1x_2$-plane: the upper-left $2\times2$ block $B$, i.e. rotate, then project straight down. With $\alpha=0$ you see a pure rotation (eigenvalues $e^{\pm i\theta}$). With $\alpha=90^\circ$ you see a pure stretch (eigenvalues $1$ and $\cos\theta$). In between, a rotation that also shrinks. The singular values never exceed 1: straight-down shadows only shrink.
""")

code(r"""
from scipy.spatial.transform import Rotation as Rot

def shadow_block(theta_deg, alpha_deg):
    a = np.deg2rad(alpha_deg); n = np.array([np.sin(a), 0, np.cos(a)])
    return Rot.from_rotvec(np.deg2rad(theta_deg) * n).as_matrix()[:2, :2]

def shadow_demo(theta_deg=57, alpha_deg=45):
    B = shadow_block(theta_deg, alpha_deg); lam = np.linalg.eigvals(B); s = np.linalg.svd(B, compute_uv=False)
    x = np.array([1., 0]); pts = [x]
    for _ in range(40):
        x = B @ x; pts.append(x)
    pts = np.array(pts).T
    fig, ax = plt.subplots(1, 2, figsize=(9, 4.2))
    ax[0].plot(*CIRCLE, color=GREY, ls="--", lw=.8); ax[0].plot(*(B @ CIRCLE), color=ORANGE, lw=2, label="B · circle")
    ax[0].plot(*pts, "-", color=BLUE, lw=.6, alpha=.5); ax[0].scatter(*pts, c=np.arange(pts.shape[1]), cmap="viridis", s=12, zorder=3)
    axes_equal(ax[0], 1.3); ax[0].legend(loc="upper right", fontsize=8); ax[0].set_title("the shadow B and repeated application")
    ax[1].plot(*CIRCLE, color=GREY, ls="--", lw=.8); ax[1].plot(lam.real, lam.imag, "o", color=RED, ms=7)
    ax[1].axhline(0, color=GREY, lw=.5); ax[1].axvline(0, color=GREY, lw=.5); axes_equal(ax[1], 1.2); ax[1].set_title("eigenvalues of B")
    plt.show()
    print(f"axis tilt {alpha_deg}°:  eigenvalues {np.round(lam, 3)},  |λ| = {np.round(abs(lam), 3)},  singular values {np.round(s, 3)}")
interact(shadow_demo, theta_deg=IntSlider(value=57, min=0, max=180, step=3), alpha_deg=IntSlider(value=45, min=0, max=90, step=5));
""")

code(r"""
th = np.deg2rad(57)
check("light straight down: tilting about x1 gives diag(1, cos θ) = Re of e^(iθ)", np.allclose(shadow_block(57, 90), np.diag([1, np.cos(th)])))
check("axis = x3: the shadow is a pure rotation, |λ| = 1", np.allclose(abs(np.linalg.eigvals(shadow_block(57, 0))), 1))
lam45 = np.linalg.eigvals(shadow_block(57, 45))
check("tilted axis: complex eigenvalues of modulus < 1 (a damped rotation)", np.all(abs(lam45.imag) > 1e-6) and np.all(abs(lam45) < 1))
check("straight-down shadows never stretch: all singular values ≤ 1",
      all(np.linalg.svd(shadow_block(t, a), compute_uv=False).max() <= 1 + 1e-12 for t in range(0, 181, 15) for a in range(0, 91, 15)))
Q3, _ = np.linalg.qr(rng.standard_normal((3, 3)))
check("CS decomposition: a 2×2 block of a 3×3 orthogonal matrix keeps a singular value 1 (only one axis can shrink)",
      np.isclose(np.linalg.svd(Q3[:2, :2], compute_uv=False)[0], 1))
# slanted light: oblique projection onto the plane x3 = 0 along d
phi = np.deg2rad(60); d = np.array([np.sin(phi), 0, np.cos(phi)])
Pob = np.eye(3) - np.outer(d, [0, 0, 1]) / d[2]
check("oblique projection: P² = P and eigenvalues {0, 1, 1}, but not symmetric",
      np.allclose(Pob @ Pob, Pob) and np.allclose(sorted(np.linalg.eigvals(Pob).real), [0, 1, 1]) and not np.allclose(Pob, Pob.T))
check("oblique projection stretches: largest singular value = 1/cos φ = 2", np.isclose(np.linalg.svd(Pob, compute_uv=False)[0], 1 / np.cos(phi)))
# Halmos dilation: every contraction is the shadow of an orthogonal matrix
T = rng.standard_normal((3, 3)); T /= 1.2 * np.linalg.norm(T, 2)
Ud = np.block([[T, sla.sqrtm(np.eye(3) - T @ T.T).real], [sla.sqrtm(np.eye(3) - T.T @ T).real, -T.T]])
check("Halmos dilation: U is orthogonal (6×6) and its upper-left block is T", np.allclose(Ud.T @ Ud, np.eye(6)) and np.allclose(Ud[:3, :3], T))
# Apollonius: the signs of the eigenvalues of a quadratic form name the conic
def conic_type(a, b, c):        # a x² + 2b xy + c y² = 1
    ev = np.linalg.eigvalsh(np.array([[a, b], [b, c]])); ev[abs(ev) < 1e-12] = 0
    return "ellipse" if ev.min() > 0 else "parabolic" if ev.min() == 0 else "hyperbola"
check("inertia names the conic: (2,1,3) ellipse, (1,1,1) parabolic case (one zero eigenvalue), (1,2,1) hyperbola",
      [conic_type(2, 1, 3), conic_type(1, 1, 1), conic_type(1, 2, 1)] == ["ellipse", "parabolic", "hyperbola"])
""")

md(r"""
### The shadow in block form: staying and leaking **[Guide §10.4, Figure 11]**
Write an orthogonal $U$ in blocks $\begin{pmatrix}T&B\\C&D\end{pmatrix}$ with $T$ the $n\times n$ corner for the subspace $V$. Rotate, then project back: $\mathbf x\mapsto(\mathbf x,\mathbf 0)\mapsto(T\mathbf x,C\mathbf x)\mapsto T\mathbf x$. What the shadow loses is exactly what leaks out: $\|T\mathbf x\|^2+\|C\mathbf x\|^2=\|\mathbf x\|^2$. Eigenvalues on the unit circle mean *stays in $V$*, eigenvalues inside the disk mean *partly turned out of $V$*.
""")

code(r"""
def rot2(a): return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
# V = first 3 of 5 coordinates; one rotation plane inside V, one meeting V in a line
U5 = np.eye(5); U5[:2, :2] = rot2(0.9); U5[2:4, 2:4] = rot2(2.3)
Tb, Cb = U5[:3, :3], U5[3:, :3]
lam = np.linalg.eigvals(Tb)
print("eigenvalues of the shadow T:", np.round(lam, 3))
check("block identity T^T T + C^T C = I (first block column of U is orthonormal)", np.allclose(Tb.T @ Tb + Cb.T @ Cb, np.eye(3)))
xr = rng.standard_normal(3)
check("shadow loses exactly the leak: |Tx|² + |Cx|² = |x|²", np.isclose(np.linalg.norm(Tb @ xr) ** 2 + np.linalg.norm(Cb @ xr) ** 2, xr @ xr))
check("plane inside V gives e^(±0.9i); plane meeting V in a line gives cos 2.3 < 0 (a flip)",
      np.allclose(sorted(np.angle(lam[abs(lam.imag) > 1e-9])), [-0.9, 0.9]) and np.allclose(lam[abs(lam.imag) < 1e-9].real, np.cos(2.3)))
w, Vw = np.linalg.eig(Tb); unit = np.isclose(abs(w), 1)
check("eigenvalues on the circle do not leak: C v = 0 for them", np.allclose(Cb @ Vw[:, unit], 0))
check("repeated shadows are not the shadow of U^k: T² ≠ corner of U²", not np.allclose(Tb @ Tb, (U5 @ U5)[:3, :3]))
check("a flip is the shadow of a half-turn: corner of a 180° rotation about x1 = diag(1, -1)",
      np.allclose(shadow_block(180, 90), np.diag([1, -1])))
from scipy.stats import ortho_group
inside = all(np.abs(np.linalg.eigvals(ortho_group.rvs(7, random_state=rng)[:4, :4])).max() < 1 for _ in range(40))
check("random orthogonal U (N = 7): eigenvalues of the 4×4 corner all lie inside the unit disk", inside)
""")

md(r"""
### Quaternions: the shadow without a leak **[Guide §10.4, Connections box]**
Left multiplication by a unit quaternion $q=\cos\theta+\sin\theta\,\mathbf u$ is a 4D rotation. On the imaginary part $V=\mathbb R^3$ it leaks: its shadow has eigenvalues $e^{\pm i\theta}$ (plane $\perp\mathbf u$) and $\cos\theta$ (the axis $\mathbf u$). The sandwich $\mathbf v\mapsto q\mathbf v\bar q$ has no leak and rotates by $2\theta$. Unit quaternions are $SU(2)$, which turns a qubit's Bloch vector by the same rotation.
""")

code(r"""
def qmul(a, b):
    a0, a1, a2, a3 = a; b0, b1, b2, b3 = b
    return np.array([a0*b0 - a1*b1 - a2*b2 - a3*b3, a0*b1 + a1*b0 + a2*b3 - a3*b2,
                     a0*b2 - a1*b3 + a2*b0 + a3*b1, a0*b3 + a1*b2 - a2*b1 + a3*b0])
th = 0.6; u = np.array([1., 2, 2]) / 3
q = np.r_[np.cos(th), np.sin(th) * u]; qbar = q * np.r_[1, -1, -1, -1]
Lq = np.array([qmul(q, e) for e in np.eye(4)]).T                  # v -> q v   (4x4)
Sq = np.array([qmul(qmul(q, e), qbar) for e in np.eye(4)]).T      # v -> q v q̄
check("left multiplication by a unit quaternion is a 4D rotation", np.allclose(Lq.T @ Lq, np.eye(4)) and np.isclose(np.linalg.det(Lq), 1))
lamL = np.linalg.eigvals(Lq[1:, 1:])
print("shadow of v -> qv on R^3:", np.round(lamL, 4), "  (cos θ =", round(np.cos(th), 4), ")")
check("its shadow on R^3: e^(±iθ) (plane ⊥ u, no leak) and cos θ (the axis u leaks)",
      np.allclose(sorted(np.angle(lamL[abs(lamL.imag) > 1e-9])), [-th, th]) and np.allclose(abs(lamL[abs(lamL.imag) > 1e-9]), 1)
      and np.allclose(lamL[abs(lamL.imag) < 1e-9].real, np.cos(th)))
check("the sandwich has no leak (B = C = 0) and rotates R^3 by 2θ about u",
      np.allclose(Sq[0, 1:], 0) and np.allclose(Sq[1:, 0], 0) and np.allclose(Sq[1:, 1:] @ u, u)
      and np.isclose(np.trace(Sq[1:, 1:]), 1 + 2 * np.cos(2 * th)))
check("q and -q give the same 3D rotation (double cover)",
      np.allclose(np.array([qmul(qmul(-q, e), -qbar) for e in np.eye(4)]).T, Sq))
# SU(2) and the Bloch sphere: i, j, k  <->  -iσx, -iσy, -iσz
sx, sy, sz = np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1., -1])
Uq = q[0] * np.eye(2) + q[1] * (-1j * sx) + q[2] * (-1j * sy) + q[3] * (-1j * sz)
r = np.array([0.3, -0.5, 0.6]); rho = 0.5 * (np.eye(2) + r[0] * sx + r[1] * sy + r[2] * sz)
rho2 = Uq @ rho @ Uq.conj().T
r2 = np.real([np.trace(rho2 @ sx), np.trace(rho2 @ sy), np.trace(rho2 @ sz)])
check("U ρ U* turns the Bloch vector exactly as the quaternion sandwich turns R^3", np.allclose(r2, Sq[1:, 1:] @ r))
""")

md(r"""
### Why pivoting matters **[Guide §9.1]**
Elimination without row swaps on $\begin{pmatrix}\varepsilon&1\\1&1\end{pmatrix}$ with a tiny $\varepsilon$:
""")

code(r"""
def lu_nopivot_solve(A, b):
    m = A[1, 0] / A[0, 0]                         # multiplier 1/eps
    u22 = A[1, 1] - m * A[0, 1]
    y2 = b[1] - m * b[0]
    x2 = y2 / u22; x1 = (b[0] - A[0, 1] * x2) / A[0, 0]
    return np.array([x1, x2])

for eps in [1e-4, 1e-10, 1e-20]:
    A2 = np.array([[eps, 1.], [1, 1]]); b2 = np.array([1., 2])
    print(f"eps={eps:.0e}:  no pivoting -> {lu_nopivot_solve(A2, b2)},   with pivoting -> {np.linalg.solve(A2, b2)}")
A2 = np.array([[1e-20, 1.], [1, 1]])
check("without pivoting, x1 is lost (computed 0 instead of ≈1)", np.isclose(lu_nopivot_solve(A2, np.array([1., 2]))[0], 0))
# bounded multipliers are not the whole story: Wilkinson's growth example
n = 20; W = np.eye(n) - np.tril(np.ones((n, n)), -1); W[:, -1] = 1
Pw, Lw, Uw = sla.lu(W)
print(f"Wilkinson n={n}: max|l_ij| = {abs(Lw).max():.0f},  growth factor max|u|/max|a| = {abs(Uw).max() / abs(W).max():.0f}")
check("partial pivoting: all |l_ij| <= 1, yet growth factor = 2^(n-1)", abs(Lw).max() <= 1 and np.isclose(abs(Uw).max(), 2 ** (n - 1)))
""")

md(r"""
### Do the flop counts hold? (Exercise 5) **[Guide §9.6]**
Timing on your machine. Expect Cholesky < LU < QR < eigh < SVD. Ratios are only indicative, because memory traffic matters as much as flops.
""")

code(r"""
def timeit(f, reps=3):
    best = np.inf
    for _ in range(reps):
        t0 = time.perf_counter(); f(); best = min(best, time.perf_counter() - t0)
    return best

ns = [200, 400, 800, 1600]
methods = {"Cholesky": np.linalg.cholesky, "LU": sla.lu_factor, "QR": np.linalg.qr,
           "eigh": np.linalg.eigh, "SVD": np.linalg.svd}
times = {m: [] for m in methods}
for n in ns:
    B = rng.standard_normal((n, n)); An = B.T @ B + n * np.eye(n)
    for m, f in methods.items():
        times[m].append(timeit(lambda: f(An)))
fig, ax = plt.subplots(figsize=(6, 3.5))
for m in methods:
    ax.loglog(ns, times[m], "o-", label=m)
ax.set_xlabel("n"); ax.set_ylabel("seconds"); ax.legend(); plt.show()
print("time relative to Cholesky at n=1600:",
      {m: round(times[m][-1] / times["Cholesky"][-1], 1) for m in methods})
check("Cholesky is the fastest of the five at n=1600", min(times, key=lambda m: times[m][-1]) == "Cholesky")
""")

# =====================================================================
md(r"""
---
## Part 4 — The SVD **[Guide §10–11]**
Every matrix: $A=U\Sigma V^\top$. Here is the worked example $A=\begin{pmatrix}3&0\\4&5\end{pmatrix}$ and the rotate–stretch–rotate picture.
""")
md(r"""
### 🎛️ Discovering the SVD from the ellipse **[Guide §10.1]**
Sweep a unit vector $\mathbf v(\theta)$ around the circle. The longest stretch $\max\|A\mathbf v\|$ *is* $\sigma_1$, its input direction *is* $\mathbf v_1$, and the shortest stretch comes from the perpendicular input.
""")

code(r"""
A_sw = np.array([[3., 0], [4, 5]])
TH = np.linspace(0, 2 * np.pi, 721); VV = np.vstack([np.cos(TH), np.sin(TH)]); NR = np.linalg.norm(A_sw @ VV, axis=0)

def sweep(theta=20):
    t = np.deg2rad(theta); v = np.array([np.cos(t), np.sin(t)]); w = A_sw @ v
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6), gridspec_kw=dict(width_ratios=[1, 1.2, 1.6]))
    ax[0].plot(*CIRCLE, color=GREY); ax[0].annotate("", v, (0, 0), arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=2))
    axes_equal(ax[0], 1.4); ax[0].set_title(r"input $\mathbf{v}(\theta)$")
    ax[1].plot(*(A_sw @ CIRCLE), color=BLUE); ax[1].annotate("", w, (0, 0), arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=2))
    axes_equal(ax[1], 7.5); ax[1].set_title(r"output $A\mathbf{v}(\theta)$")
    ax[2].plot(np.degrees(TH), NR, color=BLUE); ax[2].plot(theta, np.linalg.norm(w), "o", color=ORANGE, ms=8)
    ax[2].set_xlabel("theta (degrees)"); ax[2].set_title(f"stretch = {np.linalg.norm(w):.4f}")
    plt.tight_layout(); plt.show()
interact(sweep, theta=IntSlider(value=20, min=0, max=360, step=1));
""")

code(r"""
s_sw = np.linalg.svd(A_sw, compute_uv=False)
check("max stretch over the circle = sigma_1 = 3*sqrt(5)", np.isclose(NR.max(), s_sw[0], atol=1e-4))
check("min stretch over the circle = sigma_2 = sqrt(5)", np.isclose(NR.min(), s_sw[1], atol=1e-4))
t1 = TH[np.argmax(NR)] % np.pi; t2 = TH[np.argmin(NR)] % np.pi
check("longest and shortest axes come from perpendicular inputs (45° and 135°)",
      np.isclose(np.degrees(t1), 45, atol=0.5) and np.isclose(np.degrees(t2), 135, atol=0.5))
v1 = np.array([1, 1]) / np.sqrt(2); w = np.array([-1, 1]) / np.sqrt(2)
check("Step 3: A v1 is perpendicular to A w for w ⊥ v1", np.isclose((A_sw @ v1) @ (A_sw @ w), 0))
check("Step 2: v1 is an eigenvector of A^T A with eigenvalue sigma_1^2 = 45", np.allclose(A_sw.T @ A_sw @ v1, 45 * v1))
""")


code(r"""
A = np.array([[3., 0], [4, 5]])
U, s, Vt = np.linalg.svd(A)
check("sigma = (3*sqrt5, sqrt5)", np.allclose(s, [3 * np.sqrt(5), np.sqrt(5)]))
check("sigma1*sigma2 = |det A| = 15", np.isclose(s.prod(), 15))
check("kappa_2 = 3", np.isclose(s[0] / s[1], 3))
check("A v_i = sigma_i u_i", np.allclose(A @ Vt.T, U * s))

Vt_ = np.array([[1, 1], [1, -1]]) / np.sqrt(2); U_ = np.array([[1, 3], [3, -1]]) / np.sqrt(10)
S_ = np.diag([np.sqrt(45), np.sqrt(5)])
stages = [(np.eye(2), "unit circle"), (Vt_, r"after $V^\top$"), (S_ @ Vt_, r"after $\Sigma$"), (A, r"after $U$: $A$")]

def svd_stage(stage=3):
    M, title = stages[stage]
    fig, ax = plt.subplots(figsize=(4, 4))
    P = M @ CIRCLE; ax.fill(*P, color="#dbe7f3"); ax.plot(*P, color=BLUE, lw=2)
    for v, col in [(Vt_[0], ORANGE), (Vt_[1], GREEN)]:
        w = M @ v; ax.annotate("", w, (0, 0), arrowprops=dict(arrowstyle="-|>", color=col, lw=2))
    axes_equal(ax, 7.5 if stage >= 2 else 1.6); ax.set_title(title); plt.show()

interact(svd_stage, stage=IntSlider(value=3, min=0, max=3));
""")

md(r"""
### 🎛️ Best low-rank approximation (Eckart–Young) **[Guide §10.6]**
""")

code(r"""
n = 200; g = np.linspace(-1, 1, n); Xg, Yg = np.meshgrid(g, g)
IMG = (np.exp(-((Xg - .3) ** 2 + (Yg + .2) ** 2) * 8) + .6 * ((abs(Xg + .45) < .25) & (abs(Yg - .4) < .3))
       + .5 * (np.hypot(Xg + .2, Yg + .45) < .22) + .25 * np.sin(6 * Xg) * np.cos(4 * Yg)
       + .4 * ((Yg - Xg > .55) & (Yg - Xg < .65)))
Ui, si, Vti = np.linalg.svd(IMG)

def lowrank(k=20):
    Ak = (Ui[:, :k] * si[:k]) @ Vti[:k]
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4), gridspec_kw=dict(width_ratios=[1, 1, 1.3]))
    ax[0].imshow(IMG, cmap="cividis"); ax[0].set_title("original"); ax[0].axis("off")
    ax[1].imshow(Ak, cmap="cividis"); ax[1].set_title(f"rank {k}"); ax[1].axis("off")
    ax[2].semilogy(si[:80], "o", ms=3, color=BLUE); ax[2].axvline(k, color=ORANGE); ax[2].set_title("singular values")
    plt.tight_layout(); plt.show()
    err2 = np.linalg.norm(IMG - Ak, 2)
    print(f"||A - A_k||_2 = {err2:.6f}  vs  sigma_(k+1) = {si[k]:.6f};  storage {k*(2*n+1)} instead of {n*n} numbers")

interact(lowrank, k=IntSlider(value=20, min=1, max=60));
""")

code(r"""
k = 7; Ak = (Ui[:, :k] * si[:k]) @ Vti[:k]
check("Eckart-Young: spectral error = sigma_(k+1)", np.isclose(np.linalg.norm(IMG - Ak, 2), si[k]))
check("Frobenius error = sqrt(sum of the remaining sigma^2)", np.isclose(np.linalg.norm(IMG - Ak), np.sqrt(np.sum(si[k:] ** 2))))
Lr = np.linalg.cholesky(A_RUN)
check("running example: kappa(A) = kappa(L)^2 ≈ 6566", np.isclose(np.linalg.cond(A_RUN), np.linalg.cond(Lr) ** 2)
      and abs(np.linalg.cond(A_RUN) - 6566) < 1)
""")

# =====================================================================
md(r"""
---
## Part 5 — Gram matrices **[Guide §12]**
$A^\top A$ is always symmetric and PSD. It is PD only for full column rank, and it keeps the **singular values** (squared), **not the eigenvalues**.
""")

code(r"""
A = np.array([[1., 1], [0, 1]])          # shear
G = A.T @ A
print("eigenvalues of A:  ", np.linalg.eigvals(A).real)
print("singular values:   ", np.linalg.svd(A, compute_uv=False))
print("eigenvalues of A^T A:", np.linalg.eigvalsh(G))
phi = (1 + np.sqrt(5)) / 2
check("shear: eigenvalues are 1, 1", np.allclose(np.linalg.eigvals(A), [1, 1]))
check("shear: singular values are the golden ratio and its inverse", np.allclose(np.linalg.svd(A, compute_uv=False), [phi, 1 / phi]))
Q, _ = np.linalg.qr(rng.standard_normal((2, 2)))
check("Gram forgets the output rotation: (QA)^T(QA) = A^T A", np.allclose((Q @ A).T @ (Q @ A), G))
B = np.array([[1., 2], [0.5, 1]])
check("rank-1 A: A^T A is PSD but singular", np.isclose(np.linalg.eigvalsh(B.T @ B).min(), 0, atol=1e-12))
check("Exercise 12: [[2,1],[0,2]] has eigenvalues 2,2 but sigma ≈ 2.56, 1.56",
      np.allclose(np.linalg.svd([[2., 1], [0, 2]], compute_uv=False), [2.5616, 1.5616], atol=1e-4))
""")

md(r"""
### 🎛️ Think with $A^\top A$, compute with $A$: the Läuchli matrix
$X=\begin{pmatrix}1&1\\\varepsilon&0\\0&\varepsilon\end{pmatrix}$. Least squares for $\mathbf y=X(1,1)^\top$ via the normal equations vs. QR. Watch what happens as $\varepsilon$ falls below $\sqrt{u}\approx10^{-8}$.
""")

code(r"""
def lauchli(log_eps=-6.0):
    eps = 10 ** log_eps
    X = np.array([[1, 1], [eps, 0], [0, eps]]); beta_true = np.array([1., 1]); y = X @ beta_true
    try:
        Lg = np.linalg.cholesky(X.T @ X)
        b_ne = sla.cho_solve((Lg, True), X.T @ y); ne = f"{np.linalg.norm(b_ne - beta_true):.1e}"
    except np.linalg.LinAlgError:
        ne = "FAILS (X^T X numerically singular)"
    Qx, Rx = np.linalg.qr(X); b_qr = sla.solve_triangular(Rx, Qx.T @ y)
    print(f"eps = {eps:.0e}, cond(X) = {np.linalg.cond(X):.1e}, cond(X^T X) ≈ {np.linalg.cond(X)**2:.1e}")
    print(f"   error, normal equations + Cholesky: {ne}")
    print(f"   error, QR on X directly:            {np.linalg.norm(b_qr - beta_true):.1e}")

interact(lauchli, log_eps=FloatSlider(value=-6, min=-10, max=-2, step=0.5));
""")

code(r"""
eps = 1e-8; X = np.array([[1, 1], [eps, 0], [0, eps]])
check("eps=1e-8: X^T X rounds to the singular [[1,1],[1,1]]", np.array_equal(X.T @ X, np.ones((2, 2))))
_, Rx = np.linalg.qr(X)
check("QR still recovers |r22| = sqrt(2)*eps", np.isclose(abs(Rx[1, 1]), np.sqrt(2) * eps))
""")

# =====================================================================
md(r"""
---
## Part 6 — Geometry of SPD matrices **[Guide §13–16]**
### 🎛️ Where do matrices add? **[Guide §13.3]**
Covariances add when uncertainties accumulate. Precisions add when information accumulates, and the precision sum lies **inside** the intersection of the two ellipses.
""")

code(r"""
def add_demo(angle=30, elong=10.0):
    th = np.deg2rad(angle); Q = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    S1 = Q @ np.diag([np.sqrt(elong) * 0.8, 0.8 / np.sqrt(elong)]) @ Q.T; S2 = np.diag([0.8, 3.0])
    A1, A2 = np.linalg.inv(S1), np.linalg.inv(S2)
    gr = np.linspace(-4, 4, 400); Xg, Yg = np.meshgrid(gr, gr); P = np.stack([Xg, Yg])
    q = lambda M: np.einsum("i...,ij,j...->...", P, M, P)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.4))
    for a in ax:
        a.plot(*ellipse(S1), color=BLUE); a.plot(*ellipse(S2), color=GREEN); axes_equal(a, 4)
    ax[0].plot(*ellipse(S1 + S2), color=ORANGE, lw=2.5); ax[0].set_title(r"$\Sigma_1+\Sigma_2$ (covariances add)")
    ax[1].contourf(Xg, Yg, ((q(A1) <= 1) & (q(A2) <= 1)).astype(float), levels=[.5, 1.5], colors=["#d9e6f2"])
    Ss = np.linalg.inv(A1 + A2)
    ax[1].plot(*ellipse(Ss), color=ORANGE, lw=2.5); ax[1].plot(*ellipse(Ss, r=np.sqrt(2)), "--", color=ORANGE)
    ax[1].set_title(r"$A_1+A_2$ (precisions add); shaded: $E_1\cap E_2$"); plt.tight_layout(); plt.show()

interact(add_demo, angle=IntSlider(value=30, min=0, max=90, step=5), elong=FloatSlider(value=10, min=1, max=40));
""")

code(r"""
# sandwich  {y^T(A1+A2)y <= 1}  ⊆  E1 ∩ E2  ⊆  {y^T(A1+A2)y <= 2}, checked on random points
th = np.pi / 6; Q = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
A1 = np.linalg.inv(Q @ np.diag([6., .6]) @ Q.T); A2 = np.linalg.inv(np.diag([.8, 3.]))
Yp = rng.uniform(-4, 4, (2, 200_000)); qf = lambda M: np.einsum("in,ij,jn->n", Yp, M, Yp)
inner = qf(A1 + A2) <= 1; inter = (qf(A1) <= 1) & (qf(A2) <= 1); outer = qf(A1 + A2) <= 2
check("inner ellipse ⊆ intersection", np.all(inter[inner]))
check("intersection ⊆ sqrt(2)-scaled ellipse", np.all(outer[inter]))
""")

md(r"""
### 🎛️ Bayesian update = precisions add **[Guide §14]**
Prior $\mathcal N\!\left(\mathbf 0,\begin{pmatrix}2&1\\1&2\end{pmatrix}\right)$. Observe $y=x_1+\varepsilon$ with noise variance $R$.
""")

code(r"""
S0 = np.array([[2., 1], [1, 2]]); H = np.array([[1., 0]])
def bayes(y=3.0, R=1.0):
    K = np.linalg.inv(S0) + H.T @ H / R               # precisions add
    Sp = np.linalg.inv(K); mp = Sp @ (H.T[:, 0] * y / R)
    fig, ax = plt.subplots(figsize=(5, 4.6))
    for r, al in [(1, 1), (2, .4)]:
        ax.plot(*ellipse(S0, r=r), color=GREY, alpha=al); ax.plot(*ellipse(Sp, mp, r=r), color=BLUE, alpha=al)
    ax.axvline(y, color=ORANGE); ax.axvspan(y - np.sqrt(R), y + np.sqrt(R), color=ORANGE, alpha=.12)
    ax.plot(*mp, "o", color=BLUE); axes_equal(ax, 5); ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$"); plt.show()
    print("posterior mean", mp, "\nposterior cov\n", Sp)
interact(bayes, y=FloatSlider(value=3, min=-4, max=4, step=0.25), R=FloatLogSlider(value=1, base=10, min=-2, max=1.5));
""")

code(r"""
K = np.linalg.inv(S0) + H.T @ H; Sp = np.linalg.inv(K)
check("worked example: posterior cov = [[2,1],[1,5]]/3", np.allclose(Sp, np.array([[2, 1], [1, 5]]) / 3))
check("worked example: posterior mean = (2, 1)", np.allclose(Sp @ np.array([3., 0]), [2, 1]))
G = S0 @ H.T @ np.linalg.inv(H @ S0 @ H.T + 1)
check("Kalman (covariance) form agrees", np.allclose(Sp, S0 - G @ H @ S0))
# conditioning = Cholesky: l_kk^2 = Var(x_k | x_1..x_{k-1})
L = np.linalg.cholesky(A_RUN)
v2 = A_RUN[1, 1] - A_RUN[1, 0] ** 2 / A_RUN[0, 0]
S12 = A_RUN[:2, :2]; v3 = A_RUN[2, 2] - A_RUN[2, :2] @ np.linalg.solve(S12, A_RUN[:2, 2])
check("l_22^2 = Var(x2|x1) = 1", np.isclose(L[1, 1] ** 2, v2) and np.isclose(v2, 1))
check("l_33^2 = Var(x3|x1,x2) = 9  (Exercise 7)", np.isclose(L[2, 2] ** 2, v3) and np.isclose(v3, 9))
""")

md(r"""
### 🎛️ Shadow and slice: marginal vs conditional **[Guide §14.2, Figure 18]**
For $\Sigma=\begin{pmatrix}\Sigma_{bb}&\Sigma_{ba}\\\Sigma_{ab}&\Sigma_{aa}\end{pmatrix}=\begin{pmatrix}4&3\\3&4\end{pmatrix}$ the **shadow** of the 1-sd ellipse on the $x_a$-axis has half-width $\sqrt{\Sigma_{aa}}=2$ (the marginal). The **slice** through the centre has half-width $\sqrt S$, with the Schur complement $S=\Sigma_{aa}-\Sigma_{ab}\Sigma_{bb}^{-1}\Sigma_{ba}=1.75$ (the conditional). Move the observed $x_b$: the red slice slides along the regression line but keeps its width.
""")

code(r"""
SIG = np.array([[4., 3], [3, 4]])                    # order (x_b, x_a)
S_schur = SIG[1, 1] - SIG[1, 0] ** 2 / SIG[0, 0]

def shadow_slice(xb=1.6):
    ma = SIG[1, 0] / SIG[0, 0] * xb; sc = np.sqrt(S_schur); sa = np.sqrt(SIG[1, 1])
    fig, ax = plt.subplots(figsize=(5, 4.6))
    ax.fill(*ellipse(SIG), color=BLUE, alpha=.08); ax.plot(*ellipse(SIG), color=BLUE)
    xs = np.array([-3.2, 3.2]); ax.plot(xs, SIG[1, 0] / SIG[0, 0] * xs, "--", color=GREY, lw=1, label="regression line")
    ax.plot([-3, -3], [-sa, sa], color=ORANGE, lw=5, label=r"shadow $\pm\sqrt{\Sigma_{aa}}$")
    ax.plot([0, 0], [-sc, sc], color=GREEN, lw=4, label=r"central slice $\pm\sqrt{S}$")
    ax.axvline(xb, color=RED, lw=.8, ls=":"); ax.plot([xb, xb], [ma - sc, ma + sc], color=RED, lw=4, label=r"given $x_b$")
    axes_equal(ax, 3.4); ax.set_xlabel("$x_b$ (observed)"); ax.set_ylabel("$x_a$"); ax.legend(fontsize=7.5, loc="lower right"); plt.show()
    print(f"x_a | x_b = {xb:.2f}  ~  N({ma:.3f}, {S_schur})     marginal x_a ~ N(0, {SIG[1, 1]})")
interact(shadow_slice, xb=FloatSlider(value=1.6, min=-2.5, max=2.5, step=0.1));
""")

code(r"""
check("Schur complement S = 4 - 9/4 = 1.75", np.isclose(S_schur, 1.75))
check("slice = 1 / (Σ^-1)_aa  (centre slice of the ellipse)", np.isclose(S_schur, 1 / np.linalg.inv(SIG)[1, 1]))
check("slice ≤ shadow: S ≤ Σ_aa", S_schur <= SIG[1, 1])
step = SIG - np.outer(SIG[:, 0], SIG[:, 0]) / SIG[0, 0]   # one right-looking Cholesky step
check("one Cholesky step leaves exactly S, and l_22^2 = S", np.isclose(step[1, 1], S_schur) and np.isclose(np.linalg.cholesky(SIG)[1, 1] ** 2, S_schur))
Z = rng.multivariate_normal([0, 0], SIG, size=1_000_000); near = Z[np.abs(Z[:, 0] - 1.6) < 0.03, 1]
print(f"Monte Carlo: {near.size} samples with x_b ≈ 1.6 -> mean {near.mean():.3f}, variance {near.var():.3f}")
check("Monte Carlo conditioning matches N(1.2, 1.75)", abs(near.mean() - 1.2) < 0.05 and abs(near.var() - 1.75) < 0.1)
""")

md(r"""
### 🎛️ Ridge regression shrinks along the short data axes **[Guide §15]**
""")

code(r"""
th = np.deg2rad(30); Q = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
Xd = rng.standard_normal((200, 2)) * np.array([2.0, 0.6]) @ Q.T; Xd -= Xd.mean(0)
yd = Xd @ np.array([1., 1.5]) + 0.7 * rng.standard_normal(200)
Ud, sd_, Vtd = np.linalg.svd(Xd, full_matrices=False)
ridge = lambda lam: Vtd.T @ ((sd_ / (sd_ ** 2 + lam)) * (Ud.T @ yd))
path = np.array([ridge(l) for l in np.logspace(-1, 4.5, 200)])

def ridge_demo(log_lam=1.5):
    lam = 10 ** log_lam; b = ridge(lam)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].plot(*path.T, color=BLUE); ax[0].plot(*ridge(0), "o", color=BLUE, label="OLS")
    ax[0].plot(*b, "o", color=ORANGE, ms=8, label=fr"ridge, $\lambda$={lam:.1f}"); ax[0].plot(0, 0, "k+")
    ax[0].set_aspect("equal"); ax[0].legend(); ax[0].set_title("coefficient path")
    f = sd_ ** 2 / (sd_ ** 2 + lam)
    ax[1].bar([r"long axis $\sigma_1$", r"short axis $\sigma_2$"], f, color=[BLUE, GREEN]); ax[1].set_ylim(0, 1.05)
    ax[1].set_title(r"filter factors $\sigma_i^2/(\sigma_i^2+\lambda)$"); plt.tight_layout(); plt.show()
interact(ridge_demo, log_lam=FloatSlider(value=1.5, min=-1, max=4.5, step=0.1));
""")

code(r"""
lam = 10.0
check("ridge via SVD = ridge via (X^T X + lam I)^-1 X^T y  (precisions add)",
      np.allclose(ridge(lam), np.linalg.solve(Xd.T @ Xd + lam * np.eye(2), Xd.T @ yd)))
f = sd_ ** 2 / (sd_ ** 2 + lam)
check("the short axis is shrunk more than the long axis", f[1] < f[0])
""")

md(r"""
### Kernels and the Schur product theorem **[Guide §16]**
""")

code(r"""
Xk = rng.standard_normal((40, 3))
D2 = ((Xk[:, None, :] - Xk[None, :, :]) ** 2).sum(-1)
K_rbf = np.exp(-0.5 * D2); K_lin = Xk @ Xk.T; K_poly = (1 + K_lin) ** 2
for name, K in [("sum RBF + linear", K_rbf + K_lin), ("product RBF * linear", K_rbf * K_lin),
                ("polynomial (1 + x^T x')^2", K_poly), ("Exercise 9: (1+x^T x')^2 * exp(-||x-x'||^2)", K_poly * np.exp(-D2))]:
    check(f"{name}: min eigenvalue {np.linalg.eigvalsh(K).min():.2e} >= 0", np.linalg.eigvalsh(K).min() > -1e-9)
a, bvec = rng.standard_normal(5), rng.standard_normal(5)
check("rank-one identity (a a^T)∘(b b^T) = (a∘b)(a∘b)^T", np.allclose(np.outer(a, a) * np.outer(bvec, bvec), np.outer(a * bvec, a * bvec)))
""")

md(r"""
### Three things named Schur **[Guide §14.2, box]**
One check each for the Schur **complement** (block elimination), the Schur **decomposition** $A=QTQ^*$ (eigenvalues of general matrices) and the Schur **product theorem** (kernels).
""")

code(r"""
# 1. complement: eliminate the first block of the running example
A11, A12, A22 = A_RUN[:1, :1], A_RUN[:1, 1:], A_RUN[1:, 1:]
S_run = A22 - A12.T @ np.linalg.solve(A11, A12)
check("complement: det A = det A11 · det S  (= 36, the chain rule behind log det)",
      np.isclose(np.linalg.det(A_RUN), np.linalg.det(A11) * np.linalg.det(S_run)) and np.isclose(np.linalg.det(A_RUN), 36))
check("complement: the lower-right block of A^-1 is S^-1  (precision of the rest)", np.allclose(np.linalg.inv(A_RUN)[1:, 1:], np.linalg.inv(S_run)))
# 2. decomposition: any square matrix, complex Schur form
M = rng.standard_normal((5, 5)); T, Qs = sla.schur(M, output="complex")
check("decomposition: M = Q T Q*, Q unitary, T upper triangular with the eigenvalues on its diagonal",
      np.allclose(Qs @ T @ Qs.conj().T, M) and np.allclose(Qs.conj().T @ Qs, np.eye(5)) and np.allclose(np.tril(T, -1), 0)
      and all(np.min(abs(np.linalg.eigvals(M) - t)) < 1e-8 for t in np.diag(T)))
# 3. product theorem: entrywise product of two PSD matrices
B1, B2 = rng.standard_normal((6, 3)), rng.standard_normal((6, 4))
check("product theorem: (B1 B1^T) ∘ (B2 B2^T) is PSD", np.linalg.eigvalsh((B1 @ B1.T) * (B2 @ B2.T)).min() > -1e-10)
""")

# =====================================================================
md(r"""
---
## Part 7 — Riemannian geometry & natural gradient **[Guide §17–19]**
Every square root below is a **Cholesky** factor, because affine invariance allows any square root.
""")

code(r"""
def whiten(S1, S2):
    L = np.linalg.cholesky(S1)
    Y = sla.solve_triangular(L, S2, lower=True)
    return L, sla.solve_triangular(L, Y.T, lower=True).T        # L^-1 S2 L^-T

def riemann_dist(S1, S2):
    lam = np.linalg.eigvalsh(whiten(S1, S2)[1])
    return np.sqrt(0.5 * np.sum(np.log(lam) ** 2))

def geodesic(S1, S2, t):
    L, M = whiten(S1, S2); w, U = np.linalg.eigh(M)
    return L @ (U * w ** t) @ U.T @ L.T

S1 = np.diag([4.0, 0.25]); th = np.pi / 2.2
Q = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]); S2 = Q @ S1 @ Q.T

def interp(t=0.5):
    E = (1 - t) * S1 + t * S2; G = geodesic(S1, S2, t)
    fig, ax = plt.subplots(1, 2, figsize=(9, 4.2))
    for a, M, name in [(ax[0], E, "Euclidean"), (ax[1], G, "geodesic")]:
        a.plot(*ellipse(S1), color=GREY, lw=.8); a.plot(*ellipse(S2), color=GREY, lw=.8)
        a.plot(*ellipse(M), color=ORANGE if name == "Euclidean" else GREEN, lw=2.5)
        axes_equal(a, 2.3); a.set_title(f"{name}:  det = {np.linalg.det(M):.3f}")
    plt.tight_layout(); plt.show()
interact(interp, t=FloatSlider(value=0.5, min=0, max=1, step=0.05));
""")

code(r"""
G = geodesic(S1, S2, 0.5)
check("geometric mean keeps det = sqrt(det1 det2) = 1", np.isclose(np.linalg.det(G), 1))
check("Euclidean mean swells: det ≈ 4.44", np.isclose(np.linalg.det((S1 + S2) / 2), 4.444, atol=1e-3))
check("midpoint halves the distance", np.isclose(riemann_dist(S1, G), riemann_dist(S1, S2) / 2))
M = rng.standard_normal((2, 2)) + 2 * np.eye(2)
check("affine invariance d(M S1 M^T, M S2 M^T) = d(S1, S2)", np.isclose(riemann_dist(M @ S1 @ M.T, M @ S2 @ M.T), riemann_dist(S1, S2)))
check("inversion invariance", np.isclose(riemann_dist(np.linalg.inv(S1), np.linalg.inv(S2)), riemann_dist(S1, S2)))
A8, B8 = np.diag([4., 1]), np.diag([1., 4])
check("Exercise 8: mean of diag(4,1), diag(1,4) is diag(2,2), d = ln 4",
      np.allclose(geodesic(A8, B8, .5), 2 * np.eye(2)) and np.isclose(riemann_dist(A8, B8), np.log(4)))
""")

md(r"""
### 🎛️ Natural vs. Euclidean gradient: fitting a covariance **[Guide §19.3]**
Loss $\mathcal L(\Sigma)=\tfrac12\log\det\Sigma+\tfrac12\operatorname{tr}(\Sigma^{-1}\hat S)$ with $\kappa(\hat S)=100$, starting from $I$.
""")

code(r"""
th = np.deg2rad(25); Q = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
Shat = Q @ np.diag([4.0, 0.04]) @ Q.T

def ngd_step(S, eta, geo=False):
    if not geo:
        return S - eta * (S - Shat)
    R = np.linalg.cholesky(S); Mw = whiten(S, Shat)[1]
    return R @ sla.expm(-eta * (np.eye(2) - Mw)) @ R.T

def egd_step(S, eta):
    Si = np.linalg.inv(S); return S - eta * 0.5 * Si @ (S - Shat) @ Si

def run(step, T=40):
    S = np.eye(2); d = [riemann_dist(S, Shat)]
    for _ in range(T):
        S = step(S)
        if np.linalg.eigvalsh(S).min() <= 0:
            d.append(np.nan); break
        d.append(riemann_dist(S, Shat))
    return np.array(d)

def race(log_eta_euclid=-2.3, eta_nat=0.5):
    fig, ax = plt.subplots(figsize=(7, 3.5))
    e = run(lambda S: egd_step(S, 10 ** log_eta_euclid))
    ax.semilogy(np.maximum(e, 1e-16), color=GREY, lw=2, label=f"Euclidean, eta={10**log_eta_euclid:.4f}")
    ax.semilogy(np.maximum(run(lambda S: ngd_step(S, eta_nat)), 1e-16), color=GREEN, lw=2, label=f"natural additive, eta={eta_nat}")
    ax.semilogy(np.maximum(run(lambda S: ngd_step(S, 1.0, True)), 1e-16), color=BLUE, lw=2, label="natural geodesic, eta=1")
    ax.set_ylim(1e-16, 10); ax.set_xlabel("iteration"); ax.set_ylabel("distance to optimum"); ax.legend(fontsize=8); plt.show()
    if np.isnan(e).any():
        print(f"Euclidean GD LEFT THE SPD CONE after {np.where(np.isnan(e))[0][0]} steps")
interact(race, log_eta_euclid=FloatSlider(value=-2.3, min=-3, max=-0.5, step=0.1), eta_nat=FloatSlider(value=0.5, min=0.1, max=1.0, step=0.1));
""")

code(r"""
check("natural additive step with eta=1 reaches S-hat in one step", np.allclose(ngd_step(np.eye(2), 1.0), Shat))
check("geodesic eta=1 does NOT land exactly on S-hat after one step", not np.allclose(ngd_step(np.eye(2), 1.0, True), Shat))
d = run(lambda S: ngd_step(S, 1.0, True))
check("...but converges to machine precision within ~10 steps (quadratic)", d[10] < 1e-12)
check("Euclidean GD with eta=0.05 leaves the cone (at step 23)", np.isnan(run(lambda S: egd_step(S, 0.05), 60)).any())
""")

# =====================================================================
md(r"""
---
## Part 8 — Large-scale methods **[Guide §20–22]**
### 🎛️ Steepest descent vs. conjugate gradients on an ellipse
""")

code(r"""
th = np.deg2rad(30); Q = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
A2 = Q @ np.diag([1., 12.]) @ Q.T; x0 = Q @ np.array([-2.6, 0.32])

def sd_path(n):
    x = x0.copy(); P = [x.copy()]
    for _ in range(n):
        r = -(A2 @ x); x = x + (r @ r) / (r @ A2 @ r) * r; P.append(x.copy())
    return np.array(P)

def cg_path():
    x = x0.copy(); P = [x.copy()]; r = -(A2 @ x); p = r.copy()
    for _ in range(2):
        a = (r @ r) / (p @ A2 @ p); x = x + a * p; P.append(x.copy())
        rn = r - a * (A2 @ p); p = rn + (rn @ rn) / (r @ r) * p; r = rn
    return np.array(P)

gr = np.linspace(-3, 3, 300); Xg, Yg = np.meshgrid(gr, gr)
F = 0.5 * (A2[0, 0] * Xg ** 2 + 2 * A2[0, 1] * Xg * Yg + A2[1, 1] * Yg ** 2)
def sd_vs_cg(steps=6):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for a, P, c, t in [(ax[0], sd_path(steps), RED, f"steepest descent, {steps} steps"),
                       (ax[1], cg_path()[:min(steps, 2) + 1], GREEN, "CG (done after 2 steps)")]:
        a.contour(Xg, Yg, F, levels=np.geomspace(.05, 40, 12), colors=[GREY], linewidths=.7)
        a.plot(*P.T, "o-", color=c); a.plot(0, 0, "k*", ms=10); a.set_aspect("equal"); a.set_title(t)
    plt.tight_layout(); plt.show()
interact(sd_vs_cg, steps=IntSlider(value=6, min=1, max=25));
""")

code(r"""
P = cg_path()
check("CG solves the 2-D problem exactly in 2 steps", np.allclose(P[-1], 0, atol=1e-12))
check("CG directions are A-conjugate = orthogonal after whitening (Exercise 10)",
      np.isclose((P[1] - P[0]) @ A2 @ (P[2] - P[1]), 0, atol=1e-10))
""")

md(r"""
### 🎛️ Pivoted Cholesky as a preconditioner **[Guide §21]**
Kernel system $(K+\sigma^2I)\mathbf x=\mathbf b$ with $n=2000$ and $\kappa\approx2.5\cdot10^4$.
""")

code(r"""
def cg(matvec, b, tol=1e-10, maxiter=1000, precond=None):
    x = np.zeros_like(b); r = b.copy(); z = precond(r) if precond else r
    p = z.copy(); rz = r @ z; hist = [np.linalg.norm(r)]
    for _ in range(maxiter):
        Ap = matvec(p); alpha = rz / (p @ Ap)
        x += alpha * p; r -= alpha * Ap; hist.append(np.linalg.norm(r))
        if hist[-1] < tol * hist[0]: break
        z = precond(r) if precond else r; rz_new = r @ z
        p = z + (rz_new / rz) * p; rz = rz_new
    return x, np.array(hist)

def pivoted_cholesky(K, k, tol=1e-12):
    n = K.shape[0]; d = np.diag(K).astype(float).copy(); L = np.zeros((n, k)); piv = []
    for j in range(k):
        i = int(np.argmax(d))
        if d[i] <= tol: return L[:, :j], piv
        piv.append(i); L[:, j] = (K[:, i] - L[:, :j] @ L[i, :j]) / np.sqrt(d[i]); d -= L[:, j] ** 2
    return L, piv

def woodbury(L, s2):
    C = np.linalg.cholesky(s2 * np.eye(L.shape[1]) + L.T @ L)
    return lambda r: (r - L @ np.linalg.solve(C.T, np.linalg.solve(C, L.T @ r))) / s2

def rbf(X1, X2, ell, sf2=1.0):
    return sf2 * np.exp(-0.5 * (X1[:, None] - X2[None, :]) ** 2 / ell ** 2)

Xn = np.sort(rng.uniform(0, 10, 2000)); s2 = 1e-2
def precond_demo(k=20, ell=0.5):
    K = rbf(Xn, Xn, ell); An = K + s2 * np.eye(len(Xn)); bn = np.ones(len(Xn))
    _, h0 = cg(lambda v: An @ v, bn)
    Lk, _ = pivoted_cholesky(K, k); _, h1 = cg(lambda v: An @ v, bn, precond=woodbury(Lk, s2))
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    ax.semilogy(h0 / h0[0], color=GREY, lw=2, label=f"no preconditioner: {len(h0)-1} it.")
    ax.semilogy(h1 / h1[0], color=ORANGE, lw=2, label=f"pivoted Cholesky k={k}: {len(h1)-1} it.")
    ax.set_xlabel("CG iteration"); ax.set_ylabel("relative residual"); ax.legend(); plt.show()
    print(f"trace error of rank-{k} approximation: {np.trace(K) - np.sum(Lk**2):.2e}")
interact(precond_demo, k=IntSlider(value=20, min=1, max=80), ell=Dropdown(options=[0.2, 0.5, 1.0], value=0.5));
""")

code(r"""
K = rbf(Xn, Xn, 0.5); An = K + s2 * np.eye(len(Xn)); bn = np.ones(len(Xn)); x_ref = np.linalg.solve(An, bn)
Lk, _ = pivoted_cholesky(K, 50); xp, hp = cg(lambda v: An @ v, bn, precond=woodbury(Lk, s2))
check("preconditioned CG (k=50) converges in a handful of iterations", len(hp) - 1 <= 5)
check("...to the dense solution", np.allclose(xp, x_ref, rtol=1e-6))
Lfull, piv = pivoted_cholesky(K, 50)
check("pivoted Cholesky = Nystrom with the pivots as landmarks",
      np.allclose(Lfull @ Lfull.T, K[:, piv] @ np.linalg.solve(K[np.ix_(piv, piv)], K[piv, :]), atol=1e-6))
""")

md(r"""
### 🎛️ Fill-in depends on the ordering **[Guide §22]**
Cholesky of a 2-D grid Laplacian ($20\times20$ grid, $n=400$) under different orderings of the unknowns.
""")

code(r"""
import scipy.sparse as sp
from scipy.sparse.csgraph import reverse_cuthill_mckee
m = 20; T1 = sp.diags([-1., 2., -1.], [-1, 0, 1], shape=(m, m))
Lap = (sp.kron(sp.eye(m), T1) + sp.kron(T1, sp.eye(m))).tocsr()
orders = {"natural (row by row)": np.arange(m * m),
          "random": rng.permutation(m * m),
          "reverse Cuthill-McKee": reverse_cuthill_mckee(Lap, symmetric_mode=True)}
def fill(order="random"):
    p = orders[order]; Ap = Lap[p][:, p].toarray(); Lp = np.linalg.cholesky(Ap)
    nnzA, nnzL = int((np.abs(np.tril(Ap)) > 0).sum()), int((np.abs(Lp) > 1e-12).sum())
    fig, ax = plt.subplots(1, 2, figsize=(8, 4))
    ax[0].spy(Ap, markersize=.6); ax[0].set_title(f"A (lower part: {nnzA} nonzeros)")
    ax[1].spy(np.abs(Lp) > 1e-12, markersize=.6); ax[1].set_title(f"L: {nnzL} nonzeros")
    plt.tight_layout(); plt.show()
interact(fill, order=Dropdown(options=list(orders), value="random"));
""")

code(r"""
def nnzL(p): return int((np.abs(np.linalg.cholesky(Lap[p][:, p].toarray())) > 1e-12).sum())
fills = {k: nnzL(p) for k, p in orders.items()}
print(fills)
print(f"random ordering creates {fills['random']/fills['reverse Cuthill-McKee']:.1f}x the fill of reverse Cuthill-McKee")
check("reverse Cuthill-McKee creates less fill than natural or random ordering",
      fills["reverse Cuthill-McKee"] < fills["natural (row by row)"] < fills["random"])
""")

# =====================================================================
md(r"""
---
## Part 9 — Synthesis: Gaussian-process regression **[Guide §23]**
Kernel (Part 6) → Cholesky with jitter (Part 1) → triangular solves → Schur-complement variance → log-determinant from $\operatorname{diag}(L)$ → samples via Cholesky → CG for scale (Part 8).
""")

code(r"""
def gp(X, y, Xs, ell, sn2, sf2=1.0):
    n = len(X); Ky = rbf(X, X, ell, sf2) + sn2 * np.eye(n)
    L = np.linalg.cholesky(Ky); alpha = sla.cho_solve((L, True), y)
    Ks = rbf(X, Xs, ell, sf2); mean = Ks.T @ alpha
    V = sla.solve_triangular(L, Ks, lower=True); cov = rbf(Xs, Xs, ell, sf2) - V.T @ V
    lml = -0.5 * y @ alpha - np.sum(np.log(np.diag(L))) - 0.5 * n * np.log(2 * np.pi)
    return mean, cov, lml

f = lambda x: np.sin(x) + 0.3 * np.sin(3 * x)
rg = np.random.default_rng(3); Xtr = np.sort(rg.uniform(0, 8, 25)); ytr = f(Xtr) + 0.1 * rg.standard_normal(25)
Xs = np.linspace(-0.5, 9.5, 300)
ells = np.linspace(0.1, 3.0, 120)

def gp_demo(ell=0.83, log_sn=-1.0):
    sn2 = (10 ** log_sn) ** 2
    mean, cov, lml = gp(Xtr, ytr, Xs, ell, sn2); sd = np.sqrt(np.maximum(np.diag(cov), 0))
    Lp = np.linalg.cholesky(cov + 1e-8 * np.eye(len(Xs))); smp = mean[:, None] + Lp @ rg.standard_normal((len(Xs), 3))
    lmls = [gp(Xtr, ytr, Xs, l, sn2)[2] for l in ells]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw=dict(width_ratios=[2, 1]))
    ax[0].fill_between(Xs, mean - 2 * sd, mean + 2 * sd, color="#c9dbef"); ax[0].plot(Xs, smp, color=GREY, lw=.8)
    ax[0].plot(Xs, f(Xs), "k--", lw=1); ax[0].plot(Xs, mean, color=BLUE, lw=2); ax[0].plot(Xtr, ytr, "o", color=ORANGE)
    ax[0].set_ylim(-2.6, 2.2); ax[0].set_title(f"lengthscale {ell:.2f}, noise sd {10**log_sn:.3f}")
    ax[1].plot(ells, lmls, color=BLUE); ax[1].axvline(ell, color=ORANGE, ls="--")
    ax[1].set_ylim(max(min(lmls), -80), max(lmls) + 5); ax[1].set_title(f"log marginal likelihood = {lml:.2f}")
    plt.tight_layout(); plt.show()
interact(gp_demo, ell=FloatSlider(value=0.83, min=0.1, max=3, step=0.01), log_sn=FloatSlider(value=-1, min=-3, max=0, step=0.1));
""")

code(r"""
from scipy.stats import multivariate_normal
sn2 = 0.01; lmls = [gp(Xtr, ytr, Xs, l, sn2)[2] for l in ells]; ell_best = ells[int(np.argmax(lmls))]
_, _, lml = gp(Xtr, ytr, Xs, ell_best, sn2)
Ky = rbf(Xtr, Xtr, ell_best) + sn2 * np.eye(25)
check(f"best lengthscale ≈ 0.83 (found {ell_best:.2f})", abs(ell_best - 0.83) < 0.03)
check("log marginal likelihood matches scipy's multivariate_normal.logpdf",
      np.isclose(lml, multivariate_normal(np.zeros(25), Ky).logpdf(ytr)))
""")

md(r"""
### Scaling up: dense Cholesky vs. preconditioned CG
Same GP, now with $n=4000$ training points. Both methods compute $\boldsymbol\alpha=K_y^{-1}\mathbf y$.
""")

code(r"""
n = 4000; Xb = np.sort(rg.uniform(0, 40, n)); yb = f(Xb) + 0.1 * rg.standard_normal(n)
Kb = rbf(Xb, Xb, 0.83); Kyb = Kb + 0.01 * np.eye(n)
t0 = time.perf_counter(); alpha_dense = sla.cho_solve(sla.cho_factor(Kyb, lower=True), yb); t_dense = time.perf_counter() - t0
t0 = time.perf_counter()
Lk, _ = pivoted_cholesky(Kb, 300)
alpha_cg, h = cg(lambda v: Kyb @ v, yb, tol=1e-10, precond=woodbury(Lk, 0.01))
t_cg = time.perf_counter() - t0
print(f"dense Cholesky: {t_dense:.2f} s   |   pivoted-Cholesky + CG: {t_cg:.2f} s, {len(h)-1} iterations")
check("CG solution agrees with dense Cholesky", np.allclose(alpha_cg, alpha_dense, rtol=1e-5, atol=1e-6))
""")

md(r"""
This kernel is smooth, so a rank-300 pivoted Cholesky captures it almost exactly and CG needs very few iterations. The work is $O(nk^2)$ for the preconditioner plus a few products, instead of $\tfrac13n^3$ for the dense factorization. For rougher kernels (shorter lengthscales) CG needs more iterations, each costing one product $K\mathbf v$. With structured kernels (KeOps, GPU batching, sparse or Kronecker structure) such a product costs far less than $n^2$, and then CG wins by orders of magnitude.
""")
# =====================================================================
md(r"""
---
## Part 10 — Outlook: physics **[Guide §25]**
### The Schmidt decomposition is the SVD
A two-qubit pure state $|\psi\rangle=\sum_{ij}C_{ij}|i\rangle|j\rangle$. The singular values of $C$ are the Schmidt coefficients, and $S=-\sum\sigma_k^2\log_2\sigma_k^2$ is the entanglement entropy.
""")

code(r"""
def schmidt(C):
    C = np.asarray(C, dtype=complex); C = C / np.linalg.norm(C)      # normalise the state
    s = np.linalg.svd(C, compute_uv=False); p = s ** 2
    S = abs(-np.sum(p[p > 1e-15] * np.log2(p[p > 1e-15])))
    return s, S

phi = (1 + np.sqrt(5)) / 2
for name, C in [("product |0>|+>", [[1, 1], [0, 0]]), ("(|00>+|01>+|10>)/sqrt3", [[1, 1], [1, 0]]),
                ("Bell (|00>+|11>)/sqrt2", [[1, 0], [0, 1]])]:
    s, S = schmidt(C); print(f"{name:28s} sigma = {np.round(s, 4)}, entropy = {S:.3f} bit")
s, S = schmidt([[1, 1], [1, 0]])
check("worked example: sigma = (phi/sqrt3, 1/(phi sqrt3))", np.allclose(s, [phi / np.sqrt(3), 1 / (phi * np.sqrt(3))]))
check("worked example: entropy ≈ 0.550 bit", np.isclose(S, 0.5500, atol=1e-3))
check("Bell state is maximally entangled (1 bit)", np.isclose(schmidt([[1, 0], [0, 1]])[1], 1))
""")

code(r"""
# 🎛️ entangle a state continuously: cos(a)|00> + sin(a)|11>
def entangle(a_deg=30):
    a = np.deg2rad(a_deg); s, S = schmidt([[np.cos(a), 0], [0, np.sin(a)]])
    fig, ax = plt.subplots(figsize=(4, 2.8)); ax.bar([r"$\sigma_1$", r"$\sigma_2$"], np.sort(s)[::-1], color=[BLUE, ORANGE])
    ax.set_ylim(0, 1.05); ax.set_title(f"entropy = {S:.3f} bit"); plt.show()
interact(entangle, a_deg=IntSlider(value=30, min=0, max=90, step=1));
""")

md(r"""
### 🎛️ A gravitational wave deforms a ring of test masses
$\mathbf x\mapsto(I+\tfrac12h(t))\mathbf x$ with $h_+=h\,\mathrm{diag}(1,-1)\cos\omega t$ or $h_\times=h\begin{pmatrix}0&1\\1&0\end{pmatrix}\cos\omega t$. The strain is exaggerated, since real signals have $h\sim10^{-21}$.
""")

code(r"""
ring = CIRCLE[:, ::25]
def gw(phase_deg=0, h=0.5, polarization="plus"):
    Hm = np.diag([1., -1]) if polarization == "plus" else np.array([[0., 1], [1, 0]])
    M = np.eye(2) + 0.5 * h * np.cos(np.deg2rad(phase_deg)) * Hm
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.plot(*CIRCLE, "--", color=GREY, lw=.7); ax.plot(*(M @ CIRCLE), color=BLUE)
    ax.scatter(*(M @ ring), color=ORANGE, zorder=3); axes_equal(ax, 1.5)
    lam = np.linalg.eigvalsh(M); ax.set_title(f"{polarization}: stretch factors {lam.round(3)}"); plt.show()
interact(gw, phase_deg=IntSlider(value=0, min=0, max=360, step=15), h=FloatSlider(value=0.5, min=0, max=0.9, step=0.05),
         polarization=Dropdown(options=["plus", "cross"], value="plus"));
""")

code(r"""
h = 0.5; Mp = np.eye(2) + 0.5 * h * np.diag([1., -1]); Mx = np.eye(2) + 0.5 * h * np.array([[0., 1], [1, 0]])
check("I + h/2 is SPD for |h| < 2 (Cholesky succeeds)", np.all(np.diag(np.linalg.cholesky(Mp)) > 0))
vx = np.linalg.eigh(Mx)[1]
check("cross polarization = plus rotated by 45 degrees (eigenvectors at ±45°)", np.allclose(np.abs(vx), 1 / np.sqrt(2)))
check("both polarizations stretch by the same factors 1 ± h/2", np.allclose(np.linalg.eigvalsh(Mp), np.linalg.eigvalsh(Mx)))
""")



# =====================================================================
md(r"""
---
## Part 11 — Extra: quadratic forms and number theory **[Guide §26]**
The same ellipses, but only **integer** points and **integer** changes of basis count. Rotations are gone, so instead of the SVD we **reduce**.
""")

code(r"""
from math import isqrt
def gauss_reduce(a, b, c, verbose=False):
    # Lagrange-Gauss reduction to |b| <= a <= c, using only integer basis changes.
    M = np.eye(2, dtype=int)
    while True:
        if verbose: print(f"  ({a}, {b}, {c})")
        if abs(b) > a:
            k = round(b / (2 * a)); b, c = b - 2 * a * k, a * k * k - b * k + c
            M = M @ np.array([[1, -k], [0, 1]])
        elif a > c:
            a, b, c = c, -b, a; M = M @ np.array([[0, -1], [1, 0]])
        else:
            return (a, b, c), M

G = np.array([[5, 8], [8, 13]])                 # Gram matrix of the basis (2,1), (3,2) of Z^2
red, M = gauss_reduce(5, 16, 13, verbose=True)
check("5x^2+16xy+13y^2 reduces to x^2+y^2 (a circle in disguise)", red == (1, 0, 1))
check("the basis change is unimodular and M^T G M = I", round(np.linalg.det(M)) == 1 and np.array_equal(M.T @ G @ M, np.eye(2, dtype=int)))
lam = np.linalg.eigvalsh(G)
print("eigenvalues of G:", lam, " -> as a real ellipse, kappa =", round(lam[1] / lam[0]))
check("eigenvalues 9 ± 4 sqrt5 are not integer invariants (discriminant is: -4)", np.allclose(lam, [9 - 4 * np.sqrt(5), 9 + 4 * np.sqrt(5)]))
check("Exercise 12: 10x^2+26xy+17y^2 is also Z^2", gauss_reduce(10, 26, 17)[0] == (1, 0, 1))
""")

code(r"""
# 🎛️ any positive definite integer form: its ellipse, its integer points, its reduced form
def form_demo(a=5, b=16, c=13):
    D = b * b - 4 * a * c
    if a <= 0 or D >= 0:
        print(f"discriminant {D} >= 0 or a <= 0: not positive definite (a hyperbola or worse)"); return
    (ra, rb, rc), M = gauss_reduce(a, b, c)
    Am = np.array([[a, b / 2], [b / 2, c]]); E = np.linalg.cholesky(np.linalg.inv(Am)) @ CIRCLE
    pts = [(x, y) for x in range(-12, 13) for y in range(-12, 13) if (x, y) != (0, 0) and a*x*x + b*x*y + c*y*y == ra]
    fig, ax = plt.subplots(figsize=(4.6, 4.6))
    ax.plot(*(E * np.sqrt(ra)), color=BLUE); ax.plot(*np.array(pts).T, "o", color=ORANGE)
    g = np.arange(-6, 7); X, Y = np.meshgrid(g, g); ax.plot(X, Y, ".", color=GREY, ms=2)
    lim = 1.2 * max(np.abs(E * np.sqrt(ra)).max(), 1.5); axes_equal(ax, lim)
    ax.set_title(f"Q = {ra}: points {pts[:4]}", fontsize=8); plt.show()
    print(f"discriminant {D}; reduced form ({ra}, {rb}, {rc}); shortest vector has Q = {ra}")
interact(form_demo, a=IntSlider(value=5, min=1, max=30), b=IntSlider(value=16, min=-40, max=40), c=IntSlider(value=13, min=1, max=60));
""")

code(r"""
# Fermat's two-squares theorem via Minkowski + Gauss reduction
def two_squares(p):
    m = next(m for m in range(2, p) if (m * m + 1) % p == 0)          # m^2 = -1 mod p
    (a, b, c), M = gauss_reduce(1 + m * m, 2 * m * p, p * p)           # Gram matrix of basis (1,m), (0,p)
    v = np.array([[1, 0], [m, p]]) @ M[:, 0]
    return int(abs(v[0])), int(abs(v[1]))

def is_prime(n): return n > 1 and all(n % d for d in range(2, isqrt(n) + 1))
primes = [p for p in range(5, 2000) if is_prime(p) and p % 4 == 1]
ok = all(sum(t * t for t in two_squares(p)) == p for p in primes)
print("13 =", two_squares(13), "  1009 =", two_squares(1009), "  1997 =", two_squares(1997))
check(f"all {len(primes)} primes p = 1 (mod 4) below 2000 written as x^2 + y^2", ok)
check("Exercise 13: 41 = 4^2 + 5^2", sorted(two_squares(41)) == [4, 5])
""")

code(r"""
# Indefinite forms: Pell's equation and Fermat factorisation
P = np.array([[3, 4], [2, 3]]); eta = np.diag([1, -2])
check("P preserves x^2 - 2y^2 (an integer 'Lorentz boost'): P^T eta P = eta", np.array_equal(P.T @ eta @ P, eta))
v, sols = np.array([1, 0]), []
for _ in range(6):
    v = P @ v; sols.append(tuple(int(t) for t in v))
print("Pell solutions:", sols)
check("all generated points satisfy x^2 - 2y^2 = 1", all(x * x - 2 * y * y == 1 for x, y in sols))

def fermat(n):
    x = isqrt(n) + (isqrt(n) ** 2 != n)
    while True:
        y = isqrt(x * x - n)
        if y * y == x * x - n: return x - y, x + y
        x += 1
print("5959 =", fermat(5959), "   1000009 * 1000037 =", fermat(1000009 * 1000037))
check("Fermat finds 5959 = 59 * 101", fermat(5959) == (59, 101))
""")


# =====================================================================
md(r"""
---
## Part 12 — Outlook: entropy, compression and prediction **[Guide §24]**
The entropy of a Gaussian is a log-determinant, so the Cholesky diagonal computes it. Cholesky also turns the GP evidence into a **prequential code length**: the bits needed to transmit the data when each point is predicted from the previous ones.
""")

code(r"""
LOG2 = np.log(2)
def gaussian_entropy_bits(S):
    L = np.linalg.cholesky(S); return (0.5 * len(S) * np.log(2 * np.pi * np.e) + np.log(np.diag(L)).sum()) / LOG2

S = np.array([[2., 1], [1, 2]]); L = np.linalg.cholesky(S)
chain = 0.5 * np.log2(2 * np.pi * np.e * S[0, 0]) + 0.5 * np.log2(2 * np.pi * np.e * L[1, 1] ** 2)
check("entropy chain rule h(x) = h(x1) + h(x2|x1) is the Cholesky diagonal", np.isclose(gaussian_entropy_bits(S), chain))
S0 = np.array([[2., 1], [1, 2]]); Sp = np.array([[2., 1], [1, 5]]) / 3
gain = gaussian_entropy_bits(S0) - gaussian_entropy_bits(Sp)
print(f"Bayesian update of Part 6 gains {gain:.3f} bits")
check("Exercise 14: information gain = 0.5*log2(3) ≈ 0.792 bits", np.isclose(gain, 0.5 * np.log2(3)))
""")

code(r"""
def prequential_bits(K, y):
    L = np.linalg.cholesky(K); z = np.linalg.solve(L, y); s = np.diag(L)
    return (0.5 * np.log(2 * np.pi * s ** 2) + 0.5 * z ** 2) / LOG2, z, s

Kq = rbf(Xtr, Xtr, 0.83) + 0.01 * np.eye(len(Xtr))
bits, z, s = prequential_bits(Kq, ytr)
seq = 0.0
for k in range(len(ytr)):
    Kk, kk = Kq[:k, :k], Kq[:k, k]
    m = kk @ np.linalg.solve(Kk, ytr[:k]) if k else 0.0
    v = Kq[k, k] - (kk @ np.linalg.solve(Kk, kk) if k else 0.0)
    seq += (0.5 * np.log(2 * np.pi * v) + 0.5 * (ytr[k] - m) ** 2 / v) / LOG2
check("Cholesky code length = explicit one-step-ahead prediction", np.isclose(bits.sum(), seq))
check("...and equals the GP's negative log marginal likelihood (in bits)",
      np.isclose(bits.sum(), -gp(Xtr, ytr, Xs, 0.83, 0.01)[2] / LOG2))
""")

md(r"""
### 🎛️ Code length as a function of the lengthscale (MDL model choice)
""")

code(r"""
def code_length(ell=0.83):
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
    for e, c in [(0.15, RED), (0.83, GREY), (3.0, GREY)]:
        b = prequential_bits(rbf(Xtr, Xtr, e) + 0.01 * np.eye(25), ytr)[0] + np.log2(100)
        ax[0].plot(np.cumsum(b), color=c, lw=1, alpha=.6)
    b = prequential_bits(rbf(Xtr, Xtr, ell) + 0.01 * np.eye(25), ytr)[0] + np.log2(100)
    ax[0].plot(np.cumsum(b), color=BLUE, lw=2.5); ax[0].set_title(f"ell = {ell:.2f}: {b.sum():.1f} bits at resolution 0.01")
    ax[0].set_xlabel("observations transmitted"); ax[0].set_ylabel("cumulative bits")
    ax[1].bar(range(25), b, color=BLUE); ax[1].set_title("bits per observation"); ax[1].set_xlabel("k")
    plt.tight_layout(); plt.show()
interact(code_length, ell=FloatSlider(value=0.83, min=0.1, max=3, step=0.01));
""")

md(r"""
### A real arithmetic coder driven by the GP
Each data point (quantised to 0.01) is encoded with the probability the GP assigns to it **given only the previous points**. The decoder runs the same predictions and recovers the data exactly.
""")

code(r"""
from fractions import Fraction
from math import erf, sqrt, ceil, log2
from statistics import NormalDist

def Phi(t): return 0.5 * (1.0 + erf(t / sqrt(2.0)))

def gp_predict(Xpast, ypast, x, ell=0.83, sn2=0.01):
    if len(Xpast) == 0: return 0.0, 1.0 + sn2
    Kp = rbf(Xpast, Xpast, ell) + sn2 * np.eye(len(Xpast)); kx = rbf(Xpast, np.array([x]), ell)[:, 0]
    a = np.linalg.solve(Kp, kx); return float(a @ ypast), float(1.0 + sn2 - a @ kx)

def bin_cdf(j, m, v, d):
    sd = sqrt(v); return Fraction(Phi(((j - .5) * d - m) / sd)), Fraction(Phi(((j + .5) * d - m) / sd))

def encode(X, y, d=0.01, predict=gp_predict):
    q = np.round(y / d).astype(int); low, width = Fraction(0), Fraction(1)
    for t in range(len(y)):
        m, v = predict(X[:t], q[:t] * d, X[t]); lo, hi = bin_cdf(q[t], m, v, d)
        low, width = low + width * lo, width * (hi - lo)
    nbits = ceil(-log2(width)) + 1
    return ceil(low * 2 ** nbits), nbits, q

def decode(X, code, nbits, d=0.01, predict=gp_predict):
    c = Fraction(code, 2 ** nbits); low, width = Fraction(0), Fraction(1); q = []
    for t in range(len(X)):
        m, v = predict(X[:t], np.array(q) * d, X[t]); u = float((c - low) / width)
        j = int(round(NormalDist(m, sqrt(v)).inv_cdf(min(max(u, 1e-15), 1 - 1e-15)) / d))
        while True:
            lo, hi = bin_cdf(j, m, v, d)
            if low + width * lo > c: j -= 1
            elif low + width * hi <= c: j += 1
            else: break
        q.append(j); low, width = low + width * lo, width * (hi - lo)
    return np.array(q)

code_, nbits, q = encode(Xtr, ytr)
check("arithmetic coding with GP predictions is lossless", np.array_equal(decode(Xtr, code_, nbits), q))
formula = prequential_bits(Kq, ytr)[0].sum() + len(ytr) * np.log2(100)
print(f"actual code: {nbits} bits   formula: {formula:.1f} bits   raw 16-bit: {16*len(ytr)} bits")
check("actual length within ~2 bits of the prequential formula", abs(nbits - formula) < 4)
naive = lambda Xp, yp, x: (0.0, 1.0)                  # a model that learns nothing: N(0, 1) every time
code_n, nbits_n, _ = encode(Xtr, ytr, predict=naive)
print(f"a model that does not learn needs {nbits_n} bits")
check("the learning model compresses better than the non-learning one", nbits < nbits_n)
""")

md(r"""
### MDL chooses the rank of a low-rank approximation
Two-part code: about $\tfrac12\log_2 N$ bits per parameter for the model, plus Gaussian code length for the residuals.
""")

code(r"""
r2 = np.random.default_rng(1); N, d = 500, 80
Xr = r2.standard_normal((N, 5)) @ r2.standard_normal((5, d)) + 0.3 * r2.standard_normal((N, d))
sv = np.linalg.svd(Xr, compute_uv=False); ks = np.arange(16)
total = [0.5 * N * d * np.log2(np.sum(sv[k:] ** 2) / (N * d)) + k * (N + d + 1) * 0.5 * np.log2(N * d) for k in ks]
check(f"MDL picks the true rank 5 (found {ks[int(np.argmin(total))]})", ks[int(np.argmin(total))] == 5)
""")

md(r"""
---
## Summary of all checks
""")

code(r"""
print(f"{CHECKS['passed']} checks passed, {CHECKS['failed']} failed")
""")

nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3"},
                  "language_info": {"name": "python"}, "colab": {"provenance": []}}
nbf.write(nb, "from_cholesky_to_svd_companion.ipynb")
print("cells:", len(cells))
