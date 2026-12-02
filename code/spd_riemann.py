import numpy as np
from scipy.linalg import cholesky, solve_triangular, eigh, expm

def whiten(S1, S2):
    """Return L (S1 = L L^T) and the whitened matrix L^-1 S2 L^-T."""
    L = cholesky(S1, lower=True)
    Y = solve_triangular(L, S2, lower=True)
    return L, solve_triangular(L, Y.T, lower=True).T

def riemann_dist(S1, S2):
    """Affine-invariant distance, metric 1/2 tr(S^-1 V S^-1 W)."""
    _, M = whiten(S1, S2)                 # same eigenvalues as S1^-1 S2
    lam = eigh(M, eigvals_only=True)
    return np.sqrt(0.5 * np.sum(np.log(lam) ** 2))

def geodesic(S1, S2, t):
    """gamma(t) = L (L^-1 S2 L^-T)^t L^T  (any square root of S1 works)."""
    L, M = whiten(S1, S2)
    w, U = eigh(M)
    return L @ (U * w ** t) @ U.T @ L.T

# --- natural gradient for the Gaussian MLE:  L = 1/2 log|S| + 1/2 tr(S^-1 Shat)
def nat_grad_step(Sig, Shat, eta, geodesic_step=False):
    if not geodesic_step:                 # additive: Sig - eta (Sig - Shat)
        return Sig - eta * (Sig - Shat)
    R = cholesky(Sig, lower=True)         # exponential map, written with R R^T = Sig
    Ri_Shat = solve_triangular(R, Shat, lower=True)
    M = solve_triangular(R, Ri_Shat.T, lower=True).T       # R^-1 Shat R^-T
    return R @ expm(-eta * (np.eye(len(Sig)) - M)) @ R.T

S1 = np.diag([4.0, 0.25])
c, s = np.cos(np.pi / 3), np.sin(np.pi / 3); Q = np.array([[c, -s], [s, c]])
S2 = Q @ S1 @ Q.T
G = geodesic(S1, S2, 0.5)                 # geometric mean S1 # S2
E = 0.5 * (S1 + S2)                       # Euclidean mean
print("det:", np.linalg.det(S1), np.linalg.det(G), np.linalg.det(E))  # 1, 1, >1
print("d(S1,S2) =", riemann_dist(S1, S2),
      " midpoint halves it:", riemann_dist(S1, G), riemann_dist(G, S2))
A = np.array([[2., 1], [0, 3]])           # affine invariance & inversion symmetry
print(riemann_dist(A @ S1 @ A.T, A @ S2 @ A.T), riemann_dist(np.linalg.inv(S1), np.linalg.inv(S2)))
