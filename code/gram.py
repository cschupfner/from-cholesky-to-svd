import numpy as np
from scipy.linalg import qr, cholesky

A = np.array([[1., 1], [0, 1]])              # shear
G = A.T @ A                                  # Gram matrix of the columns
print(np.allclose(G, G.T), np.linalg.eigvalsh(G))       # symmetric, PSD
print("eig(A):", np.linalg.eigvals(A))                   # [1, 1]
print("sigma :", np.linalg.svd(A, compute_uv=False))     # [1.618, 0.618]

# Gram forgets the output rotation: (QA)^T (QA) = A^T A
Q, _ = np.linalg.qr(np.random.default_rng(0).standard_normal((2, 2)))
print(np.allclose((Q @ A).T @ (Q @ A), G))

# rank deficiency: PSD but not PD, same null space as A
B = np.array([[1., 2], [0.5, 1]])
print(np.linalg.eigvalsh(B.T @ B), np.linalg.matrix_rank(B))   # [0, 6.25], rank 1

# every PSD matrix is a Gram matrix: S = L L^T = Gram of the rows of L
S = np.array([[4., 2], [2, 3]]); L = cholesky(S, lower=True)
print(np.allclose(L @ L.T, S))

# forming A^T A squares the condition number (Lauchli matrix)
eps = 1e-8
X = np.array([[1, 1], [eps, 0], [0, eps]])
print("cond(X) =", np.linalg.cond(X))                  # ~1.4e8
print("X^T X   =", X.T @ X)                            # [[1,1],[1,1]]: singular!
try:
    cholesky(X.T @ X)
except np.linalg.LinAlgError:
    print("Cholesky of X^T X fails: numerically singular")
_, R = qr(X, mode="economic")                         # QR works on X directly
print("R from QR:\n", R)                              # |R| = Cholesky factor of exact X^T X
