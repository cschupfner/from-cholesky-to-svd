import numpy as np, scipy.linalg as sla
A = np.array([[4., 12, -16], [12, 37, -43], [-16, -43, 98]])

P, L, U = sla.lu(A)                      # A = P @ L @ U   (partial pivoting)
Ld, D, perm = sla.ldl(A)                 # A = Ld @ D @ Ld.T (symmetric indefinite OK)
X = np.array([[1., 1], [1, 2], [1, 3]])
Q, R = np.linalg.qr(X)                   # X = Q @ R  (Householder)
lam, V = np.linalg.eigh(A)               # A = V @ diag(lam) @ V.T  (symmetric)
T, Z = sla.schur(np.array([[0., -1], [1, 0]]), output="complex")  # Schur form

print(np.allclose(P @ L @ U, A), np.allclose(Ld @ D @ Ld.T, A))
print(np.abs(R), np.linalg.cholesky(X.T @ X).T)   # |R| = Cholesky factor of X^T X
print(lam)
