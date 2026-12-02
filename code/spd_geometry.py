import numpy as np

# --- 1. covariance vs precision: semi-axes and volume -------------------
Sigma = np.array([[2., 1], [1, 2]])
lam, V = np.linalg.eigh(Sigma)
print("semi-axes of x^T Sigma^-1 x <= 1:", np.sqrt(lam))        # sqrt(eig(Sigma))
L = np.linalg.cholesky(Sigma)
print("log volume factor:", np.sum(np.log(np.diag(L))),
      0.5 * np.log(np.linalg.det(Sigma)))                       # both = (1/2) log det

# --- 2. Bayesian update = adding precisions -----------------------------
Sigma0, m0 = Sigma, np.zeros(2)            # prior  x ~ N(0, Sigma0)
H, R, y = np.array([[1., 0]]), np.array([[1.]]), np.array([3.])
K_post = np.linalg.inv(Sigma0) + H.T @ np.linalg.inv(R) @ H     # precisions add
Sigma_post = np.linalg.inv(K_post)
# same thing in covariance form (Schur complement / Kalman gain)
S = H @ Sigma0 @ H.T + R
G = Sigma0 @ H.T @ np.linalg.inv(S)
print(np.allclose(Sigma_post, Sigma0 - G @ H @ Sigma0))          # True
print("posterior mean:", m0 + G @ (y - H @ m0))                  # [2, 1]
print("posterior cov:\n", Sigma_post)                            # [[2/3,1/3],[1/3,5/3]]

# --- 3. conditioning = one block step of Cholesky -----------------------
J = np.array([[2., 1], [1, 3]])            # joint cov of (x_b, x_a), b first
Lj = np.linalg.cholesky(J)
print(Lj[1, 1] ** 2, J[1, 1] - J[1, 0] ** 2 / J[0, 0])           # Var(x_a | x_b)

# --- 4. Schur product theorem: Hadamard products of PSD matrices --------
rng = np.random.default_rng(0)
X = rng.standard_normal((30, 3))
D2 = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
K_rbf = np.exp(-0.5 * D2)                  # RBF kernel matrix
K_lin = X @ X.T                            # linear kernel (rank 3)
for name, K in [("sum", K_rbf + K_lin), ("product", K_rbf * K_lin)]:
    print(name, "min eigenvalue:", np.linalg.eigvalsh(K).min())  # >= -1e-12
