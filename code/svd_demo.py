import numpy as np

A = np.array([[3., 0], [4, 5]])
U, s, Vt = np.linalg.svd(A)              # A = U @ diag(s) @ Vt
print(s, s**2)                          # [6.708 2.236], [45. 5.]
print(np.allclose(U @ np.diag(s) @ Vt, A))

# everything the SVD reveals
cond   = s[0] / s[-1]                   # 2-norm condition number = 3
rank   = np.sum(s > s[0] * max(A.shape) * np.finfo(float).eps)
A_pinv = Vt.T @ np.diag(1 / s) @ U.T    # Moore-Penrose pseudoinverse
print(cond, rank, np.allclose(A_pinv, np.linalg.pinv(A)))

# best rank-k approximation (Eckart-Young) of a data matrix
rng = np.random.default_rng(1)
X = rng.standard_normal((500, 5)) @ rng.standard_normal((5, 80)) \
    + 0.01 * rng.standard_normal((500, 80))
U, s, Vt = np.linalg.svd(X, full_matrices=False)   # thin SVD
k = 5
X_k = (U[:, :k] * s[:k]) @ Vt[:k]
print(np.linalg.norm(X - X_k, 2), s[k])            # equal: error = sigma_{k+1}

# PCA = SVD of the centred data matrix
Xc = X - X.mean(axis=0)
_, s_c, Vt_c = np.linalg.svd(Xc, full_matrices=False)
explained = s_c**2 / np.sum(s_c**2)
print(np.round(explained[:6], 4))       # first 5 components carry ~all variance
