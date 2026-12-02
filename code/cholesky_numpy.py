import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular

A = np.array([[4., 12, -16], [12, 37, -43], [-16, -43, 98]])
b = np.array([1., 2, 3])

L = np.linalg.cholesky(A)                 # lower factor, A = L @ L.T
c = cho_factor(A, lower=True)             # factor once ...
x = cho_solve(c, b)                       # ... reuse for many right-hand sides

logdet = 2 * np.sum(np.log(np.diag(L)))   # log det A, no overflow
print(np.allclose(A @ x, b), logdet, np.log(np.linalg.det(A)))

# sampling from N(mu, A): x = mu + L z with z ~ N(0, I)
rng = np.random.default_rng(0)
Z = rng.standard_normal((3, 100_000))
S = L @ Z
print(np.round(np.cov(S), 1))             # close to A

# Mahalanobis distance  d^2 = x^T A^{-1} x  via one triangular solve
y = solve_triangular(L, b, lower=True)
print(y @ y, b @ np.linalg.solve(A, b))

def safe_cholesky(K, jitter=1e-10, tries=6):
    """Cholesky with 'jitter': add eps*I if K is only numerically PSD."""
    I = np.eye(len(K))
    for t in range(tries):
        eps = 0.0 if t == 0 else jitter * 10 ** (t - 1)
        try:
            return np.linalg.cholesky(K + eps * I)
        except np.linalg.LinAlgError:
            continue
    raise np.linalg.LinAlgError("matrix is not positive definite")

K = np.ones((3, 3))                       # PSD but singular: plain Cholesky fails
print(np.round(safe_cholesky(K), 4))
