import numpy as np

def cg(matvec, b, tol=1e-8, maxiter=1000, precond=None):
    """(Preconditioned) conjugate gradients for SPD systems A x = b.
    Needs only products A @ v; returns x and the residual history."""
    x = np.zeros_like(b); r = b.copy()
    z = precond(r) if precond else r
    p = z.copy(); rz = r @ z; hist = [np.linalg.norm(r)]
    for _ in range(maxiter):
        Ap = matvec(p)
        alpha = rz / (p @ Ap)                 # exact line search along p
        x += alpha * p; r -= alpha * Ap
        hist.append(np.linalg.norm(r))
        if hist[-1] < tol * hist[0]:
            break
        z = precond(r) if precond else r
        rz_new = r @ z
        p = z + (rz_new / rz) * p             # new A-conjugate direction
        rz = rz_new
    return x, np.array(hist)

def pivoted_cholesky(K, k, tol=1e-12):
    """Rank-k partial Cholesky: K ~ L L^T with L (n x k), greedy pivoting
    on the largest remaining diagonal entry. Cost O(n k^2), reads k columns."""
    n = K.shape[0]; d = np.diag(K).astype(float).copy()
    L = np.zeros((n, k)); piv = []
    for j in range(k):
        i = int(np.argmax(d))
        if d[i] <= tol:
            return L[:, :j], piv
        piv.append(i)
        L[:, j] = (K[:, i] - L[:, :j] @ L[i, :j]) / np.sqrt(d[i])
        d -= L[:, j] ** 2                     # diagonal of the remaining Schur complement
    return L, piv

def woodbury_precond(L, s2):
    """Apply P^-1 for P = L L^T + s2 I via the Woodbury identity, O(n k)."""
    C = np.linalg.cholesky(s2 * np.eye(L.shape[1]) + L.T @ L)
    def apply(r):
        t = np.linalg.solve(C, L.T @ r)
        return (r - L @ np.linalg.solve(C.T, t)) / s2
    return apply

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = np.sort(rng.uniform(0, 10, 2000))
    K = np.exp(-0.5 * (X[:, None] - X[None, :]) ** 2 / 0.5 ** 2)   # RBF kernel
    s2 = 1e-2; A = K + s2 * np.eye(len(X)); b = rng.standard_normal(len(X))
    x_ref = np.linalg.solve(A, b)
    print("cond(A) = %.1e" % np.linalg.cond(A))
    x, h = cg(lambda v: A @ v, b, tol=1e-8)
    print("plain CG:      %4d iterations" % (len(h) - 1))
    for k in (5, 20, 50):
        L, _ = pivoted_cholesky(K, k)
        x, h = cg(lambda v: A @ v, b, tol=1e-8, precond=woodbury_precond(L, s2))
        print("pivoted-Chol k=%2d: %4d iterations, error %.1e"
              % (k, len(h) - 1, np.linalg.norm(x - x_ref) / np.linalg.norm(x_ref)))
