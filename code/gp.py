import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular

def rbf(X1, X2, ell, sf2=1.0):
    """Squared-exponential kernel (Part IV): valid by the Schur product theorem."""
    return sf2 * np.exp(-0.5 * (X1[:, None] - X2[None, :]) ** 2 / ell ** 2)

def gp_fit_predict(X, y, Xs, ell, sn2, sf2=1.0):
    n = len(X)
    Ky = rbf(X, X, ell, sf2) + sn2 * np.eye(n)       # covariances add (Part IV)
    L = np.linalg.cholesky(Ky)                       # (1/3) n^3, once (Part I)
    alpha = cho_solve((L, True), y)                  # Ky^-1 y by two triangular solves
    Ks = rbf(X, Xs, ell, sf2)
    mean = Ks.T @ alpha                              # posterior mean
    V = solve_triangular(L, Ks, lower=True)          # whitening (Part I, Section 3)
    cov = rbf(Xs, Xs, ell, sf2) - V.T @ V            # Schur complement (Part IV)
    # log marginal likelihood: data fit + log-volume (2 sum log l_ii) + const
    lml = -0.5 * y @ alpha - np.sum(np.log(np.diag(L))) - 0.5 * n * np.log(2 * np.pi)
    return mean, cov, lml

rng = np.random.default_rng(3)
f = lambda x: np.sin(x) + 0.3 * np.sin(3 * x)
X = np.sort(rng.uniform(0, 8, 25)); sn2 = 0.1 ** 2
y = f(X) + np.sqrt(sn2) * rng.standard_normal(len(X))
Xs = np.linspace(-0.5, 9.5, 300)

# choose the lengthscale by maximising the log marginal likelihood
ells = np.linspace(0.1, 3.0, 120)
lmls = [gp_fit_predict(X, y, Xs, l, sn2)[2] for l in ells]
ell = ells[int(np.argmax(lmls))]
mean, cov, lml = gp_fit_predict(X, y, Xs, ell, sn2)
print("best lengthscale %.2f, log marginal likelihood %.2f" % (ell, lml))

# posterior samples: f = mean + L_post z  (Cholesky again, with jitter)
Lp = np.linalg.cholesky(cov + 1e-8 * np.eye(len(Xs)))
samples = mean[:, None] + Lp @ rng.standard_normal((len(Xs), 3))
