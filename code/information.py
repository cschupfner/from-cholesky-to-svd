import numpy as np

LOG2 = np.log(2)

def gaussian_entropy_bits(S):
    """Differential entropy of N(0, S) in bits, from the Cholesky diagonal."""
    L = np.linalg.cholesky(S); n = len(S)
    return (0.5 * n * np.log(2 * np.pi * np.e) + np.sum(np.log(np.diag(L)))) / LOG2

def prequential_bits(K, y):
    """-log2 p(y) under N(0, K), split into one term per observation.
    z = L^-1 y are the standardised one-step-ahead prediction errors and
    l_kk the one-step-ahead predictive standard deviations."""
    L = np.linalg.cholesky(K); z = np.linalg.solve(L, y); s = np.diag(L)
    per_point = (0.5 * np.log(2 * np.pi * s ** 2) + 0.5 * z ** 2) / LOG2
    return per_point, z, s

# 1. entropy = log-volume; conditioning lowers it (chain rule = Cholesky)
S = np.array([[2., 1], [1, 2]])
L = np.linalg.cholesky(S)
h_x1 = 0.5 * np.log2(2 * np.pi * np.e * S[0, 0])
h_x2_given_x1 = 0.5 * np.log2(2 * np.pi * np.e * L[1, 1] ** 2)
print("h(x) = h(x1) + h(x2|x1):", np.isclose(gaussian_entropy_bits(S), h_x1 + h_x2_given_x1))

# 2. information gained by the Bayesian update of Section 14 (prior -> posterior)
S0 = np.array([[2., 1], [1, 2]]); Sp = np.array([[2., 1], [1, 5]]) / 3
print("information gain: %.3f bits" % (gaussian_entropy_bits(S0) - gaussian_entropy_bits(Sp)))

# 3. the GP evidence of the Synthesis is a prequential code length
rng = np.random.default_rng(3)
X = np.sort(rng.uniform(0, 8, 25)); y = np.sin(X) + 0.3 * np.sin(3 * X) + 0.1 * rng.standard_normal(25)
K = np.exp(-0.5 * (X[:, None] - X[None, :]) ** 2 / 0.83 ** 2) + 0.01 * np.eye(25)
bits, z, s = prequential_bits(K, y)
seq = 0.0                                   # explicit one-step-ahead predictions
for k in range(len(y)):
    Kk, kk = K[:k, :k], K[:k, k]
    m = kk @ np.linalg.solve(Kk, y[:k]) if k else 0.0
    v = K[k, k] - (kk @ np.linalg.solve(Kk, kk) if k else 0.0)
    seq += (0.5 * np.log(2 * np.pi * v) + 0.5 * (y[k] - m) ** 2 / v) / LOG2
print("Cholesky vs sequential prediction: %.6f bits vs %.6f bits" % (bits.sum(), seq))
delta = 0.01                                # quantisation step of the transmitted data
print("code length at resolution 0.01: %.1f bits" % (bits.sum() + len(y) * np.log2(1 / delta)))
