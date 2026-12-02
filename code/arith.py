import numpy as np
from fractions import Fraction
from math import erf, sqrt, ceil, log2

def Phi(t):                                  # standard normal CDF (deterministic float)
    return 0.5 * (1.0 + erf(t / sqrt(2.0)))

def gp_predict(Xpast, ypast, x, ell=0.83, sn2=0.01):
    k = lambda a, b: np.exp(-0.5 * (a[:, None] - b[None, :]) ** 2 / ell ** 2)
    if len(Xpast) == 0:
        return 0.0, 1.0 + sn2
    Kp = k(Xpast, Xpast) + sn2 * np.eye(len(Xpast)); kx = k(Xpast, np.array([x]))[:, 0]
    a = np.linalg.solve(Kp, kx)
    return float(a @ ypast), float(1.0 + sn2 - a @ kx)

def bin_mass(j, m, v, delta):                # probability of the bin [ (j-1/2)d, (j+1/2)d )
    sd = sqrt(v)
    lo, hi = Phi(((j - 0.5) * delta - m) / sd), Phi(((j + 0.5) * delta - m) / sd)
    return Fraction(lo), Fraction(hi)

def encode(X, y, delta=0.01):
    q = np.round(y / delta).astype(int)       # transmitted symbols
    low, width = Fraction(0), Fraction(1)
    for t in range(len(y)):
        m, v = gp_predict(X[:t], q[:t] * delta, X[t])   # predict from the PAST only
        F_lo, F_hi = bin_mass(q[t], m, v, delta)
        low, width = low + width * F_lo, width * (F_hi - F_lo)
    nbits = ceil(-log2(width)) + 1            # enough bits to name a point inside [low, low+width)
    code = ceil(low * 2 ** nbits)             # smallest dyadic number >= low
    return code, nbits, q

def decode(X, code, nbits, delta=0.01):
    c = Fraction(code, 2 ** nbits); low, width = Fraction(0), Fraction(1); q = []
    for t in range(len(X)):
        m, v = gp_predict(X[:t], np.array(q) * delta, X[t])
        u = float((c - low) / width)
        from statistics import NormalDist
        j = int(round((NormalDist(m, sqrt(v)).inv_cdf(min(max(u, 1e-15), 1 - 1e-15))) / delta))
        while True:                           # exact correction with rational arithmetic
            F_lo, F_hi = bin_mass(j, m, v, delta)
            if low + width * F_lo > c: j -= 1
            elif low + width * F_hi <= c: j += 1
            else: break
        q.append(j); low, width = low + width * F_lo, width * (F_hi - F_lo)
    return np.array(q)

if __name__ == "__main__":
    rng = np.random.default_rng(3)
    X = np.sort(rng.uniform(0, 8, 25)); y = np.sin(X) + 0.3 * np.sin(3 * X) + 0.1 * rng.standard_normal(25)
    code, nbits, q = encode(X, y)
    q_dec = decode(X, code, nbits)
    print("lossless:", np.array_equal(q, q_dec), " length:", nbits, "bits")
    print("raw 16-bit transmission:", 16 * len(y), "bits")
