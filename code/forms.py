import numpy as np
from math import isqrt

def form_matrix(a, b, c):
    """Q(x,y) = a x^2 + b x y + c y^2  <->  symmetric matrix [[a, b/2], [b/2, c]]."""
    return np.array([[a, b / 2], [b / 2, c]])

def gauss_reduce(a, b, c, verbose=False):
    """Lagrange-Gauss reduction of a positive definite binary form. Uses only
    integer changes of basis (translations and swaps); returns (a, b, c) with
    |b| <= a <= c, together with the accumulated basis change M in SL(2, Z)."""
    M = np.eye(2, dtype=int)
    while True:
        if verbose: print(f"  ({a}, {b}, {c})")
        if abs(b) > a:                            # translation x -> x - k y
            k = round(b / (2 * a))
            b, c = b - 2 * a * k, a * k * k - b * k + c
            M = M @ np.array([[1, -k], [0, 1]])
        elif a > c:                               # swap (x, y) -> (-y, x)
            a, b, c = c, -b, a
            M = M @ np.array([[0, -1], [1, 0]])
        else:
            return (a, b, c), M

# 1. a circle in disguise: Gram matrix of the skewed basis (2,1), (3,2) of Z^2
B = np.array([[2, 3], [1, 2]]); G = B.T @ B            # [[5, 8], [8, 13]]
a0, b0, c0 = int(G[0, 0]), int(2 * G[0, 1]), int(G[1, 1])
print("form:", (a0, b0, c0), " discriminant:", b0 ** 2 - 4 * a0 * c0)
red, M = gauss_reduce(5, 16, 13, verbose=True)
print("reduced:", red, " basis change M =", M.tolist(), " det M =", round(np.linalg.det(M)))
print("eigenvalues of G:", np.linalg.eigvalsh(G), "-> not integer invariants")

# 2. Fermat via Minkowski: write a prime p = 1 (mod 4) as x^2 + y^2
def two_squares(p):
    m = next(m for m in range(2, p) if (m * m + 1) % p == 0)     # m^2 = -1 (mod p)
    # lattice {(x, y): y = m x mod p} with basis (1, m), (0, p); Gram matrix:
    a, b, c = 1 + m * m, 2 * m * p, p * p
    (a, b, c), M = gauss_reduce(a, b, c)                # shortest vector has norm a
    v = np.array([[1, 0], [m, p]]) @ M[:, 0]
    return int(abs(v[0])), int(abs(v[1])), a

for p in [13, 29, 37, 41, 53, 61, 73, 89, 97, 1009]:
    x, y, n = two_squares(p)
    assert x * x + y * y == p == n
    print(f"{p} = {x}^2 + {y}^2")

# 3. Pell: x^2 - 2 y^2 = 1, all solutions from one integer 'Lorentz boost'
P = np.array([[3, 4], [2, 3]]); eta = np.diag([1, -2])
print("P^T eta P == eta:", np.array_equal(P.T @ eta @ P, eta))
v = np.array([1, 0])
for _ in range(5):
    v = P @ v; print(v, v[0] ** 2 - 2 * v[1] ** 2)

# 4. Fermat factorisation: lattice points on the hyperbola x^2 - y^2 = n
def fermat(n):
    x = isqrt(n) + (isqrt(n) ** 2 != n)
    while True:
        r = x * x - n; y = isqrt(r)
        if y * y == r:
            return x - y, x + y, x, y
        x += 1
print("5959 =", fermat(5959))
