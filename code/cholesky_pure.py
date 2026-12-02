import math

def cholesky(A):
    """Return lower-triangular L with A = L L^T (column-by-column,
    'left-looking' Cholesky-Crout). Only the lower triangle of A is read.
    Raises ValueError if A is not (numerically) positive definite."""
    n = len(A)
    L = [[0.0] * n for _ in range(n)]
    for j in range(n):                       # column j
        # 1) diagonal entry
        d = A[j][j] - sum(L[j][k] ** 2 for k in range(j))
        if d <= 0.0:
            raise ValueError(f"not positive definite (pivot {j}: {d:.3g})")
        L[j][j] = math.sqrt(d)
        # 2) entries below the diagonal
        for i in range(j + 1, n):
            s = A[i][j] - sum(L[i][k] * L[j][k] for k in range(j))
            L[i][j] = s / L[j][j]
    return L

def forward_sub(L, b):                       # solve L y = b
    y = [0.0] * len(b)
    for i in range(len(b)):
        y[i] = (b[i] - sum(L[i][k] * y[k] for k in range(i))) / L[i][i]
    return y

def backward_sub_LT(L, y):                   # solve L^T x = y
    n = len(y); x = [0.0] * n
    for i in reversed(range(n)):
        x[i] = (y[i] - sum(L[k][i] * x[k] for k in range(i + 1, n))) / L[i][i]
    return x

def solve_spd(A, b):
    L = cholesky(A)                          # (1/3) n^3 flops, once
    return backward_sub_LT(L, forward_sub(L, b))   # 2 n^2 flops per b

A = [[  4.0,  12.0, -16.0],
     [ 12.0,  37.0, -43.0],
     [-16.0, -43.0,  98.0]]
print(cholesky(A))            # [[2,0,0],[6,1,0],[-8,5,3]]
print(solve_spd(A, [1.0, 2.0, 3.0]))
