import numpy as np, scipy.sparse as sp
import cdlib as cd

# 1D heat equation, u' = A u, A = second-difference matrix (symmetric, negative definite)
n = 200; dx = 1.0 / (n + 1)
A = sp.diags([1.0, -2.0, 1.0], [-1, 0, 1], shape=(n, n), format="csr") / dx**2
Lam = 4.0 / dx**2                          # Gershgorin bound of the spectral radius
matvec = lambda x: A @ x
x = np.linspace(dx, 1 - dx, n)
y0 = np.exp(-((x - 0.4) / 0.1) ** 2)

T, N, tol = 0.01, 4, 1e-6
h = T / N
probe = cd.lanczos_probe(matvec, y0, 60)                 # once; reusable for any h
poly = cd.select_polynomial(probe, h, Lam, tol / N)      # degree, damping, coefficients
assert poly is not None, "no polynomial accepted: extend the probe or reduce h"

y = y0.copy()
for _ in range(N):
    y = cd.clenshaw_apply(matvec, Lam, poly["at"], y)    # poly["s"] products per step

lam, Q = np.linalg.eigh(A.toarray())
exact = Q @ (np.exp(T * lam) * (Q.T @ y0))
print("degree", poly["s"], "relative error", np.linalg.norm(y - exact) / np.linalg.norm(y0))
