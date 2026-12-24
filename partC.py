"""Part C: semilinear problem u' = A u + g(u); ETD2RK with phi-polynomials induced by the contractive propagator."""
import json, time, numpy as np, scipy.sparse as sp, cdlib as cd
from numpy.polynomial import chebyshev as Ch
from scipy.integrate import solve_ivp
from partB import fd_operator, patch, bump
import os
BETA, T = float(os.environ.get("BETA", "100")), 0.02
g = lambda u: BETA * u * (1.0 - u)

def induced(at, hLam):
    """Chebyshev coefficients (in x) of P1=(R-1)/z and P2=(P1-1)/z, z = hLam (x-1)/2."""
    def div(c):
        c = np.array(c, dtype=float); c[0] -= Ch.chebval(1.0, c)        # subtract the value at z=0
        q, r = Ch.chebdiv(c, np.array([-1.0, 1.0])); return q * 2.0 / hLam
    p1 = div(at); p2 = div(p1); return p1, p2

def etd2_poly(A, Lam, u0, N, at, hLam):
    h = T / N; mv = lambda x: A @ x; p1, p2 = induced(at, hLam); u = u0.copy()
    for _ in range(N):
        gu = g(u); F = mv(u) + gu
        a = u + h * cd.clenshaw_apply(mv, Lam, p1, F)
        u = a + h * cd.clenshaw_apply(mv, Lam, p2, g(a) - gu)
    return u, N * (1 + (len(p1) - 1) + (len(p2) - 1))

def etd2_exact(lam, Q, u0, N):
    h = T / N; z = h * lam; ez = np.exp(z); ph1 = np.expm1(z) / z; ph2 = (ph1 - 1) / z
    small = np.abs(z) < 1e-4; ph2[small] = 0.5 + z[small] / 6
    ap = lambda f, x: Q @ (f * (Q.T @ x)); u = u0.copy()
    for _ in range(N):
        gu = g(u); a = ap(ez, u) + h * ap(ph1, gu); u = a + h * ap(ph2, g(a) - gu)
    return u

def main():
    A, Lam, X, Y = fd_operator(lambda X, Y: 1.0 + 0 * X, lambda X, Y: 2e5 * patch(X, Y))
    u0 = 0.8 * bump(X, Y, 0.4, 0.45, 0.15).ravel(); n0 = np.linalg.norm(u0); mv = lambda x: A @ x
    t0 = time.time()
    sol = solve_ivp(lambda t, u: A @ u + g(u), (0, T), u0, method='Radau', rtol=1e-12, atol=1e-14,
                    jac=lambda t, u: (A + sp.diags(BETA * (1 - 2 * u))).tocsc())
    uT = sol.y[:, -1]; print('reference', sol.status, sol.nfev, f'{time.time()-t0:.0f}s', 'norm ratio', np.linalg.norm(uT) / n0, flush=True)
    lam, Q = np.linalg.eigh(A.toarray()); err = lambda u: float(np.linalg.norm(u - uT) / n0)
    out = dict(info=dict(Lam=Lam, beta=BETA, T=T, growth=float(np.linalg.norm(uT) / n0)), cd=[], interval=[], rkc=[], rock=[], exact=[])
    for N in (2, 4, 8, 16, 32, 64, 128, 256, 512):
        out['exact'].append(dict(N=N, err=err(etd2_exact(lam, Q, u0, N)))); print('exact ETD2RK', N, f"{out['exact'][-1]['err']:.2e}", flush=True)
    cache = {}
    for N in (2, 4, 8, 16, 32, 64, 128, 256, 512):
        h = T / N; hL = h * Lam; smin = cd.s_min(hL)
        for tol in 10.0 ** -np.arange(1.0, 10.01, 1.0):
            for tag in ('cd', 'interval'):
                if tag == 'cd':
                    res = None; m_p = smin + 8
                    while res is None and m_p <= 400:
                        if m_p not in cache: cache[m_p] = cd.lanczos_probe(mv, u0, m_p)
                        pr = cache[m_p]; res = cd.select_polynomial(pr, h, Lam, tol / N); m = pr['m']
                        if res is None: m_p += max(8, m_p // 10)
                else:
                    res = cd.select_polynomial(None, h, Lam, tol / N, measure='interval', smax=600); m = 0
                if res is None: continue
                u, cost = etd2_poly(A, Lam, u0, N, res['at'], hL)
                out[tag].append(dict(N=N, tol=float(tol), s=res['s'], m=m, cost=cost + m, err=err(u)))
                print(tag, N, f'{tol:.0e}', res['s'], m, cost + m, f"{out[tag][-1]['err']:.2e}", flush=True)
    f = lambda u: A @ u + g(u)
    for N in [2 ** k for k in range(1, 14)]:
        h = T / N
        for kind in ('rkc', 'rock'):
            if kind == 'rkc': s = cd.rkc2_stages(h * (Lam + BETA)); step = lambda y: cd.rkc2_step(f, y, h, s)
            else:
                try: i = cd.rock2_index(hLam=h * (Lam + BETA))
                except ValueError: continue
                s = cd.R2_MS[i] + 2; step = lambda y: cd.rock2_step(f, y, h, i)
            u = u0.copy()
            for _ in range(N): u = step(u)
            out[kind].append(dict(N=N, s=s, cost=N * s, err=err(u))); print(kind, N, s, N * s, f"{out[kind][-1]['err']:.2e}", flush=True)
    json.dump(out, open(cd.res(f"partC_beta{int(BETA)}.json"), "w"), indent=1)
if __name__ == '__main__':
    main()
