"""Part B: CD time stepping vs interval projection vs RKC2 vs ROCK2 on 2D diffusion problems."""
import json, time, numpy as np, scipy.sparse as sp, cdlib as cd
from style import *
NX = 64

def fd_operator(Dfun, kfun, N=NX):
    """5-point conservative discretization of div(D grad u) - kappa u on (0,1)^2, Dirichlet."""
    hx = 1.0 / (N + 1); x = np.arange(1, N + 1) * hx; xe = np.arange(0, N + 2) * hx
    X, Y = np.meshgrid(x, x, indexing='ij'); XE, YE = np.meshgrid(xe, xe, indexing='ij'); D = Dfun(XE, YE)
    Dx = 0.5 * (D[:-1, 1:-1] + D[1:, 1:-1]); Dy = 0.5 * (D[1:-1, :-1] + D[1:-1, 1:])
    idx = np.arange(N * N).reshape(N, N)
    diag = (Dx[:-1] + Dx[1:] + Dy[:, :-1] + Dy[:, 1:]) / hx ** 2 + kfun(X, Y)
    A = sp.diags(-diag.ravel()).tocsr()
    for (r, c, v) in ((idx[:-1, :], idx[1:, :], Dx[1:-1]), (idx[:, :-1], idx[:, 1:], Dy[:, 1:-1])):
        r, c, v = r.ravel(), c.ravel(), (v / hx ** 2).ravel()
        A = A + sp.coo_matrix((v, (r, c)), shape=A.shape) + sp.coo_matrix((v, (c, r)), shape=A.shape)
    A = A.tocsr()
    Lam = float(np.max(-A.diagonal() + np.asarray(abs(A - sp.diags(A.diagonal())).sum(axis=1)).ravel()))   # Gershgorin
    return A, Lam, X, Y

patch = lambda X, Y: ((X >= 0.45) & (X <= 0.75) & (Y >= 0.45) & (Y <= 0.75)).astype(float)
bump = lambda X, Y, cx, cy, wd: np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / wd ** 2)

def problems():
    rng = np.random.default_rng(20261113); P = {}
    A, Lam, X, Y = fd_operator(lambda X, Y: 1.0 + 0 * X, lambda X, Y: 0 * X)
    P['B1s'] = dict(name='heat, smooth data', A=A, Lam=Lam, y0=bump(X, Y, 0.4, 0.45, 0.15).ravel(), T=0.02)
    P['B1r'] = dict(name='heat, rough data', A=A, Lam=Lam, y0=rng.standard_normal(A.shape[0]), T=0.02)
    A, Lam, X, Y = fd_operator(lambda X, Y: 1.0 + 0 * X, lambda X, Y: 2e5 * patch(X, Y))
    P['B2'] = dict(name='absorbing patch', A=A, Lam=Lam, y0=bump(X, Y, 0.4, 0.45, 0.15).ravel(), T=0.02, stiff_cut=1e5)
    A, Lam, X, Y = fd_operator(lambda X, Y: 1.0 + 99.0 * patch(X, Y), lambda X, Y: 0 * X)
    P['B3'] = dict(name='high-contrast inclusion', A=A, Lam=Lam, y0=bump(X, Y, 0.4, 0.45, 0.15).ravel(), T=0.02)
    for d in P.values(): d['y0'] = d['y0'] / np.linalg.norm(d['y0'])
    return P

def run_poly(d, measure, N, tol, pr_cache):
    """CD time stepping for N equal steps and target tolerance tol; returns error, cost and diagnostics."""
    A, Lam, y0, T = d['A'], d['Lam'], d['y0'], d['T']; h = T / N; mv = lambda x: A @ x
    tau_fit = tol / N; smin = cd.s_min(h * Lam); res = None; m_used = 0
    if measure == 'probe':
        m_p = smin + 8
        while res is None and m_p <= 400:
            if m_p not in pr_cache: pr_cache[m_p] = cd.lanczos_probe(mv, y0, m_p)
            pr = pr_cache[m_p]; res = cd.select_polynomial(pr, h, Lam, tau_fit); m_used = pr['m']
            if res is None: m_p += max(8, m_p // 10)
    else:
        res = cd.select_polynomial(None, h, Lam, tau_fit, measure='interval', smax=600)
    if res is None: return None
    y = y0.copy(); mint = 0.0
    for _ in range(N):
        y, mi = cd.clenshaw_apply(mv, Lam, res['at'], y, monitor=True); mint = max(mint, mi)
    return dict(N=N, tol=tol, s=res['s'], eta=float(res['eta']), eps=float(res['eps']), rho=res['rho'], m=m_used,
                cost=m_used + N * res['s'], err=float(np.linalg.norm(y - d['yT'])), mint=float(mint))

def run_classical(d, kind, N):
    A, Lam, y0, T = d['A'], d['Lam'], d['y0'], d['T']; h = T / N; f = lambda x: A @ x
    if kind == 'rkc':
        s = cd.rkc2_stages(h * Lam); step = lambda y: cd.rkc2_step(f, y, h, s)
    else:
        try: i = cd.rock2_index(hLam=h * Lam)
        except ValueError: return None
        s = cd.R2_MS[i] + 2; step = lambda y: cd.rock2_step(f, y, h, i)
    y = y0.copy()
    for _ in range(N): y = step(y)
    return dict(N=N, s=s, cost=N * s, err=float(np.linalg.norm(y - d['yT'])))

TOLS = 10.0 ** -np.arange(-1.0, 10.01, 1.0)
NLIST = dict(B1s=[1, 2, 4, 8, 16, 32, 64], B1r=[1, 2, 4, 8, 16, 32, 64], B2=[1, 2, 4, 8, 16, 32, 64], B3=[8, 16, 32, 64, 128, 256])

def setup(d):
    lam, Q = np.linalg.eigh(d['A'].toarray()); c = Q.T @ d['y0']
    d.update(lam=lam, Q=Q, yT=Q @ (np.exp(d['T'] * lam) * c)); w = c ** 2
    info = dict(name=d['name'], n=int(lam.size), Lam=d['Lam'], lam_max=float(-lam[0]), lam_min=float(-lam[-1]), T=d['T'],
                decay=float(np.linalg.norm(d['yT'])), mass_top_half=float(w[lam < -d['Lam'] / 2].sum()),
                lam99=float(-lam[::-1][np.searchsorted(np.cumsum(w[::-1]), 1 - 1e-8)]))
    if 'stiff_cut' in d:
        st = lam < -d['stiff_cut']; ls = np.sort(-lam); i = np.argmax(np.diff(ls))
        info.update(n_stiff=int(st.sum()), mass_stiff=float(w[st].sum()), gap=[float(ls[i]), float(ls[i + 1])])
    return info

def main():
    P = problems(); out = {}
    for key, d in P.items():
        t0 = time.time(); info = setup(d); print(key, info, flush=True)
        runs = dict(cd=[], interval=[], rkc=[], rock=[], krylov=[]); cache = {}
        for N in NLIST[key]:
            for tol in TOLS:
                for tag, meas in (('cd', 'probe'), ('interval', 'interval')):
                    r = run_poly(d, meas, N, tol, cache)
                    if r: runs[tag].append(r)
                    print('  ', tag, N, f'{tol:.0e}', None if r is None else (r['s'], r['m'], r['cost'], f"{r['err']:.2e}", f"eps={r['eps']:.1e}", f"eta={r['eta']:.0e}", f"Mint={r['mint']:.1f}"), flush=True)
        for N in [2 ** k for k in range(0, 14)]:
            for kind in ('rkc', 'rock'):
                r = run_classical(d, kind, N)
                if r and r['cost'] <= 6e4: runs[kind].append(r); print('  ', kind, N, r['s'], r['cost'], f"{r['err']:.2e}", flush=True)
        pk = cd.lanczos_probe(lambda x: d['A'] @ x, d['y0'], 400, return_Q=True)      # Krylov reference (one step of length T)
        for m in list(range(5, 100, 5)) + list(range(100, 401, 20)):
            a, b = pk['alpha'][:m], pk['beta'][:m - 1]; th, S = np.linalg.eigh(np.diag(a) + np.diag(b, 1) + np.diag(b, -1))
            y = pk['Q'][:, :m] @ (S @ (np.exp(d['T'] * th) * S[0]))
            runs['krylov'].append(dict(m=m, cost=m, err=float(np.linalg.norm(y - d['yT']))))
        out[key] = dict(info=info, runs=runs); print(key, f'done {time.time()-t0:.0f}s', flush=True)
        json.dump(out, open(cd.res('partB.json'), 'w'), indent=1)
if __name__ == '__main__':
    main()
