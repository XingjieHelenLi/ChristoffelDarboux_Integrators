"""Probe reuse: one probe, a family of K initial states (heat operator and absorbing patch)."""
import json, numpy as np, cdlib as cd
from partB import problems, setup
K, N = 16, 8
P = problems(); out = {}
for key in ('B1s', 'B2'):
    d = P[key]; setup(d); A, Lam, T, lam, Q = d['A'], d['Lam'], d['T'], d['lam'], d['Q']; h = T / N; mv = lambda x: A @ x
    n1 = int(np.sqrt(A.shape[0])); x = np.arange(1, n1 + 1) / (n1 + 1); X, Y = np.meshgrid(x, x, indexing='ij')
    rng = np.random.default_rng(5); fam = []
    for _ in range(K):
        cx, cy = rng.uniform(0.25, 0.75, 2); wd = rng.uniform(0.12, 0.2)
        b = np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / wd ** 2).ravel(); fam.append(b / np.linalg.norm(b))
    fam = np.array(fam); Cf = fam @ Q; exact = (Cf * np.exp(T * lam)) @ Q.T
    def errs_poly(at):
        e = []
        for b, ye in zip(fam, exact):
            y = b.copy()
            for _ in range(N): y = cd.clenshaw_apply(mv, Lam, at, y)
            e.append(np.linalg.norm(y - ye))
        return np.array(e)
    def errs_classical(kind, Nc):
        hc = T / Nc
        if kind == 'rkc': s = cd.rkc2_stages(hc * Lam); R = cd.stab_poly(cd.rkc2_step, hc * lam, s=s)
        else: i = cd.rock2_index(hLam=hc * Lam); s = cd.R2_MS[i] + 2; R = cd.stab_poly(cd.rock2_step, hc * lam, idx=i)
        return np.linalg.norm(Cf * (R ** Nc - np.exp(T * lam)), axis=1), s
    # distinct-eigenvalue groups for the transfer factor
    grp = np.concatenate([[0], np.cumsum(np.diff(lam) > 1e-9 * Lam)])
    def gamma(cb, cv):
        nb = np.sqrt(np.bincount(grp, cb ** 2)); nv = np.sqrt(np.bincount(grp, cv ** 2)); return float(np.max(nb / np.maximum(nv, 1e-300)))
    probes = {'first state': fam[0], 'family sum': fam.sum(0) / np.linalg.norm(fam.sum(0))}
    res = dict(K=K, N=N, rows=[])
    for pname, v in probes.items():
        for tol in (1e-4, 1e-6, 1e-8):
            sel = None; m_p = cd.s_min(h * Lam) + 8
            while sel is None:
                pr = cd.lanczos_probe(mv, v, m_p); sel = cd.select_polynomial(pr, h, Lam, tol / N); m_p += 8
            e = errs_poly(sel['at']); emax = float(e.max())
            # interval projection: smallest degree whose worst error over the family is not larger
            s_int = cd.s_min(h * Lam)
            while True:
                ri = cd.smallest_stable(cd.make_fit(None, h, Lam, s_int, measure='interval'))
                if ri is not None and errs_poly(ri['at']).max() <= emax: break
                s_int += 1
            row = dict(probe=pname, tol=tol, s=sel['s'], m=pr['m'], eps=float(sel['eps']), err_max=emax, err_med=float(np.median(e)),
                       err_probe_vec=float(e[0]) if pname == 'first state' else None, s_int=s_int,
                       cost_cd=pr['m'] + K * N * sel['s'], cost_int=K * N * s_int,
                       Gamma_med=float(np.median([gamma(c, v @ Q) for c in Cf])))
            for kind in ('rkc', 'rock'):
                Nc = 1
                while True:
                    try: ec, sc = errs_classical(kind, Nc)
                    except ValueError: Nc *= 2; continue
                    if ec.max() <= emax or Nc >= 2 ** 16: break
                    Nc *= 2
                row[kind + '_N'] = Nc; row[kind + '_s'] = sc; row['cost_' + kind] = K * Nc * sc; row[kind + '_reached'] = bool(ec.max() <= emax)
            res['rows'].append(row); print(key, row, flush=True)
    out[key] = res
json.dump(out, open(cd.res('partB_reuse.json'), 'w'), indent=1)
