"""Part A diagnostics on the two-band spectrum A2: estimators, damping sweep, gamma, gap robustness, probe transfer."""
import json, numpy as np, cdlib as cd
from style import *
from partA import spectra, GRID, mul
S = spectra(); out = {}
d = S['A2']; lam, v, h, Lam = d['lam'], d['v'], d['h'], d['Lam']; hL = h * Lam; z = h * lam
abserr = lambda R, b: float(np.linalg.norm((R - np.exp(z)) * b))

# ---- D1: computable indicators against the true error
out['D1'] = {}
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.5), sharey=True)
for ax, m in zip(axs, (24, 48)):
    pr = cd.lanczos_probe(mul(lam), v, m); chat = cd.probe_coefficients(pr, h); rows = []
    for s in range(9, m - 1):
        D = cd.delta_indicator(pr, h, s, chat=chat)[0]
        r = cd.smallest_stable(cd.make_fit(pr, h, Lam, s), grid=GRID)
        rows.append(dict(s=s, Delta=float(D), eps=None if r is None else float(r['eps']),
                         true=None if r is None else abserr(cd.cheb_eval(r['at'], z, hL), v)))
    out['D1'][m] = rows
    fl = lambda k: ([r['s'] for r in rows if r[k]], [max(r[k], 1e-17) for r in rows if r[k]])
    ax.semilogy(*fl('Delta'), color=COL['mute'], ls=':', marker='v', ms=3.5, lw=1.3, label=r'$\Delta_s$ (undamped indicator)')
    ax.semilogy(*fl('true'), color=COL['cd'], ls='-', marker='o', ms=3.2, lw=1.3, mec='white', mew=.5, label=r'true error $\|(R_{\eta_*}(hA)-e^{hA})v\|_2$')
    ax.semilogy(*fl('eps'), color=COL['interval'], ls='none', marker='s', ms=6, mfc='none', mew=1.0, label=r'$\varepsilon_{\eta_*}$ (measured fit)')
    ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(integer=True))
    ax.set_title(f'probe length $m={m}$', loc='left'); ax.set_xlabel('degree $s$'); ax.set_ylim(1e-17, 1)
axs[1].legend(loc='upper right'); save(fig, 'figA_estimator')

# ---- D2: damping sweep at s = 16
pr = cd.lanczos_probe(mul(lam), v, 48); s = 16; out['D2'] = {}
etas = 10.0 ** np.arange(-24, 2.01, 0.25)
fig, axs = plt.subplots(1, 3, figsize=(6.9, 2.2))
for gamma, ls, c in ((5.0, '-', COL['cd']), (0.0, '--', COL['interval'])):
    fit = cd.make_fit(pr, h, Lam, s, gamma=gamma); rows = []
    for eta in etas:
        a, at, eps, Sv, rho = fit.solve(eta)
        rows.append(dict(eta=float(eta), eps=float(eps), S=Sv, rho=rho, true=abserr(cd.cheb_eval(at, z, hL), v)))
    out['D2'][gamma] = rows; lab = rf'$\gamma={gamma:g}$'
    axs[0].loglog(etas, [r['eps'] for r in rows], color=c, ls=ls, lw=1.4, label=lab)
    axs[1].loglog(etas, [r['S'] for r in rows], color=c, ls=ls, lw=1.4, label=lab)
    axs[2].loglog(etas, [r['rho'] for r in rows], color=c, ls=ls, lw=1.4, label=lab)
    eps_ = np.array([r['eps'] for r in rows]); S_ = np.array([r['S'] for r in rows]); rho_ = np.array([r['rho'] for r in rows])
    out['D2'][f'mono_{gamma}'] = dict(E_nondecreasing=bool(np.all(np.diff(eps_) >= -1e-13 * eps_[1:] - 1e-16)),
        S_nonincreasing=bool(np.all(np.diff(S_) <= 1e-9 * S_[:-1])), rho_monotone=bool(np.all(np.diff(rho_) <= 1e-12)),
        rho_increases=int(np.sum(np.diff(rho_) > 1e-9)))
axs[2].axhline(1.0, color=COL['mute'], lw=0.7)
for ax, t in zip(axs, (r'fit $\varepsilon_\eta=E(\eta)^{1/2}$', r'safety norm $S(\eta)$', r'interval maximum $\rho_\eta$')):
    ax.set_title(t, loc='left'); ax.set_xlabel(r'damping $\eta$'); ax.set_xticks([1e-24, 1e-16, 1e-8, 1])
axs[0].legend(); save(fig, 'figA_damping')

# ---- D3: effect of the adaptive weight
out['D3'] = []
for key, s in (('A2', 16), ('A3', 110), ('A4', 16), ('A5', 16), ('A6', 16)):
    dd = S[key]; prk = cd.lanczos_probe(mul(dd['lam']), dd['v'], dd['m']); zz = dd['h'] * dd['lam']
    for gamma, M in ((0, 20), (1, 20), (5, 20), (20, 20), (5, 1e3)):
        r = cd.smallest_stable(cd.make_fit(prk, dd['h'], dd['Lam'], s, gamma=gamma, M=M), grid=GRID)
        e = float(np.linalg.norm((cd.cheb_eval(r['at'], zz, dd['h'] * dd['Lam']) - np.exp(zz)) * dd['v']))
        out['D3'].append(dict(key=key, s=s, gamma=gamma, M=M, eta=float(r['eta']), err=e))
        print('D3', key, s, gamma, M, f"eta={r['eta']:.1e} err={e:.2e}")

# ---- D4: eigenvalues appearing in the gap (spectral drift)
rng = np.random.default_rng(7); lg = -np.linspace(60, 860, 20); out['D4'] = []
lam2 = np.concatenate([lam, lg]); g = rng.standard_normal(20); g *= 0.1 / np.linalg.norm(g)
b2 = np.concatenate([np.sqrt(0.99) * v, g]); z2 = h * lam2
for s in (12, 16, 20):
    fit = cd.make_fit(pr, h, Lam, s); a0 = fit.solve(0.0); r = cd.smallest_stable(fit, grid=GRID)
    row = dict(s=s)
    for tag, at, rho in (('undamped', a0[1], a0[4]), ('damped', r['at'], r['rho'])):
        R = cd.cheb_eval(at, z2, hL)
        row[tag] = dict(rho=rho, amp_gap=float(np.abs(R[-20:]).max()), err1=float(np.linalg.norm((R - np.exp(z2)) * b2)),
                        err10=float(np.linalg.norm((R ** 10 - np.exp(10 * z2)) * b2)), err_orig=abserr(cd.cheb_eval(at, z, hL), v))
    out['D4'].append(row); print('D4', row)

# ---- D5: probe-to-vector transfer
r = cd.smallest_stable(cd.make_fit(pr, h, Lam, 16), grid=GRID); R = cd.cheb_eval(r['at'], z, hL)
L2v = abserr(R, v); rng = np.random.default_rng(11); out['D5'] = dict(L2v=L2v, rows=[])
def unit(x): return x / np.linalg.norm(x)
slow = lam > -100
cases = {'second random vector': unit(rng.standard_normal(400)),
         'slow band only': unit(rng.standard_normal(400) * slow),
         'stiff band only': unit(rng.standard_normal(400) * ~slow),
         'smooth weights': unit(np.exp(lam / 40) * rng.standard_normal(400))}
for name, b in cases.items():
    Gam = float(np.max(np.abs(b) / np.abs(v))); e = abserr(R, b)
    out['D5']['rows'].append(dict(case=name, Gamma=Gam, err=e, bound=Gam * L2v)); print('D5', name, f"Gamma={Gam:.1f} err={e:.2e} bound={Gam*L2v:.2e}")
# probe that misses the stiff band entirely
vs = unit(v * slow); prs = cd.lanczos_probe(mul(lam), vs, 48)
rs = cd.smallest_stable(cd.make_fit(prs, h, Lam, 16), grid=GRID); Rs = cd.cheb_eval(rs['at'], z, hL)
a0 = cd.make_fit(prs, h, Lam, 16).solve(0.0)
out['D5']['blind'] = dict(m=prs['m'], err_probe=abserr(Rs, vs), err_random=abserr(Rs, v), max_stiff=float(np.abs(Rs[~slow]).max()),
                          undamped_max_stiff=float(np.abs(cd.cheb_eval(a0[1], z, hL)[~slow]).max()), undamped_err_random=abserr(cd.cheb_eval(a0[1], z, hL), v))
print('D5 blind', out['D5']['blind']); print('D2 mono', {k: v_ for k, v_ in out['D2'].items() if str(k).startswith('mono')})
json.dump(out, open(cd.res('partA_diag.json'), 'w'), indent=1)
