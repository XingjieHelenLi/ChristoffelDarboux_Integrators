"""Check of the a priori bound (slow band + stiff cluster) against the constructed polynomial and the CD projection."""
import json, numpy as np, cdlib as cd
from math import comb, factorial
from partA import spectra, mul
def bound(a, c, r, k, m, rho):
    M = np.exp(rho) * (1 - rho / c) ** (-m)
    slow = M * (a / rho) ** (k + 1) / (1 - a / rho)
    stiff = M * (k + 1) * ((c + r) / rho) ** k * (r / c) ** m + np.exp(-(c - r))
    return max(slow, stiff)
def best_bound(a, c, r, s, p=2):
    best = (np.inf, None)
    for k in range(p, s + 1):
        m = s - k
        for rho in np.exp(np.linspace(np.log(a * 1.01), np.log(c * 0.99), 400)):
            b = bound(a, c, r, k, m, rho)
            if b < best[0]: best = (b, (k, m, rho))
    return best
def constructed_error(a, c, r, k, m):
    """sup |e^z - Q(z)(1+z/c)^m| on the two bands, Q = degree-k Taylor polynomial of e^z (1+z/c)^(-m)."""
    g = [(-1) ** i * comb(m + i - 1, i) / c ** i if m > 0 else float(i == 0) for i in range(k + 1)]
    e = [1 / factorial(i) for i in range(k + 1)]
    F = [sum(e[j] * g[i - j] for j in range(i + 1)) for i in range(k + 1)]
    z = np.concatenate([np.linspace(-a, 0, 2001), np.linspace(-c - r, -c + r, 2001)])
    Q = np.polyval(F[::-1], z)
    return float(np.max(np.abs(np.exp(z) - Q * (1 + z / c) ** m)))
S = spectra(); out = {}
for key, (a, c, r) in (('A2', (0.5, 47.5, 2.5)), ('A3', (0.05, 4750.0, 250.0))):
    d = S[key]; pr = cd.lanczos_probe(mul(d['lam']), d['v'], d['m']); chat = cd.probe_coefficients(pr, d['h']); rows = []
    for s in (8, 12, 16, 20, 24, 28, 32):
        b, (k, m, rho) = best_bound(a, c, r, s)
        hL = d['h'] * d['Lam']; x = 1 + 2 * d['lam'] / d['Lam']
        fit = cd.DampedFit(x, d['v'] ** 2, np.exp(d['h'] * d['lam']), s, 2, hL, np.eye(s + 1))
        opt = min(fit.solve(eta)[2] for eta in (0.0, 1e-30, 1e-28, 1e-26))      # exact spectral measure, undamped
        rows.append(dict(s=s, bound=float(b), k=k, m=m, rho=float(rho), constructed=constructed_error(a, c, r, k, m),
                         optimal=float(opt), Delta=float(cd.delta_indicator(pr, d['h'], s, chat=chat)[0])))
        print(key, rows[-1])
    out[key] = dict(a=a, c=c, r=r, hLam=d['h'] * d['Lam'], smin=cd.s_min(d['h'] * d['Lam']), rows=rows)
json.dump(out, open(cd.res('apriori.json'), 'w'), indent=1)
