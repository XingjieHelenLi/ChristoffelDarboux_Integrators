"""Part A: approximation of exp(z) for different spectra (one-step action error)."""
import json, numpy as np, cdlib as cd
from style import *
SEED = 20261113
GRID = np.concatenate([[0.0], 10.0 ** np.arange(-24, 4.01, 0.25)])
mul = lambda lam: (lambda x: lam * x)

def spectra():
    rng = np.random.default_rng(SEED)
    g = lambda n: rng.standard_normal(n)
    S = {}
    lam = -np.linspace(0.02, 1000, 400); S['A1'] = dict(name='dense, uniform weights', lam=lam, v=g(400), h=0.05, m=48)
    lam = np.concatenate([-np.linspace(0.02, 10, 120), -np.linspace(900, 1000, 280)])
    S['A2'] = dict(name='two bands', lam=lam, v=g(400), h=0.05, m=48, stiff=lam < -100, gap=(-890, -20))
    lam = np.concatenate([-np.linspace(0.02, 10, 120), -np.linspace(9e5, 1e6, 280)])
    S['A3'] = dict(name=r'two bands, $h\Lambda=5000$', lam=lam, v=g(400), h=0.005, m=180, stiff=lam < -100)
    lam = np.concatenate([-np.linspace(0.02, 5, 80)] + [-np.linspace(c - 10, c + 10, 80) for c in (150, 420, 700, 990)])
    S['A4'] = dict(name='five clusters', lam=lam, v=g(400), h=0.05, m=48)
    lam = np.concatenate([-np.linspace(0.02, 100, 390), -np.linspace(550, 1000, 10)])
    S['A5'] = dict(name='bulk and ten outliers', lam=lam, v=g(400), h=0.05, m=48, stiff=lam < -200)
    lam = -np.linspace(0.02, 1000, 400); S['A6'] = dict(name='dense, decaying weights', lam=lam, v=g(400) * np.exp(lam / 40), h=0.05, m=48)
    for d in S.values():
        d['v'] = d['v'] / np.linalg.norm(d['v']); d['Lam'] = float(np.max(-d['lam']))
    return S

def act_err(R, d):
    ex = np.exp(d['h'] * d['lam']) * d['v']          # ||v||_2 = 1: error relative to the input vector
    return float(np.linalg.norm(R * d['v'] - ex))

def classical_best(kind, d, budget):
    """Best RKC2/ROCK2 configuration (substeps x stages) using at most `budget` products."""
    z = d['h'] * d['lam']; hL = d['h'] * d['Lam']; best = (np.inf, None)
    for k in range(1, budget // 2 + 1):
        cap = budget // k
        if kind == 'rkc':
            smin = cd.rkc2_stages(hL / k)
            cands = [(s, dict(s=s)) for s in range(smin, cap + 1)]
            step = cd.rkc2_step
        else:
            try: i0 = cd.rock2_index(hLam=hL / k)
            except ValueError: continue
            cands = [(cd.R2_MS[i] + 2, dict(idx=i)) for i in range(i0, len(cd.R2_MS)) if cd.R2_MS[i] + 2 <= cap]
            step = cd.rock2_step
        for s, kw in cands:
            e = act_err(cd.stab_poly(step, z / k, **kw) ** k, d)
            if e < best[0]: best = (e, (k, s))
    return best

def main():
    S = spectra(); out = {}
    for key, d in S.items():
        pr = cd.lanczos_probe(mul(d['lam']), d['v'], d['m']); d['pr'] = pr
        hL = d['h'] * d['Lam']; smin = cd.s_min(hL)
        degs = list(range(80, 141, 10)) if key == 'A3' else [9, 10, 12, 14, 16, 18, 20, 22, 24]
        rows = []
        for s in degs:
            row = dict(s=s)
            for meas in ('probe', 'interval'):
                r = cd.smallest_stable(cd.make_fit(pr, d['h'], d['Lam'], s, measure=meas), grid=GRID)
                tag = 'cd' if meas == 'probe' else 'interval'
                if r is None: row[tag] = None; continue
                R = cd.cheb_eval(r['at'], d['h'] * d['lam'], hL)
                row[tag] = act_err(R, d); row[tag + '_eta'] = float(r['eta']); row[tag + '_rho'] = r['rho']
                if 'stiff' in d: row[tag + '_dstiff'] = float(np.abs(R[d['stiff']]).max())
                if meas == 'probe':
                    y, mint = cd.clenshaw_apply(mul(d['lam']), d['Lam'], r['at'], d['v'], monitor=True)
                    row['cd_mint'] = float(mint); row['cd_eps'] = float(r['eps'])
                    row['cd_clenshaw_dev'] = float(np.linalg.norm(y - R * d['v']))
            for kind in ('rkc', 'rock'):
                e, cfg = classical_best(kind, d, s); row[kind] = None if cfg is None else e; row[kind + '_cfg'] = cfg
            rows.append(row)
            f = lambda x: '   --   ' if x is None else f'{x:8.2e}'
            print(key, s, f(row['cd']), f(row['interval']), f(row['rkc']), row['rkc_cfg'], f(row['rock']), row['rock_cfg'], f"Mint={row.get('cd_mint',0):.1f}", flush=True)
        out[key] = dict(name=d['name'], hLam=hL, smin=smin, m=pr['m'], rows=rows)
    json.dump(out, open(cd.res('partA_spectra.json'), 'w'), indent=1)
    # ---- figure: six panels
    fig, axs = plt.subplots(2, 3, figsize=(6.9, 4.1), sharey=False)
    for ax, key in zip(axs.ravel(), ['A1', 'A2', 'A3', 'A4', 'A5', 'A6']):
        rows = out[key]['rows']
        for tag in ('cd', 'interval', 'rkc', 'rock'):
            xs = [r['s'] for r in rows if r[tag] is not None]; ys = [max(r[tag], 1e-16) for r in rows if r[tag] is not None]
            ax.semilogy(xs, ys, **STY[tag])
        ax.set_title(f"({key}) {out[key]['name']}", loc='left')
        ax.set_ylim(1e-16, 5); ax.set_yticks([1e-15, 1e-10, 1e-5, 1])
    for ax in axs[1]: ax.set_xlabel('products with $A$ per action')
    for ax in axs[:, 0]: ax.set_ylabel(r'action error $\mathcal{E}_{\rm act}$')
    h_, l_ = axs[0, 0].get_legend_handles_labels()
    fig.legend(h_, l_, loc='upper center', ncol=4, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.97)); save(fig, 'figA_spectra')

if __name__ == '__main__':
    main()
