"""Figures 1-3 of the paper, built from the stored result files in results/."""
import json, sys, numpy as np, cdlib as cd
from style import *
STY['cd']['label'] = 'CD'
def front(pts, gain=1.0):
    pts = sorted(pts); f = []; best = np.inf
    for c, e in pts:
        if e < gain * best: f.append((c, e)); best = e
    return np.array(f)

def fig_spectra():
    A = json.load(open(cd.res('partA_spectra.json')))
    panels = [('A1', '(S1) dense spectrum, uniform weights'), ('A2', '(S2) two bands'),
              ('A5', '(S3) bulk and outliers'), ('A6', '(S4) dense spectrum, decaying weights')]
    fig, axs = plt.subplots(2, 2, figsize=(6.2, 4.3), sharex=True, sharey=True)
    for ax, (key, title) in zip(axs.ravel(), panels):
        rows = A[key]['rows']
        for tag in ('rkc', 'rock', 'interval', 'cd'):
            xs = [r['s'] for r in rows if r[tag] is not None]; ys = [max(r[tag], 1e-16) for r in rows if r[tag] is not None]
            ax.semilogy(xs, ys, **STY[tag])
        ax.set_title(title, loc='left'); ax.set_ylim(1e-16, 5); ax.set_yticks([1e-15, 1e-10, 1e-5, 1]); ax.set_xticks([10, 12, 14, 16, 18, 20, 22, 24])
    for ax in axs[1]: ax.set_xlabel('products with $A$')
    for ax in axs[:, 0]: ax.set_ylabel(r'action error $\mathcal{E}_{\rm act}$')
    h_, l_ = axs[0, 0].get_legend_handles_labels(); o = [3, 2, 0, 1]
    fig.legend([h_[i] for i in o], [l_[i] for i in o], loc='upper center', ncol=4, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.98)); save(fig, 'fig1spectra')

def fig_linear():
    B = json.load(open(cd.res('partB.json')))
    panels = [('B1s', '(L1) heat equation, smooth data'), ('B1r', '(L2) heat equation, rough data'), ('B2', '(L3) absorbing patch')]
    fig, axs = plt.subplots(1, 3, figsize=(6.9, 2.6), sharey=True)
    for ax, (key, title) in zip(axs, panels):
        R = B[key]['runs']
        f = front([(r['cost'], r['err']) for r in R['krylov']]); ax.loglog(f[:, 0], f[:, 1], color='#9a9993', lw=1.2, label='Lanczos (reference)')
        for tag in ('rkc', 'rock', 'interval'):
            f = front([(r['cost'], r['err']) for r in R[tag]]); ax.loglog(f[:, 0], f[:, 1], **STY[tag])
        f = front([(r['cost'] - r['m'], r['err']) for r in R['cd']])
        ax.loglog(f[:, 0], f[:, 1], color=COL['cd'], ls=':', lw=1.3, marker='o', ms=4, mfc='white', mew=0.9, label='CD, probe reused')
        f = front([(r['cost'], r['err']) for r in R['cd']]); st = dict(STY['cd']); st['label'] = 'CD, probe included'; ax.loglog(f[:, 0], f[:, 1], **st)
        ax.set_title(title, loc='left'); ax.set_ylim(1e-11, 2); ax.set_yticks([1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1]); ax.set_xlim(20, 2e4)
        ax.set_xlabel('total products with $A$')
    axs[0].set_ylabel(r'error at $T$')
    h_, l_ = axs[0].get_legend_handles_labels(); o = [5, 4, 3, 1, 2, 0]
    fig.legend([h_[i] for i in o], [l_[i] for i in o], loc='upper center', ncol=3, bbox_to_anchor=(0.5, 1.16))
    fig.tight_layout(); save(fig, 'fig2linear')

def fig_semilinear():
    betas = (1, 10, 100)
    fig, axs = plt.subplots(1, 3, figsize=(6.9, 2.6), sharey=True)
    for ax, b in zip(axs, betas):
        C = json.load(open(cd.res(f'partC_beta{b}.json')))
        for tag in ('rkc', 'rock', 'interval', 'cd'):
            f = front([(r['cost'], r['err']) for r in C[tag]], gain=0.8); st = dict(STY[tag])
            if tag in ('cd', 'interval'): st['label'] = ('CD' if tag == 'cd' else 'interval projection') + ' (exponential scheme)'
            ax.loglog(f[:, 0], f[:, 1], **st)
        ax.set_title(rf'$\beta={b}$', loc='left'); ax.set_xlabel('total products with $A$'); ax.set_xlim(100, 3e4); ax.set_ylim(1e-9, 1)
    axs[0].set_ylabel(r'error at $T$')
    h_, l_ = axs[0].get_legend_handles_labels(); o = [3, 2, 0, 1]
    fig.legend([h_[i] for i in o], [l_[i] for i in o], loc='upper center', ncol=4, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout(); save(fig, 'fig3semilinear')

if __name__ == '__main__':
    for name in sys.argv[1:]: globals()['fig_' + name]()
