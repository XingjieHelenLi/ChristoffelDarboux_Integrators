import json, numpy as np, cdlib as cd
A = json.load(open(cd.res('partA_spectra.json'))); B = json.load(open(cd.res('partB.json')))
def sci(x, d=1):
    if x is None: return '--'
    e = int(np.floor(np.log10(abs(x)))); m = x / 10 ** e
    if round(m, d) >= 10: m /= 10; e += 1
    return f"${m:.{d}f}\\times10^{{{e}}}$"
def best(runs, t, sub=None):
    c = [r for r in runs if r['err'] <= t]
    if not c: return None
    return min(c, key=(lambda r: r['cost'] - (r.get('m', 0) if sub else 0)))
T = {}
spec = [('A1', 'S1', 'dense, uniform weights', '$[-1000,-0.02]$ (400)'),
        ('A2', 'S2', 'two bands', '$[-10,-0.02]$ (120) $\\cup$ $[-1000,-900]$ (280)'),
        ('A5', 'S3', 'bulk and outliers', '$[-100,-0.02]$ (390) $\\cup$ $[-1000,-550]$ (10)'),
        ('A6', 'S4', 'dense, decaying weights', 'as S1, with $v_i\\propto g_i\\,e^{\\lambda_i/40}$')]
T['tabSpectra'] = '\n'.join(f"{s} & {d} & {sp} \\\\" for _, s, d, sp in spec)
rows = []
for key, s_, _, _ in spec:
    for s in (16, 24):
        r = next(r for r in A[key]['rows'] if r['s'] == s)
        rows.append(f"{s_ if s == 16 else ''} & {s} & {sci(r['cd'])} & {sci(r['interval'])} & {sci(r['rkc'])} & {sci(r['rock'])} \\\\")
    if s_ != 'S4': rows.append('\\addlinespace')
T['tabA'] = '\n'.join(rows)
rows = []
for key, name in (('B1s', 'L1'), ('B1r', 'L2'), ('B2', 'L3')):
    for t in (1e-2, 1e-4, 1e-6, 1e-8):
        R = B[key]['runs']; c = best(R['cd'], t); cr = best(R['cd'], t, sub=True)
        cells = [str(c['cost']), str(cr['cost'] - cr['m'])] + [str(best(R[tag], t)['cost']) for tag in ('interval', 'rkc', 'rock')]
        rows.append(f"{name if t == 1e-2 else ''} & $10^{{{int(np.log10(t))}}}$ & " + ' & '.join(cells) + ' \\\\')
    if name != 'L3': rows.append('\\addlinespace')
T['tabB'] = '\n'.join(rows)
rows = []; facts = []
for b in (1, 10, 100):
    C = json.load(open(cd.res(f'partC_beta{b}.json')))
    for t in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
        cells = []
        for tag in ('cd', 'interval', 'rkc', 'rock'):
            r = best(C[tag], t); cells.append('--' if r is None else f"{r['cost']} ({r['N']}, {r['s']})")
        rows.append(f"{'$'+str(b)+'$' if t == 1e-2 else ''} & $10^{{{int(np.log10(t))}}}$ & " + ' & '.join(cells) + ' \\\\')
        c, i, k, o = (best(C[tag], t) for tag in ('cd', 'interval', 'rkc', 'rock'))
        facts.append((b, t, None if c is None else round(c['cost'] / k['cost'], 2), None if c is None else round(c['cost'] / o['cost'], 2), None if c is None or i is None else round(c['cost'] / i['cost'], 2)))
    if b != 100: rows.append('\\addlinespace')
    ex = {r['N']: r['err'] for r in C['exact']}
    dev = [abs(r['err'] / ex[r['N']] - 1) for r in C['cd'] if r['N'] in ex and r['tol'] <= 0.1 * ex[r['N']]]
    print('beta', b, C['info'], 'exact', [(N, f'{e:.1e}') for N, e in ex.items()], 'maxdev %.4f n=%d' % (max(dev), len(dev)),
          'stable', all(np.isfinite(r['err']) and r['err'] < 1 for r in C['cd'] + C['interval']), len(C['cd']))
    print('   rkc', [(r['N'], r['s'], r['cost'], f"{r['err']:.1e}") for r in C['rkc']][:11]); print('   rock', [(r['N'], r['s'], r['cost'], f"{r['err']:.1e}") for r in C['rock']][:11])
T['tabC'] = '\n'.join(rows)
json.dump(T, open(cd.res('tables.json'), 'w'), indent=1)
for k, v in T.items(): print('%%', k); print(v)
print('cd/rkc, cd/rock, cd/int:'); [print('  ', f) for f in facts]
