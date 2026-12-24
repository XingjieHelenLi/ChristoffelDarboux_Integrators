"""Christoffel-Darboux stabilized polynomial integrators: reference implementation.

Implements the Lanczos probe, the polynomial construction and the time-stepping
scheme of the paper, together with the baselines used in its numerical
experiments (interval projection, RKC2, ROCK2).  All methods act on a symmetric
negative semidefinite operator through a user-supplied product x -> A x.
"""
import os
import numpy as np
from numpy.polynomial import chebyshev as Ch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def res(name):
    """Path of a result file in the top-level results/ folder."""
    d = os.path.join(ROOT, 'results'); os.makedirs(d, exist_ok=True); return os.path.join(d, name)

SQ2 = np.sqrt(2.0)
C2_OPT = 0.82          # constant of the optimal second-order stability polynomial


# ----------------------------------------------------------------------------
# Lanczos probe and Gauss-Christoffel data
# ----------------------------------------------------------------------------
def lanczos_probe(matvec, v, m_p, tau_br=1e-12, return_Q=False):
    """Lanczos with full (twice) reorthogonalization.

    Returns dict(alpha, beta, theta, w, m).  Costs m products with A.
    """
    n = v.size
    Q = np.zeros((n, m_p))
    alpha = np.zeros(m_p)
    beta = np.zeros(max(m_p - 1, 0))
    q = v / np.linalg.norm(v)
    Q[:, 0] = q
    m = m_p
    for k in range(m_p):
        u = matvec(Q[:, k])
        r = u - (beta[k - 1] * Q[:, k - 1] if k > 0 else 0.0)
        alpha[k] = Q[:, k] @ r
        r = r - alpha[k] * Q[:, k]
        for _ in range(2):                       # full reorthogonalization, twice
            r -= Q[:, :k + 1] @ (Q[:, :k + 1].T @ r)
        if k == m_p - 1:
            break
        bk = np.linalg.norm(r)
        tol = tau_br * max(1.0, np.linalg.norm(u), abs(alpha[k]),
                           beta[k - 1] if k > 0 else 0.0)
        if bk <= tol:
            m = k + 1
            break
        beta[k] = bk
        Q[:, k + 1] = r / bk
    alpha, beta = alpha[:m], beta[:m - 1]
    T = np.diag(alpha) + np.diag(beta, 1) + np.diag(beta, -1)
    theta, S = np.linalg.eigh(T)
    w = S[0, :] ** 2
    w /= w.sum()
    out = dict(alpha=alpha, beta=beta, theta=theta, w=w, m=m)
    if return_Q:
        out.update(Q=Q[:, :m], S=S)
    return out


def probe_polys(pr, lam, kmax, nder=0):
    """Orthonormal polynomials p_k(lam), k=0..kmax, of the probe measure.

    With nder>0 also returns derivatives of order 1..nder (array [nder+1, len, kmax+1]).
    """
    a, b = pr['alpha'], pr['beta']
    lam = np.atleast_1d(np.asarray(lam, dtype=float))
    P = np.zeros((nder + 1, lam.size, kmax + 1))
    P[0, :, 0] = 1.0
    with np.errstate(over='ignore', invalid='ignore'):
        for k in range(kmax):
            for l in range(nder + 1):
                t = (lam - a[k]) * P[l, :, k]
                if l > 0:
                    t = t + l * P[l - 1, :, k]
                if k > 0:
                    t = t - b[k - 1] * P[l, :, k - 1]
                P[l, :, k + 1] = t / b[k]
    return P if nder > 0 else P[0]


# ----------------------------------------------------------------------------
# Section 4: order-constrained projection in the probe basis and indicator Delta_s
# ----------------------------------------------------------------------------
def probe_coefficients(pr, h):
    """Full-degree discrete coefficients c_hat_k = sum_j w_j exp(h theta_j) p_k(theta_j)."""
    P = probe_polys(pr, pr['theta'], pr['m'] - 1)
    return P.T @ (pr['w'] * np.exp(h * pr['theta']))


def delta_indicator(pr, h, s, p=2, chat=None):
    """Delta_s of Theorem 4.3 (tail and order-correction parts) and the coefficients c_*."""
    if chat is None:
        chat = probe_coefficients(pr, h)
    Dp = probe_polys(pr, [0.0], s, nder=p)[:, 0, :]          # derivatives w.r.t. lambda
    C = Dp / (h ** np.arange(p + 1))[:, None]                # derivatives w.r.t. z
    d = np.ones(p + 1)
    sc = np.linalg.norm(C, axis=1)
    corr = np.linalg.lstsq(C / sc[:, None], (C @ chat[:s + 1] - d) / sc, rcond=None)[0]
    tail2 = float(np.sum(chat[s + 1:] ** 2))
    return np.sqrt(tail2 + corr @ corr), np.sqrt(tail2), np.linalg.norm(corr), chat[:s + 1] - corr


# ----------------------------------------------------------------------------
# Chebyshev-basis machinery (Sections 5-6)
# ----------------------------------------------------------------------------
def cheb_basis(x, s):
    """Orthonormal Chebyshev basis chi_0..chi_s at mapped points x in [-1,1]."""
    V = Ch.chebvander(np.asarray(x, dtype=float), s)
    V[:, 1:] *= SQ2
    return V


def order_constraints(s, p, hLam):
    """D[l,k] = d^l/dz^l chi_k at z=0 (x=1), and d=1 for the exponential."""
    k = np.arange(s + 1, dtype=float)
    D = np.zeros((p + 1, s + 1))
    t = np.ones(s + 1)                                   # T_k^{(l)}(1)
    for l in range(p + 1):
        if l > 0:
            t = t * (k ** 2 - (l - 1) ** 2) / (2 * l - 1)
        D[l] = t * (2.0 / hLam) ** l
    D[:, 1:] *= SQ2
    return D, np.ones(p + 1)


def safety_gram(pr, Lam, s, gamma, M, Nsig=None):
    """Safety Gram matrix H of (35) by Gauss-Chebyshev quadrature with Nsig >= s+1 nodes."""
    if gamma == 0.0 or pr is None:
        return np.eye(s + 1), None, None
    Nsig = Nsig or max(1024, 8 * (s + 1))
    x = np.cos((2 * np.arange(1, Nsig + 1) - 1) * np.pi / (2 * Nsig))
    lam = Lam * (x - 1) / 2
    P = probe_polys(pr, lam, s)
    with np.errstate(over='ignore', invalid='ignore'):
        K = np.sum(P ** 2, axis=1) / (s + 1)
    K[~np.isfinite(K)] = np.inf
    om = 1.0 + gamma * np.minimum(K, M)
    X = cheb_basis(x, s)
    H = (X * om[:, None]).T @ X / Nsig
    return 0.5 * (H + H.T), x, om


def poly_max(a_tilde):
    """max |r(x)| on [-1,1] for a Chebyshev series: stationary points plus a dense grid."""
    s = len(a_tilde) - 1
    pts = [np.array([-1.0, 1.0]), np.cos(np.linspace(0, np.pi, 40 * (s + 1) + 1))]
    if 2 <= s <= 400:
        r = Ch.chebroots(Ch.chebder(a_tilde))
        r = r[np.abs(r.imag) < 1e-9].real
        pts.append(r[(r > -1) & (r < 1)])
    x = np.concatenate(pts)
    return float(np.max(np.abs(Ch.chebval(x, a_tilde))))


class DampedFit:
    """Order-constrained damped least squares (34)/(36) for one degree s.

    nodes/weights describe the fitting measure in the mapped variable x=1+2z/(h Lam).
    """

    def __init__(self, xnodes, w, fvals, s, p, hLam, H):
        self.s, self.p, self.w = s, p, w
        self.B = cheb_basis(xnodes, s)
        self.f = fvals
        D, d = order_constraints(s, p, hLam)
        sc = np.linalg.norm(D, axis=1)
        D, d = D / sc[:, None], d / sc
        Qf, _ = np.linalg.qr(D.T, mode='complete')
        self.Z = Qf[:, p + 1:]
        self.af = np.linalg.lstsq(D, d, rcond=None)[0]
        self.L = np.linalg.cholesky(H).T
        sw = np.sqrt(w)
        self.A1 = sw[:, None] * (self.B @ self.Z)
        self.b1 = sw * (fvals - self.B @ self.af)
        self.A2 = self.L @ self.Z
        self.b2 = -self.L @ self.af
        self.H = H

    def solve(self, eta):
        if self.Z.shape[1] == 0:
            a = self.af.copy()
        else:
            se = np.sqrt(eta)
            Aug = np.vstack([self.A1, se * self.A2])
            rhs = np.concatenate([self.b1, se * self.b2])
            y = np.linalg.lstsq(Aug, rhs, rcond=None)[0]
            a = self.af + self.Z @ y
        eps = np.sqrt(np.sum(self.w * (self.B @ a - self.f) ** 2))
        S = float(a @ self.H @ a)
        at = a.copy()
        at[1:] *= SQ2
        return a, at, eps, S, poly_max(at)


ETA_GRID = np.concatenate([[0.0], 10.0 ** np.arange(-16, 4.01, 0.5)])


def make_fit(pr, h, Lam, s, p=2, gamma=0.0, M=20.0, measure='probe'):
    """Fit object for the CD polynomial (measure='probe') or the interval projection."""
    hLam = h * Lam
    if measure == 'probe':
        x = 1.0 + 2.0 * pr['theta'] / Lam
        H = safety_gram(pr, Lam, s, gamma, M)[0]
        return DampedFit(x, pr['w'], np.exp(h * pr['theta']), s, p, hLam, H)
    N = max(400, 8 * (s + 1))                              # Gauss-Chebyshev rule for sigma_h
    x = np.cos((2 * np.arange(1, N + 1) - 1) * np.pi / (2 * N))
    return DampedFit(x, np.full(N, 1.0 / N), np.exp(hLam * (x - 1) / 2), s, p, hLam,
                     np.eye(s + 1))


def smallest_stable(fit, delta_stab=1e-8, tau_fit=np.inf, grid=ETA_GRID):
    """Smallest eta on the grid passing the contractivity test (and the fit tolerance)."""
    for eta in grid:
        a, at, eps, S, rho = fit.solve(eta)
        if eps > tau_fit:
            return None                                   # early exit (Theorem 5.2)
        if rho <= 1.0 + delta_stab:
            return dict(eta=eta, a=a, at=at, eps=eps, rho=rho, S=S, s=fit.s)
    return None


def s_min(hLam, p=2):
    c = {1: 2.0, 2: C2_OPT}[p]
    return max(p, int(np.ceil(np.sqrt(hLam / c))))


def select_polynomial(pr, h, Lam, tau_fit, tau_pre=None, p=2, gamma=0.0, M=20.0,
                      delta_stab=1e-8, measure='probe', smax=None):
    """Polynomial selection: smallest degree, then smallest damping, meeting both tests."""
    tau_pre = 0.1 * tau_fit if tau_pre is None else tau_pre
    smax = smax or (pr['m'] - 1 if measure == 'probe' else 400)
    chat = probe_coefficients(pr, h) if measure == 'probe' else None
    for s in range(s_min(h * Lam, p), smax + 1):
        if measure == 'probe' and delta_indicator(pr, h, s, p, chat)[0] > tau_pre:
            continue
        res = smallest_stable(make_fit(pr, h, Lam, s, p, gamma, M, measure), delta_stab, tau_fit)
        if res is not None:
            return res
    return None


# ----------------------------------------------------------------------------
# Applying polynomials
# ----------------------------------------------------------------------------
def clenshaw_apply(matvec, Lam, at, b, monitor=False):
    """R(hA) b for R = sum at_k T_k(1+2z/(h Lam)); s products with A, no inner products."""
    s = len(at) - 1
    Ahat = lambda x: x + (2.0 / Lam) * matvec(x)
    d1 = np.zeros_like(b)
    d2 = np.zeros_like(b)
    mx = 0.0
    for k in range(s, 0, -1):
        d1, d2 = (2.0 * Ahat(d1) if k < s else 0.0) - d2 + at[k] * b, d1
        if monitor:
            mx = max(mx, np.linalg.norm(d1))
    y = Ahat(d1) - d2 + at[0] * b
    return (y, mx / np.linalg.norm(b)) if monitor else y


def cheb_eval(at, z, hLam):
    return Ch.chebval(1.0 + 2.0 * np.asarray(z) / hLam, at)


# ----------------------------------------------------------------------------
# Baselines: RKC2 (Verwer-Sommeijer-Hundsdorfer) and ROCK2 (Abdulle-Medovikov)
# ----------------------------------------------------------------------------
def _cheb_T(s, w0):
    T = np.zeros(s + 1); dT = np.zeros(s + 1); d2T = np.zeros(s + 1)
    T[0], T[1], dT[1] = 1.0, w0, 1.0
    for j in range(2, s + 1):
        T[j] = 2 * w0 * T[j - 1] - T[j - 2]
        dT[j] = 2 * T[j - 1] + 2 * w0 * dT[j - 1] - dT[j - 2]
        d2T[j] = 4 * dT[j - 1] + 2 * w0 * d2T[j - 1] - d2T[j - 2]
    return T, dT, d2T


def rkc2_beta(s, eps=2.0 / 13.0):
    """Real stability boundary of RKC2 (computed, not the asymptotic formula)."""
    w0 = 1 + eps / s ** 2
    T, dT, d2T = _cheb_T(s, w0)
    return (1 + w0) * d2T[s] / dT[s]


def rkc2_stages(hLam, eps=2.0 / 13.0):
    s = 2
    while rkc2_beta(s, eps) < hLam:
        s += 1
    return s


def rkc2_step(f, y, h, s, eps=2.0 / 13.0):
    """One RKC2 step for y' = f(y) (autonomous); s evaluations of f."""
    w0 = 1 + eps / s ** 2
    T, dT, d2T = _cheb_T(s, w0)
    w1 = dT[s] / d2T[s]
    b = np.zeros(s + 1)
    b[2:] = d2T[2:] / dT[2:] ** 2
    b[0] = b[1] = b[2]
    a = 1 - b * T
    F0 = f(y)
    Y0, Y1 = y, y + b[1] * w1 * h * F0
    for j in range(2, s + 1):
        mu = 2 * b[j] * w0 / b[j - 1]
        nu = -b[j] / b[j - 2]
        mut = 2 * b[j] * w1 / b[j - 1]
        gat = -a[j - 1] * mut
        Y0, Y1 = Y1, (1 - mu - nu) * y + mu * Y1 + nu * Y0 + mut * h * f(Y1) + gat * h * F0
    return Y1


_R2 = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'rock2_coeffs.npz'))
R2_MS = [int(x) for x in _R2['ms']]


def rock2_index(hLam=None, stages=None):
    """Table index for ROCK2: by the code's rule from h*rho, or the smallest table entry
    with total stage count >= stages."""
    if stages is None:
        mdeg = int(np.sqrt((1.5 + hLam) / 0.811)) + 1
        if mdeg > 200:
            raise ValueError('ROCK2 limited to 200 stages')
        mdeg = max(mdeg, 3) - 2
    else:
        mdeg = stages - 2
    for i, msi in enumerate(R2_MS):
        if msi >= mdeg:
            return i
    raise ValueError('ROCK2 stage table exceeded')


def rock2_step(f, y, h, idx):
    """One ROCK2 step with table index idx; ms[idx]+2 evaluations of f."""
    ms, fp1, fp2, recf = R2_MS, _R2['fp1'], _R2['fp2'], _R2['recf']
    mdeg = ms[idx]
    st = sum(2 * m - 1 for m in ms[:idx])
    u2 = y
    u1 = y + h * recf[st] * f(y)
    u = u1
    for i in range(2, mdeg + 1):
        mu, ka = recf[st + 2 * (i - 2) + 1], recf[st + 2 * (i - 2) + 2]
        nu = -1 - ka
        u = h * mu * f(u1) - nu * u1 - ka * u2
        if i < mdeg:
            u2, u1 = u1, u
    d1, d2 = h * fp1[idx], h * fp2[idx]
    k1 = f(u)
    v = u + d1 * k1
    k2 = f(v)
    return v + d1 * k2 + d2 * (k2 - k1)


def stab_poly(step, z, **kw):
    """Evaluate the stability polynomial of a one-step method at points z."""
    z = np.asarray(z, dtype=float)
    return step(lambda y: z * y, np.ones_like(z), 1.0, **kw)
