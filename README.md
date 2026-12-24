# Christoffel–Darboux stabilized polynomial integrators

Python code for the numerical experiments of the paper

> X. Li and S. J. Thomas, *Christoffel–Darboux Stabilized Polynomial Integrators*,
> submitted to BIT Numerical Mathematics, 2026.

The method builds an explicit polynomial propagator for stiff systems
`y' = A y (+ g(y))` with `A` symmetric negative semidefinite. A short Lanczos
probe gives a Gaussian quadrature rule for the spectral measure of the data. An
order-constrained polynomial approximation of the exponential is fitted on that
measure, damped on the whole spectral interval, checked for contractivity, and
applied with one matrix–vector product per degree and no inner products.

## Contents

| Path | Purpose |
|---|---|
| `code/cdlib.py` | Library: Lanczos probe, polynomial construction and selection, Clenshaw application, and the baselines (interval projection, RKC2, ROCK2) |
| `code/example.py` | Minimal usage example (1D heat equation) |
| `code/test_lib.py` | Checks of the RKC2 and ROCK2 implementations and of the polynomial construction |
| `code/partA.py` | Approximation of the exponential for model spectra |
| `code/partA_diag.py`, `code/apriori.py` | Diagnostics for the two-band spectrum: undamped polynomial, internal amplification, a priori bound |
| `code/partB.py`, `code/partB_reuse.py` | Linear diffusion problems; reuse of one probe for 16 initial states |
| `code/partC.py` | Semilinear problem with the induced phi-polynomials |
| `code/make_tables.py`, `code/make_figures.py` | Tables and figures of the paper from the files in `results/` |
| `code/rock2_coeffs.npz` | ROCK2 coefficient tables (see `THIRD_PARTY_NOTICES.md`) |
| `results/` | Stored results (JSON) from which the tables and figures of the paper were made |
| `figures/` | Output folder of `make_figures.py` |

## Requirements

Python 3 with NumPy, SciPy and Matplotlib:

```
pip install -r requirements.txt
```

The code was last run with Python 3.13, NumPy 2.5, SciPy 1.18 and Matplotlib 3.11.
All scripts can be started from any folder; they locate `results/` and
`figures/` relative to their own position.

## Quick start

```
python code/example.py      # one probe, one polynomial, four time steps
python code/test_lib.py     # checks of the implementation
```

The core of `example.py`:

```python
import cdlib as cd

probe = cd.lanczos_probe(matvec, y0, 60)               # once; reusable for any h
poly = cd.select_polynomial(probe, h, Lam, tol / N)    # degree, damping, coefficients
y = y0.copy()
for _ in range(N):
    y = cd.clenshaw_apply(matvec, Lam, poly["at"], y)  # poly["s"] products per step
```

Here `matvec` is the product `x -> A x`, `Lam` is an upper bound of the spectral
radius of `A`, and `select_polynomial` returns `None` if no polynomial passes the
accuracy and contractivity tests (extend the probe or reduce `h`).

## Reproducing the paper

The tables and figures can be rebuilt from the stored results in a few seconds:

```
python code/make_tables.py                              # LaTeX rows -> results/tables.json
python code/make_figures.py spectra linear semilinear   # figures/fig1spectra.pdf, fig2linear.pdf, fig3semilinear.pdf
```

To recompute the results themselves (times measured on two cores of a cloud
machine; each script overwrites its file in `results/`):

| Command | Output in `results/` | Time |
|---|---|---|
| `python code/partA.py` | `partA_spectra.json` | 4 s |
| `python code/partA_diag.py` | `partA_diag.json` | 3 s |
| `python code/apriori.py` | `apriori.json` | 1 s |
| `python code/partB.py` | `partB.json` | 10 min |
| `python code/partB_reuse.py` | `partB_reuse.json` | 2.5 min |
| `BETA=1 python code/partC.py` (also `BETA=10`, `BETA=100`) | `partC_beta1.json`, ... | 3.5 min each |

Which script produces which item of the section "Numerical experiments":

| Item in the paper | Script | Result file |
|---|---|---|
| Model spectra S1–S4: table of action errors at equal work, figure of error against products | `partA.py` | `partA_spectra.json` |
| A priori bound for the spectrum S2 | `apriori.py` | `apriori.json` |
| Undamped polynomial and internal amplification for S2 | `partA_diag.py` | `partA_diag.json` |
| Linear problems L1–L3: table of products needed for a given error, figure of error against products | `partB.py` | `partB.json` |
| Reuse of one probe for 16 initial states | `partB_reuse.py` | `partB_reuse.json` |
| Semilinear problem: table and figure for the three values of beta | `partC.py` | `partC_beta*.json` |

The scripts use their own short names for the test cases:

| Paper | Code |
|---|---|
| S1, S2, S3, S4 | `A1`, `A2`, `A5`, `A6` |
| L1, L2, L3 | `B1s`, `B1r`, `B2` |

The scripts also compute a few cases that are not reported in the paper
(spectra `A3`, `A4`, the problem `B3`, and additional diagnostics in
`partA_diag.py`).

### Notes on reproducibility

- Random vectors are generated with `numpy.random.default_rng` and fixed seeds:
  `20261113` in `partA.py` and `partB.py`, and `5` for the family of initial
  states in `partB_reuse.py`.
- A rerun with the library versions listed above reproduced all tables of the
  paper, with one exception: the entry for S2 at 24 products, which is at the
  level of rounding errors, came out as `2.3e-15` instead of `2.2e-15`.
  Quantities of this size (errors near `1e-15`, the indicator below `1e-12`)
  depend on the platform and on the versions of NumPy and the BLAS library.
- For the same reason a run that is very close to an acceptance threshold can
  be accepted on one machine and rejected on another. In the rerun, one
  additional run of the problem L3 was accepted; it does not change any number
  in the paper.

## Use of AI tools

The code was generated with the large language model Claude (Anthropic) and
checked by the authors, as declared in the paper.

## License

The code is released under the MIT License, see `LICENSE`. The ROCK2 coefficient
tables come from OrdinaryDiffEq.jl, which is also MIT-licensed; see
`THIRD_PARTY_NOTICES.md`.

## Citation

If you use this code, please cite the paper above. Citation details will be
updated on publication.

## Contact

CONTACT_NAME, CONTACT_EMAIL
