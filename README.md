# Regulatory–inflammatory dynamics in CCHFV infection under anti-TNF-α treatment

Reproducible code for the mathematical modelling section of the manuscript on
anti-TNF-α treatment in a CCHFV mouse model (IFNAR⁻/⁻).

A single script calibrates the **published model**, quantifies what the data can
and cannot determine about it, derives its equilibria and control number, and
writes Figures 6–8 at 300 dpi.

## Quick start

```bash
pip install -r requirements.txt
python cchf_immune_model.py --data All_Data.xlsx --out results
```

`All_Data.xlsx` is the experimental data file (one row per mouse; sheets
`Immuno Profiling` and `Virus Load`). It is not redistributed here — place your
copy next to the script or pass `--data`.

Options: `--n-boot` (bootstrap resamples, default 100), `--n-starts` (restarts
for the multistart optimiser, default 24), `--out`. A full run takes a few
minutes on a laptop.

## The model

```
dV/dt = a V - b R V
dR/dt = c R (1 - R/R_max) + d V - e I R
dI/dt = f V / (1 + h R) - mu I + s
```

States are non-dimensionalised against the **uninfected untreated** arm, so that
the healthy host sits at `r = i = 1`:

- `r(t) = Treg(%) × pFoxp3(MFI) / R̄`, with `R̄ = 1.362 × 10⁵`
- `i(t) = Th1(%) × IL-6(pg/ml) / I*`, with `I* = 44.16`
- `v(t) = V(t) / V(untreated, day 4)`

`μ = 0.25 day⁻¹` is fixed from the literature (cytokine half-life ≈ 6 h).

## What the calibration does differently

| | manuscript as submitted | this code |
|---|---|---|
| time points | days 4 and 10 | days 2, 4, 6, 8, 10 |
| observations | group means | every mouse (88 observations of `r` and `i`) |
| uninfected arms | not used | used to pin each arm's virus-free equilibrium |
| `e`, `s` | fitted | determined by the uninfected arms |
| uncertainty | none reported | bootstrap and profile-likelihood intervals |
| threshold claims | asserted | derived, with the control number `ℛ_V` |

Pinning the virus-free equilibrium is the main gain. The published model has

```
R̄ = R_max (1 − e s / (c μ)),      I* = s / μ
```

so requiring each arm to sit at its own measured uninfected state fixes

```
untreated : (r, i) = (1, 1)          →  s = μ,        e = c (1 − 1/r_max)
treated   : (r, i) = (1.270, 0.531)  →  s = 0.531 μ,  e = c (1 − 1.270/r_max) / 0.531
```

Two parameters that were free become measurements, and the treated arm's
baseline — `s_T/s_U = 0.53`, that is anti-TNF-α roughly halves basal
inflammatory production — comes from data the submitted manuscript never used.

## Analytical results

The virus-free equilibrium is `E₀ = (0, R̄, s/μ)`, positive iff `es < cμ`. Its
Jacobian is block triangular; the `(R, I)` block has `trace = −(c + μ − es/μ) < 0`
and `det = cμ − es > 0` whenever `R̄ > 0`, so that block is always stable and the
stability of `E₀` rests on the single eigenvalue `a − bR̄`. Writing the control
number

```
ℛ_V = a / (b R̄) = a c μ / (b R_max (c μ − e s))
```

`E₀` is locally asymptotically stable iff `ℛ_V < 1`, with a transcritical
bifurcation at `ℛ_V = 1`.

**`h` does not appear in `ℛ_V`.** In this model regulatory potency cannot
determine whether the virus is controlled. It moves the inflammatory set-point
only, and only where the virus persists, since
`sign(∂I*/∂h) = −sign(ℛ_V − 1)`. At the interior equilibrium `R* = a/b`,
independent of `e`, `f`, `h`, `s` and `μ`, so therapy cannot move the regulatory
level there either. This replaces the informal statement that the bifurcation
occurs when `f` overcomes `h`.

## Structural diagnostic of the viral equation

`clearance_sign_test()` runs a check that needs no fitting. Over days 4–10 the
mean of `d(ln v)/dt` equals `b⟨x⟩ − a`, so the two arms give two linear equations
in `(a, b)`. With the Δ-Ct values reported in the manuscript the untreated arm
clears **faster** (1.225 day⁻¹ against 0.762) while carrying a **four-fold lower**
regulatory compartment (`⟨r⟩ = 0.334` against `1.370`). Solving gives

- `x = r` (the published term): `a = −1.374`, `b = −0.446`
- `x = i`: `a = −0.459`, `b = +0.051`

Neither is admissible for non-negative rates. No first-order clearance term of
this form can reproduce both arms, whatever the initial conditions, because
inflammation rises while viral burden falls and the arm with less regulation
clears faster.

The calibration bears this out: `b` is driven to its lower bound, so the fit
effectively switches the Treg-mediated clearance term off, and the viral
residuals reach 5.9 SD (`SSR = 82.7` over 8 viral residuals, against `SSR = 76.6`
over 88 residuals of `r` and `i`). With `b → 0` the control number diverges, that
is the fitted model never controls the virus through the regulatory compartment.
This is reported as a limitation of the model rather than repaired by changing
it; the regulatory and inflammatory compartments, which carry the paper's
argument, are fitted well (`SSR/dof ≈ 0.87` on their own residuals).

## Identifiability

`parameters.csv` carries bootstrap intervals, profile-likelihood intervals and a
flag for parameters resting on a bound. Two results matter for interpretation:

- **`h` is not identifiable.** Its profile interval spans the searched range, and
  the sign of its apparent treatment effect is not stable. The data cannot
  support a claim that therapy acts by increasing regulatory potency — which is
  consistent with `h` being absent from `ℛ_V`.
- **`b`** is driven to its lower bound, as the diagnostic above predicts.

What the data do support is `e_T/e_U ≈ 0.19`, a roughly five-fold reduction in
inflammation-driven destabilisation of the regulatory compartment, and
`s_T/s_U = 0.53`, both anchored to the uninfected arms rather than fitted.

## Immune Regulation Index

`IRI` is reported normalised to the uninfected baseline, so that a healthy animal
sits at 1 and the index is dimensionless. Computed per mouse, with the spread
across animals:

| day | untreated | anti-TNF-α |
|---|---|---|
| 2 | 0.44 | 0.75 |
| 4 | 0.18 | 0.67 |
| 6 | 0.044 | 0.47 |
| 8 | 0.017 | 0.15 |
| 10 | 0.004 | 0.13 |

The index falls in **both** arms, about nine times more slowly under therapy; the
separation between arms widens from 3.8-fold at day 4 to 34.8-fold at day 10.

## Treg suppression threshold

Fitting a Hill function to suppression of CD69 against phosphorylated Foxp3 over
all 54 mice gives a half-maximal point at **7 859 MFI** (95 % CI 6 977–9 209) with
Hill coefficient **1.24** (95 % CI 1.13–1.52) and R² = 0.878. Fixing the
coefficient at 4 lowers R² to 0.583. The relationship is graded rather than
switch-like, and no bootstrap resample places the half-maximal point above
15 000 MFI.

## Timing of therapy (Figure 8)

In the timing scenario only the **measured** effects of therapy switch at the
start time: the regulatory set-point through `e` and the basal inflammatory
production through `s`, both pinned to the uninfected arms. The regulatory
potency `h` is held fixed, because it is not identifiable; switching it as well
reverses the ordering of the curves. The direction of the timing effect should
be read as illustrative. No animals were treated from day 6 onwards.

## Data

The script reads the `Immuno Profiling` sheet. Viral burden is taken from the
Δ-Ct means and standard deviations reported in the manuscript, not from the raw
`Virus Load` sheet.

Experimental design in the file: infected ± anti-TNF-α (n = 2 at day 2, n = 5 at
days 4, 6, 8 and 10) and uninfected ± anti-TNF-α (n = 1 per day across five
days), with two or three technical replicates per animal.

## Funding

Supported by TÜBİTAK 1001 grant 123F116.

## License

Released under the MIT License (see `LICENSE`). The experimental data are the
property of the experimental authors and are not distributed here.

## Citation

Citation metadata are in `CITATION.cff`. Please cite the accompanying article
rather than the repository alone once it has been published.
