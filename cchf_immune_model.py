#!/usr/bin/env python3
"""
Regulatory-inflammatory dynamics in CCHFV infection under anti-TNF-alpha treatment.

Calibration and uncertainty analysis of the model published in the manuscript:

    dV/dt = a V - b R V
    dR/dt = c R (1 - R/R_max) + d V - e I R
    dI/dt = f V / (1 + h R) - mu I + s

The script
  * reads the mouse-level experimental data (All_Data.xlsx),
  * non-dimensionalises R and I against the uninfected untreated arm,
  * pins each arm's virus-free equilibrium to its measured uninfected arm, so that
    e and s are determined by data instead of fitted,
  * calibrates the remaining parameters to five time points (days 2, 4, 6, 8, 10)
    using every mouse rather than group means at two days,
  * quantifies uncertainty by residual bootstrap and profile likelihood,
  * runs the structural diagnostics reported in the revision,
  * derives the equilibria, their stability and the control number R_V,
  * writes Figures 6-8 at 300 dpi, a parameter table and a summary.

Viral load enters from the Delta-Ct values reported in the manuscript, not from
the raw qPCR sheet.

Usage
-----
    python cchf_immune_model.py --data All_Data.xlsx --out results

Requires: numpy, pandas, scipy, matplotlib, openpyxl.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares, curve_fit

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

MU = 0.25            # cytokine decay rate, 1/day (half-life ~6 h, fixed from literature)
DAYS = np.array([2.0, 4.0, 6.0, 8.0, 10.0])
FIT_DAYS = (4, 6, 8, 10)
ARM = {"U": "No TNFa Ab", "T": "TNFa Ab"}

W_R, W_I = 0.25, 0.35       # residual scales for log r and log i (mouse-to-mouse spread)

# Splenic viral RNA as reported in the manuscript: Delta-Ct mean (SD), n = 5.
# Delta-Ct = Ct(CCHFV NC) - Ct(GAPDH); a HIGHER Delta-Ct means LESS viral RNA.
MANUSCRIPT_DCT = {
    "U": {4: (2.1, 1.2), 6: (4.0, 2.4), 8: (10.4, 4.0), 10: (12.7, 1.7)},
    "T": {4: (7.7, 3.2), 6: (7.9, 1.9), 8: (14.8, 1.7), 10: (14.3, 1.0)},
}
DCT_REF = MANUSCRIPT_DCT["U"][4][0]      # viral scale: untreated day 4 == 1

# "Mean" column of each measurement block in the 'Immuno Profiling' sheet.
MEAN_COL = {"IL6": 7, "IFNg": 13, "TGFb": 19, "Tcell": 24,
            "Th": 29, "Th1": 34, "Treg": 39, "pFoxp3": 44}
CD69_SUP_COLS, CD154_SUP_COLS = [50, 54], [59, 63]

PARAM_NAMES = ["a", "b", "c", "r_max", "d", "f", "h_U", "h_T", "v0_U", "v0_T"]
LOWER = np.log([0.01, 1e-4, 0.02, 1.30, 1e-6, 1e-4, 1e-3, 1e-3, 1e-5, 1e-5])
UPPER = np.log([5.00, 20.0, 3.00, 10.0, 50.0, 200.0, 100.0, 100.0, 10.0, 10.0])


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #

def load_data(path: Path) -> pd.DataFrame:
    """One tidy row per mouse from the 'Immuno Profiling' sheet."""
    raw = pd.read_excel(path, sheet_name="Immuno Profiling", header=None)
    tab = raw.iloc[3:, [0, 1, 2, 3]].copy()
    tab.columns = ["virus", "ab", "day", "id"]
    tab[["virus", "ab"]] = tab[["virus", "ab"]].ffill()
    tab = tab[tab["id"].notna()].copy()
    tab["day"] = tab.groupby(["virus", "ab"], sort=False)["day"].ffill()
    tab["dayn"] = tab["day"].str.replace("D=", "", regex=False).astype(int)

    for name, col in MEAN_COL.items():
        tab[name] = pd.to_numeric(raw.iloc[3:, col], errors="coerce").reindex(tab.index)
    tab["CD69sup"] = pd.to_numeric(raw.iloc[3:, CD69_SUP_COLS].mean(axis=1),
                                   errors="coerce").reindex(tab.index) * 100
    tab["CD154sup"] = pd.to_numeric(raw.iloc[3:, CD154_SUP_COLS].mean(axis=1),
                                    errors="coerce").reindex(tab.index) * 100
    for name in ("Tcell", "Th", "Th1", "Treg"):
        tab[name] *= 100.0

    tab["R"] = tab["Treg"] * tab["pFoxp3"]     # regulatory abundance x Foxp3 signalling
    tab["I"] = tab["Th1"] * tab["IL6"]         # Th1 polarisation x inflammatory cytokine
    return tab


def reference_scales(tab: pd.DataFrame) -> tuple[float, float]:
    base = tab[(tab.virus == "No Virus") & (tab.ab == "No TNFa Ab")]
    return float(base.R.mean()), float(base.I.mean())


def nondimensionalise(tab: pd.DataFrame) -> pd.DataFrame:
    r_bar, i_bar = reference_scales(tab)
    tab = tab.copy()
    tab["r"] = tab.R / r_bar
    tab["i"] = tab.I / i_bar
    tab["IRI_norm"] = (tab.R / tab.I) / (r_bar / i_bar)    # healthy baseline == 1
    tab["IBS"] = tab.i / tab.r                             # inflammatory burden score
    return tab


def manuscript_log2_v(arm: str) -> np.ndarray:
    return np.array([-(MANUSCRIPT_DCT[arm][d][0] - DCT_REF) for d in FIT_DAYS])


def manuscript_log2_v_sd(arm: str) -> np.ndarray:
    return np.array([MANUSCRIPT_DCT[arm][d][1] for d in FIT_DAYS])


# --------------------------------------------------------------------------- #
# The published model
# --------------------------------------------------------------------------- #

def arm_parameters(p, arm, r_free_T, i_free_T):
    """Expand the free parameter vector for one arm.

    The virus-free equilibrium of the published model is
        R_bar = R_max (1 - e s / (c mu)),   I* = s / mu.
    Pinning it to the measured uninfected arm of the same treatment determines e
    and s, so neither is a free parameter:

        untreated : (r, i) = (1, 1)             -> s = mu,        e = c (1 - 1/r_max)
        treated   : (r, i) = (r_free_T, i_free_T)
                                                -> s = i_free_T mu,
                                                   e = c (1 - r_free_T/r_max) / i_free_T
    """
    a, b, c, r_max, d, f, h_U, h_T, v0_U, v0_T = p
    if arm == "U":
        e, s, h, v0 = c * (1.0 - 1.0 / r_max), MU, h_U, v0_U
    else:
        s = i_free_T * MU
        e = c * (1.0 - r_free_T / r_max) / i_free_T
        h, v0 = h_T, v0_T
    return a, b, c, r_max, d, f, h, e, s, v0


def rhs(t, x, p, arm, r_free_T, i_free_T):
    """Published model in log coordinates, so that the states stay positive.

        dv/dt = v (a - b r)
        dr/dt = c r (1 - r/r_max) + d v - e i r
        di/dt = f v / (1 + h r) - mu i + s
    """
    a, b, c, r_max, d, f, h, e, s, _ = arm_parameters(p, arm, r_free_T, i_free_T)
    lv, lr, li = np.clip(x, -200.0, 200.0)
    v, r, i = np.exp(lv), np.exp(lr), np.exp(li)
    return [
        a - b * r,
        c * (1.0 - r / r_max) + d * v / r - e * i,
        f * v / ((1.0 + h * r) * i) - MU + s / i,
    ]


class Problem:
    """Data, initial conditions and residuals for the published model."""

    def __init__(self, tab: pd.DataFrame):
        inf = tab[tab.virus == "Virus"]
        un_T = tab[(tab.virus == "No Virus") & (tab.ab == "TNFa Ab")]
        self.r_free_T = float(un_T.r.mean())
        self.i_free_T = float(un_T.i.mean())
        self.log2_v = {g: manuscript_log2_v(g) for g in "UT"}
        self.log2_v_sd = {g: manuscript_log2_v_sd(g) for g in "UT"}
        self.ic = {g: (np.log(inf[(inf.ab == ARM[g]) & (inf.dayn == 2)].r.mean()),
                       np.log(inf[(inf.ab == ARM[g]) & (inf.dayn == 2)].i.mean()))
                   for g in "UT"}
        self.obs = {g: (inf[inf.ab == ARM[g]].dayn.values,
                        np.log(inf[inf.ab == ARM[g]].r.values),
                        np.log(inf[inf.ab == ARM[g]].i.values)) for g in "UT"}
        self.index = {d: k for k, d in enumerate(DAYS)}
        self.n_ri = sum(2 * len(self.obs[g][0]) for g in "UT")
        self.n_obs = self.n_ri + 2 * len(FIT_DAYS)

    def trajectory(self, p, arm, t_eval=DAYS, t_end=10.2):
        v0 = arm_parameters(p, arm, self.r_free_T, self.i_free_T)[9]
        sol = solve_ivp(rhs, (DAYS[0], t_end), [np.log(v0), *self.ic[arm]],
                        args=(p, arm, self.r_free_T, self.i_free_T),
                        t_eval=t_eval, method="LSODA", rtol=1e-7, atol=1e-9)
        return sol.y if sol.success else None

    def residuals(self, p, split=False):
        """Weighted residuals; `split` returns the (r, i) and viral parts apart."""
        ri, viral = [], []
        for g in "UT":
            y = self.trajectory(p, g)
            if y is None or not np.all(np.isfinite(y)):
                return None
            lv, lr, li = y
            days, obs_r, obs_i = self.obs[g]
            ri += [(lr[self.index[d]] - o) / W_R for d, o in zip(days, obs_r)]
            ri += [(li[self.index[d]] - o) / W_I for d, o in zip(days, obs_i)]
            viral += [(lv[self.index[d]] / np.log(2.0) - m) / sd
                      for d, m, sd in zip(FIT_DAYS, self.log2_v[g], self.log2_v_sd[g])]
        ri, viral = np.asarray(ri), np.asarray(viral)
        return (ri, viral) if split else np.concatenate([ri, viral])

    def objective(self, theta):
        res = self.residuals(np.exp(theta))
        return res if res is not None else np.full(self.n_obs, 50.0)


# --------------------------------------------------------------------------- #
# Calibration and uncertainty
# --------------------------------------------------------------------------- #

def fit(problem: Problem, n_starts: int = 24, seed: int = 21):
    rng = np.random.default_rng(seed)
    best = None
    for k in range(n_starts):
        start = np.clip((LOWER + UPPER) / 2 + (0 if k == 0 else rng.normal(0, 0.9, len(LOWER))),
                        LOWER + 1e-6, UPPER - 1e-6)
        try:
            res = least_squares(problem.objective, start, bounds=(LOWER, UPPER),
                                method="trf", max_nfev=1500, x_scale="jac")
        except Exception:
            continue
        if best is None or res.cost < best.cost:
            best = res
    return np.exp(best.x), best


def aicc(ssr: float, n: int, k: int) -> float:
    return n * np.log(ssr / n) + 2 * k + 2 * k * (k + 1) / (n - k - 1)


def at_bound(p_hat) -> list[bool]:
    theta = np.log(p_hat)
    return [min(abs(theta[j] - LOWER[j]), abs(theta[j] - UPPER[j])) < 0.02
            for j in range(len(p_hat))]


def bootstrap(problem: Problem, p_hat, n_boot: int = 100, seed: int = 31):
    base = problem.residuals(p_hat)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(base), len(base))

        def obj(theta, idx=idx):
            res = problem.residuals(np.exp(theta))
            return (res - base + base[idx]) if res is not None else np.full(len(base), 50.0)

        try:
            res = least_squares(obj, np.log(p_hat), bounds=(LOWER, UPPER),
                                method="trf", max_nfev=250, x_scale="jac")
            draws.append(np.exp(res.x))
        except Exception:
            continue
    return np.asarray(draws)


def profile_likelihood(problem: Problem, p_hat, name: str, n_grid: int = 13):
    """95 % interval from the profile of one parameter (chi-square, 1 df).

    Returns (lo, hi, identifiable); `identifiable` is False when the interval
    spans the whole searched range.
    """
    j = PARAM_NAMES.index(name)
    base_ssr = float(np.sum(problem.residuals(p_hat) ** 2))
    free = [k for k in range(len(p_hat)) if k != j]
    grid, prof = np.linspace(LOWER[j] + 0.05, UPPER[j] - 0.05, n_grid), []
    for value in grid:
        theta = np.log(p_hat).copy()
        theta[j] = value

        def obj(x_free, theta=theta):
            full = theta.copy()
            full[free] = x_free
            return problem.objective(full)

        try:
            res = least_squares(obj, theta[free], bounds=(LOWER[free], UPPER[free]),
                                method="trf", max_nfev=200)
            prof.append((np.exp(value), 2 * res.cost))
        except Exception:
            continue
    prof = np.asarray(prof)
    inside = prof[prof[:, 1] <= base_ssr + 3.84]
    return float(inside[:, 0].min()), float(inside[:, 0].max()), len(inside) < len(prof)


# --------------------------------------------------------------------------- #
# Structural diagnostics of the viral equation
# --------------------------------------------------------------------------- #

def clearance_sign_test(tab: pd.DataFrame) -> dict:
    """Can dV/dt = V(a - b x) match the reported viral load for x = r and x = i?

    Over days 4-10 the mean of d(ln v)/dt equals b <x> - a, so the two arms give
    two linear equations in (a, b). Solving them shows whether a non-negative
    solution exists.
    """
    inf = tab[tab.virus == "Virus"]
    out = {}
    means = {}
    for g in "UT":
        ln_v = manuscript_log2_v(g) * np.log(2.0)
        rate = -(ln_v[-1] - ln_v[0]) / (FIT_DAYS[-1] - FIT_DAYS[0])
        sub = inf[(inf.ab == ARM[g]) & (inf.dayn.isin(FIT_DAYS))]
        means[g] = dict(rate=float(rate), r=float(sub.r.mean()), i=float(sub.i.mean()))
    out["arms"] = means
    for x in ("r", "i"):
        # rate_U = b <x>_U - a ;  rate_T = b <x>_T - a
        denom = means["U"][x] - means["T"][x]
        b = (means["U"]["rate"] - means["T"]["rate"]) / denom
        a = b * means["U"][x] - means["U"]["rate"]
        out[x] = {"a": float(a), "b": float(b), "admissible": bool(a >= 0 and b >= 0)}
    return out


def published_model_analysis() -> str:
    """Equilibria, stability and control number, derived symbolically."""
    return (
        "Virus-free equilibrium E0 = (0, R_bar, s/mu) with\n"
        "    R_bar = R_max (1 - e s / (c mu)),  positive iff e s < c mu.\n"
        "The Jacobian at E0 is block triangular. Its (R, I) block has\n"
        "    trace = -(c + mu - e s / mu) < 0,   det = c mu - e s > 0\n"
        "whenever R_bar > 0, so that block is always stable; the stability of E0 is\n"
        "decided by the single eigenvalue along V,\n"
        "    lambda_V = a - b R_bar.\n"
        "Writing the control number\n"
        "    R_V = a / (b R_bar) = a c mu / (b R_max (c mu - e s)),\n"
        "E0 is locally asymptotically stable iff R_V < 1, and the system undergoes a\n"
        "transcritical bifurcation at R_V = 1.\n\n"
        "NOTE: h does not appear in R_V. In this model the regulatory potency h\n"
        "cannot determine whether the virus is controlled; the bifurcation is\n"
        "governed by a, b, c, mu, R_max and e s.\n\n"
        "Interior equilibrium (V > 0) requires R* = a/b exactly, independent of e, f,\n"
        "h, s and mu: therapy cannot move the regulatory level at that equilibrium.\n"
        "It does move the inflammatory set-point, with\n"
        "    sign(d I*/d h) = -sign(R_V - 1),\n"
        "so raising h lowers the inflammatory set-point only where R_V > 1, that is\n"
        "only where the virus is not controlled.\n"
    )


# --------------------------------------------------------------------------- #
# Treg suppression (Figure 7B)
# --------------------------------------------------------------------------- #

def hill(x, s_max, k, n):
    return s_max * x ** n / (k ** n + x ** n)


def fit_hill(x, y, n_fixed=None):
    if n_fixed is None:
        p, _ = curve_fit(hill, x, y, p0=[95, 15000, 4],
                         bounds=([50, 1e3, 0.3], [100, 1e5, 12]), maxfev=40000)
        return p
    p, _ = curve_fit(lambda xx, s, k: hill(xx, s, k, n_fixed), x, y, p0=[95, 15000],
                     bounds=([50, 1e3], [100, 1e5]), maxfev=40000)
    return np.array([p[0], p[1], n_fixed])


def hill_bootstrap(x, y, n_boot: int = 2000, seed: int = 3):
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(x), len(x))
        try:
            draws.append(fit_hill(x[idx], y[idx]))
        except Exception:
            continue
    return np.asarray(draws)


def r_squared(x, y, p) -> float:
    return float(1.0 - np.sum((y - hill(x, *p)) ** 2) / np.sum((y - y.mean()) ** 2))


# --------------------------------------------------------------------------- #
# Timing scenario (Figure 8)
# --------------------------------------------------------------------------- #

def timing_scenario(problem: Problem, p_hat, t_switch, h_used, t_eval):
    """Therapy starting at t_switch, switching only its measured effects.

    At t_switch the regulatory set-point (through e) and the basal inflammatory
    production (through s) move to the treated values, both pinned to the measured
    uninfected arms. The regulatory potency h is held fixed, because it is not
    identifiable: switching h as well reverses the ordering of the curves, which is
    why a timing effect must be read as illustrative rather than predictive.
    """
    def rhs_switch(tt, x):
        arm = "U" if tt < t_switch else "T"
        a, b, c, r_max, d, f, _, e, s, _ = arm_parameters(
            p_hat, arm, problem.r_free_T, problem.i_free_T)
        lv, lr, li = np.clip(x, -200.0, 200.0)
        v, r, i = np.exp(lv), np.exp(lr), np.exp(li)
        return [a - b * r,
                c * (1.0 - r / r_max) + d * v / r - e * i,
                f * v / ((1.0 + h_used * r) * i) - MU + s / i]

    v0 = arm_parameters(p_hat, "U", problem.r_free_T, problem.i_free_T)[9]
    sol = solve_ivp(rhs_switch, (DAYS[0], DAYS[-1] + 0.01),
                    [np.log(v0), *problem.ic["U"]],
                    t_eval=t_eval, method="LSODA", rtol=1e-7, atol=1e-9)
    return np.exp(sol.y)


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #

def _style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 10,
        "legend.fontsize": 7.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.spines.top": True, "axes.spines.right": True,
        "axes.linewidth": 0.9,
        "axes.grid": True, "grid.alpha": 0.30, "grid.linewidth": 0.5,
        "axes.titleweight": "bold", "axes.titlelocation": "center",
        "axes.labelweight": "bold",
        "legend.frameon": True, "legend.framealpha": 1.0,
        "legend.edgecolor": "0.55", "legend.fancybox": False,
        "xtick.direction": "out", "ytick.direction": "out",
        "savefig.bbox": "tight", "savefig.dpi": 300,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


# colour convention of the submitted figures: untreated red dashed, anti-TNF green solid
C_UNTREATED, C_TREATED = "#D62728", "#1A7A1A"
M_UNTREATED, M_TREATED = "#8B0000", "#006400"
C_GREY = "#6B6B6B"


def figure6(problem: Problem, tab, p_hat, boots, out: Path):
    """Figure 6 - model calibration and phase portrait, in the layout of the
    submitted version (A viral burden, B regulatory, C inflammatory, D phase portrait)."""
    import matplotlib.pyplot as plt
    _style()
    t = np.linspace(DAYS[0], DAYS[-1], 81)
    traj, band = {}, {}
    for g in "UT":
        traj[g] = np.exp(problem.trajectory(p_hat, g, t_eval=t, t_end=DAYS[-1] + 0.01))
        draws = [problem.trajectory(q, g, t_eval=t, t_end=DAYS[-1] + 0.01) for q in boots[:60]]
        draws = [np.exp(d) for d in draws if d is not None and np.all(np.isfinite(d))]
        band[g] = np.percentile(np.asarray(draws), [2.5, 97.5], axis=0)

    inf = tab[tab.virus == "Virus"]
    fig, axs = plt.subplots(2, 2, figsize=(9.6, 7.2))
    axs = axs.ravel()
    style = {"U": dict(color=C_UNTREATED, ls="--", lw=1.8),
             "T": dict(color=C_TREATED, ls="-", lw=1.8)}
    mark = {"U": M_UNTREATED, "T": M_TREATED}

    # A - viral burden
    for g, lab in [("U", "Model: Untreated"), ("T", "Model: Anti-TNF")]:
        axs[0].plot(t, np.log2(traj[g][0]), label=lab, **style[g])
        axs[0].fill_between(t, np.log2(band[g][0][0]), np.log2(band[g][1][0]),
                            color=style[g]["color"], alpha=0.15, lw=0)
    for g, lab in [("U", "Data: UN"), ("T", "Data: TR")]:
        axs[0].errorbar(FIT_DAYS, problem.log2_v[g], yerr=problem.log2_v_sd[g], fmt="o",
                        ms=6, color=mark[g], capsize=3, lw=1.1, label=lab, zorder=5)
    axs[0].set_title("A. Viral Burden (V)")
    axs[0].set_ylabel("Relative viral RNA (log$_2$)")

    # B - regulatory activity, C - inflammatory activity
    for ax, state, var, title, ylab in [
            (axs[1], 1, "r", "B. Regulatory Activity (R)", "Regulatory activity (R)"),
            (axs[2], 2, "i", "C. Inflammatory Activity (I)", "Inflammatory activity (I)")]:
        for g, lab in [("U", "Regulatory Collapse" if state == 1 else "Inflammatory Dominance"),
                       ("T", "Regulatory Preservation" if state == 1 else "Attenuated Inflammation")]:
            ax.plot(t, traj[g][state], label=lab, **style[g])
            ax.fill_between(t, band[g][0][state], band[g][1][state],
                            color=style[g]["color"], alpha=0.15, lw=0)
            sub = inf[inf.ab == ARM[g]]
            ax.plot(sub.dayn + (0.10 if g == "T" else -0.10), sub[var], "o", ms=4,
                    color=mark[g], alpha=0.65, mew=0)
        ax.axhline(1.0, color=C_GREY, lw=0.9, ls=":")
        ax.set_title(title)
        ax.set_ylabel(ylab)
    axs[2].set_yscale("log")

    for ax in axs[:3]:
        ax.set_xlabel("Days Post Infection")
        ax.set_xticks([2, 4, 6, 8, 10])
        ax.margins(0.06)
        ax.legend(loc="best")

    # D - phase portrait
    ax = axs[3]
    for g, lab in [("U", "Untreated (Trajectory)"), ("T", "Anti-TNF (Trajectory)")]:
        ax.plot(traj[g][1], traj[g][2], label=lab, **style[g])
        ax.annotate("", xy=(traj[g][1][45], traj[g][2][45]),
                    xytext=(traj[g][1][38], traj[g][2][38]),
                    arrowprops=dict(arrowstyle="-|>", color=style[g]["color"], lw=1.6))
        ax.plot(traj[g][1][0], traj[g][2][0], "o", ms=7, mfc="white",
                mec=style[g]["color"], mew=1.6)
    ax.plot(1, 1, "*", ms=16, color=C_GREY, mec="k", mew=0.5,
            label="Uninfected state (measured)")
    ax.plot(problem.r_free_T, problem.i_free_T, "*", ms=16, color=C_TREATED,
            mec="k", mew=0.5, label="Anti-TNF uninfected state (measured)")
    ax.set_xlabel("Regulatory Activity (R)")
    ax.set_ylabel("Inflammatory Activity (I)")
    ax.set_yscale("log")
    ax.set_title("D. Phase Portrait of Immune Stability")
    ax.margins(0.10)
    ax.legend(loc="best")

    fig.tight_layout()
    fig.savefig(out / "Figure6.png", dpi=300)
    plt.close(fig)


def figure7(tab, out: Path, n_boot: int = 500):
    """Figure 7 - immune regulation index and the Treg suppression curve,
    in the two-panel layout of the submitted version."""
    import matplotlib.pyplot as plt
    _style()
    inf = tab[tab.virus == "Virus"]
    fig, axs = plt.subplots(1, 2, figsize=(10.2, 4.0))

    # A - immune regulation index
    for g, col, mk, ls, lab in [("U", C_UNTREATED, M_UNTREATED, "--", "Untreated (Regulatory Decline)"),
                                ("T", C_TREATED, M_TREATED, "-", "Anti-TNF (Regulatory Preservation)")]:
        grp = inf[inf.ab == ARM[g]].groupby("dayn")["IRI_norm"]
        axs[0].errorbar(grp.mean().index, grp.mean(), yerr=grp.std(), fmt="o", ms=6,
                        color=mark_col(col, mk), ls=ls, lw=1.8, capsize=3, label=lab,
                        markerfacecolor=mk, markeredgecolor=mk)
    axs[0].axhline(1.0, color=C_GREY, lw=1.0, ls=":")
    axs[0].text(10.25, 1.07, "Uninfected", fontsize=7.5, color=C_GREY, ha="right")
    axs[0].set_yscale("log")
    axs[0].set_xlabel("Days Post Infection")
    axs[0].set_ylabel("Immune Regulation Index (R/I),\nrelative to uninfected")
    axs[0].set_title("A. Divergence of Immune Balance (IRI)")
    axs[0].set_xticks([2, 4, 6, 8, 10])
    axs[0].margins(0.08)
    axs[0].legend(loc="lower left")

    # B - Hill fit of suppressive capacity
    sub = tab.dropna(subset=["pFoxp3", "CD69sup"])
    x, y = sub.pFoxp3.values.astype(float), sub.CD69sup.values.astype(float)
    p_free = fit_hill(x, y)
    draws = hill_bootstrap(x, y, n_boot=n_boot)
    grid = np.linspace(0.0, x.max() * 1.10, 220)
    curves = np.asarray([hill(grid, *q) for q in draws])
    k_lo, k_hi = np.percentile(draws[:, 1], [2.5, 97.5])
    axs[1].axvspan(k_lo, k_hi, color="0.75", alpha=0.45, lw=0,
                   label="Half-maximal suppression (95% CI)")
    axs[1].fill_between(grid, *np.percentile(curves, [2.5, 97.5], axis=0),
                        color="0.55", alpha=0.30, lw=0)
    axs[1].plot(grid, hill(grid, *p_free), color="k", lw=2.0, label="Hill fit")
    axs[1].axvline(p_free[1], color="k", lw=1.1, ls="--")
    for g, col, lab in [("No TNFa Ab", M_UNTREATED, "Untreated"),
                        ("TNFa Ab", M_TREATED, "Anti-TNF")]:
        m = sub.ab == g
        axs[1].plot(sub.pFoxp3[m], sub.CD69sup[m], "o", ms=5, color=col,
                    alpha=0.85, mew=0, label=lab)
    axs[1].set_xlabel("pFoxp3 Signaling Intensity (MFI)")
    axs[1].set_ylabel("Suppression of CD69 (%)")
    axs[1].set_title("B. Hill Fit of Treg Functionality")
    axs[1].margins(0.04)
    axs[1].legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(out / "Figure7.png", dpi=300)
    plt.close(fig)
    return p_free, draws


def mark_col(line_colour, marker_colour):
    return line_colour


def figure8(problem: Problem, tab, p_hat, out: Path):
    """Figure 8 - effect of the start time of therapy on the inflammatory burden,
    in the single-panel layout of the submitted version."""
    import matplotlib.pyplot as plt
    _style()
    t = np.linspace(DAYS[0], DAYS[-1], 81)
    h_used = p_hat[PARAM_NAMES.index("h_U")]

    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    # schedules the experiment realised
    y = timing_scenario(problem, p_hat, 2, h_used, t)
    ax.plot(t, y[2] / y[1], lw=2.0, color=C_TREATED, label="Day 2 (as administered)")
    y = timing_scenario(problem, p_hat, 4, h_used, t)
    ax.plot(t, y[2] / y[1], lw=2.0, color="#4FA36B", label="Day 4 (as administered)")
    y = timing_scenario(problem, p_hat, 99, h_used, t)
    ax.plot(t, y[2] / y[1], lw=2.0, color=C_UNTREATED, ls="--", label="Never (as administered)")
    # start times between those two anchors
    for t_switch, col in [(6, "#C99700"), (8, "#D98C00")]:
        y = timing_scenario(problem, p_hat, t_switch, h_used, t)
        ax.plot(t, y[2] / y[1], lw=1.6, color=col, ls=":",
                label=f"Day {t_switch} (interpolated)")

    inf = tab[tab.virus == "Virus"]
    for g, col, lab in [("U", M_UNTREATED, "Untreated (measured)"),
                        ("T", M_TREATED, "Anti-TNF (measured)")]:
        grp = inf[inf.ab == ARM[g]].groupby("dayn")["IBS"]
        ax.errorbar(grp.mean().index, grp.mean(), yerr=grp.std(), fmt="o", ms=6,
                    color=col, capsize=3, lw=1.1, zorder=5, label=lab)

    ax.set_yscale("log")
    ax.set_xlabel("Days Post Infection")
    ax.set_ylabel("Inflammatory Burden Score (I/R)")
    ax.set_title("Impact of Treatment Timing on the Inflammatory Burden Score")
    ax.set_xticks([2, 4, 6, 8, 10])
    ax.margins(0.06)
    ax.legend(loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(out / "Figure8.png", dpi=300)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path(__file__).with_name("All_Data.xlsx"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--n-boot", type=int, default=100)
    ap.add_argument("--n-starts", type=int, default=24)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    tab = nondimensionalise(load_data(args.data))
    r_bar, i_bar = reference_scales(tab)
    tab.to_csv(args.out / "tidy_mouse_level.csv", index=False)
    problem = Problem(tab)

    print(f"reference scales (uninfected, untreated): R_bar={r_bar:.4g}  I*={i_bar:.4g}")
    print(f"treated virus-free state (uninfected + anti-TNF): "
          f"r={problem.r_free_T:.3f}  i={problem.i_free_T:.3f}")

    diag = clearance_sign_test(tab)
    print("\nstructural diagnostic of dV/dt = V(a - b x), days 4-10")
    for g in "UT":
        m = diag["arms"][g]
        print(f"  arm {g}: mean clearance {m['rate']:.3f}/day   <r>={m['r']:.3f}   <i>={m['i']:.2f}")
    for x in ("r", "i"):
        s = diag[x]
        print(f"  x = {x}: a = {s['a']:+.3f}, b = {s['b']:+.4f}  -> "
              f"{'admissible' if s['admissible'] else 'NOT admissible (needs a<0 or b<0)'}")

    p_hat, res = fit(problem, n_starts=args.n_starts)
    ri, viral = problem.residuals(p_hat, split=True)
    ssr_ri, ssr_v = float(np.sum(ri ** 2)), float(np.sum(viral ** 2))
    n, k = problem.n_obs, len(PARAM_NAMES)
    print(f"\ncalibration on five time points: SSR={ssr_ri + ssr_v:.2f}  n={n}  "
          f"SSR/dof={(ssr_ri + ssr_v) / (n - k):.3f}  AICc={aicc(ssr_ri + ssr_v, n, k):.2f}")
    print(f"  split: SSR(r, i)={ssr_ri:.2f} over {len(ri)} residuals, "
          f"SSR(viral)={ssr_v:.2f} over {len(viral)} residuals")
    print(f"  viral residuals in SD units: {np.round(viral, 2)}")

    boots = bootstrap(problem, p_hat, n_boot=args.n_boot)
    table = pd.DataFrame({
        "estimate": p_hat,
        "ci_lo_95": np.percentile(boots, 2.5, axis=0),
        "ci_hi_95": np.percentile(boots, 97.5, axis=0),
        "at_bound": at_bound(p_hat),
    }, index=PARAM_NAMES)
    for name in ("b", "h_U", "h_T"):
        lo, hi, ident = profile_likelihood(problem, p_hat, name)
        table.loc[name, ["profile_lo", "profile_hi"]] = [lo, hi]
        table.loc[name, "identifiable"] = bool(ident)
    table.to_csv(args.out / "parameters.csv")
    print("\n" + table.round(4).to_string())

    e_U = arm_parameters(p_hat, "U", problem.r_free_T, problem.i_free_T)[7]
    e_T = arm_parameters(p_hat, "T", problem.r_free_T, problem.i_free_T)[7]
    print(f"\ne_T/e_U = {e_T / e_U:.3f}   s_T/s_U = {problem.i_free_T:.3f}   "
          f"(both pinned to the uninfected arms, not fitted)")
    r_bar_U = p_hat[3] * (1.0 - e_U * MU / (p_hat[2] * MU))
    print(f"control number of the untreated arm: R_V = a/(b R_bar) = "
          f"{p_hat[0] / (p_hat[1] * max(r_bar_U, 1e-9)):.3f}")

    figure6(problem, tab, p_hat, boots, args.out)
    p_hill, hill_draws = figure7(tab, args.out)
    figure8(problem, tab, p_hat, args.out)
    k_lo, k_hi = np.percentile(hill_draws[:, 1], [2.5, 97.5])
    n_lo, n_hi = np.percentile(hill_draws[:, 2], [2.5, 97.5])
    x = tab.dropna(subset=["pFoxp3", "CD69sup"]).pFoxp3.values.astype(float)
    y = tab.dropna(subset=["pFoxp3", "CD69sup"]).CD69sup.values.astype(float)
    print(f"\nTreg suppression: half-maximal at {p_hill[1]:,.0f} MFI "
          f"(95% CI {k_lo:,.0f}-{k_hi:,.0f}), Hill n={p_hill[2]:.2f} "
          f"(95% CI {n_lo:.2f}-{n_hi:.2f}), R2={r_squared(x, y, p_hill):.3f}; "
          f"with n fixed at 4, R2={r_squared(x, y, fit_hill(x, y, 4)):.3f}")

    (args.out / "equilibrium_analysis.txt").write_text(published_model_analysis(),
                                                       encoding="utf-8")
    summary = {
        "reference_R_bar": r_bar, "reference_I_star": i_bar,
        "treated_virus_free_r": problem.r_free_T, "treated_virus_free_i": problem.i_free_T,
        "ssr_r_i": ssr_ri, "ssr_viral": ssr_v, "n_observations": n, "n_parameters": k,
        "aicc": aicc(ssr_ri + ssr_v, n, k),
        "clearance_sign_test": diag,
        "e_T_over_e_U": e_T / e_U, "s_T_over_s_U": problem.i_free_T,
        "hill_K_MFI": float(p_hill[1]), "hill_K_ci": [float(k_lo), float(k_hi)],
        "hill_n": float(p_hill[2]), "hill_n_ci": [float(n_lo), float(n_hi)],
        "hill_r2_free_n": r_squared(x, y, p_hill),
        "hill_r2_n_fixed_4": r_squared(x, y, fit_hill(x, y, 4)),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nwritten to {args.out}/: Figure6.png Figure7.png Figure8.png "
          f"parameters.csv tidy_mouse_level.csv equilibrium_analysis.txt summary.json")


if __name__ == "__main__":
    main()
