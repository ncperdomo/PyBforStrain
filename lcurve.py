"""L-curve sweep over beta and selection of the betas used for the inversion.

With params.lcurve = True, choose_betas() sweeps params.lcurve_points log-spaced betas over
10**params.lcurve_range and picks params.n_betas log-spaced betas by params.lcurve_rule:

* 'corner' (default): around the corner of the L-curve, the point of maximum curvature of the
  linear curve (body-force norm squared against residual norm squared) with both axes
  normalized to [0, 1]; betas span corner * 10**lo ... corner * 10**hi with
  (lo, hi) = params.corner_range (lo <= 0 <= hi, e.g. [-0.25, 1] leans to the smoother side),
  and always include the corner itself.
* 'chi2': the beta interval whose reduced chi2 (params.chi2_type) lies in params.chi2_window.

With params.lcurve = False it returns the fixed params.betas. Pass the betas to
bForStrain.Inversion(mesh, betas); with params.uncertainty = True, params.num posterior draws
are made for each of them.
"""
import warnings
from dataclasses import dataclass

import numpy as np
import scipy.linalg

import bForStrain as bFS
import params

CHI2_TYPES = ("N", "dof")
RULES = ("corner", "chi2")


@dataclass
class LCurve:
    """Per-beta norms of the first-step (Tikhonov) solution.

    misfit     : ||(d - G m) / sig||^2, residual norm squared
    model_norm : ||m_bf||^2, body-force norm squared (L is the identity on body forces)
    dof_eff    : trace of the hat matrix Gw A^-1 Gw^T, effective number of parameters
    chi2_N     : misfit / N, the chi2 that Inversion prints
    chi2_dof   : misfit / (N - dof_eff)
    """
    betas: np.ndarray
    misfit: np.ndarray
    model_norm: np.ndarray
    dof_eff: np.ndarray
    N: int

    @property
    def chi2_N(self):
        return self.misfit / self.N

    @property
    def chi2_dof(self):
        return self.misfit / (self.N - self.dof_eff)

    def chi2(self, chi2_type="N"):
        if chi2_type not in CHI2_TYPES:
            raise ValueError(f"chi2_type must be one of {CHI2_TYPES}, got {chi2_type!r}")
        return self.chi2_N if chi2_type == "N" else self.chi2_dof


def sweep(mesh, betas):
    """Solve the regularized inversion (first step only, no sampling) for each beta.

    Uses a Cholesky factorization of the normal equations A m = Gw^T d/sig (+ creep term),
    A = bForStrain.normal_matrix: one factorization per beta gives both the solution and the
    effective dof, tr(Gw A^-1 Gw^T) = ||R^-T Gw^T||_F^2 with A = R^T R, much faster than the
    QR solve Inversion uses (same solution to round-off).
    """
    s = bFS.build_system(mesh)
    betas = np.asarray(betas, dtype=float)
    rhs = s.Gw.T @ (s.d / s.sig)
    if s.creeping:
        rhs = rhs + params.Wcreep * s.Lcreep.T @ s.creep_rates
    misfit, model_norm, dof_eff = [], [], []
    for beta in betas:
        R = scipy.linalg.cholesky(bFS.normal_matrix(s, beta))
        m = scipy.linalg.cho_solve((R, False), rhs)
        misfit.append(np.sum(((s.d - s.G @ m) / s.sig) ** 2))
        model_norm.append(np.sum((s.L @ m) ** 2))
        dof_eff.append(np.sum(scipy.linalg.solve_triangular(R, s.Gw.T, trans='T') ** 2))
    return LCurve(betas, np.array(misfit), np.array(model_norm), np.array(dof_eff), s.d.shape[0])


def _log_beta_at(logb, c, target):
    """log10(beta) where the (non-decreasing) chi2 curve c first reaches target, clipped to the sweep."""
    if target <= c[0]:
        return logb[0]
    if target >= c[-1]:
        return logb[-1]
    i = int(np.argmax(c > target))
    return np.interp(target, c[i - 1:i + 1], logb[i - 1:i + 1])


def select_betas(lc, window=(1, 3), chi2_type="N", n=5):
    """n log-spaced betas spanning the beta interval whose reduced chi2 lies in window.

    chi2 grows with beta; the interval bounds are interpolated linearly in log10(beta).
    A window that extends past the sweep is clipped to it (with a warning); a window
    entirely outside the sweep raises ValueError.
    """
    c = lc.chi2(chi2_type)
    order = np.argsort(lc.betas)
    logb = np.log10(lc.betas[order])
    c = np.maximum.accumulate(c[order])          # guard against round-off wiggles
    lo, hi = sorted(window)
    if c[0] > hi:
        raise ValueError(f"chi2 > {hi} for every beta in the sweep: lower params.lcurve_range "
                         f"to try smaller betas (smallest swept beta = {10 ** logb[0]:.3g}, chi2 = {c[0]:.3g})")
    if c[-1] < lo:
        raise ValueError(f"chi2 < {lo} for every beta in the sweep: raise params.lcurve_range "
                         f"to try larger betas (largest swept beta = {10 ** logb[-1]:.3g}, chi2 = {c[-1]:.3g})")
    if c[0] > lo or c[-1] < hi:
        warnings.warn(f"chi2 window [{lo}, {hi}] extends past the swept range "
                      f"(chi2 {c[0]:.3g} to {c[-1]:.3g}); betas clipped to it. "
                      f"Widen params.lcurve_range to cover the whole window.")
    a, b = _log_beta_at(logb, c, lo), _log_beta_at(logb, c, hi)
    if n == 1:
        return np.array([10 ** ((a + b) / 2)])
    return np.logspace(a, b, n)


def curvature(lc):
    """Curvature of the linear L-curve (misfit, model_norm), both axes scaled to [0, 1],
    parametrized by ln(beta); betas sorted ascending. Returns (sorted betas, curvature)."""
    order = np.argsort(lc.betas)
    t = np.log(lc.betas[order])
    x, y = lc.misfit[order], lc.model_norm[order]
    x = (x - x.min()) / np.ptp(x)
    y = (y - y.min()) / np.ptp(y)
    dx, dy = np.gradient(x, t), np.gradient(y, t)
    ddx, ddy = np.gradient(dx, t), np.gradient(dy, t)
    return lc.betas[order], (dx * ddy - dy * ddx) / (dx ** 2 + dy ** 2) ** 1.5


def find_corner(lc):
    """Beta at the corner of the L-curve: maximum |curvature| of the normalized linear curve,
    over the interior sweep points (warns if it is within two points of an end of the sweep)."""
    betas, k = curvature(lc)
    i = 1 + int(np.argmax(np.abs(k[1:-1])))
    if i <= 2 or i >= len(betas) - 3:
        warnings.warn(f"L-curve corner (beta = {betas[i]:.3g}) is at the edge of the sweep; "
                      f"widen params.lcurve_range to bracket it.")
    return float(betas[i])


def select_corner_betas(lc, corner_range=(-0.25, 1.0), n=5):
    """n log-spaced betas from corner * 10**lo to corner * 10**hi, (lo, hi) = corner_range in
    decades with lo <= hi. If the range contains the corner (lo <= 0 <= hi), the grid point nearest
    the corner is replaced by the corner, so the corner model is included; a range with lo > 0
    lies entirely on the smooth (larger-beta) side and leaves the corner out. n = 1 gives the
    corner if the range contains it, otherwise the middle of the range."""
    lo, hi = (float(v) for v in corner_range)
    if lo > hi:
        raise ValueError(f"corner_range must satisfy lo <= hi, got {list(corner_range)}")
    c = np.log10(find_corner(lc))
    contains = lo <= 0.0 <= hi
    if n == 1:
        return np.array([10 ** (c if contains else c + (lo + hi) / 2)])
    grid = np.linspace(c + lo, c + hi, n)
    if contains:
        grid[np.argmin(np.abs(grid - c))] = c
    return 10 ** grid


def choose_betas(mesh):
    """(betas, lc): the fixed params.betas and None, or, with params.lcurve = True,
    params.n_betas betas selected from an L-curve sweep (params.lcurve_rule) and the LCurve."""
    if not params.lcurve:
        return params.betas, None
    rule = getattr(params, "lcurve_rule", "corner")
    if rule not in RULES:
        raise ValueError(f"params.lcurve_rule must be one of {RULES}, got {rule!r}")
    lc = sweep(mesh, np.logspace(*params.lcurve_range, params.lcurve_points))
    if rule == "corner":
        betas = select_corner_betas(lc, params.corner_range, params.n_betas)
        print(f"L-curve corner at beta = {find_corner(lc):.3g}; using {len(betas)} betas over "
              f"corner * 10**{list(params.corner_range)}: " + ", ".join(f"{b:.3g}" for b in betas))
    else:
        betas = select_betas(lc, params.chi2_window, params.chi2_type, params.n_betas)
        print(f"L-curve: chi2_{params.chi2_type} in {list(params.chi2_window)} for beta "
              f"{betas[0]:.3g} to {betas[-1]:.3g}; using {len(betas)} betas: "
              + ", ".join(f"{b:.3g}" for b in betas))
    return betas, lc
