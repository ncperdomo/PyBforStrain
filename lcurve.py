"""L-curve sweep over beta and selection of the betas whose reduced chi2 lies in a window.

With params.lcurve = True, choose_betas() sweeps params.lcurve_points log-spaced betas over
10**params.lcurve_range, keeps the interval where the reduced chi2 (params.chi2_type) lies in
params.chi2_window, and returns params.n_betas log-spaced betas inside it. Otherwise it returns
the fixed params.betas. Pass the betas to bForStrain.Inversion(mesh, betas); with
params.uncertainty = True, params.num posterior draws are made for each of them.
"""
import warnings
from dataclasses import dataclass

import numpy as np
import scipy.linalg

import bForStrain as bFS
import params

CHI2_TYPES = ("N", "dof")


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
    """Solve the regularized inversion (first step only, no sampling) for each beta."""
    s = bFS.build_system(mesh)
    betas = np.asarray(betas, dtype=float)
    GwtGw = s.Gw.T @ s.Gw
    misfit, model_norm, dof_eff = [], [], []
    for beta in betas:
        GL, d0 = bFS.stacked_system(s, beta)
        m = scipy.linalg.lstsq(GL, d0, lapack_driver='gelsy')[0]
        misfit.append(np.sum(((s.d - s.G @ m) / s.sig) ** 2))
        model_norm.append(np.sum((s.L @ m) ** 2))
        dof_eff.append(np.trace(scipy.linalg.solve(bFS.normal_matrix(s, beta), GwtGw, assume_a='pos')))
    return LCurve(betas, np.array(misfit), np.array(model_norm), np.array(dof_eff), s.d.shape[0])
