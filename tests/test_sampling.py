"""Posterior sampling in Inversion: joint (body-force) draws vs the legacy per-field draws."""
import numpy as np
import pytest

import bForStrain as bFS
import params
from conftest import make_tiny_mesh

BETA = 3.0


def theory(mesh, covariance="estimator"):
    """Model covariance and field Green's functions for the tiny mesh at BETA."""
    s = bFS.build_system(mesh)
    Ainv = np.linalg.inv(bFS.normal_matrix(s, BETA))
    if covariance == "estimator":
        Gs = Ainv @ s.Gw.T
        C = Gs @ Gs.T
    else:
        C = Ainv
    return s, C


def run(mesh, sampling, covariance="estimator", num=4000):
    params.uncertainty = True
    params.twostep = False
    params.num = num
    params.sampling = sampling
    params.covariance = covariance
    res = bFS.Inversion(mesh, [BETA])
    return res


def most_correlated_cell(s, C):
    """Cell where Exx and Eyy are most strongly correlated."""
    cxy = np.einsum("ij,jk,ik->i", s.GExx, C, s.GEyy)
    vx = np.einsum("ij,jk,ik->i", s.GExx, C, s.GExx)
    vy = np.einsum("ij,jk,ik->i", s.GEyy, C, s.GEyy)
    return int(np.argmax(np.abs(cxy) / np.sqrt(vx * vy)))


def dilatation_variance(s, C, k):
    g = s.GExx[k] + s.GEyy[k]
    return g @ C @ g


def test_joint_sampling_keeps_cross_covariance_of_strain_components():
    mesh = make_tiny_mesh()
    s, C = theory(mesh)
    k = most_correlated_cell(s, C)
    res = run(mesh, "joint")
    dil = res.Exx[0][k] + res.Eyy[0][k]
    assert np.var(dil) == pytest.approx(dilatation_variance(s, C, k), rel=0.1)


def test_independent_sampling_drops_cross_covariance():
    # legacy behaviour, kept selectable: dilatation variance = var(Exx) + var(Eyy)
    mesh = make_tiny_mesh()
    s, C = theory(mesh)
    k = most_correlated_cell(s, C)
    res = run(mesh, "independent", num=2000)
    dil = res.Exx[0][k] + res.Eyy[0][k]
    vx = s.GExx[k] @ C @ s.GExx[k]
    vy = s.GEyy[k] @ C @ s.GEyy[k]
    assert np.var(dil) == pytest.approx(vx + vy, rel=0.15)
    assert abs(vx + vy - dilatation_variance(s, C, k)) > 0.3 * (vx + vy)   # the test cell is informative


def test_joint_sampling_matches_field_variances():
    mesh = make_tiny_mesh()
    s, C = theory(mesh)
    res = run(mesh, "joint")
    v_theory = np.einsum("ij,jk,ik->i", s.GVe, C, s.GVe)
    np.testing.assert_allclose(np.var(res.Ve[0], axis=1), v_theory, rtol=0.15)


def test_posterior_covariance_option():
    mesh = make_tiny_mesh()
    s, C = theory(mesh, "posterior")
    res = run(mesh, "joint", "posterior")
    v_theory = np.einsum("ij,jk,ik->i", s.GExy, C, s.GExy)
    np.testing.assert_allclose(np.var(res.Exy[0], axis=1), v_theory, rtol=0.15)


def test_joint_sampling_mean_is_the_best_fit():
    mesh = make_tiny_mesh()
    res = run(mesh, "joint")
    s = bFS.build_system(mesh)
    np.testing.assert_allclose(res.Ve[0].mean(axis=1), s.GVe @ res.mhats[0], atol=5 * np.sqrt(
        np.var(res.Ve[0], axis=1).max() / 4000))


def test_unknown_sampling_options_raise():
    mesh = make_tiny_mesh()
    with pytest.raises(ValueError, match="sampling"):
        run(mesh, "bogus", num=5)
    with pytest.raises(ValueError, match="covariance"):
        run(mesh, "joint", "bogus", num=5)


def test_sampling_defaults():
    import runpy, types
    p = types.SimpleNamespace(**runpy.run_path("params.py"))   # fresh, unaffected by other tests
    assert p.sampling == "joint" and p.covariance == "estimator"
