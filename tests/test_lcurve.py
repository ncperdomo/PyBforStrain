"""Tests for explicit betas in Inversion and the L-curve beta selection (lcurve.py)."""
import types
import warnings

import numpy as np
import pytest

import bForStrain as bFS
import params
from conftest import make_tiny_mesh


def fixed_mode():
    params.uncertainty = False
    params.twostep = False


# --- Task 1: Inversion(mesh, betas) and results.betas

def test_inversion_accepts_explicit_betas():
    fixed_mode()
    mesh = make_tiny_mesh()
    params.betas = [3.0, 30.0]
    ref = bFS.Inversion(mesh)
    params.betas = [999.0]                       # must be ignored when betas are passed
    res = bFS.Inversion(mesh, [3.0, 30.0])
    for a, b in zip(ref.mhats, res.mhats):
        np.testing.assert_allclose(a, b)
    np.testing.assert_allclose(ref.chi2, res.chi2)


def test_results_record_the_betas_used():
    fixed_mode()
    mesh = make_tiny_mesh()
    params.betas = [5.0]
    assert list(bFS.Inversion(mesh).betas) == [5.0]
    assert list(bFS.Inversion(mesh, [1.0, 2.0]).betas) == [1.0, 2.0]


def test_map_principal_counts_betas_from_results(monkeypatch, capsys, tmp_path):
    gp = pytest.importorskip("gmt_plots")
    pytest.importorskip("pygmt")
    monkeypatch.setitem(gp.STYLE, "folder", str(tmp_path))
    params.betas = [1, 2, 3]                     # stale: the run used one beta and 2 realizations
    mesh = make_tiny_mesh()
    rng = np.random.default_rng(0)
    E = rng.normal(0, 0.05, (3, 2, mesh.tri.shape[0]))
    res = types.SimpleNamespace(Exx=E[0], Exy=E[1], Eyy=E[2], dilatation=E[0] + E[2], betas=[7.0])
    gp.map_principal(mesh, res, spacing_deg=0.1, show=False)
    assert "without bowties" not in capsys.readouterr().out


def test_save_vtk_names_files_by_the_betas_used(tmp_path):
    fixed_mode()
    mesh = make_tiny_mesh()
    params.betas = [1.0, 2.0, 3.0]               # stale
    res = bFS.Inversion(mesh, [4.0, 8.0])
    res.post_process()
    mesh.save_vtk(results=res, filename=str(tmp_path / "out.vtk"))
    assert sorted(p.name for p in tmp_path.glob("*.vtk")) == ["out_beta_4.0.vtk", "out_beta_8.0.vtk"]


# --- Task 2: lcurve.sweep

SWEEP_BETAS = np.logspace(-1, 2, 8)


def test_sweep_norms_trade_off_monotonically():
    import lcurve
    lc = lcurve.sweep(make_tiny_mesh(), SWEEP_BETAS)
    np.testing.assert_allclose(lc.betas, SWEEP_BETAS)
    assert np.all(np.diff(lc.misfit) > 0)
    assert np.all(np.diff(lc.model_norm) < 0)


def test_sweep_chi2_N_matches_inversion():
    import lcurve
    fixed_mode()
    mesh = make_tiny_mesh()
    lc = lcurve.sweep(mesh, SWEEP_BETAS[[1, 5]])
    np.testing.assert_allclose(lc.chi2_N, bFS.Inversion(mesh, SWEEP_BETAS[[1, 5]]).chi2)


def test_sweep_effective_dof_and_chi2_dof():
    import lcurve
    lc = lcurve.sweep(make_tiny_mesh(), SWEEP_BETAS)
    assert np.all((lc.dof_eff > 0) & (lc.dof_eff < lc.N))
    assert np.all(np.diff(lc.dof_eff) < 0)
    np.testing.assert_allclose(lc.chi2_dof, lc.misfit / (lc.N - lc.dof_eff))
    np.testing.assert_allclose(lc.chi2_N, lc.misfit / lc.N)


def test_sweep_model_norm_excludes_creep_parameters():
    import lcurve
    mesh = make_tiny_mesh(patch_ends=[[-2, 5, 2, 5]], patch_ids=[1], rates=[3.])
    lc = lcurve.sweep(mesh, [1.0])
    fixed_mode()
    m = bFS.Inversion(mesh, [1.0]).mhats[0]
    nbf = mesh.nodes.shape[0] * 2
    assert lc.model_norm[0] == pytest.approx(np.sum(m[:nbf] ** 2))
