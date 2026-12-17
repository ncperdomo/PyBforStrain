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
