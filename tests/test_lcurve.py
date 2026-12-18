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


# --- Task 3: select_betas, choose_betas, params flags

def synthetic(chi2, dof=None, betas=None):
    """LCurve whose chi2_N equals `chi2` (N = 100); dof_eff optional."""
    import lcurve
    chi2 = np.asarray(chi2, dtype=float)
    betas = np.logspace(-1, 2, chi2.size) if betas is None else np.asarray(betas, dtype=float)
    dof = np.zeros_like(chi2) if dof is None else np.asarray(dof, dtype=float)
    return lcurve.LCurve(betas, chi2 * 100, 1 / betas, dof, 100)


def test_select_interpolates_window_bounds_in_log_beta():
    import lcurve
    lc = synthetic([0.5, 1.5, 2.5, 3.5], betas=[1, 10, 100, 1000])
    b = lcurve.select_betas(lc, [1, 3], "N", 4)
    # chi2 = 1 halfway between 1 and 10 (log), chi2 = 3 halfway between 100 and 1000
    np.testing.assert_allclose(b, np.logspace(0.5, 2.5, 4))


def test_select_single_beta_is_geometric_midpoint():
    import lcurve
    lc = synthetic([0.5, 1.5, 2.5, 3.5], betas=[1, 10, 100, 1000])
    np.testing.assert_allclose(lcurve.select_betas(lc, [1, 3], "N", 1), [10 ** 1.5])


def test_select_uses_requested_chi2_type():
    import lcurve
    # chi2_dof = chi2_N * 100 / (100 - 50) = 2 * chi2_N
    lc = synthetic([0.25, 0.75, 1.25, 1.75], dof=[50] * 4, betas=[1, 10, 100, 1000])
    np.testing.assert_allclose(lcurve.select_betas(lc, [1, 3], "dof", 2), [10 ** 0.5, 10 ** 2.5])
    with pytest.raises(ValueError, match="chi2_type"):
        lcurve.select_betas(lc, [1, 3], "bogus", 2)


def test_select_clips_to_sweep_with_warning():
    import lcurve
    lc = synthetic([1.5, 2.0, 2.5], betas=[1, 10, 100])     # window [1, 3] wider than the sweep
    with pytest.warns(UserWarning, match="lcurve_range"):
        b = lcurve.select_betas(lc, [1, 3], "N", 3)
    np.testing.assert_allclose(b, [1, 10, 100])


def test_select_errors_when_window_outside_sweep():
    import lcurve
    with pytest.raises(ValueError, match="smaller betas"):
        lcurve.select_betas(synthetic([4, 5, 6]), [1, 3], "N", 3)
    with pytest.raises(ValueError, match="larger betas"):
        lcurve.select_betas(synthetic([0.1, 0.2, 0.3]), [1, 3], "N", 3)


def test_choose_betas_fixed_mode_returns_params_betas():
    import lcurve
    params.lcurve = False
    params.betas = [35, 40]
    betas, lc = lcurve.choose_betas(make_tiny_mesh())
    assert betas == [35, 40] and lc is None


def test_choose_betas_lcurve_mode_uses_params():
    import lcurve
    params.lcurve = True
    params.lcurve_rule = "chi2"
    params.lcurve_range = [-1, 2]
    params.lcurve_points = 6
    params.chi2_type = "N"
    params.n_betas = 3
    mesh = make_tiny_mesh()
    lc0 = lcurve.sweep(mesh, np.logspace(-1, 2, 6))
    lo, hi = np.interp([0.2, 0.9], [0, 1], [lc0.chi2_N.min(), lc0.chi2_N.max()])
    params.chi2_window = [lo, hi]
    betas, lc = lcurve.choose_betas(mesh)
    np.testing.assert_allclose(lc.betas, np.logspace(-1, 2, 6))
    np.testing.assert_allclose(betas, lcurve.select_betas(lc0, [lo, hi], "N", 3))
    assert len(betas) == 3


def test_params_defaults_keep_fixed_betas():
    import runpy, types
    p = types.SimpleNamespace(**runpy.run_path("params.py"))   # fresh, unaffected by other tests
    assert p.lcurve is False and p.lcurve_range == [-1, 2] and p.chi2_window == [1, 3]
    assert p.chi2_type == "N" and p.lcurve_points == 30 and p.n_betas == 5
    assert p.lcurve_rule == "corner" and p.corner_range == [-0.25, 1] and "corner_width" not in vars(p)


# --- Task 4: map_lcurve

def test_map_lcurve_writes_pdf(tmp_path, monkeypatch):
    gp = pytest.importorskip("gmt_plots")
    pytest.importorskip("pygmt")
    import lcurve
    monkeypatch.setitem(gp.STYLE, "folder", str(tmp_path))
    lc = lcurve.sweep(make_tiny_mesh(), np.logspace(-1, 2, 8))
    window = np.interp([0.2, 0.8], [0, 1], [lc.chi2_N.min(), lc.chi2_N.max()])
    betas = lcurve.select_betas(lc, window, "N", 3)
    gp.map_lcurve(lc, betas, window=window, chi2_type="N", name="lcurve", show=False)
    pdf = tmp_path / "WUS_lcurve.pdf"
    assert pdf.exists() and pdf.read_bytes()[:4] == b"%PDF"


def test_lcurve_points_at_interpolates_in_log_beta():
    gp = pytest.importorskip("gmt_plots")
    lc = synthetic([1, 2, 3], betas=[1, 10, 100])          # misfit 100..300, model_norm 1/beta
    x, y = gp.lcurve_points_at(lc, [10 ** 0.5])
    assert x[0] == pytest.approx(10 ** ((np.log10(100) + np.log10(200)) / 2))
    assert y[0] == pytest.approx(10 ** -0.5)


def test_lcurve_axes_linear_by_default_log_on_request():
    gp = pytest.importorskip("gmt_plots")
    assert gp.lcurve_projection(11, log=False) == "X11c/8c"
    assert gp.lcurve_projection(11, log=True) == "X11cl/8cl"


def test_map_lcurve_log_option_writes_pdf(tmp_path, monkeypatch):
    gp = pytest.importorskip("gmt_plots")
    pytest.importorskip("pygmt")
    monkeypatch.setitem(gp.STYLE, "folder", str(tmp_path))
    lc = synthetic([0.5, 1.5, 2.5, 3.5], betas=[1, 10, 100, 1000])
    for log in (False, True):
        gp.map_lcurve(lc, [10 ** 1.5], window=[1, 3], chi2_type="N", log=log, name=f"lc_{log}", show=False)
        assert (tmp_path / f"WUS_lc_{log}.pdf").read_bytes()[:4] == b"%PDF"


# --- corner rule

def symmetric_L(l0=0.5, k=4.0):
    """Smooth synthetic L symmetric about log10(beta) = l0 (sweep -1..2 is symmetric about 0.5)."""
    import lcurve
    lb = np.linspace(-1, 2, 31)
    sp = lambda u: np.log1p(np.exp(u))
    return lcurve.LCurve(10 ** lb, 100 * sp(k * (lb - l0)), 100 * sp(-k * (lb - l0)), np.zeros(31), 100)


def test_corner_is_max_curvature_of_normalized_linear_curve():
    import lcurve
    assert lcurve.find_corner(symmetric_L()) == pytest.approx(10 ** 0.5)


def test_corner_ignores_axis_units():
    import lcurve
    lc = symmetric_L()
    lc.misfit = lc.misfit * 1e4                      # rescaling an axis must not move the corner
    assert lcurve.find_corner(lc) == pytest.approx(10 ** 0.5)


def test_corner_suite_is_symmetric_in_log_beta():
    import lcurve
    b = lcurve.select_corner_betas(symmetric_L(), corner_range=(-0.5, 0.5), n=5)
    np.testing.assert_allclose(b, np.logspace(0.0, 1.0, 5))


def test_corner_suite_can_be_asymmetric_and_always_contains_the_corner():
    import lcurve
    b = lcurve.select_corner_betas(symmetric_L(), corner_range=(-0.25, 1.0), n=5)   # corner at 10**0.5
    expected = np.logspace(0.25, 1.5, 5)
    expected[1] = 10 ** 0.5                       # grid point nearest the corner becomes the corner
    np.testing.assert_allclose(b, expected)


def test_corner_suite_starting_at_the_corner():
    import lcurve
    b = lcurve.select_corner_betas(symmetric_L(), corner_range=(0.0, 1.0), n=3)
    np.testing.assert_allclose(b, np.logspace(0.5, 1.5, 3))


def test_corner_range_may_lie_entirely_on_the_smooth_side():
    import lcurve
    b = lcurve.select_corner_betas(symmetric_L(), corner_range=(0.5, 1.5), n=5)   # corner at 10**0.5
    np.testing.assert_allclose(b, np.logspace(1.0, 2.0, 5))                       # corner not included


def test_single_beta_outside_the_corner_is_the_range_midpoint():
    import lcurve
    np.testing.assert_allclose(lcurve.select_corner_betas(symmetric_L(), (0.5, 1.5), 1), [10 ** 1.5])


def test_corner_range_must_be_ordered():
    import lcurve
    with pytest.raises(ValueError, match="corner_range"):
        lcurve.select_corner_betas(symmetric_L(), corner_range=(1.0, 0.2), n=3)


def test_single_corner_beta_is_the_corner():
    import lcurve
    np.testing.assert_allclose(lcurve.select_corner_betas(symmetric_L(), (-0.25, 1.0), 1), [10 ** 0.5])


def test_corner_at_sweep_edge_warns():
    import lcurve
    lb = np.linspace(-1, 2, 31)
    x = lb + 1.0
    y = 3.1 - x                                  # straight line ...
    x[-1] = 30.0                                 # ... kinked at the last swept beta
    lc = lcurve.LCurve(10 ** lb, x, y, np.zeros(31), 100)
    with pytest.warns(UserWarning, match="lcurve_range"):
        lcurve.select_corner_betas(lc, (-0.5, 0.5), 3)


@pytest.mark.filterwarnings("ignore:L-curve corner")   # 6-point sweep on the tiny mesh
def test_choose_betas_corner_rule_is_default():
    import lcurve
    params.lcurve = True
    params.lcurve_range = [-1, 2]
    params.lcurve_points = 6
    params.n_betas = 3
    params.corner_range = [-0.25, 0.5]
    mesh = make_tiny_mesh()
    betas, lc = lcurve.choose_betas(mesh)
    np.testing.assert_allclose(betas, lcurve.select_corner_betas(lc, (-0.25, 0.5), 3))


def test_choose_betas_rejects_unknown_rule():
    import lcurve
    params.lcurve = True
    params.lcurve_rule = "bogus"
    params.lcurve_points = 4
    with pytest.raises(ValueError, match="lcurve_rule"):
        lcurve.choose_betas(make_tiny_mesh())


def test_map_lcurve_marks_corner(tmp_path, monkeypatch):
    gp = pytest.importorskip("gmt_plots")
    pytest.importorskip("pygmt")
    monkeypatch.setitem(gp.STYLE, "folder", str(tmp_path))
    lc = symmetric_L()
    gp.map_lcurve(lc, np.logspace(0, 1, 5), corner=10 ** 0.5, name="corner", show=False)
    assert (tmp_path / "WUS_corner.pdf").read_bytes()[:4] == b"%PDF"


def test_map_lcurve_chi2_panel_is_optional(tmp_path, monkeypatch):
    gp = pytest.importorskip("gmt_plots")
    pytest.importorskip("pygmt")
    monkeypatch.setitem(gp.STYLE, "folder", str(tmp_path))
    counts = []
    real = gp.panels
    monkeypatch.setattr(gp, "panels", lambda fig, n, style=None: counts.append(n) or real(fig, n, style))
    lc = symmetric_L()
    gp.map_lcurve(lc, np.logspace(0, 1, 5), corner=10 ** 0.5, name="one", show=False)
    gp.map_lcurve(lc, np.logspace(0, 1, 5), corner=10 ** 0.5, chi2_panel=True, name="two", show=False)
    assert counts == [2]                         # the single-panel figure has no a)/b) panels
    assert (tmp_path / "WUS_one.pdf").exists() and (tmp_path / "WUS_two.pdf").exists()
