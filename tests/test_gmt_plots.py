"""Tests for gmt_plots: pure helpers always, PyGMT smoke tests when PyGMT is installed."""
import importlib.util
import os
import types

import numpy as np
import pytest

import gmt_plots as gp
import params
import tools
from conftest import make_tiny_mesh

needs_pygmt = pytest.mark.skipif(importlib.util.find_spec("pygmt") is None,
                                 reason="PyGMT not installed")


def parse_segments(text):
    """[(z, (k, 2) lon/lat array), ...] from GMT multi-segment text."""
    out = []
    for block in text.strip().split(">")[1:]:
        lines = block.strip().splitlines()
        z = float(lines[0].split("-Z")[1])
        out.append((z, np.array([[float(t) for t in ln.split()] for ln in lines[1:]])))
    return out


def test_segments_one_closed_polygon_per_triangle():
    mesh = make_tiny_mesh()
    vals = np.arange(mesh.tri.shape[0], dtype=float)
    segs = parse_segments(gp.triangles_to_segments(mesh, vals))
    assert len(segs) == mesh.tri.shape[0]
    assert [z for z, _ in segs] == list(vals)
    ll = tools.local2llh(mesh.nodes[:, 0], mesh.nodes[:, 1])
    for (z, poly), tri in zip(segs, mesh.tri):
        assert poly.shape == (4, 2)
        np.testing.assert_allclose(poly[0], poly[-1])
        np.testing.assert_allclose(poly[:3], ll[tri], atol=1e-6)


def test_segments_skip_non_finite_values():
    mesh = make_tiny_mesh()
    vals = np.ones(mesh.tri.shape[0])
    vals[[0, 3]] = np.nan
    vals[5] = np.inf
    assert len(parse_segments(gp.triangles_to_segments(mesh, vals))) == mesh.tri.shape[0] - 3


def test_segments_accept_boolean_masks():
    mesh = make_tiny_mesh()
    mask = np.zeros(mesh.tri.shape[0], dtype=bool)
    mask[2] = True
    zs = [z for z, _ in parse_segments(gp.triangles_to_segments(mesh, mask))]
    assert zs.count(1.0) == 1 and zs.count(0.0) == len(zs) - 1


def test_segments_reject_wrong_length():
    mesh = make_tiny_mesh()
    with pytest.raises(ValueError):
        gp.triangles_to_segments(mesh, np.ones(3))


def test_strain_units_nano_and_micro():
    np.testing.assert_allclose(gp.to_strain_units([0.01, -0.002]), [10.0, -2.0])
    np.testing.assert_allclose(gp.to_strain_units([0.01], unit="micro"), [0.01])
    assert gp.strain_label() == "10@+-9@+/yr" and gp.strain_label("micro") == "10@+-6@+/yr"


def test_strain_units_log_floors_non_positive():
    out = gp.to_strain_units([0.1, 0.0, -1.0, np.nan], log=True, floor=1e-6)
    np.testing.assert_allclose(out[:3], [2.0, -6.0, -6.0])
    assert np.isnan(out[3])


def test_region_covers_mesh():
    mesh = make_tiny_mesh()
    w, e, s, n = gp.region_of(mesh)
    ll = tools.local2llh(mesh.nodes[:, 0], mesh.nodes[:, 1])
    assert w < ll[:, 0].min() and e > ll[:, 0].max() and s < ll[:, 1].min() and n > ll[:, 1].max()


def axial_diff(a, b):
    """Smallest difference between two axes (degrees), in [-90, 90)."""
    return (np.asarray(a) - np.asarray(b) + 90.0) % 180.0 - 90.0


def test_principal_axes_north_shortening():
    e1, e2, az = gp.principal_axes(0.0, 0.0, -1.0)
    assert e1 == pytest.approx(0.0) and e2 == pytest.approx(-1.0) and az == pytest.approx(0.0)


def test_principal_axes_east_shortening():
    e1, e2, az = gp.principal_axes(-1.0, 0.0, 0.0)
    assert e2 == pytest.approx(-1.0) and az == pytest.approx(90.0)


def test_principal_axes_pure_shear():
    # Exy only: extension along azimuth 45, shortening along azimuth 135
    e1, e2, az = gp.principal_axes(0.0, 1.0, 0.0)
    assert e1 == pytest.approx(1.0) and e2 == pytest.approx(-1.0) and az == pytest.approx(135.0)


def test_principal_axes_match_eigendecomposition():
    rng = np.random.default_rng(0)
    E = rng.normal(size=(50, 3))
    e1, e2, az = gp.principal_axes(E[:, 0], E[:, 1], E[:, 2])
    for (exx, exy, eyy), a, b, t in zip(E, e1, e2, az):
        w, v = np.linalg.eigh([[exx, exy], [exy, eyy]])
        assert b == pytest.approx(w[0]) and a == pytest.approx(w[1])
        east, north = v[:, 0]                       # axis of the smaller (shortening) rate
        assert abs(axial_diff(np.degrees(np.arctan2(east, north)), t)) < 1e-6
        assert 0.0 <= t < 180.0


def test_axis_spread_tight_cluster():
    rng = np.random.default_rng(1)
    mean, half = gp.axis_spread(40.0 + rng.normal(0.0, 2.0, 2000))
    assert mean == pytest.approx(40.0, abs=0.3) and 2.5 < half < 5.5


def test_axis_spread_wraps_at_0_and_180():
    mean, half = gp.axis_spread(np.array([178.0, 179.0, 1.0, 2.0, 0.5, 179.5]))
    assert abs(axial_diff(mean, 0.0)) < 0.5 and half < 3.0


def test_axis_spread_isotropic_is_wide_and_capped():
    rng = np.random.default_rng(2)
    _, half = gp.axis_spread(rng.uniform(0.0, 180.0, 5000))
    assert 80.0 < half <= 90.0


def test_axis_spread_per_site_along_last_axis():
    mean, half = gp.axis_spread(np.array([[10.0, 12.0, 8.0], [100.0, 101.0, 99.0]]))
    np.testing.assert_allclose(mean, [10.0, 100.0], atol=0.1)
    assert half.shape == (2,)


def test_thin_sites_one_per_occupied_cell_nearest_centre():
    mesh = make_tiny_mesh()
    spacing = 0.2
    idx = gp.thin_sites(mesh, spacing)
    c = tools.local2llh(mesh.tri_centroids[:, 0], mesh.tri_centroids[:, 1])
    cells = np.floor(c / spacing).astype(int)
    assert len(idx) == len(np.unique(cells, axis=0))
    assert len(np.unique(cells[idx], axis=0)) == len(idx)
    for i in idx:
        same = np.all(cells == cells[i], axis=1)
        centre = (cells[i] + 0.5) * spacing
        assert np.hypot(*(c[i] - centre)) == pytest.approx(np.hypot(*(c[same] - centre).T).min())


def test_thin_sites_coarse_spacing_gives_single_site():
    # the tiny mesh spans ~0.6 deg around (-120, 34); one 7-degree cell holds it all
    assert len(gp.thin_sites(make_tiny_mesh(), 7.0)) == 1


def pdf_ok(path):
    return os.path.isfile(path) and os.path.getsize(path) > 1000


@pytest.fixture
def figdir(tmp_path, monkeypatch):
    monkeypatch.setitem(gp.STYLE, "folder", str(tmp_path))
    return tmp_path


@needs_pygmt
def test_map_field_saves_pdf(figdir):
    mesh = make_tiny_mesh()
    gp.map_field(mesh, np.arange(mesh.tri.shape[0], dtype=float), label="test", unit="mm/yr",
                 title="Field", edges=True, name="field", show=False)
    assert pdf_ok(figdir / "WUS_field.pdf")


@needs_pygmt
def test_map_field_handles_non_finite_and_constant_values(figdir):
    mesh = make_tiny_mesh()
    vals = np.full(mesh.tri.shape[0], 5.0)
    vals[:4] = [np.nan, np.inf, -np.inf, np.nan]
    gp.map_field(mesh, vals, name="const", show=False)
    gp.map_field(mesh, np.full(mesh.tri.shape[0], np.nan), name="allnan", show=False)
    assert pdf_ok(figdir / "WUS_const.pdf") and pdf_ok(figdir / "WUS_allnan.pdf")


@needs_pygmt
def test_map_field_draws_creep_traces_when_present(figdir):
    mesh = make_tiny_mesh(patch_ends=[[-10, 5, 10, 5]], patch_ids=[1], rates=[1.0])
    mesh.SegEnds = mesh.PatchEnds
    gp.map_field(mesh, np.ones(mesh.tri.shape[0]), name="creep", show=False)
    assert pdf_ok(figdir / "WUS_creep.pdf")


@needs_pygmt
def test_map_mask_accepts_bool_and_nan(figdir):
    mesh = make_tiny_mesh()
    mask = np.arange(mesh.tri.shape[0]) % 2 == 0
    gp.map_mask(mesh, mask, name="mask_bool", show=False)
    m = mask.astype(float)
    m[:3] = np.nan
    gp.map_mask(mesh, m, name="mask_nan", show=False)
    assert pdf_ok(figdir / "WUS_mask_bool.pdf") and pdf_ok(figdir / "WUS_mask_nan.pdf")


@needs_pygmt
def test_panels_compose_and_save(figdir):
    import pygmt
    mesh = make_tiny_mesh()
    fig = pygmt.Figure()
    seen = []
    for i in gp.panels(fig, 2):
        seen.append(i)
        gp.map_field(mesh, np.full(mesh.tri.shape[0], float(i)), fig=fig, title=f"panel {i}")
    path = gp.save(fig, "two_panels")
    assert seen == [0, 1] and pdf_ok(path) and path.endswith("WUS_two_panels.pdf")


def test_nice_numbers():
    assert [gp._nice(x) for x in (0.37, 7.0, 180.0, 260.0, 4900.0)] == [0.25, 5.0, 100.0, 250.0, 2500.0]


def test_velocity_scale_maps_median_speed_to_length():
    mesh = make_tiny_mesh()
    v = mesh.vel_centroids.mag()[mesh.ind]
    assert gp.velocity_scale(mesh, 2.0) * np.nanmedian(v) == pytest.approx(2.0)
    assert gp.velocity_scale(mesh) * np.nanmedian(v) == pytest.approx(0.6)


def test_velocity_reference_is_nice_median_speed():
    mesh = make_tiny_mesh()
    v = mesh.vel_centroids.mag()[mesh.ind]
    _, ref = gp._velocity_defaults(mesh, None, None)
    assert ref == gp._nice(np.nanmedian(v))


def test_residual_scale_maps_p95_residual_to_0_6_cm():
    mesh = make_tiny_mesh()
    Ve, Vn = mesh.vel_centroids.Ve * 0.9, mesh.vel_centroids.Vn * 0.9
    r = np.hypot(mesh.vel_centroids.Ve - Ve, mesh.vel_centroids.Vn - Vn)[mesh.ind]
    scale, ref = gp._residual_defaults(mesh, Ve, Vn, None, None)
    assert scale * np.nanpercentile(r, 95) == pytest.approx(0.6)
    assert ref == gp._nice(np.nanpercentile(r, 95))


def test_vector_styles_observed_blue_and_thicker():
    s = gp._style(None)
    assert s["data_vec"]["fill"] == "blue"
    width = lambda key: float(s[key]["pen"].split("p")[0])
    assert width("model_vec") >= 0.5 and width("resid_vec") >= 0.5 and width("data_vec") > width("model_vec")


def test_vectors_direction_and_length():
    rows = gp._vectors(np.array([[0.0, 0.0], [1.0, 1.0]]), np.array([3.0, 0.0]), np.array([0.0, -2.0]), 0.5)
    np.testing.assert_allclose(rows, [[0, 0, 0, 1.5], [1, 1, -90, 1.0]])


@needs_pygmt
def test_map_velocities_data_and_model(figdir):
    mesh = make_tiny_mesh()
    model = mesh.vel_centroids.Ve * 0.9, mesh.vel_centroids.Vn * 0.9
    gp.map_velocities(mesh, topography=False, name="obs", show=False)
    gp.map_velocities(mesh, *model, topography=False, name="fit", show=False)
    assert pdf_ok(figdir / "WUS_obs.pdf") and pdf_ok(figdir / "WUS_fit.pdf")


@needs_pygmt
def test_map_residuals_in_panels(figdir):
    import pygmt
    mesh = make_tiny_mesh()
    Ve, Vn = mesh.vel_centroids.Ve * 0.9, mesh.vel_centroids.Vn * 0.9
    fig = pygmt.Figure()
    for i in gp.panels(fig, 2):
        if i == 0:
            gp.map_velocities(mesh, Ve, Vn, fig=fig, topography=False)
        else:
            gp.map_residuals(mesh, Ve, Vn, fig=fig, topography=False)
    assert pdf_ok(gp.save(fig, "fit_resid"))


def fake_results(mesh, rows, seed=0):
    """post_process()-shaped results: (rows, ntri) arrays in micro-strain/yr."""
    rng = np.random.default_rng(seed)
    n = mesh.tri.shape[0]
    E = rng.normal(0.0, 0.05, (3, 1, n)) + rng.normal(0.0, 0.005, (3, rows, n))
    return types.SimpleNamespace(Exx=E[0], Exy=E[1], Eyy=E[2], dilatation=E[0] + E[2])


@needs_pygmt
def test_map_principal_with_realizations(figdir, monkeypatch, capsys):
    monkeypatch.setattr(params, "uncertainty", True)
    mesh = make_tiny_mesh()
    gp.map_principal(mesh, fake_results(mesh, 20), spacing_deg=0.1, name="principal", show=False)
    assert pdf_ok(figdir / "WUS_principal.pdf")
    assert "without bowties" not in capsys.readouterr().out


@needs_pygmt
def test_map_principal_without_realizations_skips_bowties(figdir, monkeypatch, capsys):
    monkeypatch.setattr(params, "uncertainty", False)
    mesh = make_tiny_mesh()
    gp.map_principal(mesh, fake_results(mesh, 3), spacing_deg=0.1, name="principal_nb", show=False)
    assert pdf_ok(figdir / "WUS_principal_nb.pdf")
    assert "without bowties" in capsys.readouterr().out


# --- final-review fixes

def test_auto_spacing_puts_sites_about_a_bowtie_apart():
    s = gp._style(None)
    # West US: 31 degrees across an 11 cm map, 0.8 cm bowties -> ~2.7 degrees
    assert gp.auto_spacing([-127, -96, 26, 54], s, 0.8) == pytest.approx(1.2 * 0.8 * 31 / 11)


@needs_pygmt
def test_map_principal_default_spacing_is_derived_from_the_map(figdir, monkeypatch):
    seen = []
    real = gp.thin_sites
    monkeypatch.setattr(gp, "thin_sites", lambda mesh, spacing: seen.append(spacing) or real(mesh, spacing))
    mesh = make_tiny_mesh()
    gp.map_principal(mesh, fake_results(mesh, 20), name="auto", show=False)
    assert seen == [pytest.approx(gp.auto_spacing(gp.region_of(mesh), gp._style(None), 0.8))]


def test_axis_spread_measures_around_given_centre():
    az = np.array([10.0, 20.0, 30.0])
    _, around_mean = gp.axis_spread(az, q=100)
    _, around_zero = gp.axis_spread(az, q=100, center=0.0)
    assert around_mean == pytest.approx(10.0) and around_zero == pytest.approx(30.0)


@needs_pygmt
def test_map_principal_bowties_are_centred_on_the_drawn_axis(figdir, monkeypatch):
    params.uncertainty = True
    drawn = []
    monkeypatch.setattr(gp, "_plot_bowties", lambda fig, ll, az, half, size, s: drawn.append((az, half)))
    mesh = make_tiny_mesh()
    res = fake_results(mesh, 20)
    gp.map_principal(mesh, res, spacing_deg=0.1, show=False)
    az, half = drawn[0]
    sites = gp.thin_sites(mesh, 0.1)
    mean = [gp.to_strain_units(np.mean(getattr(res, k), axis=0)[sites]) for k in ("Exx", "Exy", "Eyy")]
    e1, e2, az_short = gp.principal_axes(*mean)
    np.testing.assert_allclose(az, gp.dominant_axis(e1, e2, az_short))
    # spread of the realizations around the mean shortening axis (same for the perpendicular axis)
    az_r = gp.principal_axes(res.Exx[:, sites], res.Exy[:, sites], res.Eyy[:, sites])[2]
    np.testing.assert_allclose(half, gp.axis_spread(az_r.T, 95, center=az_short)[1])


@needs_pygmt
def test_map_principal_bowties_follow_the_data_not_the_flag(figdir, monkeypatch, capsys):
    monkeypatch.setattr(params, "betas", [35, 45])
    mesh = make_tiny_mesh()
    monkeypatch.setattr(params, "uncertainty", False)          # stale flag, but 20 realizations
    gp.map_principal(mesh, fake_results(mesh, 20), spacing_deg=0.1, show=False)
    assert "without bowties" not in capsys.readouterr().out
    monkeypatch.setattr(params, "uncertainty", True)           # stale flag, but one row per beta
    gp.map_principal(mesh, fake_results(mesh, 2), spacing_deg=0.1, show=False)
    assert "without bowties" in capsys.readouterr().out


# --- bowties on the dominant axis, log colour scale

def test_dominant_axis_follows_largest_absolute_rate():
    e1 = np.array([1.0, 3.0, 2.0])
    e2 = np.array([-2.0, -1.0, -2.0])
    az_short = np.array([10.0, 10.0, 170.0])
    np.testing.assert_allclose(gp.dominant_axis(e1, e2, az_short), [10.0, 100.0, 170.0])


@needs_pygmt
def test_map_principal_bowties_on_dominant_axis(figdir, monkeypatch):
    drawn = []
    monkeypatch.setattr(gp, "_plot_bowties", lambda fig, ll, az, half, size, s: drawn.append((az, half)))
    mesh = make_tiny_mesh()
    n = mesh.tri.shape[0]
    rng = np.random.default_rng(1)
    Exx = 0.10 + rng.normal(0, 0.005, (20, n))        # extension along x dominates
    Eyy = -0.02 + rng.normal(0, 0.005, (20, n))
    Exy = rng.normal(0, 0.005, (20, n))
    res = types.SimpleNamespace(Exx=Exx, Exy=Exy, Eyy=Eyy, dilatation=Exx + Eyy)
    gp.map_principal(mesh, res, spacing_deg=0.1, show=False)
    az, half = drawn[0]
    dev = np.abs((az - 90.0 + 90.0) % 180.0 - 90.0)  # bowties point east-west (extension axis)
    assert np.all(dev < 15)


def test_log_series_spans_positive_values():
    lo, hi = gp.log_series(np.array([0.0, -1.0, 1.0, 10.0, 100.0, 1000.0, np.nan]))
    assert 0 < lo < hi and lo >= 1.0 and hi <= 1000.0


@needs_pygmt
def test_map_field_log_scale_writes_pdf(figdir):
    mesh = make_tiny_mesh()
    vals = 10 ** np.random.default_rng(0).uniform(0, 3, mesh.tri.shape[0])
    vals[0] = 0.0                                      # non-positive values must not break the log scale
    gp.map_field(mesh, vals, log=True, label="Maximum shear", name="logfield", show=False)
    assert pdf_ok(figdir / "WUS_logfield.pdf")


def test_log_series_rounds_out_to_whole_decades():
    lo, hi = gp.log_series(10 ** np.linspace(1.3, 2.6, 200))
    assert (lo, hi) == (10.0, 1000.0)


# --- user-set colour range for the dilatation background of map_principal

@needs_pygmt
def test_map_principal_dil_limit_sets_background_range(figdir, monkeypatch):
    seen = []
    real = gp.map_field
    monkeypatch.setattr(gp, "map_field", lambda *a, **k: seen.append(k["series"]) or real(*a, **k))
    mesh = make_tiny_mesh()
    res = fake_results(mesh, 20)
    gp.map_principal(mesh, res, spacing_deg=0.1, dil_limit=7.0, show=False)
    gp.map_principal(mesh, res, spacing_deg=0.1, show=False)
    dil = gp.to_strain_units(np.mean(res.dilatation, axis=0))
    assert seen[0] == [-7.0, 7.0]
    assert seen[1] == [pytest.approx(-np.nanpercentile(np.abs(dil), 98)), pytest.approx(np.nanpercentile(np.abs(dil), 98))]


# --- max shear helper; notebooks take it from the mean tensor (as plot_inversion_results.m)

def test_max_shear_pure_and_simple_shear():
    np.testing.assert_allclose(tools.max_shear(1.0, 0.0, -1.0), 1.0)
    np.testing.assert_allclose(tools.max_shear(0.0, 2.0, 0.0), 2.0)


def test_max_shear_of_mean_tensor_cancels_noise():
    # two realizations with opposite noise around a zero tensor: the mean tensor has no shear,
    # the mean of the per-realization magnitudes does
    Exx, Exy, Eyy = np.array([[1.0], [-1.0]]), np.array([[0.5], [-0.5]]), np.zeros((2, 1))
    assert tools.max_shear(Exx.mean(0), Exy.mean(0), Eyy.mean(0))[0] == 0.0
    assert tools.max_shear(Exx, Exy, Eyy).mean(0)[0] > 0.5


# --- velocity maps label each vector type in the key box

def _texts(monkeypatch):
    import pygmt
    seen = []
    real = pygmt.Figure.text
    monkeypatch.setattr(pygmt.Figure, "text", lambda self, **k: seen.append(k.get("text")) or real(self, **k))
    return seen


@needs_pygmt
def test_velocity_fit_map_labels_observed_and_model(figdir, monkeypatch):
    seen = _texts(monkeypatch)
    mesh = make_tiny_mesh()
    gp.map_velocities(mesh, mesh.vel_centroids.Ve * 0.9, mesh.vel_centroids.Vn * 0.9, topography=False, show=False)
    assert "Observed" in seen and "Model" in seen


@needs_pygmt
def test_velocity_data_map_labels_observed_only(figdir, monkeypatch):
    seen = _texts(monkeypatch)
    mesh = make_tiny_mesh()
    gp.map_velocities(mesh, topography=False, show=False)
    assert "Observed" in seen and "Model" not in seen


@needs_pygmt
def test_residual_map_labels_residuals(figdir, monkeypatch):
    seen = _texts(monkeypatch)
    mesh = make_tiny_mesh()
    gp.map_residuals(mesh, mesh.vel_centroids.Ve * 0.9, mesh.vel_centroids.Vn * 0.9, topography=False, show=False)
    assert any(t and t.startswith("Residual") for t in seen)


# --- systematic misfit index of the residuals (Johnson et al., 2024)

def test_misfit_index_parallel_residuals_are_systematic():
    xy = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])
    np.testing.assert_allclose(tools.systematic_misfit_index(xy, [1.0, 2.0, 0.5], [1.0, 2.0, 0.5], 50.0), 1.0)


def test_misfit_index_uses_absolute_mean_of_unit_dot_products():
    # site 0 has one parallel and one antiparallel neighbour -> mean 0; magnitudes do not matter
    xy = np.array([[0.0, 0.0], [10.0, 0.0], [-10.0, 0.0]])
    idx = tools.systematic_misfit_index(xy, [1.0, 5.0, -0.1], [0.0, 0.0, 0.0], 15.0)
    assert idx[0] == pytest.approx(0.0)
    assert idx[1] == pytest.approx(1.0)            # only neighbour within 15 km is site 0, parallel


def test_misfit_index_perpendicular_and_isolated():
    xy = np.array([[0.0, 0.0], [10.0, 0.0], [500.0, 0.0]])
    idx = tools.systematic_misfit_index(xy, [1.0, 0.0, 1.0], [0.0, 1.0, 0.0], 50.0)
    assert idx[0] == pytest.approx(0.0) and idx[1] == pytest.approx(0.0)
    assert np.isnan(idx[2])                        # no neighbour within the radius


def test_misfit_index_random_residuals_are_low():
    rng = np.random.default_rng(1)
    xy = rng.uniform(0, 100, (400, 2))
    idx = tools.systematic_misfit_index(xy, rng.normal(size=400), rng.normal(size=400), 30.0)
    assert np.nanmean(idx) < 0.2


@needs_pygmt
def test_residual_map_colours_by_misfit_index_with_labelled_colorbar(figdir, monkeypatch):
    import pygmt
    bars, texts = [], []
    real_bar, real_text = pygmt.Figure.colorbar, pygmt.Figure.text
    monkeypatch.setattr(pygmt.Figure, "colorbar", lambda self, **k: bars.append(k) or real_bar(self, **k))
    monkeypatch.setattr(pygmt.Figure, "text", lambda self, **k: texts.append(k) or real_text(self, **k))
    mesh = make_tiny_mesh()
    rng = np.random.default_rng(0)
    Ve = mesh.vel_centroids.Ve + rng.normal(size=len(mesh.vel_centroids.Ve))
    Vn = mesh.vel_centroids.Vn + rng.normal(size=len(mesh.vel_centroids.Vn))
    gp.map_residuals(mesh, Ve, Vn, radius_km=50, topography=False, name="resid_index", show=False)
    assert pdf_ok(figdir / "WUS_resid_index.pdf")
    assert len(bars) == 1
    frame = bars[0]["frame"]
    assert frame[0].startswith("xa") and "+lSystematic misfit index" in frame[0]   # numeric 0 ... 1 ticks
    inside = {k["text"]: k for k in texts if k.get("text") in ("random", "systematic")}
    assert set(inside) == {"random", "systematic"} and all(k["angle"] == 90 for k in inside.values())


@needs_pygmt
def test_velocity_fit_map_has_no_colorbar(figdir, monkeypatch):
    import pygmt
    bars = []
    monkeypatch.setattr(pygmt.Figure, "colorbar", lambda self, **k: bars.append(k))
    mesh = make_tiny_mesh()
    gp.map_velocities(mesh, mesh.vel_centroids.Ve * 0.9, mesh.vel_centroids.Vn * 0.9, topography=False, show=False)
    assert bars == []
