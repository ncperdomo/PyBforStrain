"""PyGMT maps for BforStrain meshes and inversion results.

Style follows the author's GMT figures: Mercator 11 cm, 8p fonts, vertical colorbars on
the right, a scale bar on a white box, PDFs at 300 dpi. bForStrain strain rates are in
micro-strain/yr; maps use nanostrain/yr by default. Colour convention: extension red,
shortening/contraction blue.
"""
import os
import tempfile

import numpy as np

import params
import tools
from tools import principal_axes  # noqa: F401  (re-exported for gmt_plots users)

try:
    import pygmt
except ImportError:  # the pure helpers below still work without PyGMT
    pygmt = None

STYLE = {
    "projection": "M11c",
    "frame": "af",
    "config": {"FONT_ANNOT_PRIMARY": "8p", "FONT_LABEL": "8p", "FONT_TITLE": "10p",
               "MAP_FRAME_PEN": "0.3p,black", "MAP_TICK_PEN": "0.3p,black"},
    "coast": {"shorelines": "0.4p,black", "area_thresh": 4000, "resolution": "h",
              "borders": "2/0.2p,darkgray,solid"},
    "water": "white",                 # velocity maps only; would hide offshore triangles
    "edge_pen": "0.05p,gray30",       # mesh edges when edges=True
    "seam_pen": None,                 # no outline (GMT ignores +z pen colours with per-segment -Z)
    "creep_pen": "0.6p,black",
    "mask_off": "lightgray",
    "data_vec": {"style": "v0.15c+e+n0.3/0.2", "fill": "blue", "pen": "1p,blue"},     # under the model
    "model_vec": {"style": "v0.15c+e+n0.3/0.2", "fill": "red", "pen": "0.6p,red"},
    "resid_vec": {"style": "v0.15c+e+n0.3/0.2", "fill": "black", "pen": "0.7p,black"},
    "resid_index_vec": {"style": "v0.15c+e+n0.3/0.2", "pen": "0.7p+c"},    # colour from the cpt
    "ref_vec": {"style": "v0.2c+e+n0.3/0.2", "fill": "black", "pen": "0.5p,black"},
    "ref_font": "7p,black",
    "topo_grid": "@earth_relief_01m",
    "topo_cpt": {"cmap": "geo", "series": [-5000, 5000, 100]},
    "topo_transparency": 70,
    "scalebar_box": "r2.8/1.2",       # white box (cm) behind the map scale
    "ext_pen": "1p,red",
    "short_pen": "1p,blue",
    "cross_halo": "2.5p,white",       # drawn under the crosses so they read on any background
    "bowtie": {"fill": "gray60", "pen": "0.2p,gray30", "transparency": 40},
    "panel_gap": 3.0,                 # cm between panels (room for the colorbar)
    "panel_font": "10p,Helvetica-Bold",
    "folder": "output_data/figures",
    "prefix": "WUS",
    "dpi": 300,
}

STRAIN_FACTOR = {"micro": 1.0, "nano": 1000.0}
STRAIN_LABEL = {"micro": "10@+-6@+/yr", "nano": "10@+-9@+/yr"}


def strain_label(unit="nano"):
    """Colorbar unit label for strain rates."""
    return STRAIN_LABEL[unit]


def to_strain_units(values, unit="nano", log=False, floor=1e-6):
    """Convert bForStrain strain rates (micro-strain/yr) to `unit`; optionally log10 with a floor."""
    v = np.asarray(values, dtype=float) * STRAIN_FACTOR[unit]
    if log:
        v = np.log10(np.maximum(v, floor))
    return v


def node_lonlat(mesh):
    """Mesh nodes as (lon, lat)."""
    return tools.local2llh(mesh.nodes[:, 0], mesh.nodes[:, 1])


def centroid_lonlat(mesh):
    """Triangle centroids as (lon, lat)."""
    return tools.local2llh(mesh.tri_centroids[:, 0], mesh.tri_centroids[:, 1])


def region_of(mesh, pad=0.02):
    """Lon/lat extent of the mesh, padded by a fraction of its size."""
    ll = node_lonlat(mesh)
    (lo0, la0), (lo1, la1) = ll.min(axis=0), ll.max(axis=0)
    dx, dy = (lo1 - lo0) * pad, (la1 - la0) * pad
    return [lo0 - dx, lo1 + dx, la0 - dy, la1 + dy]


def triangles_to_segments(mesh, values):
    """GMT multi-segment text: one closed lon/lat polygon per triangle with a -Z value.
    Triangles with non-finite values are skipped."""
    values = np.asarray(values, dtype=float)
    if values.shape != (mesh.tri.shape[0],):
        raise ValueError(f"expected {mesh.tri.shape[0]} values (one per triangle), got shape {values.shape}")
    ll = node_lonlat(mesh)
    lines = []
    for tri, v in zip(mesh.tri, values):
        if not np.isfinite(v):
            continue
        lines.append(f"> -Z{v:.10g}")
        lines.extend(f"{lon:.6f} {lat:.6f}" for lon, lat in ll[np.append(tri, tri[0])])
    return "\n".join(lines) + "\n"


def dominant_axis(e1, e2, az_short):
    """Azimuth of the principal axis with the larger |rate|: the shortening axis az_short where
    |e2| >= |e1|, else the extension axis (az_short + 90), in [0, 180)."""
    e1, e2, az_short = (np.asarray(a, dtype=float) for a in (e1, e2, az_short))
    return np.where(np.abs(e2) >= np.abs(e1), az_short, (az_short + 90.0) % 180.0)


def axis_spread(az, q=95, center=None):
    """Axial statistics of azimuths (degrees) along the last axis: the mean axis in [0, 180)
    from doubled angles, and half-angle = q-th percentile of |deviation| (max 90) from
    `center` if given (e.g. the axis actually drawn), else from that mean."""
    az = np.asarray(az, dtype=float)
    mean = np.asarray((np.degrees(np.angle(np.exp(2j * np.radians(az)).mean(axis=-1))) / 2) % 180.0)
    ref = mean if center is None else np.asarray(center, dtype=float)
    dev = np.abs((az - ref[..., None] + 90.0) % 180.0 - 90.0)
    return mean, np.minimum(np.percentile(dev, q, axis=-1), 90.0)


def thin_sites(mesh, spacing_deg=0.5):
    """One triangle per occupied lon/lat cell of size spacing_deg: the one whose centroid is
    closest to the cell centre. Returns sorted triangle indices."""
    c = centroid_lonlat(mesh)
    cells = np.floor(c / spacing_deg).astype(int)
    dist = np.hypot(*(c - (cells + 0.5) * spacing_deg).T)
    order = np.lexsort((dist, cells[:, 1], cells[:, 0]))
    _, first = np.unique(cells[order], axis=0, return_index=True)
    return np.sort(order[first])


# ----------------------------------------------------------------------------- drawing core

def _require_pygmt():
    if pygmt is None:
        raise ImportError("gmt_plots maps need PyGMT: conda install -c conda-forge pygmt")


def _style(style):
    s = dict(STYLE)
    s.update(style or {})
    return s


def _width_cm(s):
    return float(s["projection"][1:-1])


def _height_cm(region, s):
    """Height (cm) of a Mercator map of width _width_cm(s) over region."""
    y = lambda lat: np.log(np.tan(np.pi / 4 + np.radians(lat) / 2))
    return _width_cm(s) * (y(region[3]) - y(region[2])) / np.radians(region[1] - region[0])


def _frame(s, title):
    return [s["frame"], f"+t{title}"] if title else s["frame"]


def _plot_text(fig, text, **kwargs):
    """Plot GMT-format text data through a temporary file."""
    with tempfile.NamedTemporaryFile("w", suffix=".gmt", delete=False) as f:
        f.write(text)
    try:
        fig.plot(data=f.name, **kwargs)
    finally:
        os.remove(f.name)


def _plot_triangles(fig, mesh, values, edges, s):
    if np.isfinite(np.asarray(values, dtype=float)).any():
        _plot_text(fig, triangles_to_segments(mesh, values), cmap=True, close=True,
                   pen=s["edge_pen"] if edges else s["seam_pen"])


def _plot_creep(fig, mesh, s):
    seg = np.asarray(getattr(mesh, "SegEnds", []), dtype=float)
    if not getattr(mesh, "creeping", False) or seg.size == 0:
        return
    a = tools.local2llh(seg[:, 0], seg[:, 1])
    b = tools.local2llh(seg[:, 2], seg[:, 3])
    _plot_text(fig, "".join(f">\n{p[0]:.6f} {p[1]:.6f}\n{q[0]:.6f} {q[1]:.6f}\n" for p, q in zip(a, b)),
               pen=s["creep_pen"])


def _nice(x, steps=(1.0, 2.0, 2.5, 5.0)):
    """Largest 'nice' number (1, 2, 2.5 or 5 x 10^n) not above x."""
    exp = 10.0 ** np.floor(np.log10(x))
    return max(m * exp for m in steps if m * exp <= x)


def _scale_bar(fig, region, s):
    lon = region[0] + 0.16 * (region[1] - region[0])
    lat = region[2] + 0.07 * (region[3] - region[2])
    km = _nice(0.2 * (region[1] - region[0]) * 111.2 * np.cos(np.radians(lat)))
    fig.plot(x=[lon], y=[lat], style=s["scalebar_box"], fill="white", transparency=30)
    fig.basemap(map_scale=f"g{lon}/{lat}+w{km:g}k+f+lkm")


def _key_box(fig, region, s, width_cm, height_cm):
    """White box in the top-right corner of the map for a legend key.
    Returns its centre (lon, lat) and the degrees per cm in x and y."""
    dx = (region[1] - region[0]) / _width_cm(s)
    dy = (region[3] - region[2]) / _height_cm(region, s)
    lon = region[1] - (width_cm / 2 + 0.2) * dx
    lat = region[3] - (height_cm / 2 + 0.2) * dy
    fig.plot(x=[lon], y=[lat], style=f"r{width_cm:.2f}/{height_cm:.2f}", fill="white", transparency=30)
    return lon, lat, dx, dy


def save(fig, name, prefix=None, folder=None, dpi=None):
    """Write fig to <folder>/<prefix>_<name>.pdf and return the path."""
    folder = folder or STYLE["folder"]
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{prefix or STYLE['prefix']}_{name}.pdf")
    fig.savefig(path, dpi=dpi or STYLE["dpi"])
    return path


def _finish(fig, name, show):
    if name:
        save(fig, name)
    if show:
        fig.show()


def panels(fig, n, style=None):
    """Iterate over n side-by-side panels of fig, labelling them a), b), ... after drawing."""
    _require_pygmt()
    s = _style(style)
    for i in range(n):
        if i:
            fig.shift_origin(xshift=f"{_width_cm(s) + s['panel_gap']}c")
        yield i
        with pygmt.config(**s["config"]):
            fig.text(position="TL", text=f"{'abcdefghij'[i]})", font=s["panel_font"],
                     offset="0.15c/-0.15c", justify="TL", fill="white")


def _auto_series(values):
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return [0.0, 1.0]
    lo, hi = np.percentile(v, [2, 98])
    return [lo - 0.5, hi + 0.5] if lo == hi else [float(lo), float(hi)]


def _draw_field(fig, mesh, values, region, s, edges, creep, title, colorbar):
    with pygmt.config(**s["config"]):
        fig.basemap(region=region, projection=s["projection"], frame=_frame(s, title))
        _plot_triangles(fig, mesh, values, edges, s)
        fig.coast(**s["coast"])
        if creep:
            _plot_creep(fig, mesh, s)
        _scale_bar(fig, region, s)
        fig.colorbar(**colorbar)


def log_series(values, q=(2, 98)):
    """[lo, hi] colour range (data units): percentiles q of the positive finite values,
    rounded out to whole decades so the colorbar is annotated 10^a ... 10^b."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v) & (v > 0)]
    if v.size == 0:
        return [1.0, 10.0]
    lo, hi = np.floor(np.log10(np.percentile(v, q[0]))), np.ceil(np.log10(np.percentile(v, q[1])))
    return [float(10 ** lo), float(10 ** max(hi, lo + 1))]


def map_field(mesh, values, fig=None, cmap="turbo", series=None, reverse=False, label="", unit="",
              log=False, title=None, edges=False, creep=True, region=None, name=None, show=True, style=None):
    """Fill each mesh triangle with its value (non-finite values left empty).
    log=True: logarithmic colour scale annotated 10^n; series is then [lo, hi] in data units
    (default log_series) and values <= 0 take the lowest colour."""
    _require_pygmt()
    s = _style(style)
    own = fig is None
    fig = pygmt.Figure() if own else fig
    region = region or region_of(mesh)
    length = 0.8 * _height_cm(region, s)
    position = f"JMR+o0.5c/0c+w{length:.2f}c+v+e"
    if log:
        lo, hi = series or log_series(values)
        values = np.where(np.asarray(values, dtype=float) > 0, values, lo)
        pygmt.makecpt(cmap=cmap, series=[np.log10(lo), np.log10(hi)], reverse=reverse, background="o", log=True)
        frame = [f"xa1pf3+l{label}" if label else "xa1pf3"] + ([f"y+l{unit}"] if unit else [])
        colorbar = dict(frame=frame, position=position, log=True)
    else:
        pygmt.makecpt(cmap=cmap, series=series or _auto_series(values), reverse=reverse, background="o")
        frame = [f"xaf+l{label}" if label else "xaf"] + ([f"y+l{unit}"] if unit else [])
        colorbar = dict(frame=frame, position=position)
    _draw_field(fig, mesh, values, region, s, edges, creep, title, colorbar)
    if own:
        _finish(fig, name, show)
    return fig


def map_mask(mesh, mask, fig=None, color="firebrick", labels=("not significant", "significant"),
             title=None, creep=True, region=None, name=None, show=True, style=None):
    """Two-class map of a boolean (or 0/1) per-triangle mask; NaN cells are left empty."""
    _require_pygmt()
    s = _style(style)
    own = fig is None
    fig = pygmt.Figure() if own else fig
    region = region or region_of(mesh)
    pygmt.makecpt(cmap=f"{s['mask_off']},{color}", series=[0, 1, 1], color_model="+c" + ",".join(labels))
    _draw_field(fig, mesh, np.asarray(mask, dtype=float), region, s, False, creep, title,
                dict(position="JMR+o0.5c/0c+w3c+v", equalsize=0.3))
    if own:
        _finish(fig, name, show)
    return fig


# ----------------------------------------------------------------------------- velocities

def _vectors(lonlat, Ve, Vn, scale):
    """Rows (lon, lat, direction counter-clockwise from east, length in cm) for GMT 'v' vectors."""
    return np.column_stack((lonlat[:, 0], lonlat[:, 1],
                            np.degrees(np.arctan2(Vn, Ve)), np.hypot(Ve, Vn) * scale))


def velocity_scale(mesh, length_cm=0.6):
    """cm per mm/yr such that the median observed speed is length_cm long."""
    return length_cm / np.nanmedian(mesh.vel_centroids.mag()[mesh.ind])


def _velocity_defaults(mesh, scale, ref):
    """(scale, ref) for velocities: median speed 0.6 cm long, reference the nice value below it."""
    return scale or velocity_scale(mesh), ref or _nice(np.nanmedian(mesh.vel_centroids.mag()[mesh.ind]))


def _residual_defaults(mesh, Ve, Vn, scale, ref, length_cm=0.6):
    """(scale, ref) for residuals, independent of the velocity scale: the 95th-percentile
    residual is length_cm long, reference the nice value below it."""
    r = np.hypot(mesh.vel_centroids.Ve - np.asarray(Ve), mesh.vel_centroids.Vn - np.asarray(Vn))[mesh.ind]
    p95 = np.nanpercentile(r, 95)
    return scale or length_cm / p95, ref or _nice(p95)


def _velocity_base(fig, region, s, title, topography):
    fig.basemap(region=region, projection=s["projection"], frame=_frame(s, title))
    if topography:
        pygmt.makecpt(**s["topo_cpt"])
        fig.grdimage(grid=s["topo_grid"], region=region, cmap=True, shading=True,
                     transparency=s["topo_transparency"])
    fig.coast(water=s["water"], **s["coast"])


def _reference_arrows(fig, region, scale, ref, s, legend=()):
    """East and north reference arrows of `ref` mm/yr with a label, on a white box (top right).
    legend: (label, vector-style key) rows drawn above the arrows, one short arrow each."""
    length = ref * scale
    row, arrow = 0.4, 0.6                       # cm per legend row, legend arrow length
    h = length + 1.0 + row * len(legend)
    width = max(length + 0.8, 2.2, *(arrow + 0.5 + 0.13 * len(label) for label, _ in legend))
    lon, lat, dx, dy = _key_box(fig, region, s, width, h)
    for i, (label, key) in enumerate(legend):
        y = lat + (h / 2 - 0.3 - i * row) * dy
        x = lon - (width / 2 - 0.2) * dx
        fig.plot(data=[[x, y, 0.0, arrow]], **s[key])
        fig.text(x=x + (arrow + 0.15) * dx, y=y, text=label, font=s["ref_font"], justify="ML")
    x0, y0 = lon - length / 2 * dx, lat + (0.6 - h / 2) * dy
    fig.plot(data=[[x0, y0, 0.0, length], [x0, y0, 90.0, length]], **s["ref_vec"])
    fig.text(x=lon, y=lat + (0.3 - h / 2) * dy, text=f"{ref:g} mm/yr", font=s["ref_font"], justify="MC")


def _velocity_map(mesh, layers, fig, scale, ref, title, topography, creep, region, name, show, style,
                  colour=None):
    """Shared body: layers is a list of (Ve, Vn, vector-style key, legend label) drawn in order;
    scale (cm per mm/yr) and ref (mm/yr) are set by the caller. colour = (per-triangle values,
    cmap, colorbar kwargs) colours the last layer through a [0, 1] cpt and adds the colorbar."""
    _require_pygmt()
    s = _style(style)
    own = fig is None
    fig = pygmt.Figure() if own else fig
    region = region or region_of(mesh)
    ll = centroid_lonlat(mesh)[mesh.ind]
    with pygmt.config(**s["config"]):
        _velocity_base(fig, region, s, title, topography)
        if creep:
            _plot_creep(fig, mesh, s)
        for i, (Ve, Vn, key, _) in enumerate(layers):
            rows = _vectors(ll, np.asarray(Ve)[mesh.ind], np.asarray(Vn)[mesh.ind], scale)
            if colour is not None and i == len(layers) - 1:
                values, cmap, bar = colour
                pygmt.makecpt(cmap=cmap, series=[0, 1])
                rows = np.column_stack((rows[:, :2], np.asarray(values, dtype=float)[mesh.ind], rows[:, 2:]))
                fig.plot(data=rows, cmap=True, **s["resid_index_vec"])
            else:
                fig.plot(data=rows, **s[key])
        _scale_bar(fig, region, s)
        _reference_arrows(fig, region, scale, ref, s, [(label, key) for _, _, key, label in layers])
        if colour is not None:
            length, width = 0.8 * _height_cm(region, s), 0.5
            fig.colorbar(position=f"JMR+o0.5c/0c+w{length:.2f}c/{width}c+v", **colour[2])
            # end labels written inside the bar, rotated along it
            x = 0.5 + width / 2
            for label, just, y in (("random", "ML", -length / 2 + 0.15), ("systematic", "MR", length / 2 - 0.15)):
                fig.text(position="MR", text=label, angle=90, justify=just, offset=f"{x}c/{y:.2f}c",
                         font="7p,Helvetica,white", no_clip=True)
    if own:
        _finish(fig, name, show)
    return fig


def map_velocities(mesh, Ve=None, Vn=None, fig=None, scale=None, ref=None, title=None, topography=True,
                   creep=True, region=None, name=None, show=True, style=None):
    """Observed centroid velocities (gray) on shaded topography; model velocities (red) if Ve/Vn given."""
    layers = [(mesh.vel_centroids.Ve, mesh.vel_centroids.Vn, "data_vec", "Observed")]
    if Ve is not None:
        layers.append((Ve, Vn, "model_vec", "Model"))
    scale, ref = _velocity_defaults(mesh, scale, ref)
    return _velocity_map(mesh, layers, fig, scale, ref, title, topography, creep, region, name, show, style)


def map_residuals(mesh, Ve, Vn, fig=None, scale=None, ref=None, title=None, topography=True,
                  creep=True, region=None, name=None, show=True, style=None, radius_km=50.0,
                  cmap="turbo", misfit_index=True):
    """Residual velocities: observed centroid velocities minus the model (Ve, Vn), on their own
    scale (default: 95th-percentile residual 0.6 cm long), not the velocity scale.
    misfit_index=True colours the vectors by the systematic misfit index (tools.systematic_misfit_index,
    Johnson et al., 2024) over neighbours within radius_km: 0 random, 1 systematic (cmap, default
    turbo); cells without neighbours are gray."""
    layers = [(mesh.vel_centroids.Ve - np.asarray(Ve), mesh.vel_centroids.Vn - np.asarray(Vn), "resid_vec",
               "Residual (observed - model)")]
    scale, ref = _residual_defaults(mesh, Ve, Vn, scale, ref)
    colour = None
    if misfit_index:
        Re, Rn = layers[0][0], layers[0][1]
        index = np.full(len(Re), np.nan)
        index[mesh.ind] = tools.systematic_misfit_index(mesh.tri_centroids[mesh.ind], np.asarray(Re)[mesh.ind],
                                                        np.asarray(Rn)[mesh.ind], radius_km)
        bar = dict(frame=["xa0.2f0.1+lSystematic misfit index"])
        colour = (index, cmap, bar)
    return _velocity_map(mesh, layers, fig, scale, ref, title, topography, creep, region, name, show, style,
                         colour)


# ----------------------------------------------------------------------------- principal directions

def _plot_bowties(fig, lonlat, az, half, size, s):
    """Two opposite geographic wedges per site, centred on the axis az with half-angle half."""
    rows = [[lon, lat, c - h, c + h]
            for (lon, lat), a, h in zip(lonlat, az, half) for c in (a, a + 180.0)]
    fig.plot(data=np.array(rows), style=f"W{size}c", **s["bowtie"])


def _plot_crosses(fig, lonlat, e1, e2, az, scale, s):
    """Principal-rate crosses: positive (extension) arms red, negative (shortening) arms blue,
    drawn over a white halo so they read on any background."""
    layers = [(np.column_stack((lonlat, np.where(sign * e1 > 0, e1, 0.0),
                                np.where(sign * e2 > 0, e2, 0.0), az)), pen)
              for sign, pen in ((1.0, s["ext_pen"]), (-1.0, s["short_pen"]))]
    for data, _ in layers:
        fig.velo(data=data, spec=f"x{scale:.6g}c", pen=s["cross_halo"])
    for data, pen in layers:
        fig.velo(data=data, spec=f"x{scale:.6g}c", pen=pen)


def _reference_cross(fig, region, ref, scale, unit, s):
    """Reference cross of `ref` strain rate with a label, on a white box (top right)."""
    arm = ref * scale
    h = 2 * arm + 1.0
    lon, lat, dx, dy = _key_box(fig, region, s, max(2 * arm + 0.6, 2.8), h)
    _plot_crosses(fig, np.array([[lon, lat + 0.25 * dy]]), np.array([ref]), np.array([-ref]),
                  np.array([0.0]), scale, s)
    fig.text(x=lon, y=lat + (0.3 - h / 2) * dy, text=f"{ref:g} {unit}strain/yr", font=s["ref_font"], justify="MC")


def auto_spacing(region, s, bowtie_size):
    """Site spacing (degrees) that puts crosses about one bowtie apart on the map."""
    return 1.2 * bowtie_size * (region[1] - region[0]) / _width_cm(s)


def map_principal(mesh, results, spacing_deg=None, fig=None, unit="nano", cross_scale=None, ref=None,
                  bowtie_size=0.8, q=95, bowties=None, dil_limit=None, title=None, creep=True, region=None,
                  name=None, show=True, style=None):
    """Principal strain-rate crosses (extension red, shortening blue) over the dilatation map,
    each on a gray bowtie along the dominant principal axis (larger |rate|) showing the q %
    spread of the principal directions across realizations.
    spacing_deg defaults to about one bowtie between sites (auto_spacing). bowties defaults to
    True when results hold realizations (more rows than betas used), i.e. the inversion ran
    with params.uncertainty = True; otherwise only crosses are drawn.
    dil_limit sets the dilatation colour range to [-dil_limit, dil_limit] (strain units of unit);
    default the 98th percentile of |mean dilatation|."""
    _require_pygmt()
    s = _style(style)
    own = fig is None
    fig = pygmt.Figure() if own else fig
    region = region or region_of(mesh)
    spacing_deg = spacing_deg or auto_spacing(region, s, bowtie_size)
    if bowties is None:
        bowties = np.shape(results.Exx)[0] > len(getattr(results, "betas", params.betas))

    dil = to_strain_units(np.mean(results.dilatation, axis=0), unit)
    lim = dil_limit or float(np.nanpercentile(np.abs(dil), 98)) or 1.0
    map_field(mesh, dil, fig=fig, cmap="polar", series=[-lim, lim], label="Dilatation rate",
              unit=strain_label(unit), title=title, creep=creep, region=region, style=style)

    sites = thin_sites(mesh, spacing_deg)
    ll = centroid_lonlat(mesh)[sites]
    mean_tensor = [to_strain_units(np.mean(getattr(results, k), axis=0)[sites], unit) for k in ("Exx", "Exy", "Eyy")]
    e1, e2, az = principal_axes(*mean_tensor)
    big = np.nanpercentile(np.abs(np.r_[e1, e2]), 95)
    cross_scale = cross_scale or 0.4 / big
    ref = ref or _nice(big)

    with pygmt.config(**s["config"]):
        if bowties:
            # bowtie on the dominant axis; the other axis is perpendicular, so its spread is the same
            az_r = principal_axes(results.Exx[:, sites], results.Exy[:, sites], results.Eyy[:, sites])[2]
            _, half = axis_spread(az_r.T, q, center=az)    # spread around the axis actually drawn
            _plot_bowties(fig, ll, dominant_axis(e1, e2, az), half, bowtie_size, s)
        else:
            print("map_principal: results have no realizations (one row per beta; run the inversion "
                  "with params.uncertainty = True); drawing crosses without bowties.")
        _plot_crosses(fig, ll, e1, e2, az, cross_scale, s)
        _reference_cross(fig, region, ref, cross_scale, unit, s)
    if own:
        _finish(fig, name, show)
    return fig


# ----------------------------------------------------------------------------- L-curve

def lcurve_points_at(lc, betas):
    """(misfit, model_norm) of the L-curve at betas, interpolated in log-log-beta."""
    lb, b = np.log10(lc.betas), np.log10(np.asarray(betas, dtype=float))
    return (10 ** np.interp(b, lb, np.log10(lc.misfit)), 10 ** np.interp(b, lb, np.log10(lc.model_norm)))


def lcurve_projection(width, log=False, height=8):
    """Cartesian projection for the L-curve panel: linear, or log-log with log=True."""
    return f"X{width}cl/{height}cl" if log else f"X{width}c/{height}c"


def _log_region(x, y, pad=1.6):
    return [float(np.min(x) / pad), float(np.max(x) * pad), float(np.min(y) / pad), float(np.max(y) * pad)]


def _lin_region(x, y, pad=0.05, right=0.15):
    dx, dy = np.max(x) - min(0, np.min(x)), np.max(y) - min(0, np.min(y))
    return [0.0, float(np.max(x) + right * dx), float(-pad * dy), float(np.max(y) + pad * dy)]


def map_lcurve(lc, betas, window=None, chi2_type=None, corner=None, rule=None, log=False, chi2_panel=False,
               fig=None, name=None, show=True, style=None):
    """The L-curve, body-force norm squared against residual norm squared (linear axes, or
    log-log with log=True); with chi2_panel=True, a second panel b) shows the reduced chi2
    against beta. Sweep points are
    coloured by beta; those within the selected beta range have a black outline, and the betas
    used for the inversion are black stars (labelled with their value in panel a). corner (a beta) is marked
    with a red ring; the chi2 window is shaded in b) when rule (default params.lcurve_rule) is 'chi2'."""
    _require_pygmt()
    s = _style(style)
    window = sorted(params.chi2_window if window is None else window)
    chi2_type = chi2_type or params.chi2_type
    rule = rule or getattr(params, "lcurve_rule", "corner")
    chi2 = lc.chi2(chi2_type)
    betas = np.asarray(betas, dtype=float)
    inside = (lc.betas >= betas.min() * (1 - 1e-9)) & (lc.betas <= betas.max() * (1 + 1e-9))
    logb = np.log10(lc.betas)
    width = _width_cm(s)
    own = fig is None
    fig = pygmt.Figure() if own else fig
    labels = [f"@~b@~ = {b:.3g}" for b in betas]
    chi2_label = "@~c@~@+2@+/N" if chi2_type == "N" else "@~c@~@+2@+/(N - dof@-eff@-)"
    lo, hi = float(logb.min()), float(logb.max())
    pygmt.makecpt(cmap="turbo", series=[lo, hi if hi > lo else lo + 1])
    axis = "a1pf3" if log else "af"

    n = 2 if chi2_panel else 1
    for i in (panels(fig, 2, style) if chi2_panel else range(1)):
        with pygmt.config(**s["config"]):
            if i == 0:
                x, y = lc.misfit, lc.model_norm
                bx, by = lcurve_points_at(lc, betas)
                if log:
                    region = _log_region(x, y)
                    region[1] *= 2.5             # room for the beta labels right of the stars
                else:
                    region = _lin_region(x, y)
                fig.basemap(region=region, projection=lcurve_projection(width, log),
                            frame=["WSne", f"x{axis}+lResidual norm squared ||(d - Gm)/@~s@~||@+2@+",
                                   f"y{axis}+lBody-force norm squared ||m||@+2@+"])
            else:
                x, y = lc.betas, chi2
                bx = betas
                by = np.interp(np.log10(betas), logb, chi2)
                region = _log_region(x, [1.0], pad=1.6)
                region[2:] = [0.0, float(max(np.max(y), window[1]) * 1.1)]
                fig.basemap(region=region, projection=f"X{width}cl/8c",
                            frame=["WSne", "xa1pf3+l@~b@~", f"yaf+lReduced {chi2_label}"])
                if rule == "chi2":
                    fig.plot(x=[region[0], region[1], region[1], region[0]],
                             y=[window[0], window[0], window[1], window[1]], fill="gray85", close=True)
            fig.plot(x=x, y=y, pen="0.6p,gray50")
            for sel, pen in ((~inside, "0.3p,gray30"), (inside, "0.9p,black")):
                if sel.any():
                    fig.plot(x=x[sel], y=y[sel], style="c0.16c", fill=logb[sel], cmap=True, pen=pen)
            if corner is not None:
                cx, cy = (lcurve_points_at(lc, [corner]) if i == 0 else
                          ([corner], np.interp([np.log10(corner)], logb, chi2)))
                fig.plot(x=cx, y=cy, style="c0.42c", pen="1.2p,red")
                fig.text(x=cx, y=cy, text="corner", font="7p,red", justify="RM" if i == 0 else "RB",
                         offset="-0.3c/0c" if i == 0 else "-0.2c/0.2c")
            fig.plot(x=bx, y=by, style="a0.32c", fill="black", pen="0.3p,white")
            if i == 1:                       # stars are labelled in panel a only
                pass
            elif not log:                    # stars crowd the flat leg: labels at 45 degrees
                fig.text(x=bx, y=by, text=labels, font="7p,black", justify="LM", angle=45,
                         offset="0.15c/0.2c")
            else:
                fig.text(x=bx, y=by, text=labels, font="7p,black", justify="LM", offset="0.25c/0.15c")
            if i == n - 1:
                fig.colorbar(position="JMR+o0.5c/0c+w6.4c+v", frame=["xa0.5f0.1+llog@-10@- @~b@~"])
    if own:
        _finish(fig, name, show)
    return fig
