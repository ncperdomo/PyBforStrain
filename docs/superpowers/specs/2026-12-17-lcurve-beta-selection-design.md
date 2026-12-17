# L-curve beta selection and California example — design

Approved in chat on 2026-12-17.

## Goal
Let the user choose between (a) the fixed `params.betas` list (current behaviour) and (b) betas
picked from an L-curve: sweep log-spaced betas, keep the interval whose reduced chi2 lies in a
window (default 1–3), and run the inversion with posterior sampling at `n_betas` log-spaced betas
inside that interval. Demonstrate it in a fast `california_test.ipynb`.

## Decisions
- Reduced chi2: both definitions, selectable with `params.chi2_type`:
  `'N'` = sum((d - Gm)/sig)^2 / N (what BforStrain prints, default) and
  `'dof'` = same sum / (N - tr(H)), H = Gw A^-1 Gw^T the hat matrix.
- Posterior sampling: keep the existing exact Gaussian draws, N(m_hat, Cov), `params.num` per beta.
  This is the exact posterior of the linear-Gaussian model (no MCMC needed); realizations of all
  betas are pooled as before.
- Default sweep: log10(beta) from -1 to 2 (`lcurve_range = [-1, 2]`), 30 points.

## Parameters (params.py)
lcurve = False; lcurve_range = [-1, 2]; lcurve_points = 30; chi2_window = [1, 3];
chi2_type = 'N'; n_betas = 5. `uncertainty` and `num` unchanged.

## Components
- `bForStrain`: per-beta system assembly factored into a shared helper;
  `Inversion(mesh, betas=None)` (default `params.betas`); `results.betas` records the betas used,
  and `save_vtk` / `gmt_plots.map_principal` use it instead of `params.betas`.
  The fixed-beta path is numerically unchanged.
- `lcurve.py` (no PyGMT):
  - `sweep(mesh, betas)` -> `LCurve` (betas, misfit = ||W(d-Gm)||^2, model_norm = ||L m||^2
    over body forces, chi2_N, chi2_dof, dof_eff, N). First inversion step only.
  - `select_betas(lc, window, chi2_type, n)` -> n log-spaced betas between the bounds found by
    interpolating chi2 in log10(beta). Window partly outside the sweep: clip + warning. Entirely
    outside: ValueError saying which end of `lcurve_range` to extend.
  - `choose_betas(mesh)` -> (betas, lc); lc is None when `params.lcurve` is False.
- `gmt_plots.map_lcurve(lc, betas, window, chi2_type)`: panel a) L-curve (log-log misfit vs model
  norm), in-window points highlighted, chosen betas labelled; panel b) chi2 vs beta (log x) with the
  window shaded and chosen betas marked.
- `california_test.ipynb`: params overridden in the first cell (lon -123..-115, lat 32..38,
  50 km spacing, lcurve on, uncertainty on), prefix "CA"; mesh, L-curve, inversion, all run.ipynb maps.

## Testing
Unit tests on the tiny synthetic mesh and synthetic L-curves (monotonic norms, chi2_N equals
Inversion's chi2, 0 < dof_eff < N, interpolation/clipping/errors, fixed mode returns params.betas,
explicit betas match params.betas, map_lcurve smoke test); notebook executed end to end.
