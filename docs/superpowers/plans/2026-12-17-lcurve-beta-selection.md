# L-curve beta selection — implementation plan

Spec: docs/superpowers/specs/2026-12-17-lcurve-beta-selection-design.md
Execution: native, TDD per task, full suite after each task.

1. `Inversion(mesh, betas=None)` + `results.betas`; shared system helper; save_vtk and
   map_principal use results.betas. Tests: explicit betas == params.betas run; results.betas set;
   map_principal bowtie detection uses results.betas.
2. `lcurve.sweep` + `LCurve`. Tests: misfit increasing / model_norm decreasing in beta;
   chi2_N equals Inversion chi2; 0 < dof_eff < N and decreasing; chi2_dof = misfit/(N-dof_eff).
3. `lcurve.select_betas` + `choose_betas` + params flags. Tests on synthetic curves:
   interpolated bounds, n log-spaced, chi2_type switch, clip warning, errors at both ends,
   fixed mode returns params.betas and None.
4. `gmt_plots.map_lcurve`. Smoke test writes a PDF.
5. `california_test.ipynb`; execute with nbconvert in the BforStrain env; inspect figures.
