# BforStrain
These codes compute strain rates on a trianglular 2D mesh using a geodetic velocity field. The method is based on the paper by K. Johnson (2024) available at https://doi.org/10.1029/2023JB027472 . Body-forces in a thin elastic plate are used to compute a velocity and strain rate field computed at the centroids of the triangles in the mesh.  The inversion solves for the distribution of body forces (at the triangle nodes) that best-fits the geodetic velocity field.  You can specify a range of smoothing values (called beta) that minimize the magnitude of the body forces. There is also an optional second step that further minimizes strain rates below a specified threshold.

Parameters can be specified in params.py. The data used in Johnson (2024) from Zeng (2022) https://doi.org/10.1785/0220220180 is currently loaded, along with creeping fault traces from the 2023 US National Seismic Hazard Model. 

To run the demo code, use the code below to download the repository and initialize a new environment

```
git clone https://github.com/jhdorsett/BforStrain
cd BforStrain
conda env create -f environment.yml
conda activate BforStrain
```

Then the code can be executed with the data provided using ``run.ipynb``.

``california_test.ipynb`` runs the same analysis on a southern/central California sub-domain (lon -123 to -115, lat 32 to 38, 50 km node spacing) and demonstrates choosing beta from an L-curve.

### Choosing beta

* **Fixed betas** (``params.lcurve = False``, default): the inversion uses the list ``params.betas``.
* **L-curve** (``params.lcurve = True``): ``lcurve.choose_betas(mesh)`` sweeps ``lcurve_points`` log-spaced betas over ``10**lcurve_range`` (default 0.1 to 100) and returns ``n_betas`` log-spaced betas chosen by ``lcurve_rule``:
  * ``'corner'`` (default): betas from corner*10^lo to corner*10^hi, (lo, hi) = ``corner_range`` in decades (default [-0.25, 1], leaning towards smoother models; lo <= hi; the corner is one of the betas when lo <= 0 <= hi, and lo > 0, e.g. [0.5, 1.5], keeps only smoother models), around the L-curve corner, the point of maximum curvature of the linear curve (body-force norm squared against residual norm squared) with both axes normalized to [0, 1].
  * ``'chi2'``: the interval where the reduced chi2 lies in ``chi2_window`` (default 1 to 3). ``chi2_type = 'N'`` uses sum((d - Gm)/sigma)^2 / N, as printed by the inversion; ``'dof'`` divides by N minus the effective number of parameters (trace of the hat matrix).

  ``gmt_plots.map_lcurve`` plots the L-curve (linear axes, or ``log=True``), marking the corner and the selected betas; ``chi2_panel=True`` adds a panel with the reduced chi2 against beta.

Either way, pass the betas to ``bFS.Inversion(mesh, betas)``. With ``params.uncertainty = True``, ``params.num`` whole body-force models are drawn for each beta, m = m_hat + dm with dm ~ N(0, Cov_m), and each is mapped through all Green's functions, so the strain-rate tensor and velocities of a realization are consistent. ``params.covariance`` sets Cov_m: ``'estimator'`` (default) is A^-1 G^T G A^-1, the scatter of the damped solution due to data noise, as in the original method; ``'posterior'`` is A^-1, the Bayesian posterior covariance with the damping treated as a Gaussian prior, which is larger where the data resolve the body forces poorly. A is the normal-equation matrix. The realizations of all betas are pooled.

Conceptual project structure:
```
BforStrain
   | bForStrain.py
   |   |-- Mesh
   |   |   |-- create_gps_obs
   |   |   |-- create_creeping_segs
   |   |   |-- create_creeping_segs
   |   |   |-- crop
   |   |   |-- save
   |   |   |-- plotting_functions
   |   |   |-- coordinate_transforms
   |   |-- Inversion
   |   |   |-- bodyforce_greens_functions
   |   |   |-- creeping_greens_functions
   |   |   |-- prepare_inversion
   |   |   |-- invert
   |   |   |-- generate_uncertainty
   |   |   |-- post_process_results
   | disloc3d.py
   |   |-- dc3d
   |   |-- dc3d_wrapper
   | mesh2d.py
   |   |-- smooth2d
   |   |-- helper_functions
   | tools.py
   |   |-- helper_functions
   | data/
   |   |-- geodetic veolcities
   |   |-- creeping faults
   |   |-- coastline data (plotting)
```
