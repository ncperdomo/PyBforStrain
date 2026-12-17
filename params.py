### Choose ONE configuration: uncomment it and comment out the other

### Alpides configuration

# gps_file = 'data/GNSS_velocities_alpides.txt'
# creeping_file = []
# origin = [32.5, 35]
# lon_range = [-20,150]
# lat_range = [5, 60]
# nom_node_spacing = 400.

### West US configuration

gps_file = 'data/Zeng_vels_augmented_PA_JDF.txt'
creeping_file = 'data/creeping_faults.txt'  
origin = [-120,34] 
lon_range = [-127, -96]
lat_range = [26, 54]
nom_node_spacing = 100.

### Meshing parameters
# mesh decimation factor (speeds up runtime, useful for debugging large scenarios), set = 1 for no decimation
decimate = 1

# creeping patch length
patchL = 15.

#option to refine mesh in vicinity of GPS data
# 0 = no refinement, 1-4 provides some
refine_mesh = 0
refine = 1

nu = 0.25
Gshear = 1

betas = [35,40,45]
# Beta selection: False = use the fixed `betas` above; True = pick betas from an L-curve
# (see lcurve.py): sweep lcurve_points log-spaced betas over 10**lcurve_range and invert with
# n_betas log-spaced betas chosen by lcurve_rule:
#   'corner': around the L-curve corner (max curvature), corner/10**corner_width ... corner*10**corner_width
#   'chi2'  : between the betas where the reduced chi2 equals chi2_window
lcurve = False
lcurve_rule = 'corner'
lcurve_range = [-1, 2]      # log10(beta) sweep bounds
lcurve_points = 30
corner_width = 0.5          # decades of beta on each side of the corner
chi2_window = [1, 3]
# reduced chi2: 'N' = sum((d-Gm)/sig)^2 / N (as printed by Inversion); 'dof' = / (N - effective dof)
chi2_type = 'N'
n_betas = 5
# Compute uncertainties? 
uncertainty = False
# number of posterior realizations of strain rate for each beta value (fixed or L-curve)
num = 50
# how realizations are drawn (see bForStrain.Inversion):
#   'joint'      : sample body forces and map them through all Green's functions (consistent tensors)
#   'independent': legacy; sample Exx, Exy, Eyy, Ve, Vn separately, ignoring their cross-covariances
sampling = 'joint'
# body-force covariance: 'estimator' = A^-1 G^T G A^-1 (data-noise scatter of the damped estimate,
# as in the original code); 'posterior' = A^-1 (Bayesian posterior, damping as a Gaussian prior)
covariance = 'estimator'
# relative weight on fitting creep rate data (creeping faults)
Wcreep = 1
# optional two-step minimization of strain rates below threshold value
# set twostep = True or False
twostep = False
# relative weight (gamma) on minimizing strain rates below strain_threshold
# (micro-strain per year)
gamma = 400
# 
strain_threshold = 9e-3  # micro-strain per year
minimize_xbound = [-600, 1000]
minimize_ybound = [-800, 1000]