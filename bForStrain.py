import numpy as np
import tools
import params
import scipy
import pickle
import pyvista as pv
import matplotlib.path as MPLpoly
import matplotlib.tri as tri
from matplotlib.colors import LogNorm, Normalize

import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from datetime import datetime
from types import SimpleNamespace
import time

class bounding_box:

    def __init__(self,range=None):
        # by default, will create bounding box in local CRS using
        # the lon/lat ranges specified in input file
        # specify range as range[:,0]=minx,maxx
        #                  range[:,1]=miny,maxy
        if range is None or range is False:
            [self.minx, self.miny] = tools.llh2local(params.lon_range[0],params.lat_range[0])
            [self.maxx, self.maxy] = tools.llh2local(params.lon_range[1],params.lat_range[1])
            
        else:
            range = np.asarray(range, dtype=float)
            [self.minx, self.miny] = range[0,:]
            [self.maxx, self.maxy] = range[1,:]

        if (self.maxx < self.minx) | (self.maxy < self.miny):
            print("Warning: Check coordinate ranges for mesh domain in params.py file.")
            print("Attempting to fix.")
            if self.maxx < self.minx: self.maxx, self.minx = self.minx, self.maxx
            if self.maxy < self.miny: self.maxy, self.miny = self.miny, self.maxy

        self.nx=round((self.maxx-self.minx)/params.nom_node_spacing)+1
        self.ny=round((self.maxy-self.miny)/params.nom_node_spacing)+1

    def make_grid(self):
        X,Y=np.meshgrid(np.linspace(self.minx,self.maxx,self.nx),np.linspace(self.miny,self.maxy,self.ny))
        nodes = np.column_stack((X.ravel(), Y.ravel()))
        return(nodes)
    
    def crop(self,vals,index=False):
        within_bounds = (
            (vals[:, 0] > self.minx) & 
            (vals[:, 0] < self.maxx) & 
            (vals[:, 1] > self.miny) & 
            (vals[:, 1] < self.maxy)
        )
        subset = vals[within_bounds]
        if index:
            return(subset,within_bounds)
        else:
            return(subset)
                
class Velocity:
    def __init__(self, Ve,Vn,Sige,Sign):
        self.Ve = Ve
        self.Vn = Vn
        self.Sige = Sige
        self.Sign = Sign

    def mag(self):
        return(np.sqrt(self.Ve**2+self.Vn**2))
    
# since pickle files just return objects, these are the same function

def load(filename):
    if filename[-4:] != (".pkl"):
        print("Mesh must be a .pkl file. Use Mesh.save_mesh, not Mesh.save_mesh_vtk.")

    with open(filename,'rb') as pkl_file:
        return(pickle.load(pkl_file))

class Mesh:
    def __init__(self,file):

        data = np.loadtxt(file,delimiter=',')
        data = data[::params.decimate,:]
        self.lon = data[:,0]
        self.lat = data[:,1]

        ind = self.lon > 180 
        if sum(ind) > 0:
            self.lon[ind] = self.lon[ind]-360
            print("Longitude data appears to span 0-360, applying correction.")

        self.xy_gps = tools.llh2local(self.lon,self.lat)
        self.xy_gps = self.xy_gps
        
        self.vel = Velocity(data[:, 2],data[:, 3],data[:, 4],data[:, 5])
        # set minimum velocity sigma
        self.vel.Sige[self.vel.Sige < 0.5] = 0.5
        self.vel.Sign[self.vel.Sign < 0.5] = 0.5

        if bool(params.creeping_file):
            self.creeping = True
            self.creeping_faults = np.loadtxt(params.creeping_file,delimiter=',')
        else:
            self.creeping = False

        print("Building mesh from coordinates and extent given in params.py")
        self.bounds = bounding_box()

    def construct(self):
        tools.build_mesh(self)

        if self.creeping:
            self.getPM()


    def assign_centroids(self):
        
        elts=self.nodes[self.tri]
        self.tri_centroids = np.mean(elts, axis=1)

        # assign each station to exactly one triangle (stations on edges/vertices included);
        # stations outside the mesh get -1 and are not used
        triang = tri.Triangulation(self.nodes[:, 0], self.nodes[:, 1], self.tri)
        data_tri = triang.get_trifinder()(self.xy_gps[:, 0], self.xy_gps[:, 1])
        n_out = np.sum(data_tri < 0)
        if n_out > 0:
            print(f"Warning: {n_out} stations fall outside the mesh and are ignored.")

        num_data_tri = np.full(self.tri.shape[0], np.nan)
        Ve_centroids = np.full(self.tri.shape[0], np.nan)
        Vn_centroids = np.full(self.tri.shape[0], np.nan)
        Sige_centroids = np.full(self.tri.shape[0], np.nan)
        Sign_centroids = np.full(self.tri.shape[0], np.nan)

        for k in range(self.tri.shape[0]):
            ind = (data_tri == k )  
            num_data_tri[k] = sum(ind)
            if np.sum(ind) > 0:
                W_sige = 1.0 / self.vel.Sige[ind]
                W_sign = 1.0 / self.vel.Sign[ind]
                
                Ve_centroids[k] = np.sum(W_sige * self.vel.Ve[ind]) / np.sum(W_sige)
                Vn_centroids[k] = np.sum(W_sign * self.vel.Vn[ind]) / np.sum(W_sign)

                Sige_centroids[k] = np.sqrt(np.sum(self.vel.Sige[ind]**2))
                Sign_centroids[k] = np.sqrt(np.sum(self.vel.Sign[ind]**2))

        self.num_data_tri = num_data_tri
        self.vel_centroids = Velocity(Ve_centroids,Vn_centroids,Sige_centroids,Sign_centroids)
        self.ind = np.squeeze(~np.isnan(Ve_centroids))        

    def getPM(self):
        # Calculate lengths and angles
        delta_x = self.PatchEnds[:, 2] - self.PatchEnds[:, 0]
        delta_y = self.PatchEnds[:, 3] - self.PatchEnds[:, 1]
        lengths = np.sqrt(delta_x**2 + delta_y**2)
        angles = np.arctan2(delta_y, delta_x)
        strike = 90 - angles * 180 / np.pi

        # Calculate centers
        center_x = (self.PatchEnds[:, 0] + self.PatchEnds[:, 2]) / 2
        center_y = (self.PatchEnds[:, 1] + self.PatchEnds[:, 3]) / 2

        # Create pm array
        self.pm = np.stack((
            lengths,
            np.full(lengths.shape, 1e6),
            np.full(lengths.shape, 1e6),
            np.full(lengths.shape, 90),
            strike,
            center_x,
            center_y
        ), axis=-1)

    def plot_vels(self, Ve=None, Vn=None, colormap='viridis',plot_centroid=False,residuals=False):

        if type(Ve) != type(Vn):
            print("Make sure to input east and north components of velocity vector as separate arguments")
            return
        
        # Scale calculation
        scale = 0.2 / (np.max(np.sqrt(self.vel_centroids.Ve[self.ind]**2 + self.vel_centroids.Vn[self.ind]**2)) /
                    (np.max(self.tri_centroids[self.ind, 0]) - np.min(self.tri_centroids[self.ind, 0])))
        
        triang = tri.Triangulation(self.nodes[:, 0], self.nodes[:, 1], self.tri)
        if residuals:
            fig, axes = plt.subplots(1, 2, figsize=(14, 7))
        else:
            fig, axes = plt.subplots(1, 1, figsize=(7, 7))
            axes=[axes]

        if plot_centroid:
            Vmag = np.sqrt(self.vel_centroids.Ve**2+self.vel_centroids.Vn**2)
            # Create the figure and subplots
            tripcolor = axes[0].tripcolor(triang, Vmag, cmap=colormap, edgecolors='k')
        
        axes[0].quiver(self.tri_centroids[self.ind, 0], self.tri_centroids[self.ind, 1],
                scale * self.vel_centroids.Ve[self.ind], scale * self.vel_centroids.Vn[self.ind], angles='xy', scale_units='xy', scale=1)
        # if modeled velocity provided, plot it too
        if Ve is not None:
            axes[0].quiver(self.tri_centroids[self.ind, 0], self.tri_centroids[self.ind, 1],
                    scale * Ve[self.ind], scale * Vn[self.ind], angles='xy', scale_units='xy', scale=1, color='r')
            
        axes[0].set_aspect('equal')
        if plot_centroid:
            plt.colorbar(tripcolor, ax=axes[0])
        
        if self.creeping:
            axes[0].plot([self.SegEnds[:, 0], self.SegEnds[:, 2]],
                    [self.SegEnds[:, 1], self.SegEnds[:, 3]], 'k-', linewidth=1.5)
        
        if residuals:
            if (Ve is None) | (Vn is None):
                print("Can't compute residuals if no model data is provided.")
                return
            
            # Subplot 2: Residual Velocities (data - model)
            axes[1].quiver(self.tri_centroids[self.ind, 0], self.tri_centroids[self.ind, 1],
                    scale * (self.vel_centroids.Ve[self.ind] - Ve[self.ind]), 
                    scale * (self.vel_centroids.Vn[self.ind] - Vn[self.ind]), 
                    angles='xy', scale_units='xy', scale=1)
            
            axes[1].set_aspect('equal')

            if self.creeping:
                axes[1].plot([self.SegEnds[:, 0], self.SegEnds[:, 2]],
                            [self.SegEnds[:, 1], self.SegEnds[:, 3]], 'k-', linewidth=1.5)         

        return(axes)
            
    def plot(self,values=None, colormap='viridis', scale=None, cbar=True, lonlat=False,edges=False,borders=False):

        if values is None:
            values=[self.score]

        # convert back to lonlat and make triangulation
        if lonlat:
            nodes_llh = tools.local2llh(self.nodes[:, 0], self.nodes[:, 1])
            triang = tri.Triangulation(nodes_llh[:,0],nodes_llh[:,1], self.tri)
        else:
            triang = tri.Triangulation(self.nodes[:, 0], self.nodes[:, 1], self.tri)

        # make sure values is a list so we can loop through below
        if isinstance(values, np.ndarray):
            values = [values]

        n_vals = len(values)
        fig, axes = plt.subplots(1, n_vals, figsize=(6 * n_vals, 4+n_vals))

        if n_vals == 1:
            axes = [axes]  # Ensure axes is always a list for consistent indexing

        for i, (val, ax) in enumerate(zip(values, axes)):
            plt.subplot(1, n_vals, i + 1)


            if edges:
                tripcolor = ax.tripcolor(triang, val, cmap=colormap, norm=scale,edgecolors='k')
            else:
                tripcolor = ax.tripcolor(triang, val, cmap=colormap, norm=scale)    
            if cbar:
                plt.colorbar(tripcolor, ax=ax)
            ax.set_aspect('equal')

            if self.creeping:
                if lonlat:
                    SegEnds_llh = tools.local2llh(self.SegEnds[:,0],self.SegEnds[:,1])  
                    SegEnds_llh= np.hstack((SegEnds_llh, tools.local2llh(self.SegEnds[:,2],self.SegEnds[:,3])))
                    ax.plot([SegEnds_llh[:, 0], SegEnds_llh[:, 2]],
                            [SegEnds_llh[:, 1], SegEnds_llh[:, 3]], 'k-', linewidth=1.5)
                else:
                    ax.plot([self.SegEnds[:, 0], self.SegEnds[:, 2]],
                            [self.SegEnds[:, 1], self.SegEnds[:, 3]], 'k-', linewidth=1.5)
            
            if borders:
                tools.plot_borders(ax,lonlat)

        if n_vals == 1:
                    return(axes[0])
        return axes
        
    def save(self,filename=False):
        import pickle
        # if file unspecified, generate default name
        if not(filename):
            timestamp = datetime.now().strftime("%d-%m-%Y_%H:%M")
            filename = f"{timestamp}_mesh.pkl"
        output = open(filename,'wb')
        pickle.dump(self,output)
        output.close()

    # for visualization in paraview
    # saves mean results
    def save_vtk(self,results=False,filename=False,save_data=False):

        # if file unspecified, generate default name
        if not(filename):
            timestamp = datetime.now().strftime("%d-%m-%Y_%H:%M")
            filename = f"{timestamp}.vtk"

        if save_data:
            # first create file with observed velocities. this is an unstructured point cloud
            gps_loc = np.hstack((self.xy_gps,np.zeros((self.xy_gps.shape[0],1))))
            gps_obs = pv.PolyData(gps_loc)

            gps_obs.point_data['Observed Velocity']  = np.column_stack((self.vel.Ve,self.vel.Vn))
            gps_obs.point_data['Velocity Uncertainty']  = np.column_stack((self.vel.Sige,self.vel.Sign))

            gps_obs.save(f"{filename[:-4]}_data.vtk",binary = False)

        # format nodes and triangles for pyvista
        mesh_points = np.hstack((self.nodes,np.zeros((self.nodes.shape[0],1))))
        cell_types = np.full(len(self.tri), pv.CellType.TRIANGLE, dtype=np.int8)
        tri_idx=np.full((self.tri.shape[0],1),3)
        connectivity = np.hstack((tri_idx,self.tri))
        connectivity = connectivity.ravel()

        # Create a PyVista mesh object and populate with velocity observations
        grid = pv.UnstructuredGrid(connectivity, cell_types, mesh_points)

        grid.cell_data['Observed Velocity']  = np.column_stack((self.vel_centroids.Ve,self.vel_centroids.Vn))
        grid.cell_data['Velocity Uncertainty']  = np.column_stack((self.vel_centroids.Sige,self.vel_centroids.Sign))
        
        if (not save_data) & (not results):
            print("Warning: you are saving a mesh with no attributes.")

        if not results:
            grid.save(filename, binary = False)
            return

        betas = getattr(results, 'betas', params.betas)
        nbeta = len(betas)

        def beta_mean(field, i):
            # mean model for the i-th beta, before or after post_process
            if isinstance(field, list):
                # (ntri,) or (ntri, num) realizations
                vals = np.asarray(field[i])
                return vals if vals.ndim == 1 else vals.mean(axis=1)
            if params.uncertainty:
                # post_process interleaves realizations: row = r*nbeta + i
                return field[i::nbeta].mean(axis=0)
            return field[i]

        for i, beta in enumerate(betas):
            grid.cell_data['Modeled Velocity']  = np.column_stack((beta_mean(results.Ve, i), beta_mean(results.Vn, i)))
            grid.cell_data['Modeled Strain']  = np.column_stack((beta_mean(results.Exx, i), beta_mean(results.Exy, i), beta_mean(results.Eyy, i)))

            # save a separate file for each beta
            out = f"{filename[:-4]}_beta_{beta}.vtk" if nbeta > 1 else filename
            grid.save(out, binary = False)


class inversion_results:

    def __init__(self):
        # build realizations
        self.Exx = []
        self.Exy = []
        self.Eyy = []

        self.Ve = []
        self.Vn = []

        self.mhats=[]
        self.dhats=[]
        self.chi2=[]

        if params.uncertainty:
            self.Cov_Ve = []
            self.Cov_Vn = []
            self.Cov_exx = []
            self.Cov_eyy = []
            self.Cov_exy = []

    def post_process(self):
        # overwrite the previous lists with new numpy arrays
        print("Unwrapping results to 2D numpy arrays. Calculating dilitation and max shear.")

        if len(self.Exx) == 0:
            print("Run inversion before postprocessing")
            return
                
        Ve_r = np.stack((self.Ve))
        Vn_r = np.stack((self.Vn))

        Exx_r = np.stack((self.Exx))
        Exy_r = np.stack((self.Exy))
        Eyy_r = np.stack((self.Eyy))

        if params.uncertainty:
            n = Ve_r.shape[1]

            Ve_r = Ve_r.transpose(1, 2, 0).reshape(n, -1).T
            Vn_r = Vn_r.transpose(1, 2, 0).reshape(n, -1).T
            Exx_r = Exx_r.transpose(1, 2, 0).reshape(n, -1).T
            Exy_r = Exy_r.transpose(1, 2, 0).reshape(n, -1).T
            Eyy_r = Eyy_r.transpose(1, 2, 0).reshape(n, -1).T

        # Exy is the tensor shear strain, so max shear = sqrt(((Exx-Eyy)/2)^2 + Exy^2)
        self.max_shear = np.sqrt(((Exx_r-Eyy_r)/2)**2+Exy_r**2)
        self.dilatation = Exx_r + Eyy_r

        
        self.Ve = Ve_r
        self.Vn = Vn_r
        self.Exx = Exx_r
        self.Exy = Exy_r
        self.Eyy = Eyy_r

    # returns eigenvectors and values of computed 2D strain tensor
    def compute_Eeig(self):
        n = self.Exx.shape[0]
        m = self.Exx.shape[1]
        # Initialize arrays to store results
        self.minVecs = np.zeros((2, n, m))
        self.maxVecs = np.zeros((2, n, m))
        self.minvals = np.zeros((n, m))
        self.maxvals = np.zeros((n, m))

        for j in range(m):
            for k in range(n):

                Exx = self.Exx[k,j]
                Exy = self.Exy[k,j]
                Eyy = self.Eyy[k,j]

                E = np.array([(Exx, Exy),
                              (Exy,Eyy)])
                
                [val, vec] = np.linalg.eig(E)[0:2]
                
                # Sort eigenvalues and eigenvectors
                idx = np.argsort(val)
                val = val[idx]
                vec = vec[:, idx]
                
                # Store results
                self.minVecs[:, k, j] = vec[:, 0]
                self.maxVecs[:, k, j] = vec[:, 1]
                self.minvals[k, j] = val[0]
                self.maxvals[k, j] = val[1]


    def save(self,filename=False):
        import pickle
        # if file unspecified, generate default name
        if not(filename):
            timestamp = datetime.now().strftime("%d-%m-%Y_%H:%M")
            filename = f"{timestamp}_results.pkl"
        output = open(filename,'wb')
        pickle.dump(self,output)
        output.close()

def build_system(mesh):
    """Data, weights, Green's functions and regularization shared by every beta."""
    s = SimpleNamespace(creeping=mesh.creeping)
    s.d = np.concatenate([mesh.vel_centroids.Ve[mesh.ind], mesh.vel_centroids.Vn[mesh.ind]])
    s.sig = np.concatenate([mesh.vel_centroids.Sige[mesh.ind], mesh.vel_centroids.Sign[mesh.ind]])

    Gpoint = tools.build_G_pointforce(mesh)

    if mesh.creeping:
        Gcreep = tools.build_G_creep(mesh)

        s.GVe = np.concatenate([Gpoint.GVe,  Gcreep.Geast], axis=1)
        s.GVn = np.concatenate([Gpoint.GVn, Gcreep.Gnorth], axis=1)
        s.GExx = np.concatenate([Gpoint.GExx, Gcreep.GExx], axis=1)
        s.GExy = np.concatenate([Gpoint.GExy, Gcreep.GExy], axis=1)
        s.GEyy = np.concatenate([Gpoint.GEyy, Gcreep.GEyy], axis=1)

    else:
        s.GVe = Gpoint.GVe
        s.GVn = Gpoint.GVn
        s.GExx = Gpoint.GExx
        s.GExy = Gpoint.GExy
        s.GEyy = Gpoint.GEyy

    s.G = np.concatenate([s.GVe[mesh.ind,:],s.GVn[mesh.ind,:]])
    # data-weighted design matrix
    s.Gw = s.G/s.sig[:, np.newaxis]

    numobs = mesh.nodes.shape[0]*2

    s.L = np.eye((numobs))
    s.Lcreep = None
    s.creep_rates = None

    # if creeping...
    if mesh.creeping:
        numfaults = mesh.PatchCreepRates.shape[0]
        s.L = np.hstack((s.L,np.zeros((numobs, numfaults))))
        s.Lcreep = np.hstack((np.zeros((numfaults,numobs)),
                              np.eye(numfaults)))
        s.creep_rates = np.ravel(params.Wcreep * mesh.PatchCreepRates)
    return s


def stacked_system(s, beta):
    """Weighted, regularized least-squares system [Gw; beta*L; Wcreep*Lcreep] m = d0."""
    GL = np.vstack((s.Gw, beta * s.L))
    d0 = np.concatenate((s.d/s.sig, np.zeros((s.L.shape[0], ))))

    if s.creeping:
        GL = np.vstack((GL, params.Wcreep * s.Lcreep))
        d0 = np.concatenate((d0, s.creep_rates))
    return GL, d0


def normal_matrix(s, beta):
    """Normal-equation matrix of stacked_system(s, beta)."""
    A = s.Gw.T @ s.Gw + beta**2 * s.L.T @ s.L
    if s.creeping:
        A += params.Wcreep**2 * s.Lcreep.T @ s.Lcreep
    return A


SAMPLING = ('joint', 'independent')
COVARIANCES = ('estimator', 'posterior')


def Inversion(mesh, betas=None):
    """Invert for each beta in `betas` (default params.betas).

    With params.uncertainty, params.num realizations are drawn for each beta around the best fit
    from the body-force covariance Cov_m chosen by params.covariance:
      'estimator': A^-1 Gw^T Gw A^-1, the scatter of the damped estimate due to data noise
      'posterior': A^-1, the Bayesian posterior covariance with the damping as a Gaussian prior
    (A = Gw^T Gw + beta^2 L^T L + ..., the normal-equation matrix), and params.sampling:
      'joint'      : draw body forces m_r ~ N(m_hat, Cov_m) and map each through all Green's
                     functions, so Exx, Exy, Eyy, Ve, Vn of a realization are consistent
      'independent': legacy; draw each field separately from its own covariance, ignoring the
                     cross-covariances between fields (slow: one eigendecomposition per field)
    """
    betas = list(params.betas if betas is None else betas)
    sampling = getattr(params, 'sampling', 'joint')
    covariance = getattr(params, 'covariance', 'estimator')
    if sampling not in SAMPLING:
        raise ValueError(f"params.sampling must be one of {SAMPLING}, got {sampling!r}")
    if covariance not in COVARIANCES:
        raise ValueError(f"params.covariance must be one of {COVARIANCES}, got {covariance!r}")
    results=inversion_results()
    results.betas = betas

    s = build_system(mesh)
    d, sig, G, Gw, L = s.d, s.sig, s.G, s.Gw, s.L
    GVe, GVn, GExx, GExy, GEyy = s.GVe, s.GVn, s.GExx, s.GExy, s.GEyy

    for beta in betas:

        GL, d0 = stacked_system(s, beta)

        print("Performing inversion")

        tic = time.time()
    
        mhat0 = scipy.linalg.lstsq(GL, d0, lapack_driver='gelsy')[0]

        T = time.time() - tic
        print(f"Inversion time: {T:.1f} seconds")

        if params.twostep:

            Exxs = GExx @ mhat0
            Exys = GExy @ mhat0
            Eyys = GEyy @ mhat0
            max_shear = np.sqrt(((Exxs-Eyys)/2)**2 + Exys**2)

            ind_boundaries = (
                (mesh.tri_centroids[:, 0] > params.minimize_xbound[0]) & 
                (mesh.tri_centroids[:, 0] < params.minimize_xbound[1]) & 
                (mesh.tri_centroids[:, 1] > params.minimize_ybound[0]) & 
                (mesh.tri_centroids[:, 1] < params.minimize_ybound[1])
            )

            ind_threshold = (max_shear < params.strain_threshold) & ind_boundaries
            pct_cells=sum(ind_threshold)/ind_threshold.shape[0]*100
            print(f"Minimizing strain rates in: {pct_cells:.1f}% of cells")
           
            L_iter = np.vstack((GExx[ind_threshold, :], GExy[ind_threshold, :], GEyy[ind_threshold, :]))
            GL_iter = np.vstack((GL, params.gamma * L_iter))
            d0_iter = np.concatenate((d0, np.zeros(3 * np.sum(ind_threshold))))


            tic = time.time()


            mhat = scipy.sparse.linalg.lsqr(GL_iter, d0_iter, x0=mhat0, iter_lim=1500)[0]
            T = time.time() - tic
            print(f"Completed second inversion step in: {T:.1f} seconds")

        else:
            mhat = mhat0


        dhat = G @ mhat
        
        # Propagate errors to strain rate
        if params.uncertainty:
            # normal equations of the weighted system GL; each block's weight enters squared
            Ginv = normal_matrix(s, beta)
            if params.twostep:
                Ginv += params.gamma**2 * L_iter.T @ L_iter

        if params.uncertainty and sampling == 'joint':
            # body-force perturbations dM (n_params x num) with covariance Cov_m
            tic = time.time()
            rng = np.random.default_rng()
            R = scipy.linalg.cholesky(Ginv)            # Ginv = R^T R
            if covariance == 'estimator':
                # Cov_m = G# G#^T with G# = Ginv^-1 Gw^T, so G# z has covariance Cov_m for z ~ N(0, I)
                Gsharp = scipy.linalg.cho_solve((R, False), Gw.T)
                dM = Gsharp @ rng.standard_normal((Gw.shape[0], params.num))
            else:
                # R^-1 z has covariance R^-1 R^-T = Ginv^-1
                dM = scipy.linalg.solve_triangular(R, rng.standard_normal((Ginv.shape[0], params.num)))
            T = time.time() - tic
            print(f"Sampled {params.num} body-force realizations in: {T:.1f} seconds")

        elif params.uncertainty:
            tic = time.time()
            Gsharp = scipy.linalg.lstsq(Ginv,Gw.T,lapack_driver='gelsy')[0]
            T = time.time() - tic
            print(f"Completed uncertainty inversion in: {T:.1f} seconds")

            # Error propagation for strain rates
            if covariance == 'estimator':
                Cov_bf = Gsharp @ Gsharp.T  # Note, data covariance is excluded because Gw is weighted
            else:
                Cov_bf = scipy.linalg.inv(Ginv)
            Cov_exx = GExx @ Cov_bf @ GExx.T
            Cov_exy = GExy @ Cov_bf @ GExy.T
            Cov_eyy = GEyy @ Cov_bf @ GEyy.T

            # Error propagation for velocities
            Cov_Ve = GVe @ Cov_bf @ GVe.T
            Cov_Vn = GVn @ Cov_bf @ GVn.T

            results.Cov_exx.append(Cov_exx)
            results.Cov_eyy.append(Cov_eyy)
            results.Cov_exy.append(Cov_exy)
            results.Cov_Ve.append(Cov_Ve)
            results.Cov_Vn.append(Cov_Vn)

        # computed strain rates and velocities
        Exxs = GExx @ mhat
        Exys = GExy @ mhat
        Eyys = GEyy @ mhat
            
        Ves = GVe @ mhat
        Vns = GVn @ mhat

        chi2=sum((d/sig - dhat/sig)**2)/(d.shape[0])

        # for each results vector, generate a set of n (specified as params.num) noisey data points
        # noise generated using covariance matrices computed above
        if params.uncertainty and sampling == 'joint':
            Exxs = Exxs[:, None] + GExx @ dM
            Exys = Exys[:, None] + GExy @ dM
            Eyys = Eyys[:, None] + GEyy @ dM
            Ves  = Ves[:, None]  + GVe @ dM
            Vns  = Vns[:, None]  + GVn @ dM
        elif params.uncertainty:
            print("Generating uncertainty matrices. Warning: this is very slow.")
            J = np.zeros(Cov_exx.shape[0])  
            # Generate Exx realizations
            rng = np.random.default_rng()
            Exxs = (Exxs + rng.multivariate_normal(J, Cov_exx, params.num, method='eigh')).T
            Exys = (Exys + rng.multivariate_normal(J, Cov_exy, params.num, method='eigh')).T
            Eyys = (Eyys + rng.multivariate_normal(J, Cov_eyy, params.num, method='eigh')).T
            Ves  = (Ves  + rng.multivariate_normal(J, Cov_Ve,  params.num, method='eigh')).T
            Vns  = (Vns  + rng.multivariate_normal(J, Cov_Vn,  params.num, method='eigh')).T

        results.mhats.append(mhat)
        results.dhats.append(dhat)
        results.chi2.append(chi2)

        results.Exx.append(Exxs)
        results.Exy.append(Exys)
        results.Eyy.append(Eyys)
        results.Ve.append(Ves)
        results.Vn.append(Vns)
        print(f"Chi-2 for beta = {beta}: {chi2:.2f}")
        
    return(results)



