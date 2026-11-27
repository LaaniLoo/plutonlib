from plutonlib.simulation_info import SimInfoSetup

from dataclasses import dataclass,field,replace
from astropy import units as u
from astropy import cosmology as cosmo  # Astropy cosmology
from astropy.convolution import convolve, Gaussian2DKernel  # Astropy convolutions
from scipy.ndimage import gaussian_filter

from scipy.spatial.transform import Rotation
import numpy as np

import itertools
import random

# beam equations
def fwhm_to_sigma():
    return 1 / (8 * np.log(2)) ** 0.5

def arcsec_to_kpc(redshift):
    return cosmo.Planck15.kpc_proper_per_arcmin(redshift).to(u.kpc/u.arcsec)

def create_obs_grid(sdata,obs_props):
    ## integration grid cell size
    grid_spacing = obs_props.pixel_size_kpc.to(u.kpc).value

    # set a min and max of the grid
    grid_setup = sdata.grid_setup
    plane_grid_map = {
    "xy" : [grid_setup["x1-grid"]["grid_extent"],grid_setup["x2-grid"]["grid_extent"]],
    "xz" : [grid_setup["x1-grid"]["grid_extent"],grid_setup["x3-grid"]["grid_extent"]],
    "yz" : [grid_setup["x2-grid"]["grid_extent"],grid_setup["x3-grid"]["grid_extent"]],
    }

    grid_lim_x = plane_grid_map[obs_props.plane][0] #e.g if xz-plane 0th element is x limits e.g. (-80,80)
    grid_lim_y = plane_grid_map[obs_props.plane][1]

    # specify our grid
    grid_x = np.arange(grid_lim_x[0], grid_lim_x[1], grid_spacing)
    grid_y = np.arange(grid_lim_y[0], grid_lim_y[1], grid_spacing)
    grid_mx = np.diff(grid_x) * 0.5 + grid_x[:-1]
    grid_my = np.diff(grid_y) * 0.5 + grid_y[:-1]

    obs_grid = {
        "grid_x":grid_x,
        "grid_y":grid_y,
        "grid_mx":grid_mx,
        "grid_my":grid_my,
    }

    return obs_grid

def convolve_sb(sb, obs_props, saved_fwhm, saved_pix_kpc):
    """sb: raw saved array (nx, ny, n_f, n_z) as plain numbers. FWHMs in arcsec, pixel in kpc.
    Returns the convolved array, same shape as sb, zeros as NaN."""
    target_fwhm = obs_props.target_resolution.to(u.arcsec).value

    if target_fwhm < saved_fwhm and not np.isclose(target_fwhm, saved_fwhm):
        raise ValueError(f"Target beam {target_fwhm}\" is finer than the saved {saved_fwhm}\"")

    if target_fwhm > saved_fwhm:
        print(f"decreasing beam resolution from {saved_fwhm}\" to {target_fwhm}\"")

    scale = (target_fwhm / saved_fwhm) ** 2           # mJy/beam rescale, 1 if equal
    sb = np.nan_to_num(sb, nan=0.0)                   # empty background = zero emission
    out = np.empty(sb.shape, dtype=sb.dtype if sb.dtype.kind == "f" else float)

    for k, z in enumerate(obs_props.redshifts):
        sigma_pix = target_fwhm * arcsec_to_kpc(z).value * fwhm_to_sigma() / saved_pix_kpc
        # sigma 0 on the frequency axis = no smoothing across freqs, so all freqs are done in one call
        out[..., k] = gaussian_filter(sb[..., k], sigma=(sigma_pix, sigma_pix, 0),
                                      mode="nearest", truncate=4.0) * scale

        # kernel = Gaussian2DKernel(sigma_pix)          # same kernel for every freq at this z
        # for f in range(sb.shape[2]):
            # out[:, :, f, k] = convolve(sb[:, :, f, k], kernel, boundary="extend") * scale

    out[out == 0] = np.nan
    return out

def add_beam_noise(sb,obs_props,redshift,pixel_kpc,seed=None):
    rng = np.random.default_rng(seed)
    if obs_props.noise_rms is None:
        return sb
        # rms = (np.nanmedian(sb,axis=(0,1)) / snr) # (n_f,)   median over x and y for each frequency
    # rms = np.asarray(rms, dtype=sb.dtype)   
    sigma_pix = obs_props.beam_sigma_pix(redshift=redshift,pixel_kpc=pixel_kpc)
    noise_norm = rng.standard_normal(sb.shape,dtype=np.float32)
    noise = gaussian_filter(noise_norm, sigma=(sigma_pix, sigma_pix, 0), mode="nearest", truncate=4.0)
    noise /= noise.std(axis=(0, 1), keepdims=True)                 
    sb_with_noise = np.nan_to_num(sb) + noise * obs_props.noise_rms

    return sb_with_noise

# def add_source_background(sb,sigma_pix,rms=None,snr=1000):
#     # increase sigma_pix for larger blobs
#     # 2 stdev above
#     rng = np.random.default_rng()
#     if rms is None:
#         rms = (np.nanmedian(sb,axis=(0,1)) / snr) # (n_f,)   median over x and y for each frequency
#     rms = np.asarray(rms, dtype=sb.dtype)   

#     noise_norm = rng.standard_normal(sb.shape,dtype=np.float32)
#     noise = gaussian_filter(noise_norm, sigma=(sigma_pix, sigma_pix, 0), mode="nearest", truncate=4.0)
#     noise /= noise.std(axis=(0, 1), keepdims=True)    
#     noise_arr = noise * rms * snr
#     noise_cut = np.where(noise_arr > 2.5*(np.std(noise_arr)),noise_arr,0)         
#     sb_with_noise = np.nan_to_num(sb) + noise_cut

#     return sb_with_noise, rms

def contour_levels(rms,vmax,base_sigma=3,factor=3):
    """Creates contour levels based on a telescope rms, starting at 3sigma and stepping in factors of n"""

    base_level = base_sigma*rms
    n_steps = int(np.floor(np.log(vmax / base_level) / np.log(factor))) #steps are spaced logarithmically
    if n_steps < 0:
        return np.array([])
    return base_level * factor**np.arange(n_steps + 1)

def obs_angles(step_size=10, max_angle=90, condition=None, rand_samples=0, seed=0):
    """Generate [x, y, z] angle sets in `step_size` degree steps from 0 to `max_angle` (inclusive).

    condition: optional function f(x, y, z) -> bool, keeps only angle sets where it is True
    rand_samples: number of random disjoint subsamples to split into (0/False = no split),
                  sizes are as even as possible (differ by at most one)
    seed: int that fixes the shuffle, same seed gives the same split
    """
    steps = range(0, max_angle + 1, step_size)
    angles = [[x, y, z] for x, y, z in itertools.product(steps, repeat=3)
              if condition is None or condition(x, y, z)]
    if not rand_samples:
        return angles

    random.Random(seed).shuffle(angles)
    return [angles[i::rand_samples] for i in range(rand_samples)]

# @dataclass
# class Telescope:

@dataclass
class ObsProperties:
    """Data class used to store frequently used radio observing properties 
    e.g. freqs, redshift etc, makes loading and plotting faster with a shared obs setup"""
    target_resolution: u.Quantity = 6*u.arcsec #target telescope res in arcsec 
    beam_pixel_ratio: float = 3 #beam ~3x pixel size
    convolve: bool = True # if True convolve beam using target_resolution
    # cell_size_kpc: u.Quantity = 0.1 * u.kpc         # simulation cell size (floor for the pixel)

    freqs: list[float] = field(default_factory=lambda:[0.15*u.GHz,1.4*u.GHz]) #list of frequencies to observe at
    redshifts: list[float] = field(default_factory=lambda:[0.03,0.05,0.1]) #list of frequencies to observe at
    angle: list[float] = field(default_factory=lambda:[0,0,0]) #observing angle list x,y,z
    plane: str = "xz" #observing plane #NOTE not sure if needed or is replaced by angle 
   
    delta_r: float = 0.3
    ray_depth_min: float = -200
    ray_depth_max: float = 200
    alpha_inj: float = 2.2 #The electron energy power law index, 2.2 gives a spectral index of \alpha = -0.6

    # add_noise: bool = False
    noise_rms: float | None = None #noise in mJy/beam
    noise_sigma_cut: float = 1 #noise to be x*sigma above any cut or sensitivity level

    def beam_kpc(self, redshift=None):
        z = self.redshift if redshift is None else redshift
        return (self.target_resolution * arcsec_to_kpc(z)).to(u.kpc)

    def beam_sigma_pix(self,redshift=None,pixel_kpc=None):
        redshift = self.redshift if redshift is None else redshift
        pixel_kpc = self.pixel_size_kpc.value if pixel_kpc is None else pixel_kpc
        return (self.beam_kpc(redshift) * fwhm_to_sigma() / pixel_kpc).value
      
    def gaussian_kernel(self, redshift=None):
        sigma_pix = (self.beam_kpc(redshift) * fwhm_to_sigma() / self.pixel_size_kpc).decompose().value
        return Gaussian2DKernel(sigma_pix)

    def replace(self,**changes):
        return replace(self,**changes)
    
    @property
    def redshift(self):
        return min(self.redshifts)

    @property
    def pixel_size_kpc(self):
        beams = [(self.target_resolution * arcsec_to_kpc(z)).to(u.kpc) for z in self.redshifts]
        return min(beams) / self.beam_pixel_ratio

    @property
    def beam_sigma(self):
        return self.target_resolution * fwhm_to_sigma()

    @property
    def omega_beam(self):
        return 2*np.pi * self.beam_sigma**2

    @property 
    def rot_matrix(self):
        return Rotation.from_euler("xyz", self.angle, degrees=True).as_matrix()

    def __post_init__(self):
        self.freqs = u.Quantity(self.freqs, u.GHz)
        self.target_resolution = u.Quantity(self.target_resolution, u.arcsec)
        # self.cell_size_kpc = u.Quantity(self.cell_size_kpc, u.kpc)
        setattr(self,"freqs",SimInfoSetup.assign_unit(getattr(self,"freqs"),u.GHz))