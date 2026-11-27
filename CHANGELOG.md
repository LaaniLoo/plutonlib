# Changelog
## [0.18.0] - 2026-11-27
#### **splines**
* ***fix:*** both paths now must pass through a bright waypoint (`splines.py`)
   * added function to trace paths through a waypoint `trace_path_with_waypoint(cost,end,wp_mask,wp_weight,path_data)`

---
#### **peaks**
* ***fix:*** fixed max peaks (`peaks.py`)
   * brightest peak is now chosen starting from the max value peak then moving along jet until the ratio of the brightest point to the subsequent peak is <0.9 then the last passing point is chosen

**`peaks.py`**
*  Call is now `_get_max_peak_idx(sb,peak_idx,side="top")`

---
#### **plotting**
* ***feat:*** fixed colourmap variables, added `cmap` kwarg updated `_set_vlim_contours_sb` (`fancy_plot.py`)

**`fancy_plot.py`**
* Can now pass in any matplotlib colourmap as a keyword argument to relevant plotters e.g `cmap = "Greys"`
* Simulated telescope noise (using new `ObsProperties` setup):
	* `pdata.vmin` is now set using the detection limit of the telescope, being `noise_rms*noise_sigma_cuit`
	* Contours are set using `obs_properties.contour_levels()` with the first contour set at `base_sigma = 3*noise_rms` and levels increasing with factors `factor`

---
#### **observing properties**
* ***feat:*** moved most of PRAiSE setup functions to here, new sbdata methods, telescope noise, resolution based object (`obs_properties.py`)

**`obs_properties.py`**
* New PRAiSE helpers/functions:
	* `fwhm_to_sigma`, `arcsec_to_kpc`, `create_obs_grid`
	* `convolve_sb()`: convolves an input sb array to a target resolution using `scipy.ndimage.gaussian_filter`
	* `add_beam_noise()`: adds beam noise to the sb array using telescope noise level `obs_props.noise_rms` where noise is generated from `numpy.random.standard_normal`
	* `obs_angles`: generates the angle sets for the PRAiSE calculation using a `step_size`,`max_angle`, `condition` (lambda function for angle conditions, e.g. `lambda x,y,z: x!=y`), `random_samples` and `seed`
* `ObsProperties` reworked around a target telescope resolution instead of a fixed pixel size
   * `pixel_size` (arcsec) and `beam_fwhm` replaced by `target_resolution` (beam FWHM, default 6") and `beam_pixel_ratio` (default 3). The pixel size is now derived: `pixel_size_kpc` is the smallest beam across `redshifts` divided by `beam_pixel_ratio`, so it is fixed in kpc rather than arcsec
   * `redshift` (float) is now `redshifts` (list), so one `sbdata.h5` holds several redshifts on a shared grid. `redshift` remains as a property returning `min(redshifts)`
   * New `convolve` flag (default `True`). When `True`, the saved unconvolved SB is convolved to `target_resolution` on load and rescaled to mJy/beam by `(target/saved)²`. When `False`, the raw saved array is returned at the saved resolution. The target beam cannot be finer than the saved beam
   * Telescope noise (`noise_rms`, `noise_sigma_cut`) is only applied when `convolve=True`, since it is smoothed on the beam scale
   * `arcsec2kpc` property replaced by the `arcsec_to_kpc(z)` function, and the `beam_kpc` property by the `beam_kpc(redshift)` method. `grid_spacing` is removed, as `create_obs_grid` uses `pixel_size_kpc`

---
#### **Surface brightness data**
* ***feat:*** PRAiSE calculations now done with multiple redshifts, overhauled saving of sbdata (`surface_brightness.py`)
* ***feat:*** overhauled loading of surface brightness data (`read_write.py`)
* ***feat:*** updated `load_sb_data` method (`simulations.py`)

**`surface_brightness.py`**
* Removed `setup_obs_properties_praise`, functionality is replaced with helpers and dataclass in `obs_properties.py`
* `calc_surface_brightness_praise`:
	* Now calculates surface brightness for a list of redshifts given by `ObsProperties`, `particle_emissivities` requires the frequency and redshift columns to be merged `emis.reshape(n_p, n_f * n_z)`
* `save_sb_hdf5`:
	* Since convolution, telescope noise have to be done in post, only the full unconvolved `sb` array is stored at a fixed pixel resolution set by `ObsProperties.target_resolution`
		* pixel size is given by `ObsProperties.pixel_size_kpc`, set as `target_resolution` at `min(redshifts)`
	* This means the data can be re-convolved to any larger beam size after saving data
	* `sb` array has shape `(n_gridx,n_gridy,n_freqs,n_redshifts)`
	* HDF5 data is now chunked and compressed using `gzip`, each chunk corresponds to a full grid at a given freq and redshift

**`read_write.py`**
* `load_sb_hdf5`:
   * Loads the unconvolved `sb` from `sbdata.h5` and does all post-processing at load time: convolution, mJy/beam rescaling, telescope noise, `log_sb` and `alpha`.
   * Raises an error if the requested `target_resolution` is finer than the saved beam
   * Convolution is controlled by `ObsProperties.convolve`:
      * `True`: `convolve_sb` smooths to `target_resolution` with a Gaussian whose width is set in pixels by the saved pixel size, and rescales by `(target/saved)²`
      * `False`: returns the raw saved array at the saved resolution
   * Telescope noise (only when `convolve=True` and `noise_rms` is set):
      * `add_beam_noise` adds beam-smoothed Gaussian noise at `noise_rms` (mJy/beam)
      * defined a detection limit based on noise and cut level, `detection_lim = noise_sigma_cut * noise_rms`
   * Returns `sbdata[sdata][output][tuple(angle)]`, with entries `sb`, `log_sb`, `alpha`, `rms`, `detection_lim` and `obs_properties` (grid arrays, `omega_beam`, `delta_r`, ray depths, `rot_mat`, `redshift`, `pixel_size_kpc`), plus a `metadata` entry (angles, freqs, redshift)

**`simulations.py`**
* `load_sb_data` now follows the new convention for `sbdata.h5`, now has `redshift=None` arg where `None` defaults to `ObsProperties.redshift` (`min(ObsProperties.redshifts)`)
* Still returns only a single freq/redshift entry for `log_sb` compared to the full dict (keyed by freq) returned by `read_write.load_sb_hdf5`

---
#### **PRAiSE scripts**
* ***feat:*** Updated praise script to new resolution based convention (`praise_hdf5.py`)
* ***feat:*** PRAiSE script yaml now has a target resolution and list of redshifts (`praise_setup.yml`)

**`praise_hdf5.py`**
* Angles are now generated using `obs_props.obs_angles()`
* redshifts are now read as a list from yaml

**`praise_setup.yml`**
* Now need to define a target resolution and list of redshifts for a given config e.g. `target_resolution = 1`and `redshifts = [0.04,0.05,0.1`

---

## [0.17.2] - 2026-11-16
#### **morphology**
* ***fix:*** renamed some functions, moved peak finding to `peaks.py` (`morphology.py`)
* ***feat:*** updated `JetMorphology` data class (`morphology.py`)
   * updated `JetMorphology` data class, now automatically assigns e.g. `classifcation`,`fr_idx` etc, can be built from splines using the method `.from_spline_data(spline_data)`
* ***fix:*** removed `calc_morphology_params` and updated `save_morphology_csv` (`morphology.py`)

---
#### **package structure**
* ***added:*** moved all peak finding functions from `morphology.py` to `peaks.py` (`peaks.py`)

---
#### **plotting**
* ***fix:*** renamed surface brightness plotters from 'surf_brightness' prefix to 'sb' (`fancy_plot.py`)
* ***docs:*** updated all fancy plot plotter docs (`fancy_plot.py`)

---
#### **splines**
* ***fix:*** `get_jet_splines_sb()` now returns both lobe and jet length (`splines.py`)
   * keys are now `lobe_length`,`jet_length` and `splines` not jet splines.

**`splines.py`**
* `path_params` now has a `trace_lobes` bool arg, change to `False` to just trace the jets, percentile cut is determined by `jet_percentile`

---
#### **read-write**
* ***fix:*** renamed particles.hdf5 to particles.h5 (`read_write.py`)
   * follows PLUTO file naming convention

---
#### **docs**
* ***fix:*** updated readme to show `sbdata.hdf5` file structure (`README.md`)

---
#### **surface brightness/observations**
* ***feat:*** added `obs_properties.py` for `ObsProperties` data class, cleaned up relevant function args (`obs_properties.py`)
   * Data class used to store observational properties for PRAiSE  e.g. redsfhit, frequencies, angle etc -> `ObsProperties(freqs=[0.15,1.4],redshift=0.05,angle=[0,0,0])`

**`obs_properties.py`**
* Function args for `redshift`,`angle`,`freq` are replaced with `obs_props`
* Singular freq values are now set to `freq=None` defaulting to `ObsProperties.freqs[0]` if not set
* Has properties for `pixel_size_kpc`, `beam_size_kpc`, `rot_matrix` etc

---
#### **scripts**
* ***fix:*** created shared pbs script args (`pbs_job.py`)
   * pbs job args for `praise_hdf5.py` and `hybrids_grid.py` are now inherited from `pbs_job.pbs_parser()`
* ***added:*** added basic script to submit a file to pbs queue (`pbs_submit_file.py`)
   * inherits args from `pbs_job.py`, use `--file-path` arg to point to file

---

## [0.17.1] - 2026-11-04
#### **morphology**
* ***feat:*** added function to get spline segment from injection to peak (`morphology.py`)
   * See `get_peak_spline_seg(spline_data)`
* ***feat:*** WIP JetMorphology dataclass and added morphology classification functions (`morphology.py`)
   * WIP `JetMorphology`dataclass, using own or spline data to assign jet/lobe lengths, FR-index etc. Can classify morphology into common classes using `classify_morphology`. Morphology parameters (e.g. length, bending angle, FR-index) are calculated with `calc_morphology_params`

**`morphology.py`**
Returns tuple `top_segment`,`bot_segment`

**`morphology.py`**
* `classify_morphology`classes into some combination of "hybrid", "FR-X", "single-sided","head-tail", "WAT" or "NAT" e.g "WAT+true-hybrid" or "single-sided+FR1"
* Can save these parameters and classifications to a csv file using `save_morphology_csv`

---
#### **plotting**
* ***fix:*** fixed percentile calculations across sb plots (`fancy_plot.py`)
   * See helpers `_get_sbdata_entries`and `_set_vlim_contours_sb`

**`fancy_plot.py`**
* Added `_get_sbdata_entries`helper to group all sbdata into a nested dict keyed by the tuple `(sim, output, tuple(angles))`
* For surface brightness: Sets `vmax`based on the 99th percentile with `vmin = vmax - 2`
* For spectral index: `vmax`is set to the 98th percentile with `vmin`being the 2nd percentile

---
#### **praise scripts**
* ***fix:*** redshift and nlfreqs are now yaml entries (`hybrids_grid.py`)
* ***fix:*** redshift and nlfreqs are now yaml entries (`praise_hdf5.py`)

---
#### **readme**
* ***fix:*** updated readme (`README.md`)

---
#### **simulations**
* ***fix:*** SimulationData now has sim_root path (`simulations.py`)
   * Removes requirement for `sim_dir`to be inside `pluto-master`allowing for multiple simulation root directories e.g `~/pluto-master/Simulations`

---
#### **all**
* ***fix:*** replaced all mentions of 'sim' to 'sdata'
   * `sdata`more accurately describes the parent `SimulationData`object

---
#### **splines**
* ***fix:*** no dependency on inj pixel brightness, improved single-sided case (`splines.py`)
   * source is now selected from the labels at the closest bright region from the injection region. `source = labels == labels[zz[i], xx[i]]`no longer requiring a bright injection region.

---

## [0.17.0] - 2026-10-26

### 🚀 Features


- *(morphology.py)* added morphology module

WIP, Can determine FR class using sb splines

- *(splines.py)* Increase tr spline fitting speed with var_choice, switched sb splines method

Changed slow skeleton based fitting to cost-map based. Create a cost map for the sb data using `cost = length_penalty + (1-normalised_sb)^exponent` this gives the cost to each sb value form inj point. see `path_build_with_endpoints` how each path is drawn using the specific endpoint selection criteria.

- *(units.py)* added units module

Units functionality is now more robust, each unit e.g. time,density,pressure is either defined or derived in the `UnitDefinitions` class. Defaults to defining a unit `length` and `velocity` with `mu_norm = 0.60364`
  unit metadata now comes from `PlutoUnits.from_definitions` where individual units are fetched from `UnitDefinitions` or from `definitions.h` (NOT IMPLEMENTED), each var is then converted to the values in `user_ini_path` (defaults to `plutonlib/src/plutonlib/user_units.ini`)

- *(pluto_utils)* updated sh scripts to python with yml setup

Can now use `pluto_setup.py`,`sim_config.yml` and `pluto_run.py` to automatically setup and run a pluto simulation: 1. setup:  construct sim dirs, 2. setup: run `jet-setup`, 3. setup:  update `definitions.h` (and user defs), 4. setup: build pluto, 5. run: run pluto locally or on cluster. See `README.md` for instructions, setup relies on `sim_config.yml`


### 🐛 Bug Fixes


- *(analysis.py)* fixed L_bend for multiple wind components

Uses `calc_v_wind_mag` to find the correct wind magnitude depending on the direction of jet propagation relative to the wind vector


### Other


- *(general)* doc cleanup and misc changes


- *(general)* doc cleanup and misc changes



### Refactoring


- *(read_write.py)* replaced load_hdf5_metadata with classmethod

replaced load_hdf5_metadata function with classmethod HDF5Metadata.from_wdir

- *(simulations.py)* Replaced ini_file with usr_units_ini

`usr_units_ini` arg is now the file path to the ini file with the user unit conversions, replacing e.g. `jet_units.ini`
  value defaults to `None` which points to `plutonlib/src/plutonlib/user_units.ini`

# Changelog

All notable changes to this project will be documented in this file.

## [0.16.0] - 2026-10-06

### 🚀 Features


- *(simulation_report.py)* added a SimulationReport dataclass

Used to quickly produce a report for a given simulation -> `SimulationReport.from_sim(sim)`. Currently WIP just prints grid, output and particle info

- *(pbs_job.py)* created a script to send pbs jobs to the cluster via a python wrapper

Copies the calling script to the cluster, builds the PBS script from job args (nodes, cpus, memory, walltime), submits it over ssh with qsub and prints the job info.


### 🐛 Bug Fixes


- *(fancy_plot.py)* cleaned up helpers, all plot functions here

All plotting functions are here now, helpers properly separated by mpl image/scatter etc

- *(simulations.py)* all outputs either grid_outputs or part_outputs, added quick fig, get_jet_data_sb and load_sb_data

Can now do `sim.quick_fig_fluid(var="rho",gird_output = 50,**kwargs)` to quickly plot the fluid vars of a sim with `fancy_plot` `kwargs`. Can now get jet spline data from either `load_jet_data_tr` or `load_jet_data_sb`. Quick loading of sbdata with `load_sb_data`. WIP: switching to pathlib

- *(splines.py)* get_jet_splines_sb now works with rotations

Spline functions separated by method, either `get_jet_splines_tr` or `get_jet_splines_sb`

- *(surface_brightness.py)* saving and loading surface brightness is done with grid_outputs not part_outputs



### Other


- *(general)* doc cleanup and misc changes


- *(general)* doc cleanup and misc changes



### Refactoring


- *(config.py)* updated global vars to PLUTO_PATH and SIM_PATH


- *(read_write.py)* Changed all outputs to either grid_outputs or part_outputs, load individual particle vars


# Changelog

All notable changes to this project will be documented in this file.

## [0.15.0] - 2026-09-16

### 🚀 Features


- *(splines.py)* added splines.py, skeleton path tracing

WIP jet and lobe tracing starting with a skeletonised path weighed by surface brightness, then is refined again by weighing the x,z points with the SB again and fitting to splines to get jet-lobe path

- *(pbs_job.py)* added a file containing some functions that help create pbs jobs for cluster

see plutonlib/scripts/praise/praise_hdf5.py for use example

- *(scripts)* added some scripts for PRAiSE cluster calculations

praise_hdf5.py calculates SB in parallell, doing up to 28 sets of calculations at once. See praise_setup.yml for how calculations are set. hybrids_grid.py creates a massive grid-style pdf plot of all angles and freqs present in a sims sbdata.h5 file.


### 🐛 Bug Fixes


- *(general)* fix prev commit


- *(read_write.py)* Changed to read_write.py, renamed pluto_loader_hdf5 and pluto_particles_hdf5

Also improved `HDF5Metadata` with some properties.

- *(simulations.py)* Changed assignemnt from sim_type and run_name to relative path to sim, metadata bug fix

Removed `sim_type` and `run_name` in favour of a relative path starting from `~/pluto-master/Simulations` e.g. `sim5 = ps.SimulationData(rel_path = "Jet_mvinj/Q36_v01_a25_wx064z064_eox58z58")` is equivalent to `sim_type` = "jet_mvinj" and `run_name` = "Q36_v01_a25_wx064z064_eox58z58"


### Other


- *(general)* fix changelog formatting


- *(general)* updated README


- *(analysis.py)* moved SB/PRAiSE functions to their own file


- *(surface_brightness.py)* added surface_brightness.py

Moved PRAiSE functions here and `save_sb_hdf5`

- *(general)* doc cleanup and misc changes


# Changelog

All notable changes to this project will be documented in this file.

## [0.14.0] - 2026-08-31

### Documentation


- *(general)* update changelog



### 🚀 Features


- *(plot.py)* plot jet splines, plot 1D slice along jet

Added `plot_jet_splines()` to see how the splines are fitted to a scatterplot of the particles. `plot_1D_slice_splines()` shows a 1D slice for a variable e.g. `rho` along the jet arc length

- *(analysis.py)* jet spline fitting, removed deprecated functions

Function to find ridgepoints along the jet arc length and resample using splines from `scipy.interpolate.splprep` and `scipy.interpolate.splev`. x,z array of splines returned as `spline_points`, interpolates to grid cells using the return `spline_slice_map`

- *(load.py)* function to get all simulation times

gets all PLUTO simulation times and returns it as a dict with key = output and value as sim_time, also returns a matched dict for every output that matches its simulation time

- *(simulations.py)* Chunked particle files,spline data and simulation times attrs

`save_particle_data_hdf5()` added as a test function to test chunking of particles.hdf5 files will migrate to `load.py`. Added `load_jet_spline_data()` to load the simulation fluid qunatities along the arc length of the jet, same use case as `load_fluid_data()`. Added `self.sim_times` and `self.sim_times_matched`

- *(analysis.py)* save and load surface brightness to hdf5

Can now save and load PRAiSE surface brightness arrays to hdf5 using `save_sb_hdf5` and `load_sb_hdf5`. File is generated per redshift value with structure like
<pre>
sbdata_0.02.h5
├── @freqs = [1]
├── @redshift = 0.02
├── Q36_v01_a25_wz09
│   ├── 500
│   │   └── [0, 0, 0]
│   │       ├── contour_levels (3,) float64
│   │       ├── log_sb (477, 310) float64
│   │       ├── rot_mat (3, 3) float64
│   │       └── sb (310, 477) float64
│   └── grid
│       └── xz
│           ├── grid_mx (310,) float64
│           ├── grid_my (477,) float64
│           ├── grid_x (311,) float64
│           └── grid_y (478,) float64
└── metadata
    ├── @delta_r = 0.3
    ├── @omega_beam = 10.197810319111186
    ├── @ray_depth_max = 200
    ├── @ray_depth_min = -200
    └── gaussian_kernel (11, 11) float64
</pre>

- *(fancy_plot.py)* added fancy plotter functions

Includes serveral plotting functions for producing clean `paper-ready` plots. Functions include `fluid` for plotting fluid variables e.g "rho" or "prs", `surface_brightness` for plotting the PRAiSE output and `spectral_idx` for plotting spectral indecies of PRAiSE output.


### 🐛 Bug Fixes


- *(simulations.py)* changed `__eq__` and `__hash__` to match `sim_type` and `run_name`



### Other


- *(general)* doc cleanup and misc changes


- *(general)* doc cleanup and misc changes


- *(general)* version 0.12.0 → 0.13.0


- *(utils.py)* added `display_h5_tree()`


- *(general)* doc cleanup and misc changes


# Changelog

All notable changes to this project will be documented in this file.

## [0.13.0] - 2026-05-14

### 🚀 Features


- *(plot.py)* plot jet splines, plot 1D slice along jet

Added `plot_jet_splines()` to see how the splines are fitted to a scatterplot of the particles. `plot_1D_slice_splines()` shows a 1D slice for a variable e.g. `rho` along the jet arc length

- *(analysis.py)* jet spline fitting, removed deprecated functions

Function to find ridgepoints along the jet arc length and resample using splines from `scipy.interpolate.splprep` and `scipy.interpolate.splev`. x,z array of splines returned as `spline_points`, interpolates to grid cells using the return `spline_slice_map`

- *(load.py)* function to get all simulation times

gets all PLUTO simulation times and returns it as a dict with key = output and value as sim_time, also returns a matched dict for every output that matches its simulation time

- *(simulations.py)* Chunked particle files,spline data and simulation times attrs

`save_particle_data_hdf5()` added as a test function to test chunking of particles.hdf5 files will migrate to `load.py`. Added `load_jet_spline_data()` to load the simulation fluid qunatities along the arc length of the jet, same use case as `load_fluid_data()`. Added `self.sim_times` and `self.sim_times_matched`


### Other


- *(general)* doc cleanup and misc changes


- *(general)* doc cleanup and misc changes


# Changelog

All notable changes to this project will be documented in this file.

## [0.12.0] - 2026-03-12

### 🚀 Features


- *(plot.py)* plot particlesand injection region

Added functions to plot simulation particles `plot_sim_particles()` and a zoom in of the jet injection region for resolution diagnostics `plot_inj_region()`

- *(analysis.py)* plot PRAiSE SB, plot ram pressure, calculate chi and length scales

Can now plow PRAiSE surface brightness distributions `plot_surface_brightness()` with their associated helpers, plot ram pressure along jet with `plot_ram_pressure()`,  calculate chi parameter to pressure match `calc_chi()` and jet length scales from Krause et al (2012) with `calc_length_scales()`

- *(simulations.py)* auto compile particle files to hdf5, dataclasses for simulation info

Added a method to auto compile all simulation particle outputs into single hdf5 using plutokore, `save_particles_hdf5()` accessed with `load_particle_data()`. `SimulationData` now has two properties
  `jet` and `env` both of which are dataclasses containing all relevant parameters for jet/env for simulation.

- *(simulation_info.py)* added simulation_info.py containing dataclasses for PLUTO simulation parameters

File contains three dataclasses, `SimInfoSetup` which handles unit assignment and filling of dataclasses with pluto.ini user params. `EnvInfo` containing all environment parameters such as environment density `rho`. `JetInfo` which is the same as `EnvInfo` but for jet parameters e.g. jet power `Q`

- *(config.py)* depricated `get_pluto_units()` for dataclass, update pluto.ini chi parameter

Replaced `get_pluto_units()` with two dataclasses, `VarInfo` containing the code/user unit values, var name etc for a given var, and `PlutoUnits` dataclass containing all the `VarInfo` for each PLUTO variable. Added a function to automatically update pluto.ini with a calculated chi parameter to pressure match using existing user parameters from the ini: `update_chi_pluto_ini()` see also `calc_chi_from_ini()`

- *(general)* moved python scripts here



### Other


- *(general)* xray module for xray cavities


- *(general)* utils/scripts for XRAiSE/GRAiLE code


- *(general)* doc cleanup and misc changes


- *(general)* doc cleanup and misc changes



### Refactoring


- *(load.py)* simplified loading functions

loading pluto outputs now only falls under `pluto_loader_hdf5()` for hdf5, `pluto_particles()` for single particle files and `pluto_particles_hdf5()` for grouped hdf5 particle outputs

# Changelog

All notable changes to this project will be documented in this file.

## [0.11.0] - 2025-12-23

### 🚀 Features


- *(analysis.py)* `calc_var_prof()` no longer loads full arrays

- `calc_var_prof()` now uses `get_grid_idx()` which finds the grid patch and array index containing the slice value e.g. at x1 = 0, meaning that we no longer require `np.argmin()` to find a specific value, improving performance.
  - Added some misc analysis functions to find sound speed, injection region etc

- *(utils.py)* added some helper functions to map variable names e.g. `ncx`->`x1`



### Other


- *(general)* doc cleanup and misc changes



### Performance


- *(config.py)* `code_to_usr_units` now more memory effiecient

-`code_to_usr_units()` no longer copies full arrays into memory, it now just overwrites the array input.


### Refactoring


- *(plot.py)* restructured all functions for performance ease of use

- `PlotData` now contains colourmaps, `spare_coord`,`plane` (e.g. plot in "xz" plane),`var_choice`
  - refactored all functions e.g. now only one 3D pcolourmesh function `pcmesh_3d()`, removed `cmap_base()`
  - renamed `plot_sim()` and `plotter()` to `plot_sim_fluid()` and `plot_1D_slice()`

# Changelog

All notable changes to this project will be documented in this file.

## [0.10.0] - 2025-12-12

### 🚀 Features


- *(compression.py)* added hdf5 compression and chunking

Can now compress and chunk simulations using `compress_simulation_chunked_single` which compresses a single simulation output and creates a chunked structure. See pluto_utils for a script that automatically compresses outputs during simulation.


### 🐛 Bug Fixes


- *(simulations.py)* New `save_dir` functionality,`to_plutokore()` method

`save_dir` now defaults to `/home/user/plutonlib_output/sim_type/run_name` storing all plot saves in ordered dirs. Can now convert `SimulationData` to `PlutoSimulation` class using method `to_plutokore()`


### Other


- *(general)* doc cleanup and misc changes


- *(general)* doc cleanup and misc changes



### Performance


- *(load.py)* optimised load to not copy arrays, reduced memory impact



### Refactoring


- *(config.py)* Deprecated `PLUTONLIB_START_DIR` and other unused directory functions


- *(utils.py)* Deprecated `sim_type_match`

`sim_type_match` is replaced by `grid_setup["dimensions"]` to determine sim match

# Changelog

All notable changes to this project will be documented in this file.

## [v0.9.0] - 2025-11-06

### 🚀 Features


- *(load.py)* Can now load slices of hdf5 files, majorly decreasing loading times

Done through `load_slice = (slice(None, None, None),75,75)`, needs to be a tuple in `pluto_loader`/`pluto_conv` is converted to a hashable input in `Simulation` classes (see `utils` helper functions). In `SimulationData` `slice_type` can be used to automatically calculate slice e.g. `slice_type = "slice_2D"`

- *(config.py)* `pc.pluto_ini_info(wdir)['grid_setup']` now has fully structured grid setup details

e.g. `defaultdict(dict, {'x1-grid': {'n_patches': 1, 'start': [-15.0], 'end': [15.0], 'patch_cells': [150.0], 'type': ['uniform'], 'origin_idx': 75}, 'x2-grid': ...}`


### Other


- *(plot.py)* testing plotting with external array profiles

see `SimulationData` `slice_type` and  `load_slice`, is currently a test case, need to implement both external and calculated profiles

- *(general)* doc cleanup and misc changes


- *(general)* version 0.8.0 → 0.9.0



### Performance


- *(analysis.py)* `calc_var_prof` now uses the `origin_idx` from grid setup to find idx closest to 0

This is done by finding the gird patch containing 0 from the ini file and counting the grid cells to that point, saves loading time due to not requiring all`xx` arrays


### Refactoring


- *(simulations.py)* Added `simulations.py`, migrated from `load.py` and split `SimulationData` class into `SimulationSetup`,`SimulationData(SimulationSetup)`

Simulation class objects are now located in simulations.py, created new `SimulationSetup`  class to contain the simulation information e.g. `setup = ps.SimulationSetup(sim_type = "Jet_wind",run_name = 'ptest2',arr_type="nc", profile_choice="xz_rho_prs",ini_file="jet_units")` then the data object `SimulationData` can accept `SimulationSetup` e.g. `sim_test = ps.SimulationData.from_setup(setup)`. This allows the `setup` object to be shared and provides easier access to information like `setup.wdir` without having to load data

## [v0.8.0] - 2025-09-29

### Documentation


- *(general)* update changelog



### 🚀 Features


- *(analysis.py)* added `plot_jet_angle_particles()` to plot and quantify bending angle of jets using a binned mean method

uses the helper functions `binned_mean_tracer_mask()` and `jet_angle_particles()`


### Other


- *(general)* doc cleanup and misc changes


- *(general)* version 0.7.2 → 0.8.0



### Performance


- *(load.py)* replaced `get_all_vars()` with `get_grid_vars()`

It was not necessary to get all vars, more often than not you just need "grid" (x1,x2,x3) and two other vars e.g. (rho,prs)


### Refactoring


- *(plot.py)* cleaned up mentions of `pdata.vars` and `pdata.d_files`

replaced with `SimulationData.get_vars(pdata.d_file)`,`SimulationData.d_files` -> vars at current d_file and d_files list

## [v0.7.2] - 2025-09-02

### Documentation


- *(general)* update changelog



### 🐛 Bug Fixes


- *(config.py)* replaced simple `profiles` dict with function to get correct profiles/array types

this includes the merging of `profiles` and `profiles2()`

- *(plot.py)* fixed `value` kwarg when plotting


- *(load.py)* depreciated `get_profiles`, `select_profile`, `pluto_load_profile`, can now load tracer values and particles

* tracer values are accessed through `tr1` varaible from `pluto_loader()` etc
  * testing implementation of particle loading through `pluto_particles`


### Other


- *(general)* doc cleanup and misc changes


- *(general)* version 0.7.1 → 0.7.2



### Refactoring


- *(analysis.py)* cleaned up `calc_var_prof`


## [v0.7.1] - 2025-09-01

### Documentation


- *(general)* update changelog



### 🐛 Bug Fixes


- *(config.py)* changed `pc.value_norm_conv` to `pc.code_to_usr_units` overhauled unit conversion

Unit conversion is now done via the unit values in the pluto_units/jet_units ini files where `code_unit_values` are the normalisations and units to convert raw pluto code units into specified units, e.g. x1=1.5kpc means that x=2 -> x=3kpc, there is then the `user_unit_values` headder to further convert the code units into a user defined unit. Note that any mention of si/cgs has been changed to uuv/cuv (user unit/code unit values)

- *(plot.py)* can now use idx/value kwargs to change plot location, depreciated multiple runs per plot


- *(load.py)* changed `d_file` formatting to include `sim_time`, replaced `vars_si` with `vars_uuv`

`d_file` now is of the format `data.001_1Myr` where the conversion to Myr or some unit is calculated in `pluto_loader()`. See changes to analysis.py re vars_uuv etc..


### Other


- *(general)* doc cleanup and misc changes


- *(general)* version 0.7.0 → 0.7.1


## [v0.7.0] - 2025-08-26

### Documentation


- *(general)* update changelog



### Other


- *(added-`SimulationData.jet_info`,`SimulationData.grid_setup`-and-`SimulationData.usr_params`)* Used to quickly acess `pluto_ini_info()` for a certain simulation


- *(general)* version 0.6.1 → 0.7.0


## [v0.6.1] - 2025-08-18

### Documentation


- *(general)* update changelog



### 🐛 Bug Fixes


- *(fixed-calc_var_prof-`value`-kwarg,-3D-analysis-plotters)* calc_var_prof `value` kwarg now works for 3D arrays, all analysis plotters work in 3D now



### Other


- *(general)* doc cleanup and misc changes


- *(general)* version 0.6.0 → 0.6.1


## [v0.6.0] - 2025-08-18

### Documentation


- *(general)* update changelog



### 🚀 Features


- *(config.py)* added get_start_dir to create start dir from origin

creates a starting directory from an origin -> save_dir is then set to run location if not PLUTONLIB_START_DIR

- *(analysis.py)* added EOS, renamed var_profile to slice_1D and slice_2D

added equation of state calculator to find temp for given prs,dens etc..
  * var_profile in cal_var_prof was renamed to slice_1D/slice_2D to better fit different grid slices.

- *(load.py)* cache delete, load_outputs = "last", SimulationData.change_arr_type()

sdata deletes cache when changing arr_type or ini_file
  * can load last output with load_outputs = "last"
  * Can now change array type (correctly reloads data) with SimulationData.change_arr_type().


### 🐛 Bug Fixes


- *(plot.py)* errors for incompatible array types when plotting

throw error if not arr_type = 'nc' in cmap_base.
  * sel_prof now overides sdata.var_choice to allow faster plotting using "all" profile


### Other


- *(general)* doc cleanup and misc changes


- *(general)* version 0.5.1 → 0.6.0


## [v0.5.1] - 2025-07-16

### Documentation


- *(general)* update changelog



### 🐛 Bug Fixes


- *(load.py)* Propper hdf5 loading from pk, new arr_type for profiles, ini_file in sdata, ThreadPoolExecutor

* Added full hdf5 support, similar to plutokore, requires arr_type to load different grid array types (see SimulationData).
  * Can now add own .ini file for units into SimulationData as ini_file (without extension, needs to be in /src).
  * Added ThreadPoolExecutor in pluto_conv for faster converts.


### Other


- *(general)* update CHANGELOG.md


- *(general)* update CHANGELOG.md


- *(general)* test propper hdf5 loading with arr_type


- *(general)* try different pcmesh_3d_nc


- *(general)* try different pcmesh_3d_nc


- *(general)* try different pcmesh_3d_nc


- *(general)* try different pcmesh_3d_nc


- *(general)* try transpose xz_jet data


- *(general)* pre commit before load optimisation


- *(general)* version 0.5.0 → 0.5.1


## [v0.5.0] - 2025-07-02

### Documentation


- *(general)* update changelog



### 🚀 Features


- *(config.py)* added custom units as pluto_units.ini

default location is in config.py, will update to sdata attr ini_path_default = ...

- *(plot.py)* added 3D plotting, cleaned up plotting functions and use cases

added pcmesh 2/3D functions for wider use cases

- *(load.py)* fix load, can load individual d_files, added data chaching,  faster

can load only specific files with load_outputs (tuple), added lru_cache for caching pluto_loader data


### 🐛 Bug Fixes


- *(all)* fix circular import error

pu.bcolors was causing a circular error in config.py, created colours.py to fix

- *(general)* attempt to fix hdf5


- *(general)* hdf5 fix, plutkore edit


- *(general)* cluster-slowness


- *(general)* import select d_files with load_outputs


- *(general)* plot.py loading all d_files


- *(general)* plotting when loading select d_files


- *(general)* profile-loading functions load all d_files


- *(general)* attempt to fix 3D plotting of jet


- *(general)* plotting correct d_files


- *(general)* can load_outputs as list


- *(general)* added pluto_units.ini


- *(general)* cach loaded data for speedup


- *(general)* cache loaded data for speedup


- *(general)* cache loaded data for speedup


- *(general)* can now load both dbl and h5


- *(general)* try np.meshgrid() for cluster plot


- *(general)* try np.meshgrid() for cluster plot


- *(general)* simple 3d plot capability


- *(general)* simple 3d plot capability


- *(general)* added Jet_Cluster sim type


- *(general)* added Jet_Cluster sim type


- *(general)* removed Jet_Cluster, added dim check


- *(general)* diff'd plot cases


- *(general)* diff'd plot cases


- *(general)* diff'd plot cases


- *(general)* diff'd plot cases


- *(general)* diff'd plot cases


- *(general)* diff'd plot cases


- *(general)* diff'd plot cases


- *(general)* diff'd plot cases


- *(general)* diff'd plot cases


- *(general)* diff'd plot cases


- *(general)* diff'd plot cases


- *(general)* diff'd plot cases


- *(general)* fixed pu.py_reload_all()


- *(general)* subplot_base 3d case


- *(general)* subplot_base 3d case


- *(general)* attempt to fix plotting same var on both subplots



### Other


- *(general)* version 0.4.3 → 0.4.4


- *(general)* doc cleanup and misc changes


- *(general)* debug slow pluto_loader for cluster


- *(general)* attempt to get plot.py to work on cluster


- *(general)* test fix for 3D plots


- *(general)* slice for 3D plotting


- *(general)* plot jet with profile


- *(general)* diff slice


- *(general)* diff slice


- *(general)* diff slice


- *(general)* diff slice


- *(general)* diff slice


- *(general)* diff slice


- *(general)* diff slice


- *(general)* test commit before tag


- *(general)* meshgrid


- *(general)* doc cleanup and misc changes


- *(general)* version 0.4.4 → 0.5.0


## [v0.4.3] - 2025-05-19

### Documentation


- *(general)* update changelog



### 🐛 Bug Fixes


- *(config.py)* error handling

Added some error handling for env vars and required directories


### Other


- *(general)* doc cleanup and misc changes


- *(general)* version 0.4.2 → 0.4.3


## [v0.4.2] - 2025-05-13

### Documentation


- *(general)* update changelog


- *(general)* update changelog



### 🐛 Bug Fixes


- *(plot.py)* fixes and kwargs

Added vmin and vmax to fix plotting vxx, note cuttoffs are given (to be changed)  makes finer details easier to see.
  Added `fig_resize` and `save_ovr`  kwargs,`save_ovr = 3` skips the `plot_save` user input.

- *(analysis.py)* fixes, plot_troughs

Plotting `plot.sim()` with jet velocity now easier to see, can plot troughs from `plot.plotter` with `plot.plot_troughs`.
  Improved peak/trough values in `all_graph_peaks`, uses numpy filtering with thresh

- *(load.py)* added warnings, sdata.d_sel

Added `sdata.d_sel(slice,start)` in `SimulationData`, used to quickly slice d_files


### Other


- *(general)* doc cleanup and misc changes


- *(general)* version 0.4.1 → 0.4.2


## [v0.4.1] - 2025-04-30

### Documentation


- *(general)* update changelog


- *(general)* update changelog


- *(general)* update changelog



### 🚀 Features


- *(analysis.py)* log-log for plot_time_prog, fixes

* can now add type = "log" into plot_time_prog, will produce a log-log plot with the calculated slope.
  * cleaned up analysis functions, can now use Jet for calculations, removed pdata dependencies.

- *(load.py)* SimulationData added get_all_vars,get_coords,fixes/warnings

* get_all_vars: auto loads profile = "all"
  * get_coords: gets a dict of just x-arrays @d_last or d_file
  * original warnings from pluto_loader about non_vars now only prints for __init__


### 🐛 Bug Fixes


- *(config.py)* fixed start_dir

start_dir can be set as an env var or plutonlib_output folder will be created in current wd

- *(plot.py)* bug fixes and error handling

fixed bug where sel_prof would run profile select function. Added some basic error handling in plot helpers to check data is formatted correctly

- *(test)* test

test

- *(load.py)* added subdir_name, fixes

Added subdir_name in SimulationData,
  * looks for a subdir with name in pc.start dir, if it doesn't exist -> prompt to create a subdir with name. If subdir_name is none, run_name is used with pc.setup_dir.
   **Note SimulationData now uses run_name not run**

- *(load.py)* added custom subdir in SimulationData, fixes

Subdir_name in init, joins name with pc.start_dir, if not a valid subdir, will prompt to create.If none -> runs pc.setup_dir(pc.start_dir).
   **run is now run_name in SimulationData**

- *(plot.py)* plotter custom slice, save types

Can now plot at custom idx or at specific value -> `idx` and `value` are kwargs that tell pa.calc_var_prof to use the index value or find the index at where the array value occurs.

  plot_save now has `file_type` kwarg defaults to png.

   **Deprecated having mutliple sets of coords/vars**

- *(analysis.py)* added find_nearest() and custom var_prof slices

See plot.py commit, calc_var_prof now takes kwargs `idx` and `value` used to get array slice at specific idx or find closest idx for a given value


### Other


- *(general)* doc cleanup and misc changes


- *(general)* doc cleanup and misc changes


- *(general)* version 0.4.0 → 0.4.1


## [v0.3.0] - 2025-04-22

### 🚀 Features


- *(load.py)* add SimulationData class

added SimulationData class: used to load converted,raw and units data from pluto_loader, pluto_conv and get_pluto_units

- *(analysis.py)* added analysis.py

added an analysis.py, contains: calc_var_prof, all peak finding functions, plot_time_prog. Now with 4 new functions: calc_energy,calc_radius,calc_radial_vel and calc_density


### 🐛 Bug Fixes


- *(plot.py)* changed PlotData class

PlotData is now used for storing d_files from sdata.d_files, sel_var,sel_coord,plotting vars as pdata.vars (assigned from sdata.get_vars(d_file), and figs etc


### Other


- *(general)* doc cleanup and misc changes


- *(general)* version 0.2.5 → 0.3.0


## [v0.2.5] - 2025-04-11

### Documentation


- *(general)* update changelog for v0.2.4


- *(general)* update changelog for v0.2.4



### 🐛 Bug Fixes


- *(config.py/load.py)* changed normalisation and conversion of units

Added the two functions: get_pluto_units() and value_norm_conv() into config.py. This replaces CGS_code_units in load.py, get_pluto_units() returns a dict like CGS_.. but now uses keys instead of indexes e.g. `"x1": {"norm": 1.496e13, "cgs": u.cm, "si": u.m, "var_name": "x1", "coord_name": f"{sel_coords[0]}"}`. value_norm_conv() does all the conversion that pluto_conv did but can handle any np array as raw_data, and can convert the norm values into si or cgs to avoid unit-conversion errors.


### Other


- *(general)* version 0.2.4 → 0.2.5


## [v0.2.4] - 2025-04-08

### Documentation


- *(CHANGELOG.md)* fixed changelog



### 🐛 Bug Fixes


- *(plot.py/load.py)* bug fixes and optimisation

* used ThreadPoolExecutor for load.py, restructured how arrays are loaded for speed\n * fixed axis bugs in plot.py\n * all plot functions now use PlotData() class for loading and handling vars


### Other


- *(general)* version 0.2.3 → 0.2.4


## [v0.2.3] - 2025-04-07

### 🐛 Bug Fixes


- *(load.py)* added sel_prof in pluto_load_profile()

can load a specific profile rather than selecting via user input, now displays profiles that only contain plottable vars, e.g. no x3 for Jet in cyl


### Other


- *(general)* version 0.2.2 → 0.2.3


## [v0.2.2] - 2025-04-04

### 🐛 Bug Fixes


- *(Changelog)* using git-cliff



### Other


- *(general)* version 0.2.1 → 0.2.2


## [v0.2.1] - 2025-04-04

### 🐛 Bug Fixes


- *(Plotting)* fixed labeling of xy and titles

added different title assignment for sim_types in plot_extras(), "stellar_wind" has its title element as a list where: title_other = [[title_L,title_R]]


### Other


- *(general)* version 0.2.0 → 0.2.1


## [v0.2.0] - 2025-04-03

### 🚀 Features


- *(plotting)* All simulation plots can now be done via plutonlib.plot.plot_sim()

type of plot\colourmap is determined in cmap_base

- *(Plotting/Analysis)* added graph_peaks() to find graphical peaks with scipy

is buggy for stellar_wind, is used with peak_findr() to plot radius increase across time with plot_jet_prog()


### 🐛 Bug Fixes


- *(Plotting)* simplified plotting, all done with plot_sim() now

sim_type determines which branch of cmap_base() to add into plot_sim(), added subplot_base() (axis,fig), plot_label(), plot_save() as helper functions


### Other


- *(general)* version 0.1.1 → 0.2.0


## [v0.1.1] - 2025-04-01

### 🚀 Features


- *(general)* added  PlotData class for easier plotting, fix: removed some plotting functions, now plot_cmap_2d -> plot_jet_profile


## [v0.0.1] - 2025-03-28
<!-- generated by git-cliff -->
