import plutonlib.utils as pu
import plutonlib.read_write as prw
# import plutonlib.simulations as ps
from plutonlib.obs_properties import arcsec_to_kpc, fwhm_to_sigma
from plutonlib.obs_properties import create_obs_grid

import plutokore.radio as pk_radio

import numpy as np

from astropy import units as u
from astropy import cosmology as cosmo  # Astropy cosmology

from scipy.spatial.transform import Rotation
from astropy.convolution import convolve, Gaussian2DKernel  # Astropy convolutions

import os
import h5py
import multiprocessing
import resource

def calc_surface_brightness_praise(sdata,obs_props,part_outputs="last"):
    """Calculates the particle emssion using PRAiSE (plutokore: pk_radio) under adiabatic, 
    sychrotron and inverse compton losses. Surface brightness is then calculated by integrating 
    emissivity with raytracing.    

    Args:
        sdata (SimulationData): SimulationData object, used for grid and wdir info
        obs_props (ObsProperties): ObsProperties object, used to store observing properties e.g. redshift, angle, freqs
        part_outputs (str, optional): _description_. Defaults to "last".

    Returns:
        sb_arr: surface brightness array
    """

    obs_grid = create_obs_grid(sdata,obs_props)
    pk_sim = sdata.to_plutokore() #convert SimulationData object to plutokore PlutoSimulation
    part_outputs = [prw.get_particle_outputs(sdata.wdir)] if part_outputs == "last" else part_outputs
    particle_spacing = sdata.part_to_simtime(part_outputs[0]) / part_outputs[0]

    #load all the available particle files from hdf5
    particle_data = sdata.load_particle_data(part_output=part_outputs[-1],force_check=False) #NOTE force_check turned off here to allow faster calcs with no checks
    alias_map = {"rho": "density", "prs": "pressure", "tr1": "tracer"} #NOTE use to convert to praise format
    for short_key, long_key in alias_map.items():
        if long_key not in particle_data and short_key in particle_data:
            particle_data[long_key] = particle_data[short_key]

    particle_times = particle_data["particle_times"]
    particle_emis = pk_radio.praise2.praise(
        sim=pk_sim,
        max_output=part_outputs[-1],
        emit_outputs=part_outputs, #calc emission for these outputs
        output_system="particles", #idx in grid or particles
        freqs=obs_props.freqs.si.value, #list of GHz freqs to calc for 
        part_data=particle_data, 
        part_times=particle_times,
        particle_spacing=particle_spacing * u.Myr, #particle outputs per Myr 
        redshift=obs_props.redshifts, #list of redshifts
        lst_index=2, #last shock time index, lowest to highest str -> 2 = only strong shocks
        losses=4, #idx to include losses: adiab, synch, inverse compton losses -> 4 = include all losses
    )

    # Remove the NaNs for each output 
    sb_arr = []
    for i in  range(0, len(part_outputs), 1):    
        part_ind = part_outputs[i]
        nan_mask = ~np.isnan(particle_data["id"][:, part_ind]) 
        emis = particle_emis['full'][i]['emis'][nan_mask]        # (n_p, n_f, n_z)
        n_p, n_f, n_z = emis.shape
        emis_flat = emis.reshape(n_p, n_f * n_z) #NOTE since raytracing is 2D, make second column include both all freqs and all redshifts


        part_coords, vel_vec = (
            np.column_stack([particle_data[k][:, part_ind][nan_mask] for k in keys])
            for keys in (("x1", "x2", "x3"), ("vx1", "vx2", "vx3"))
        )

        integrated_emissivity = pk_radio.raytracing.raytrace_particles_multiple_freq(
            grid=(obs_grid["grid_mx"], obs_grid["grid_my"]),
            ray_depth_lim=(obs_props.ray_depth_min, obs_props.ray_depth_max),
            rot_mat=obs_props.rot_matrix,
            s= obs_props.alpha_inj,
            delta_r=obs_props.delta_r,
            coords=part_coords,
            dist_upper_bound = 2,      # <-- NOTE the praise default is 20... this will mess up your results. 2 is better
            vel_vec=vel_vec,
            obs_normal=[0, 1, 0],
            particle_emissivities=emis_flat #only the non-nan particles, all frequencies, and the ith snapshot 
        )

        #NOTE particle_emis has shape (n_part,n_freq,n_z)
        nx, ny = integrated_emissivity.shape[:2]
        integrated_emissivity = integrated_emissivity.reshape(nx, ny, n_f, n_z)

        # we multiple our integrated emissivity by kpc (to account for integration), and divide by 4pi to account for solid angle
        surface_brightness = (integrated_emissivity * u.kpc / (4 * np.pi)).to(u.mJy / u.beam, equivalencies=u.beam_angular_area(obs_props.omega_beam))
        surface_brightness = np.nan_to_num(surface_brightness, nan=0.0, posinf=0.0, neginf=0.0)
        sb_arr.append(surface_brightness)

    return sb_arr

def _compute_sb_task(sdata,obs_props,grid_output):
    """Runs the computation needed for save_sb_hdf5 to run in parallel"""
    print(f"Computing SB data for {sdata.run_name}: grid output={grid_output}, angle={obs_props.angle}°")
    obs_grid = create_obs_grid(sdata=sdata, obs_props=obs_props)
    part_output = sdata.simtime_to_part(grid_output,round_val=True) #convert to particle output for calculation
    sb_arr = calc_surface_brightness_praise(
        sdata=sdata,
        obs_props=obs_props,
        part_outputs=[part_output],
    )

    #mutli-freq calculation, #NOTE needs redshifts
    freqs = obs_props.freqs.to(u.GHz).value
    freq_sb = sb_arr[0].to(u.mJy / u.beam)          # (nx, ny, n_f, n_z)
    freq_sb[freq_sb == 0] = np.nan

    peak_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2)  # KB -> GB
    print(f"Memory used: {peak_gb:.2f} GB")  

    task_data = {
        "run_name": sdata.run_name,
        "grid_output": grid_output,     # the identifier you key by
        "part_output": part_output,     # only used internally to fetch/compute
        "freqs": obs_props.freqs,
        "angle": obs_props.angle,
        "redshifts": obs_props.redshifts,
        "freq_sb": freq_sb,
        "peak_gb": peak_gb,
        "obs_grid": obs_grid,
        "pixel_size_kpc": obs_props.pixel_size_kpc,
        "rot_mat": obs_props.rot_matrix,
    }
  
    return task_data

def save_sb_hdf5(sdata,obs_props,grid_outputs,angles,wdir=None,memory=None,task_req_mem=30):    
    wdir = sdata.wdir if wdir is None else wdir
    file_path = os.path.join(wdir, f"sbdata.h5") 
    fmode = "a" if os.path.exists(file_path) else "w"

    freqs = obs_props.freqs.to(u.GHz).value
    redshifts = np.asarray(obs_props.redshifts, dtype=float)
    pixel_kpc = obs_props.pixel_size_kpc.to(u.kpc).value
    target_res = obs_props.target_resolution.value

    def _all_in(requested, saved):
        return all(np.isclose(saved, x).any() for x in requested)

    task_args = []
    with h5py.File(file_path, fmode) as h5f:
        saved_pix = h5f["metadata"].attrs.get("pixel_size_kpc") if "metadata" in h5f else None
        saved_res = h5f["metadata"].attrs.get("target_resolution_arcsec") if "metadata" in h5f else None
        if saved_pix is not None and not np.isclose(saved_pix, pixel_kpc):
            raise ValueError(f"File has beam resolution of {saved_res}\" (pixel size = {saved_pix:.3f} kpc) but obs_props gives {target_res}\" ({pixel_kpc:.3f} kpc), "
                             "use a new file (wdir) or matching redshifts/target_resolution")

        for grid_output in grid_outputs:
            for angle_set in angles:
                obs_i = obs_props.replace(angle=angle_set)
                key = f"{grid_output}/{obs_i.angle}"        # same key format as before, e.g. 500/[0, 0, 0]
                if key in h5f and "sb" in h5f[key]:
                    saved = h5f[key].attrs
                    if _all_in(freqs, saved.get("freqs", [])) and _all_in(redshifts, saved.get("redshifts", [])):
                        print(f"Found angle '{angle_set}' with freqs {freqs} and redshifts {redshifts} in '{file_path}/{grid_output}', skipping...")
                        continue
                task_args.append((sdata, obs_i, grid_output))

    if not task_args:
        print("Nothing to compute")
        return
    
    n_workers = pu.setup_workers(n_tasks=len(task_args),task_req_mem=task_req_mem,memory=memory) #NOTE helper to find number of workers
    if n_workers == 1:
        results = [_compute_sb_task(*a) for a in task_args]
    else:
        with multiprocessing.Pool(n_workers) as pool:
            results = pool.starmap(_compute_sb_task, task_args, chunksize=1)

    with h5py.File(file_path, "a") as h5f: #reopen file to assign data
        h5f.attrs['run_name'] = sdata.run_name #store run_name and freq as base attrs

        metadata = h5f.require_group("metadata")       # same for every array in the file, set once
        if "pixel_size_kpc" not in metadata.attrs:
            metadata.attrs.update({
                "pixel_size_kpc": pixel_kpc,
                "target_resolution_arcsec": obs_props.target_resolution.to(u.arcsec).value,
                "beam_pixel_ratio": obs_props.beam_pixel_ratio,
                "delta_r": obs_props.delta_r,
                "ray_depth_min": obs_props.ray_depth_min,
                "ray_depth_max": obs_props.ray_depth_max,
                "alpha_inj": obs_props.alpha_inj,
                "plane": obs_props.plane,
            })

        #create the grid x,mx and y,my data is the same for all redshifts etc
        grid = h5f.require_group("grid").require_group(obs_props.plane)
        if "grid_x" not in grid:                       # grid is identical for every task
            for name, arr in results[0]["obs_grid"].items():
                grid.create_dataset(name, data=arr)

        for task_data in results:
            angle = h5f.require_group(f"{task_data['grid_output']}").require_group(f"{task_data['angle']}") # /timestep/angle e.g. 500/[0,0,0] as str
            for name in ("sb", "rot_mat"):             
                if name in angle:
                    del angle[name]

            sb = np.asarray(task_data["freq_sb"].value, dtype=np.float32)   # (nx, ny, n_f, n_z), unconvolved
            angle.create_dataset("sb", data=sb, compression="gzip", chunks=(*sb.shape[:2], 1, 1))
            angle.create_dataset("rot_mat", data=task_data["rot_mat"])
            angle.attrs["freqs"] = freqs
            angle.attrs["redshifts"] = redshifts
