#!/usr/bin/env python3

print("Importing libraries...") #TODO add a verbose tag to see the import time

from pathlib import Path
import os
os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import plutonlib.simulations as ps
# import plutonlib.analysis as pa
import plutonlib.surface_brightness as pl_sb
from plutonlib.pbs_job import init_script_dirs,create_run_script, submit_run_script,pbs_parser
from plutonlib.obs_properties import ObsProperties,obs_angles

import yaml

import itertools
import numpy as np 
import astropy.units as u

import argparse
# import sys
# import logging

print("Import complete")

def_yml_path = "/home/laani/plutonlib/scripts/praise/praise_setup.yml"
plane = 'xz'

def dry_run(sdata, grid_output, angle, obs_props):
    print(f"Executing a dry run to gauge memory usage: len(freqs) = {len(obs_props.freqs)}, len(redshifts) = {len(obs_props.redshifts)}""\n")
    task = pl_sb._compute_sb_task(sdata=sdata, obs_props=obs_props.replace(angle=angle), grid_output=grid_output)
    print("Dry run complete!\n")
    return task["peak_gb"]

def run_sb_calc(args):
    # if not os.path.isfile(args.yml):
    if not Path(args.yml).exists():
        raise FileNotFoundError(f"yaml file '{args.yml}' does not exist, specify yaml file with --yml arg")

    with open(args.yml,'r') as file:
        setup_yml = yaml.safe_load(file)
    configs = setup_yml['configs']

    for sim_path in setup_yml["simulations"].keys(): #this will do sim by sim rather than constructing a sim dict
        sdata = ps.SimulationData(rel_path=sim_path)
        sim_params = setup_yml["simulations"][sim_path]

        if sim_params['config'] not in configs:
            raise KeyError(f"Config '{sim_params['config']}' not found for sim '{sim_path}', available configs: {list(configs.keys())}")
        config = configs[sim_params['config']]

        freqs = config["freqs"]
        log_space = config["log_space"]
        nlfreqs = None
        if log_space:
            nlfreqs = config.get("nfreqs")
            if nlfreqs is None:
                raise ValueError("`log_space` is True but the yaml config is missing `nfreqs`.")
        
        angles = config["angles"] #TODO replace these with get()
        outputs = sim_params["outputs"]
        redshifts = config["redshifts"]
        redshifts = [redshifts] if np.isscalar(redshifts) else list(redshifts)
        target_resolution = config.get("target_resolution",3) #NOTE default to a 3 arcsec beam otherwise

        if isinstance(freqs,list) and log_space:
            if len(freqs) > 2:
                raise ValueError(f"Log frequency scale needs two values, start and end. Frequencies given: {freqs}")
            
            freqs = np.geomspace(freqs[0], freqs[1], num=nlfreqs).round(2)
            print(f"Using logarithmically spaced frequencies between {freqs[0]} and {freqs[-1]}\nfrequencies = {freqs}\n")

        if isinstance(angles, str): #angles = all config
            if angles == "all":
                angles = obs_angles(step_size=10,max_angle=90)
            elif angles == "all_unequal":
                angles = obs_angles(step_size=10,max_angle=90,condition=lambda x,y,z:x!=y)
                # angles = obs_angles(step_size=10,max_angle=90,condition=lambda x,y,z:x!=y,rand_samples=9)[0] #NOTE this is the 0th random sample of 9 using seed = 0 ->100 angles
            else:
                raise ValueError(f"'angles' string value '{angles}' not recognized, only 'all' or 'all_unequal' is supported.")
        elif not isinstance(angles, list):
            raise TypeError(f"'angles' is type = {type(angles)}, either use list input or 'all' for a generated list.")

        obs_props = ObsProperties(
            freqs=freqs,
            redshifts=redshifts,
            target_resolution=target_resolution
        )

        #do a dry run to see the memory usage, else use 30gb per worker
        req_mem = 30 if args.no_dry_run else dry_run(sdata, outputs[-1], angles[0], obs_props)

        pl_sb.save_sb_hdf5(
            sdata=sdata,
            obs_props=obs_props,
            grid_outputs=outputs,
            angles=angles,
            memory = args.memory,
            task_req_mem=req_mem
            )

def main():
    parser = argparse.ArgumentParser(parents=[pbs_parser()],formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.set_defaults(job_name="sb_calc")
    # parser.set_defaults(memory=840) #NOTE if using a full node worth of cpus for each 30gb job -> 840Gb of mem

    parser.add_argument("--yml",type=str,help=f"Path to praise setup yaml",default=def_yml_path)
    parser.add_argument("-c","--cluster",help="Submits this script as a PBS job to kunanyi",action="store_true")
    parser.add_argument("-d","--no_dry_run",help="Dont pre-run a SB calculation to see memory usage and allocate workers",action="store_true")
    args = parser.parse_args()

    if args.cluster:
        output_dir = init_script_dirs("~",files=[Path(args.yml).expanduser()],cluster=True) #NOTE set output dir to user home
        script_cluster = output_dir / Path(__file__).name #use script file in output dir
        yml_cluster = output_dir / Path(args.yml).name #use yml file in output dir

        py_cmd = f'python3 -u "{script_cluster}" --yml "{yml_cluster}" --memory {args.memory}'

        if args.no_dry_run:
            py_cmd += " --no_dry_run"
        cmd = f'{py_cmd} && rm -rf "{output_dir}"'

        script_info = create_run_script(
            cmd=cmd,
            job_name=args.job_name,
            job_length=args.job_length,
            nodes=args.nodes,
            cpus=args.cpus,
            memory=args.memory,
        )
        job_id, info_str = submit_run_script(script_info=script_info)
    else:
        run_sb_calc(args)

if __name__ == "__main__":
    main()
