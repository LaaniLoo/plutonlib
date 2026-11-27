import plutonlib.config as pc
import plutonlib.units as pl_units
import plutonlib.utils as pu
from plutonlib.obs_properties import arcsec_to_kpc, fwhm_to_sigma, convolve_sb,add_beam_noise,add_source_background

coord_systems = pc.coord_systems

from concurrent.futures import ThreadPoolExecutor, as_completed,ProcessPoolExecutor
# from astropy.convolution import convolve, Gaussian2DKernel  # Astropy convolutions
from dataclasses import dataclass, field
from typing import Dict, Any, List,Optional
from collections import defaultdict 
import h5py as h5py
import hdf5plugin

import numpy as np
import astropy.units as u 

import time
import glob
import os
from pathlib import Path

@dataclass
class HDF5Metadata:
    wdir: str
    load_output: int
    file_path: Optional[str] = None #not required, used for _load_from_file
    # sim_time: float #NOTE now done by the property
    dtype: str = "dbl.h5"
    # dataset_paths: Dict[str, str] #NOTE now done by the property

    t_load: float = 0
    geometry: str = "CARTESIAN"
    is_compressed: bool = False   
    is_conv: bool = False
    time_str: str = "0 Myr"
    extra_info: Dict[str, Any] = field(default_factory=dict)

    _sim_time: float = field(default=None, repr=False, init=False)
    _dataset_paths: Dict[str, str] = field(default=None, repr=False, init=False)

    @property
    def sim_time(self):
        if self._sim_time is None:
            self._load_from_file()
        return self._sim_time

    @sim_time.setter
    def sim_time(self,value):
        self._sim_time = value

    @property
    def dataset_paths(self):
        if self._dataset_paths is None:
            self._load_from_file()
        return self._dataset_paths

    def _load_from_file(self):
        """Assign file metadata attrs like sim_time, dataset paths etc"""
        if not os.path.isfile(self.file_path):
            raise FileNotFoundError(f"{self.file_path} not present locally, this is required for sim_time and dataset_paths")
        _h5_kwargs = dict(rdcc_nbytes=512*1024*1024, rdcc_nslots=2_000_003, rdcc_w0=0.75)
        try:
            data_file = h5py.File(self.file_path, "r", **_h5_kwargs)
        except BlockingIOError:
            is_written_out = pu.pluto_is_written_out(self.file_path, 3)
            if not self.is_compressed and not is_written_out:
                raise BlockingIOError(f"Cannot open {self.file_path}, still being written by PLUTO")
            print(f"File ({self.file_path}) still compressing, using default output")
            self.file_path = self.file_path.removesuffix(".compressed")
            data_file = h5py.File(self.file_path, "r", **_h5_kwargs)

        try:
            self._sim_time = data_file[f"Timestep_{self.load_output}"].attrs["Time"]
            file_vars = list(data_file[f"Timestep_{self.load_output}/vars"].keys())
            paths = {v: f"Timestep_{self.load_output}/vars/{v}" for v in file_vars}

            for group, prefix in (("node_coords", "nc"), ("cell_coords", "cc")):
                if group in data_file:
                    for dim in ("X", "Y", "Z"):
                        if dim in data_file[group]:
                            paths[f"{prefix}{dim.lower()}"] = f"{group}/{dim}"

            self._dataset_paths = paths
        finally:
            data_file.close()

    @classmethod
    def from_wdir(cls,wdir:str,grid_output:int) -> "HDF5Metadata":
        """
        Loads certain metadata from a single HDF5 file with minimal performance and memory impact,
        stores information in the HDF5Metadata dataclass.

        Parameters:
        -----------
        wdir : str
            Working directory where simulation files are located.
        grid_output : int
            Integer of which output file to load metadata from (e.g., 0 for data.0000.flt.h5).
        
        Returns:
        --------
        HDF5Metadata
            Dataclass containing:
            - file_path: Path to the HDF5 file (compressed or uncompressed)
            - sim_time: Simulation time at this output
            - dataset_paths: Dictionary mapping variable names to their HDF5 dataset paths
            - load_output: The output number loaded
            - geometry: Coordinate system geometry (default "CARTESIAN")
            - dtype: Data type string ("hdf5_float" or "hdf5_double")
            - is_compressed: Boolean indicating if file is compressed
        """
        n_outputs = get_file_outputs(wdir)  # reads .out log, cheap
        if grid_output > n_outputs:
            raise ValueError(f"output {grid_output} exceeds last recorded output ({n_outputs}) in {wdir}")
        
        dtype = get_output_dtype(wdir)        
        geometry = pc.get_geometry_gridout(wdir)

        base_file_path = os.path.join(wdir, f"data.{grid_output:04d}.{dtype}")
        compressed_file_path = base_file_path + ".compressed"
        is_compressed = os.path.isfile(compressed_file_path)
        file_path = compressed_file_path if is_compressed else base_file_path

        return cls( #HDF5Metadata should then assign simtime etc by itself using file path
            wdir=wdir,
            load_output=grid_output,
            file_path=file_path,
            dtype=dtype,
            is_compressed=is_compressed,
            geometry=geometry,
        )
    
@dataclass
class SBMetadata:
    wdir: str
    file_path: Path = field(init=False)
    avail_outputs: list[int] = field(init=False)
    angles_all: dict[int, list[list[int]]] = field(init=False)
    freqs: np.ndarray = field(init=False)        # GHz, union over all saved entries
    redshifts: np.ndarray = field(init=False)    # union over all saved entries
    attrs: dict = field(init=False)              # file-level metadata (pixel size, beam, plane, ...)

    def __post_init__(self):
        self.file_path = Path(self.wdir).expanduser() / "sbdata.h5"

        if not self.file_path.is_file():
            raise FileNotFoundError(f"{self.file_path} not present in {self.wdir}")

        h5_kwargs = dict(rdcc_nbytes=512 * 1024 * 1024, rdcc_nslots=2_000_003, rdcc_w0=0.75)
        with h5py.File(self.file_path, "r", **h5_kwargs) as data_file:
            self.avail_outputs = sorted(int(k) for k in data_file.keys() if k.isdigit())
            self.angles_all = {
                o: [[int(x) for x in k.strip("[]").split(",")] for k in data_file[str(o)].keys()]
                for o in self.avail_outputs
            }

            freqs, zs = [], []
            for o in self.avail_outputs:
                for entry in data_file[str(o)].values():
                    if "sb" in entry:                       # skip entries that were created but never completed
                        freqs.append(np.atleast_1d(entry.attrs["freqs"]))
                        zs.append(np.atleast_1d(entry.attrs["redshifts"]))
            self.freqs = np.unique(np.concatenate(freqs)) if freqs else np.array([])
            self.redshifts = np.unique(np.concatenate(zs)) if zs else np.array([])

            self.attrs = dict(data_file["metadata"].attrs) if "metadata" in data_file else {}

def get_file_outputs(wdir):
    """
    Gets number of simulation file outputs
    """
    is_dbl_h5 = os.path.isfile(os.path.join(wdir,r"dbl.h5.out"))
    is_flt_h5 = os.path.isfile(os.path.join(wdir,r"flt.h5.out"))
    is_dbl = os.path.isfile(os.path.join(wdir,r"dbl.out"))
    # print(is_dbl_h5,is_flt_h5,is_dbl)

    if is_dbl_h5 and is_flt_h5: #combination of float and double -> get max
        out_fnames = ["dbl.h5.out","flt.h5.out"]
        last_outputs = []
        for out_fname in out_fnames:
            file_path = os.path.join(wdir,out_fname)
            with open(file_path, "r") as f:
                last_outputs.append(int(f.readlines()[-1].split()[0]))
        last_output = max(last_outputs)

    elif is_dbl_h5 or is_flt_h5:
        out_fname = "dbl.h5.out" if is_dbl_h5 else "flt.h5.out" #assigns correct dtype for loading
        file_path = os.path.join(wdir,out_fname)
        with open(file_path, "r") as f:
            last_output = int(f.readlines()[-1].split()[0])

    elif is_dbl: #should be deprecated?
        out_fname = "dbl.out"
        file_path = os.path.join(wdir,out_fname)
        with open(file_path, "r") as f:
            last_output = int(f.readlines()[-1].split()[0])

    else:
        raise FileNotFoundError("Either .out is missing or file is not of type [flt.h5,dbl.h5,.dbl]")
    
    return last_output

def get_all_written_files(wdir):
    """
    gets the file names of all fully-written PLUTO outputs NOT including compressed files
    """
    written_outputs = get_file_outputs(wdir) + 1 #to fix indexing

    is_dbl_h5 = os.path.isfile(os.path.join(wdir,r"dbl.h5.out"))
    is_flt_h5 = os.path.isfile(os.path.join(wdir,r"flt.h5.out"))
    is_dbl = os.path.isfile(os.path.join(wdir,r"dbl.out"))

    # compressed_files = glob.glob(os.path.join(wdir,f"*.compressed")) #check if there exists a single compressed file
    # is_compressed = os.path.isfile(compressed_files[0]) if compressed_files else False

    if pu.is_dbl_and_flt(wdir): #combination of float and double -> get only float for analysis 
        dext = "flt.h5" 

        files = sorted(glob.glob(os.path.join(wdir,f'data.*.{dext}')))
    
    elif is_dbl_h5 or is_flt_h5:
        dext = "flt.h5" if is_flt_h5 else "dbl.h5" #assigns correct dtype for loading, preferentially load float

        files = sorted(glob.glob(os.path.join(wdir,f'data.*.{dext}')))
    
    elif is_dbl:
        dext = "dbl"         
        files = sorted(glob.glob(os.path.join(wdir,f'data.*.{dext}')))

    return files[:written_outputs]

def get_output_dtype(wdir):
    """Only requires .out and pluto.ini files to determine output type"""
    is_dbl_h5 = os.path.isfile(os.path.join(wdir,r"dbl.h5.out"))
    is_flt_h5 = os.path.isfile(os.path.join(wdir,r"flt.h5.out"))
    is_dbl = os.path.isfile(os.path.join(wdir,r"dbl.out"))

    if pu.is_dbl_and_flt(wdir): #combination of float and double -> get only float for analysis 
        return "flt.h5" 
    elif is_dbl_h5 or is_flt_h5:
        return "flt.h5" if is_flt_h5 else "dbl.h5" #assigns correct dtype for loading, preferentially load float
    elif is_dbl:
        return "dbl" 
    else:
        raise FileNotFoundError(f"No .out log file found in {wdir}; cannot determine dtype")

def get_sim_times(wdir):
    """gets all simulation times corresponding to a output file, also matches outputs that share the same simtime
    e.g output 10 = 10Myr

    Args:
        wdir (str): path to output files
    
    Returns:
        sim_times (dict): dict of output and corresponding simulation time
        sim_times_matched (dict): dict of matching output and simulation times 
    """
    sim_times = {}
    sim_times_matched = {}
    n_outputs = get_file_outputs(wdir)
    for output in range(1,n_outputs + 1):
        try:
            metadata = HDF5Metadata.from_wdir(wdir,output)
        except (FileNotFoundError,OSError) as e:
            print(e)

        sim_time = pl_units.code_to_usr_units("sim_time",metadata.sim_time,usr_ini_path = None)["conv_data_uuv"]
        
        if round(sim_time) == output:
            sim_times_matched[output] = sim_time
        sim_times[output] = sim_time

    return sim_times, sim_times_matched

#---Fluid data---#
def load_hdf5_lazy(wdir,grid_output,var_choice,load_slice = None):
    """
    Loads specific variables from a single HDF5 file output using metadata for efficient access.
    
    This function uses HDF5Metadata to locate datasets, then loads only the requested
    variables from the HDF5 file. Arrays are automatically transposed from PLUTO's [z,y,x]
    ordering to [x,y,z] ordering for compatibility.
    
    Parameters:
    -----------
    wdir : str
        Working directory where simulation files are located.
    load_output : int
        Integer of which output file to load (e.g., 0 for data.0000.flt.h5).
    var_choice : list or str
        List of variable names to load from the file (e.g., ['rho', 'prs', 'ncx', 'ncy']).
        Includes both field variables and coordinate arrays.
    load_slice : tuple, optional
        Array slice to load a subset of data instead of the full array (e.g., (slice(0,100), slice(0,50))).
        Slice is applied in [z,y,x] order before transposition.
    
    Returns:
    --------
    dict
        Dictionary containing:
        - sim_time: Simulation time at this output
        - {var_name}: Loaded and transposed arrays for each requested variable

    """
    
    metadata = HDF5Metadata.from_wdir(wdir=wdir,grid_output=grid_output)
    dataset_paths = metadata.dataset_paths

    file_data = {}
    file_data["sim_time"] = metadata.sim_time
    data_file = h5py.File(metadata.file_path, "r", 
            rdcc_nbytes=512 * 1024 * 1024, #was 512
            rdcc_nslots=2_000_003,
            rdcc_w0=0.75)
    
    try:
        vars_to_load = [v for v in metadata.dataset_paths if v in var_choice]
        for v in vars_to_load:
            if load_slice is not None: #load in chunks though slicing the data
                reversed_slice = tuple(load_slice[::-1])
                data_array = data_file[dataset_paths[v]][reversed_slice] # avail_vars[v] = 'rho': 'Timestep_16/vars/rho', load this dataset 
            else: #no slicing
                data_array = data_file[dataset_paths[v]][()]
            

            if data_array.ndim == 3: #NOTE this transposes z,y,x arrays into x,y,z arrays
                file_data[v] = (np.transpose(data_array, (2, 1, 0)))
                
            elif data_array.ndim == 2:
                file_data[v] = (np.transpose(data_array, (1, 0)))
            else:
                file_data[v] = data_array

    finally:
        data_file.close()

    return file_data

def load_fluid_hdf5(wdir,var_choice, grid_outputs=None,load_slice=None,usr_ini_path=None,conv=True):
    """
    Loads and optionally converts units of multiple HDF5 simulation outputs with metadata.
        
    Parameters:
    -----------
    wdir : str
        Working directory where simulation files are located.
    var_choice : list or str
        List (or single string) of variable names to load (e.g., ['rho', 'prs', 'ncx', 'ncy']).
    grid_output : tuple, int, or "last", optional
        Which outputs to load:
        - tuple: Load specific outputs (e.g., (0, 5, 10))
        - int: Load outputs from 0 to grid_output (inclusive)
        - "last": Load only the last available output
        - None: Load the last available output (default)
    load_slice : tuple, optional
        Array slice to load a subset of data (e.g., (slice(None, None, None), slice(None, None, None), 733)).
    usr_ini_path : str, optional
        INI file path to use for unit conversion e.g. ~/plutonlib/units/usr_units.ini
    conv : bool, optional
        If True, convert data from code units to user units (default True).
        If False, return raw code unit data.
    
    Returns:
    --------
    dict
        Dictionary with structure pluto_data[output] containing:
        - {var_name}: Arrays for each requested variable (converted or raw)
        - metadata: HDF5Metadata dataclass with additional fields:
            - t_load: Time taken to load this output (seconds)
            - time_str: Formatted time string (e.g., "$1.5 \\; [Myr]$")
            - sim_time: Simulation time in user units
            - is_conv: Boolean indicating if data was converted
    
    """
    
    t_start = time.time()
    var_choice = [var_choice] if isinstance(var_choice,str) else var_choice
    pluto_data = defaultdict(list)  # Stores variables for each D_file
    d_files = []
    tsteps = []
    
    n_outputs = get_file_outputs(wdir)
    if grid_outputs == None or grid_outputs == "last":
        grid_outputs = (n_outputs,)

    if isinstance(grid_outputs,int):
        grid_outputs = tuple(i for i in range(1,grid_outputs+1)) #create a tuple of outputs up to int e.g load all up to 10

    if isinstance(grid_outputs, int) and grid_outputs > n_outputs:
        raise ValueError(f"Trying to load more outputs ({grid_outputs}) than available ({n_outputs})")
    
    if isinstance(grid_outputs, tuple) and max(grid_outputs) > n_outputs:
        raise ValueError(f"Trying to load more outputs ({max(grid_outputs)}) than available ({n_outputs})")

    for output in grid_outputs:
        pluto_units = pl_units.PlutoUnits.from_definitions(defs=None, usr_ini_path=usr_ini_path)
        metadata = HDF5Metadata.from_wdir(wdir=wdir,grid_output=output)
        time_val = pl_units.code_to_usr_units("sim_time",metadata.sim_time,usr_ini_path=None)["conv_data_uuv"]
        time_unit = str(pluto_units.sim_time.usr_uv)
        time_str = f"${time_val:.2f} \\; [{time_unit}]$"
        basename = (os.path.basename(metadata.file_path))
        d_files.append('.'.join(basename.split('.')[:2]))
        tsteps.append(time_str)

        if not conv:
            pluto_data[output] = load_hdf5_lazy(wdir=wdir,grid_output=output,var_choice=var_choice,load_slice=load_slice)
            metadata.is_conv = False

        if conv:
            raw_data = load_hdf5_lazy(wdir=wdir,grid_output=output,var_choice=var_choice,load_slice=load_slice)
            metadata.is_conv = True
            def convert_var(var_name):
                conv = pl_units.code_to_usr_units(
                    var_name=var_name,
                    raw_data=raw_data[var_name],
                    usr_ini_path=usr_ini_path
                )
                return var_name, conv["conv_data_uuv"]
            
            file_results = {}
            with ThreadPoolExecutor() as exe:
                futures = [exe.submit(convert_var, v) for v in var_choice]
                for f in as_completed(futures):
                    v, conv_arr = f.result()
                    file_results[v] = conv_arr
            pluto_data[output] = file_results
            metadata.is_conv = True
        
        metadata.t_load = (round(time.time()-t_start,2))
        metadata.time_str = time_str
        metadata.sim_time = time_val
        pluto_data[output]["metadata"] = metadata
    return pluto_data

#---Particles---#
def get_particle_outputs(wdir,part_output=None):
    '''
    Gets the number of simulation particle file outputs
    
    :param wdir: working directory containing the particle files
    :param part_output: used to make a list of all particle file directories to load
    '''
    # part_files = []
    pattern = os.path.join(wdir, "particles.*.dbl")
    particle_paths = sorted(glob.glob(pattern), key=lambda f: int(f.split(".")[-2]))
    file_ext = particle_paths[0].split(".")[-1]
    n_outputs = int(particle_paths[-1].split(".")[-2])
    
    if part_output == None:
        return n_outputs

    if not particle_paths:
        raise FileNotFoundError(f"No files found that match `particles.` in {wdir}")

    if isinstance(part_output,int):
        part_output = tuple(i for i in range(1,part_output+1)) #create a tuple of outputs up to int e.g load all up to 10

    elif part_output == "last":
        part_output = (particle_paths[n_outputs],)

    max_output = max(part_output) if isinstance(part_output,tuple) else part_output
    if max_output > n_outputs:
        raise ValueError(f"Attempting to load output {max_output} when there are {n_outputs} outputs")

    loaded_files = [particle_paths[output_n] for output_n in part_output if output_n <= n_outputs]
    part_files = list(part_output)

    returns = {
        "n_outputs":n_outputs,
        "files":particle_paths,
        "loaded_files":loaded_files,
        "part_files": part_files,
    }
    return returns

def get_particle_file_header(line_):
    file_header = {}
    if line_.split()[1] != "PLUTO":
        hlist = line_.split()[1:]
        if hlist[0] == "field_names":
            vars_ = hlist[1:]
            t = tuple([hlist[0], vars_])
            file_header.update(dict([t]))
        elif hlist[0] == "field_dim":
            varsdim_ = [int(fd) for fd in hlist[1:]]
            t = tuple([hlist[0], varsdim_])
            file_header.update(dict([t]))
        elif hlist[0] == "shk_thresh":
            shk_thresh_list = [float(st) for st in hlist[1:]]
            t = tuple([hlist[0], shk_thresh_list])
            file_header.update(dict([t]))
        else:
            t = tuple(["".join(hlist[:-1]), hlist[-1]])
            file_header.update(dict([t]))

    return file_header

def read_particle_file(file_name):
    # print("Reading Particle Data file : %s"%self.fname)
    file_header = {}
    with open(file_name, "rb") as fp_:
        for l in fp_.readlines():
            try:
                ld = l.decode("ascii").strip()
                if ld.split()[0] == "#":
                    file_header.update(get_particle_file_header(ld))
                else:
                    break
            except UnicodeDecodeError:
                break
    tot_fdim = np.sum(np.array(file_header["field_dim"], dtype=int))
    HeadBytes_ = int(file_header["nparticles"]) * tot_fdim * 8
    with open(file_name, "rb") as fp_:
        scrh_ = fp_.read()
        data_str = scrh_[len(scrh_) - HeadBytes_ :]
    
    hdict = file_header
    returns = {"hdict":hdict,"data_str":data_str,"tot_fdim":tot_fdim}
    return returns

def load_particles(wdir,part_output=None):
    particle_data = defaultdict(list)  # Stores variables for each particle file
    var_map = {"tracer":"tr1","density":"rho","pressure":"prs"}

    particle_outputs = get_particle_outputs(wdir,part_output)
    loaded_files = particle_outputs["loaded_files"]
    part_files = particle_outputs["part_files"]

    for file_idx,file_name in enumerate(loaded_files): #used to loop over file path and particle file string
        part_file = part_files[file_idx]

        hdict = read_particle_file(file_name)['hdict']
        data_str  = read_particle_file(file_name)['data_str']
        tot_fdim = read_particle_file(file_name)['tot_fdim']

        hdict["field_names"] = [var_map.get(v,v) for v in hdict["field_names"]]
        vars_ = hdict["field_names"]

        endianess = "<"
        if hdict["endianity"] == "big":
            endianess = ">"
        dtyp_ = np.dtype(endianess + "dbl"[0])
        DataDict_ = hdict
        n_particles = int(DataDict_["nparticles"])
        data_ = np.frombuffer(data_str, dtype=dtyp_)

        fdims = np.array(hdict["field_dim"], dtype=int)

        if n_particles <= 0 and isinstance(part_output,tuple) and len(part_output) == 1: 
            print(DataDict_)
            raise AttributeError(f"Particle file {file_name} has nparticles = 0")

        elif n_particles <= 0:
            # print(f"Particle file {file_name} has nparticles = 0") #debug part files with nparticles = 0
            continue

        reshaped_data = data_.reshape(n_particles, tot_fdim)
        tup_ = []
        ind = 0
        field_data = {}
        for c, v in enumerate(vars_):
            v_data = reshaped_data[:, ind : ind + fdims[c]]
            if fdims[c] == 1:
                v_data = v_data.reshape((n_particles))
            field_data[v] = v_data
            tup_.append((v, v_data))
            ind += fdims[c]
        DataDict_.update(dict(tup_))
        particle_data[part_file] = DataDict_

    return particle_data

def load_all_particles_batched(wdir, existing_data=None, existing_times=None):
    n_outputs = get_particle_outputs(wdir)
    total_outputs = n_outputs + 1

    if existing_data is None:
        outputs = range(total_outputs)
        ptimes = np.zeros((total_outputs))
    else:
        existing_outputs = len(existing_times)
        outputs = range(existing_outputs, total_outputs)   # only the new ones
        ptimes = np.pad(existing_times, (0, total_outputs - existing_outputs),
                         mode="constant", constant_values=0.0)

    all_data = load_particles(wdir, part_output=tuple(outputs))   

    last_output = all_data[n_outputs]   
    total_particle_count = int(last_output["id"].astype(int).max())

    particle_data = {}
    for fname, fdim in zip(last_output["field_names"], last_output["field_dim"]):
        full_shape = [total_particle_count, total_outputs]
        if fdim != 1:
            full_shape.append(fdim)
        if existing_data is None:
            particle_data[fname] = np.full(full_shape, np.nan)
        else:
            os_ = existing_data[fname].shape
            pad_width = [(0, full_shape[0] - os_[0]), (0, full_shape[1] - os_[1])]
            if fdim != 1:
                pad_width.append((0, 0))
            particle_data[fname] = np.pad(existing_data[fname], pad_width,
                                           mode="constant", constant_values=np.nan)

    for o in outputs:
        if o not in all_data:
            continue
        po = all_data[o]
        ids = po["id"].astype(int)
        sort_index = np.argsort(ids, kind="heapsort")
        insert_ind = ids[sort_index] - 1
        for fname in po["field_names"]:
            particle_data[fname][insert_ind, o] = po[fname][sort_index]
        ptimes[o] = float(po["time"])

    return (particle_data, ptimes)

def save_particle_data_hdf5(wdir,force_check=True):

    zfp_kwargs = {"reversible": True}
    file_path = os.path.join(wdir,"particles.h5")

    resave = False
    existing_data = None
    existing_times = None

    if os.path.isfile(file_path): #if particles.h5 already exists and there are more outputs, update
        with h5py.File(file_path,"r") as f:
            if not force_check:
                # print(f"'force_check' = False, skipping particle update check, using existing particle data")
                return

            n_saved = f["time"][:].shape[0]
            part_outputs = get_particle_outputs(wdir=wdir)

            if part_outputs <= n_saved:
                print(f"Found {file_path}, exiting...")
                return

            resave = True
            print("New particle files found, resaving particles.h5...")
            existing_times = f["time"][:]                                   
            existing_data = {k: v[:] for k, v in f["particle_data"].items()}

    print(f"{file_path} not found, saving particle data to HDF5") if not resave else None #confusing print if resaving
    print("Loading all particle files...")
    particle_data_dict, particle_times = load_all_particles_batched(wdir,existing_data=existing_data, existing_times=existing_times)
    print("Particle files loaded")

    with h5py.File(file_path, "a") as particle_data_file:
        data_group = particle_data_file.require_group("particle_data")
        for k, v in particle_data_dict.items():

            #chunk to get all timesteps associated with n*1000 particles, fast multi-output loading
            # if v.ndim == 2:
            #     chunks = (min(v.shape[0], 1_000), v.shape[1])
            # elif v.ndim == 3:
            #     chunks = (min(v.shape[0], 1_000), v.shape[1], v.shape[2])

            # else:
            #     chunks = None

            if v.ndim == 2:
                chunks = (min(v.shape[0], 1_000), 1)
            elif v.ndim == 3:
                chunks = (min(v.shape[0], 1_000), 1, v.shape[2])
            else:
                chunks = None

            ds_maxshape = [None] * len(v.shape)
            # We create a dataset if it doesn't already exist
            if k in data_group:
                ds = data_group[k]
                # resize dataset if necessary
                ds.resize(v.shape)
            else:
                ds = data_group.create_dataset(
                    k,
                    shape=v.shape,
                    dtype=np.float32,
                    maxshape=ds_maxshape,
                    chunks = chunks,
                    **hdf5plugin.Zfp(**zfp_kwargs),
                )
            ds[...] = v.astype(np.float32)
        # get time dataset
        if "time" in particle_data_file:
            ds = particle_data_file["time"]
            # resize if necessary
            ds.resize(particle_times.shape)
        else:
            # create it if it doesn't already exist
            ds = particle_data_file.create_dataset(
                "time",
                shape=particle_times.shape,
                dtype=np.float32,
                maxshape=[None] * len(particle_times.shape),
                chunks = None,
                **hdf5plugin.Zfp(**zfp_kwargs),
            )
        ds[...] = particle_times.astype(np.float32)

    print(f"File saved to {file_path}")

def load_particles_hdf5(wdir,part_outputs = None,tr_cut = None,var_choice = None):
    """if output = int, load all particles up to output, if output = tuple, load just that particle output"""
    particle_data_path = os.path.join(wdir,"particles.h5")

    particle_dict = {}
    particle_times = None

    # particle_data_file = h5py.File(particle_data_path, "r")
    with h5py.File(particle_data_path,"r") as f:
        n_outpus = f["time"][:].shape[0]
        n_available_outputs = get_particle_outputs(wdir=wdir)  # int, total outputs on disk
        loaded_outputs = get_particle_outputs(wdir=wdir) if part_outputs is None else part_outputs

        if n_available_outputs >= n_outpus:
            print(f"particles.h5 only has {n_outpus} outputs saved, there are {n_available_outputs} outputs, consider resaving file.\n")

        if isinstance(loaded_outputs,tuple) and max(loaded_outputs) > n_outpus:
            raise IndexError(f"Trying to load output {max(loaded_outputs)}, when there are only {n_outpus} outputs saved")
        
        if isinstance(loaded_outputs,int) and loaded_outputs > n_outpus:
            raise IndexError(f"Trying to load output {loaded_outputs}, when there are only {n_outpus} outputs saved")

        available_vars = list(f["particle_data"].keys())
        if var_choice is None:
            selected_vars = available_vars
        else:
            selected_vars = [var_choice] if isinstance(var_choice, str) else list(var_choice)
            missing = set(selected_vars) - set(available_vars)
            if missing:
                raise KeyError(f"Requested var_choice {sorted(missing)} not in particle_data: {available_vars}")

        for var in selected_vars:
            dset = f["particle_data"][var]
            if part_outputs is None:
                particle_dict[var] = dset[:]
            elif isinstance(part_outputs, int):
                particle_dict[var] = dset[:, :part_outputs + 1] # (n_particles, 0:5) → 2D
            else:  # tuple
                particle_dict[var] = dset[:, list(part_outputs)]# specific columns

        particle_times = f["time"][:]
        particle_dict["particle_times"] = particle_times

    if tr_cut is not None:
        if "tr1" not in particle_dict:
            raise KeyError("tr_cut requires 'tr1' in var_choice (or var_choice=None) to filter on")
        tr_mask = particle_dict["tr1"] >= tr_cut
        for var in particle_dict:
            if var != "particle_times":
                particle_dict[var] = particle_dict[var][tr_mask]

    return particle_dict

#---Surface brightness----#
def _find_idx(saved, value, name):
    """Index of `value` in the saved axis, matched with isclose"""
    hits = np.flatnonzero(np.isclose(saved, value))
    if hits.size == 0:
        raise ValueError(f"{name} {value} not found, available: {list(saved)}")
    return int(hits[0])

def load_sb_hdf5(sdata,obs_props,grid_outputs,angles,redshift=None,all_freqs=False):
    """Loads unconvolved surface brightness from sbdata.h5, convolves to obs_props.target_resolution
    at one redshift, can save this data to simulation run dir using
    `plutonlib.surface_brightness.save_sb_hdf5`. Not that beam convolution is set using ObsProperties.convolve (bool)

    Args:
        sdata (SimulationData): SimulationData object: stored simulation data, wdir etc
        obs_props (ObsProperties): ObsProperties object: stores redsfhit,freqs etc
        grid_outputs (list): list of PLUTO grid outputs to load data for
        angles (nested list [[]]): nested list of 3D angles to load data for e.g. [[0,0,0],[0,0,90]]
        redshift (float, optional): which saved redshift to load, defaults to obs_props.redshift
        all_freqs (bool): use every freq saved in the file rather than obs_props.freqs
    Returns:
        sbdata: dict containing entires for log_sb, alpha etc from sbdata.h5, keyed as: sbdata[sdata][output][tuple(angle)]
    """
    file_path = os.path.join(sdata.wdir, f"sbdata.h5")
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"SB data file '{file_path}' does not exist")

    z = obs_props.redshift if redshift is None else redshift
    target_fwhm = obs_props.target_resolution.to(u.arcsec).value

    # print(f"Found {file_path}")
    with h5py.File(file_path, "r") as data_file:
        if data_file.attrs["run_name"] != sdata.run_name: 
            raise ValueError(f"File {file_path} does not have matching run_name attr, \n{dict(data_file.attrs)}")

        meta = data_file["metadata"]
        saved_fwhm = float(meta.attrs["target_resolution_arcsec"])
        saved_pix = float(meta.attrs["pixel_size_kpc"])
        if target_fwhm < saved_fwhm and not np.isclose(target_fwhm, saved_fwhm):
            raise ValueError(f"Requested beam {target_fwhm}\" is finer than the saved {saved_fwhm}\"")

        grid = data_file["grid"][obs_props.plane]
        grid_data = {k: grid[k][()] for k in ("grid_x", "grid_y", "grid_mx", "grid_my")}

        avail_outputs = [int(k) for k in data_file.keys() if k.isdigit()]
        angles_all = {
            o: [[int(x) for x in k.strip("[]").split(",")] for k in data_file[str(o)].keys()]
            for o in avail_outputs
        }

        used_freqs = None
        sb_data = {}
        for output in grid_outputs:
            if str(output) not in data_file:
                raise ValueError(f"Output {output} not found in {file_path}\n Available outputs: {avail_outputs}")

            sb_data.setdefault(output, {})
            for angle_set in angles:
                key = str(list(angle_set))
                if key not in data_file[str(output)]:
                    raise ValueError(f"Angles {angle_set} not found for output {output}")

                entry = data_file[str(output)][key]
                entry_freqs = np.asarray(entry.attrs["freqs"], dtype=float)
                entry_z = np.asarray(entry.attrs["redshifts"], dtype=float)

                freqs = entry_freqs if all_freqs else obs_props.freqs.to(u.GHz).value
                freq_idx = [_find_idx(entry_freqs, f, "freq") for f in freqs]
                kz = _find_idx(entry_z, z, "redshift")
                used_freqs = freqs if used_freqs is None else used_freqs

                raw = entry["sb"][:, :, :, kz:kz + 1]          # (nx, ny, n_f, 1), reads one redshift only
                detection_lim = None #telescope detection limit set some level above the noise
                if obs_props.convolve:
                    sb_z = convolve_sb(
                        sb=raw,
                        obs_props=obs_props,
                        saved_fwhm=saved_fwhm,
                        saved_pix_kpc=saved_pix
                    )[:, :, :, 0]  # (nx, ny, n_f)
                else:
                    sb_z = raw[:, :, :, 0].astype(float)

                if obs_props.convolve and obs_props.noise_rms is not None: #adding signal noise
                    sb_z = add_beam_noise(
                        sb=sb_z,
                        obs_props=obs_props,
                        redshift=z,
                        pixel_kpc=saved_pix
                    )

                    print(f"adding noise to signal with rms = {obs_props.noise_rms} mJy/beam")
                    detection_lim = obs_props.noise_sigma_cut * obs_props.noise_rms     # scalar, mJy/beam
                    sb_z = np.where(sb_z > detection_lim, sb_z, np.nan)
                    
                #compute log sb and spectral index, ignore errors 
                with np.errstate(divide="ignore", invalid="ignore"):
                    log_sb_vals = {f: np.log10(sb_z[:, :, i]).T for f, i in zip(freqs, freq_idx)}   # (ny, nx)
                    if len(freqs) == 1:
                        log_sb_vals = log_sb_vals[freqs[0]]
                    alpha = None
                    n_pairs = len(entry_freqs) // 2

                    if len(freqs) % 2 != 0:
                        print(f"Note: {len(freqs)} freqs given, freqs[{len(freqs)-1}]={freqs[-1]} GHz has no pair, skipping alpha for it")

                    if n_pairs > 0:
                        alpha = {}
                        for p in range(n_pairs):
                            f_a, f_b = float(entry_freqs[2 * p]), float(entry_freqs[2 * p + 1])
                            alpha[(f_a, f_b)] = (
                                (np.log10(sb_z[:, :, 2 * p]).T - np.log10(sb_z[:, :, 2 * p + 1]).T)
                                / (np.log10(f_a) - np.log10(f_b))
                            )

                obs_properties = {
                    **grid_data,
                    "delta_r": meta.attrs["delta_r"], "omega_beam": obs_props.omega_beam.to(u.arcsec**2).value,
                    "ray_depth_min": meta.attrs["ray_depth_min"], "ray_depth_max": meta.attrs["ray_depth_max"],
                    "rot_mat": entry["rot_mat"][()],
                    # "gaussian_kernel": kernel_arr,
                    "redshift": z, "pixel_size_kpc": saved_pix,
                }

                sb_data[output][tuple(angle_set)] = {
                    "sb": sb_z,
                    "obs_properties": obs_properties,
                    "log_sb": log_sb_vals,
                    "detection_lim": detection_lim,
                    "rms": obs_props.noise_rms,
                    "alpha": alpha,   # {(f_first, f_second): (ny, nx) array} or None
                }

    return {"metadata": {"angles": angles, "angles_all": angles_all, "freqs": used_freqs, "redshift": z},
            **{sdata: sb_data}}
