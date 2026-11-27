import plutonlib.config as pc

import os
import time
import importlib
from glob import glob 
import psutil
import h5py
import math

from astropy import units as u
import multiprocessing

def py_reload(module):
    if isinstance(module,str):
        module_name = module
    else:
        module_name = module.__name__

    module = importlib.import_module(module_name) #, package=None
    importlib.reload(module)

    print(f"{module_name} Last Saved:",time.ctime(os.path.getmtime(module.__file__))) # Checks last modification time

def py_reload_all():
    is_path = os.path.isdir(pc.SRC_PATH)
    if not is_path:
        raise FileNotFoundError(f"Cannot locate src path, currently set to: {pc.SRC_PATH}")
    
    for f in glob(str(pc.SRC_PATH) + '/*.py'):
        py_file = f.split("/")[6]
        module_name = "plutonlib." + py_file.split(".py")[0]

        module = importlib.import_module(module_name) #, package=None
        importlib.reload(module)

        print(f"{module_name} Last Saved:",time.ctime(os.path.getmtime(module.__file__))) # Checks last modification time

def _slice_to_hashable(slice_obj):
    """Convert slice object to hashable tuple representation"""
    if slice_obj is None:
        return None
    if isinstance(slice_obj, slice):
        return ('slice', slice_obj.start, slice_obj.stop, slice_obj.step)
    if isinstance(slice_obj, tuple):
        return tuple(_slice_to_hashable(s) for s in slice_obj)
    return slice_obj

def _hashable_to_slice(hashable_obj):
    """Convert hashable tuple representation back to slice object"""
    if hashable_obj is None:
        return None
    if isinstance(hashable_obj, tuple) and len(hashable_obj) == 4 and hashable_obj[0] == 'slice':
        return slice(hashable_obj[1], hashable_obj[2], hashable_obj[3])
    if isinstance(hashable_obj, tuple):
        return tuple(_hashable_to_slice(s) for s in hashable_obj)
    return hashable_obj

def is_num_or_str(x):
    try:
        x = float(x)
        return int(x) if x.is_integer() else x
    except ValueError:
        return x

def is_dbl_and_flt(wdir):
    """
    Checks pluto.ini to see if sim outputs both dbl and flt h5 files
    """
    ini_grid_output = pc.pluto_ini_info(sim_dir = wdir)["ini_grid_output"]
    dbl = ini_grid_output["dbl.h5_freq"]
    flt = ini_grid_output["flt.h5_freq"]
    is_dbl = True if dbl != 0 else False
    is_flt = True if flt != 0 else False

    if is_dbl and is_flt:
        return True
    else:
        return False

def guess_arr_type(coord_name):

    if not isinstance(coord_name, str):
        raise TypeError(f"coord_name must be string, got {type(coord_name)}")
    
    # Direct mapping: check if it matches any known pattern
    coord_patterns = {
        'nc': ['ncx', 'ncy', 'ncz'],
        'cc': ['ccx', 'ccy', 'ccz'],
        'e': ['ex', 'ey', 'ez'],
        'm': ['mx', 'my', 'mz'],
        'd': ['dx', 'dy', 'dz'],
    }
    
    for arr_type, coords in coord_patterns.items():
        if coord_name in coords:
            return arr_type
    
    # If it's x1/x2/x3 or unrecognized, return None (default)
    if coord_name in ['x1', 'x2', 'x3']:
        return None
    
    # If we get here, it's unrecognized
    raise ValueError(f"Unrecognized coordinate name: '{coord_name}'. "
                    f"Expected one of: {[c for coords in coord_patterns.values() for c in coords] + ['x1', 'x2', 'x3']}")

def get_coord_names(arr_type = "nc",coord = None):
    coord_prefixes = {
    "e":  ["ex",  "ey",  "ez"],
    "m":  ["mx",  "my",  "mz"],
    "d":  ["dx",  "dy",  "dz"],
    # "x":  ["x1",  "x2",  "x3"],
    "nc": ["ncx", "ncy", "ncz"],
    "cc": ["ccx", "ccy", "ccz"],
    None: ["x1",  "x2",  "x3"],  # default if None
    }

    if arr_type not in coord_prefixes:
        raise KeyError(f"{arr_type} not recognised array type, see {coord_prefixes}")

    # Get the correct coordinate labels, defaults to mx ...
    coords = coord_prefixes.get(arr_type, ["x1", "x2", "x3"])
    x, y, z = coords
    coord_idx = {"x1":0,"x2":1,"x3":2}

    if not coord:
        return x,y,z  
    else:
        return coords[coord_idx[coord]]

def map_coord_name(var):
    """
    Allows any coordinate convention to be mapped to PLUTOs coordinates (x1,x2,x3)
    """
    coord_map = {
    'ncx': 'x1', 'ncy': 'x2', 'ncz': 'x3',
    'ccx': 'x1', 'ccy': 'x2', 'ccz': 'x3',
    'ex': 'x1', 'ey': 'x2', 'ez': 'x3',
    'mx': 'x1', 'my': 'x2', 'mz': 'x3',
    'dx': 'x1', 'dy': 'x2', 'dz': 'x3',
    'x': "x1","y": "x2","z": "x3",
    }
    
    return coord_map.get(var, var)

def unmap_coord_name(coord):
    arr_type = guess_arr_type(coord)
    if arr_type:
        if coord.startswith(arr_type) and coord[-1] in ('x', 'y', 'z'):
            return coord

        axis_map = {
            'x1': 'x',
            'x2': 'y',
            'x3': 'z',
        }

        return f"{arr_type}{axis_map.get(coord, coord)}"
    else:
        return coord    

def is_coord(var):
    mapped_var = map_coord_name(var)
    is_coord = True if mapped_var in ("x1","x2","x3") else False

    return is_coord

def pluto_is_written_out(file,chk_time):
    """
    Checks if PLUTO output is fully written as sometimes even if in .dbl.out the cluster hasn't fully written the file 
    """
    if not os.path.exists(file):
        return False
    
    s0 = os.path.getsize(file)
    time.sleep(chk_time)
    s1 = os.path.getsize(file)
    if s1 == s0:
        return True
    else:
        return False
    
def inspect_pluto_h5(file):
    """
    Displays shape and size (in GB) of PLUTO HDF5 file datasets
    """
    with h5py.File(file,"r") as f:
        def dset_info(name,obj):
            if isinstance(obj,h5py.Dataset):
                print(f"{name} size: {obj.nbytes / 1e9:.2f} GB, Shape: {obj.shape}")

        f.visititems(dset_info)

def h5_attrs(val, pre, out, has_children):
    """Print attributes attached to a group or dataset."""
    attrs = list(val.attrs.items())
    for i, (akey, aval) in enumerate(attrs):
        is_last_attr = (i == len(attrs) - 1) and not has_children
        connector = '└── ' if is_last_attr else '├── '
        out += pre + connector + f'@{akey} = {aval}\n'
    return out

def h5_tree(val, pre='', out=""):
    length = len(val)
    for key, val in val.items():
        length -= 1
        is_last = (length == 0)
        connector = '└── ' if is_last else '├── '
        cont_pre = pre + ('    ' if is_last else '│   ')

        if type(val) == h5py._hl.group.Group:
            out += pre + connector + key + "\n"
            out = h5_attrs(val, cont_pre, out, has_children=len(val) > 0)
            out = h5_tree(val, cont_pre, out)
        else:
            out += pre + connector + key + f' {val.shape} {val.dtype}\n'
            out = h5_attrs(val, cont_pre, out, has_children=False)
    return out

def display_h5_tree(filename):
    """Wraps h5_tree to also show the root/file-level attributes."""
    with h5py.File(filename, "r") as file:
        out = ""
        out += file.filename + "\n"
        out = h5_attrs(file, '', out, has_children=len(file) > 0)
        out = h5_tree(file, '', out)
    print(out)

def ergs_to_watt(val):
    conv_unit = u.W
    original_unit = (u.erg / u.s)
    conv_value = original_unit.to(conv_unit)
    return val * conv_value

def gcm3_to_kgm3(val):
    conv_unit = (u.kg/u.m**3)
    original_unit = (u.g / u.cm**3)
    conv_value = original_unit.to(conv_unit)
    return (val * conv_value)

def setup_workers(n_tasks,task_req_mem = 30,memory = None):
    """Calculates the number of workers for a given task with a given required per task memory

    Args:
        n_tasks (int): number of tasks to calculate
        task_req_mem (float, optional): Amount of memory it takes for one task. Defaults to 30.
        memory (float, optional): Extra memory arg, use only if psutil doesn't report correct mem value. Defaults to None.

    Returns:
        int: Number of workers
    """
    req_mem = math.ceil(task_req_mem)*1.05 #add an extra 10% of headroom
    per_task_bytes =  req_mem * 1024**3 #rounds up and conv to int
    avail_bytes = memory * 1024**3 if memory is not None else psutil.virtual_memory().available
    max_workers_by_mem = max(1, avail_bytes // per_task_bytes)
    n_workers = min(n_tasks, multiprocessing.cpu_count(), max_workers_by_mem)
    print(f"{avail_bytes / 1024**3:.1f} Gb available, using {n_workers} workers with {per_task_bytes / 1024**3:.1f} Gb each")

    return int(n_workers)
