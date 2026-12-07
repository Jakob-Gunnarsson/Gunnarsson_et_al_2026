"""Compatibility imports for the original loading interface."""
from preprocessing.grid import match_files, standardize_dataset, truncate_to_depth, _finalize_loaded_dataset
from preprocessing.load_cmip6 import load_cmip6, load_CMIP6, _add_areacello, _add_thkcello
from preprocessing.load_observations import load_obs, load_OBS, load_ecco
