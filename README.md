# Global stratification diagnostics for CMIP6

Scripts to compute ocean stratification diagnostics for 26 CMIP6 models and gridded observational products EN4, IAP and ECCO.

This repository provides scripts used for computations and figures in the manuscript Gunnarsson et al (2026) Ocean Stratification Biases from Surface to Seafloor in CMIP6 Historical Simulations.


## Inputs and software
Use Python 3.11 and install the required packages:

```sh
pip install -r requirements.txt
```

Set the input data root:

```sh
export CMIP6_DATA=/path/to/data
```


Organize annual NetCDF files containing monthly values as follows:

```text
$CMIP6_DATA/
  MODEL/historical/MEMBER/{thetao,so,areacello,thkcello,...}/
  MODEL/piControl/MEMBER/{thetao,so,areacello,thkcello,...}/
  EC-Earth3/historical/MEMBER/{thetao,so,...}/
  observations/{EN4,IAP,ECCO}/
```

Each variable directory contains annual NetCDF files with monthly data, or fixed geometry files. Keep the archived CMIP6 filenames; annual filenames must identify the calendar year.

The model list, historical ensemble and archived grid, known historical versions, and piControl periods and members are in `datasets.csv`.


## Calculations

Reusable diagnostic functions are in `diagnostics/`; batch calculations are in `analysis/`. In `preprocessing/`, `load_cmip6.py` handles model fields and geometry, `load_observations.py` handles EN4, IAP and ECCO, and `grid.py` contains shared grid operations.

Run from the repository root. Unless a model or year is specified, each calculation processes the manuscript sources and periods.

```sh
# Historical global DCOM and N²; also assemble 1850–2014 and 1992–2014 tables.
python -m analysis.compute_global_dcom_n2

# Geometry, decomposition, normalization and model ranking.
python -m analysis.compute_depth_decomposition
python -m analysis.compute_geometry_normalization

# Model and observation density profiles.
python -m analysis.compute_density_profiles

# Density anomalies and their high–low group composite.
python -m analysis.compute_density_anomaly
python -m analysis.compute_regridded_density
python -m analysis.compute_density_composite

# Local DCOM and composites 
python -m analysis.compute_local_dcom
python -m analysis.compute_local_composite
python -m analysis.compute_observation_local_dcom

# Supplementary analysis.
python -m analysis.compute_picontrol_dcom
python -m analysis.compute_ec_earth_ensemble --start 1992 --end 2014
python -m analysis.compute_amoc_correlation

```


```text
outputs/
  global/          annual diagnostics, assembled tables, volume centers and normalized tables
  decomposition/   annual and assembled upper/deep components
  profiles/        density-profile inputs and assembled profiles
  density/         annual anomalies, regridded fields and composites
  local/           annual local DCOM, model climatologies and observations
  picontrol/       annual piControl checkpoints and coverage reports
  ensemble/        EC-Earth3 ensemble checkpoints
  supplementary/   supplementary tables and observational climatologies
  final_figures/   main and supplementary PDFs
```

## Figures

All manuscript figures can be reproduced from the included derived data without downloading CMIP6 input datasets:

```sh
python -m figures.figure1
python -m figures.figure2
python -m figures.figure3
python -m figures.figure4
python -m figures.supplementary_global
python -m figures.supplementary_local_models
python -m figures.supplementary_observation_maps
python -m figures.supplementary_persistence
python -m analysis.compute_amoc_correlation --plot-only
```

Figure scripts write to `outputs/final_figures/`; the AMOC figure is written to `outputs/amoc/`.

