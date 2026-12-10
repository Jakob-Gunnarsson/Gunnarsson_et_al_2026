"""Load CMIP6 fields and model-specific ocean geometry."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Mapping, Optional, Sequence
import numpy as np
import xarray as xr

from preprocessing.grid import (
    DepthArg,
    DepthKeep,
    _broadcast_like_reference,
    _deduplicate_names,
    _finalize_loaded_dataset,
    _find_bounds_dim,
    _mask_like_reference,
    _open_standardized,
    _path_string,
    _reference_3d_variable_name,
    _standardize_dataarray,
    match_files,
    truncate_to_depth,
)

from preprocessing.load_observations import (
    DEFAULT_EN4_VARIABLES,
    _add_regular_grid_areacello,
    _convert_en4_to_teos10,
    _is_en4_path,
    _load_en4_main_dataset,
)

LOGGER = logging.getLogger(__name__)

RHO0 = 1035.0

DEFAULT_CMIP6_VARIABLES: tuple[str, ...] = ("thetao", "so", "zos")

def _first_file_token(filepath: str | Path) -> str:
    return Path(filepath).stem.split("_")[0].lower()

def _find_cell_metric_files(
    root: str,
    variable: str,
    year: int,
) -> list[str]:
    """Find annual or static CMIP6 cell-metric files."""

    # Preferred: one monthly file for the requested year.
    files = match_files(
        f"{root}/*/{variable}*{year}01-{year}12.nc"
    )
    if files:
        return files

    # Fixed ocean field.
    files = match_files(
        f"{root}/*/{variable}_Ofx_*.nc"
    )
    if files:
        return files

    # Less common generic fixed-field naming.
    return match_files(
        f"{root}/*/{variable}_fx_*.nc"
    )

def _derive_thkcello_from_bounds(ds: xr.Dataset) -> xr.DataArray:
    if "lev_bounds" not in ds:
        raise KeyError("Cannot derive thkcello because 'lev_bounds' is missing.")

    bounds = ds["lev_bounds"]
    bounds_dim = _find_bounds_dim(bounds)
    if bounds_dim is None:
        raise ValueError("Could not determine the bounds dimension of 'lev_bounds'.")

    upper = bounds.isel({bounds_dim: 0}, drop=True)
    lower = bounds.isel({bounds_dim: 1}, drop=True)
    thickness = lower - upper

    if "time" in thickness.dims:
        thickness = thickness.isel(time=0, drop=True)

    return _broadcast_like_reference(ds, thickness)

def _add_thkcello(
    ds: xr.Dataset,
    path: str | Path,
    year,
    *,
    combine: str,
    parallel: bool,
    compat: str,
    chunks: Optional[Mapping[str, int]],
) -> xr.Dataset:
    """Ensure that ``thkcello`` exists, deriving it when necessary."""
    if "thkcello" in ds:
        thkcello = ds["thkcello"]
    else:
        root = _path_string(path)
        thkcello_files = _find_cell_metric_files(root, "thkcello", year)
        masscello_files = _find_cell_metric_files(root, "masscello", year)
        volcello_files = _find_cell_metric_files(root, "volcello", year)

        if thkcello_files:
            ds_thkcello = _open_standardized(
                thkcello_files, combine=combine, parallel=parallel, compat=compat, chunks=chunks
            )
            thkcello = ds_thkcello["thkcello"]
        elif masscello_files:
            ds_mass = _open_standardized(
                masscello_files, combine=combine, parallel=parallel, compat=compat, chunks=chunks
            )
            masscello = _standardize_dataarray(ds_mass["masscello"])
            ds["thkcello"] = _mask_like_reference(
                ds, _broadcast_like_reference(ds, masscello / RHO0)
            )
            return ds
        elif volcello_files and "areacello" in ds:
            ds_vol = _open_standardized(
                volcello_files, combine=combine, parallel=parallel, compat=compat, chunks=chunks
            )
            volcello = _standardize_dataarray(ds_vol["volcello"])
            thkcello = (volcello / ds["areacello"]).rename("thkcello")
            thkcello.attrs.update(
                {
                    "long_name": "ocean cell thickness",
                    "units": "m",
                    "source": "derived from volcello / areacello",
                }
            )
        else:
            ds["thkcello"] = _mask_like_reference(ds, _derive_thkcello_from_bounds(ds))
            return ds

    thkcello = _standardize_dataarray(thkcello)
    for dim in ("y", "x"):
        if dim in thkcello.dims and dim in ds.dims and thkcello.sizes[dim] != ds.sizes[dim]:
            raise ValueError(f"Thickness {dim} dimension does not match tracer grid")
    # Static and monthly files can differ slightly in their level coordinates.
    if "lev" in thkcello.dims and "lev" in ds.dims and thkcello.sizes["lev"] == ds.sizes["lev"]:
        thkcello = thkcello.assign_coords(lev=ds["lev"])
    ds["thkcello"] = _mask_like_reference(ds, _broadcast_like_reference(ds, thkcello))
    return ds

def _add_areacello(
    ds: xr.Dataset,
    path: str | Path,
    *,
    combine: str,
    parallel: bool,
    compat: str,
    chunks: Optional[Mapping[str, int]],
) -> xr.Dataset:
    if "areacello" in ds:
        ds["areacello"] = _standardize_dataarray(ds["areacello"])
        return ds

    files = match_files(f"{_path_string(path)}/*/areacello*.nc")
    if not files:
        return ds

    ds_area = _open_standardized(files, combine=combine, parallel=parallel, compat=compat, chunks=chunks)
    ds["areacello"] = _standardize_dataarray(ds_area["areacello"])
    return ds

def _apply_gfdl_depth_correction(
    ds: xr.Dataset,
    path: str | Path,
    *,
    combine: str,
    parallel: bool,
    compat: str,
    chunks: Optional[Mapping[str, int]],
) -> xr.Dataset:
    root = _path_string(path)
    if "GFDL" not in root or "thkcello" not in ds or "zos" not in ds:
        return ds

    deptho_files = match_files(f"{root}/*/deptho*.nc")
    if not deptho_files:
        return ds

    ds_deptho = _open_standardized(
        deptho_files,
        combine=combine,
        parallel=parallel,
        compat=compat,
        chunks=chunks,
    )
    ds["deptho"] = _standardize_dataarray(ds_deptho["deptho"])

    reference_name = _reference_3d_variable_name(ds)
    corrected = ds["thkcello"] * (ds["deptho"] + ds["zos"]) / ds["deptho"]
    if reference_name is not None:
        corrected = corrected.transpose(*ds[reference_name].dims)
    ds["thkcello"] = corrected
    return ds

def _requested_monthly_cmip6_variables(path: str | Path, variables: Sequence[str]) -> tuple[str, ...]:
    requested = set(variables)
    requested.update({"thkcello", "masscello", "volcello"})

    # GFDL thickness correction needs sea surface height.
    if "GFDL" in _path_string(path):
        requested.add("zos")

    return tuple(sorted(requested))

def _load_cmip6_main_dataset(
    path: str | Path,
    year: int,
    variables: Sequence[str],
    *,
    combine: str,
    parallel: bool,
    compat: str,
    chunks: Optional[Mapping[str, int]],
    decode_times=None,
) -> Optional[xr.Dataset]:
    pattern = f"{_path_string(path)}/*/*Omon*_{year}01-{year}12.nc"
    candidates = match_files(pattern)
    if not candidates:
        return None

    allowed = {name.lower() for name in _requested_monthly_cmip6_variables(path, variables)}
    selected_files = [filepath for filepath in candidates if _first_file_token(filepath) in allowed]
    if not selected_files:
        return None

    return _open_standardized(
        selected_files,
        combine=combine,
        parallel=parallel,
        compat=compat,
        chunks=chunks,
        decode_times=decode_times,
    )

def load_cmip6(
    path: str | Path,
    year: int,
    depth: DepthArg = "full",
    variables: Optional[Sequence[str]] = None,
    *,
    keep: DepthKeep = "above",
    combine: str = "by_coords",
    parallel: bool = False,
    compat: str = "no_conflicts",
    chunks: Optional[Mapping[str, int]] = None,
    corrected_metrics: bool = True,
    decode_times=None,
) -> Optional[xr.Dataset]:
    is_en4 = _is_en4_path(path)
    default_variables = DEFAULT_EN4_VARIABLES if is_en4 else DEFAULT_CMIP6_VARIABLES
    requested = _deduplicate_names(variables or default_variables)

    try:
        if is_en4:
            ds = _load_en4_main_dataset(
                path,
                year,
                requested,
                combine=combine,
                parallel=parallel,
                compat=compat,
                chunks=chunks,
            )
            ds = ds.chunk({"time": 12, "lev": 42, "y": 87, "x": 180})
        else:
            ds = _load_cmip6_main_dataset(
                path,
                year,
                requested,
                combine=combine,
                parallel=parallel,
                compat=compat,
                chunks=chunks,
                decode_times=decode_times,
            )
    except Exception:
        LOGGER.exception("Failed to open files from %s for year %s.", path, year)
        return None

    if ds is None:
        LOGGER.warning("No matching files found in %s for year %s.", path, year)
        return None

    try:
        if is_en4:
            ds = _convert_en4_to_teos10(ds)
            ds = _add_regular_grid_areacello(ds, source_name="EN4")
        else:
            ds = _add_areacello(
                ds,
                path,
                combine=combine,
                parallel=parallel,
                compat=compat,
                chunks=chunks,
            )
            if corrected_metrics and 'MCM-UA-1-0' in Path(path).parts:
                # The published ocean area is incorrectly scaled. Keep its
                # ocean mask and use the native latitude/longitude bounds.
                lat = ds['lat_bounds']
                lon = ds['lon_bounds']
                lat_bounds = _find_bounds_dim(lat)
                lon_bounds = _find_bounds_dim(lon)
                south, north = (lat.isel({lat_bounds: i}, drop=True) for i in (0, 1))
                west, east = (lon.isel({lon_bounds: i}, drop=True) for i in (0, 1))
                longitude_width = abs((east - west + 180) % 360 - 180)
                area = (6371000.0 ** 2 * abs(np.sin(np.deg2rad(north)) - np.sin(np.deg2rad(south)))
                        * np.deg2rad(longitude_width)).where(ds['areacello'].notnull())
                area.attrs = dict(ds['areacello'].attrs)
                area.attrs['comment'] = 'Spherical area from native bounds; radius 6371000 m; original ocean mask'
                ds['areacello'] = area.transpose('y', 'x')

        ds = _add_thkcello(
            ds,
            path,
            year,
            combine=combine,
            parallel=parallel,
            compat=compat,
            chunks=chunks,
        )

        if corrected_metrics and 'MIROC6' in Path(path).parts:
            # COCO4.9 uses sigma layers over z layers and a separate bottom
            # boundary layer. Retain the published partial and bottom layers.
            count = int(ds['nsigma'].item())
            sigma = ds['sigma_bnds'].isel(lev=slice(0, count))
            bounds_dim = _find_bounds_dim(sigma)
            sigma_width = sigma.isel({bounds_dim: 0}, drop=True) - sigma.isel({bounds_dim: 1}, drop=True)
            sigma_depth = np.minimum(ds['depth'], ds['depth_c'])
            upper = sigma_width * (sigma_depth + ds['eta'])
            upper = upper.where(ds['thkcello'].isel(lev=slice(0, count)).notnull())
            thickness = xr.concat([upper, ds['thkcello'].isel(lev=slice(count, None))], dim='lev')
            thickness = thickness.transpose(*ds['thkcello'].dims)
            thickness.attrs = dict(ds['thkcello'].attrs)
            thickness.attrs['comment'] = 'CF sigma-z upper layers from monthly eta; fixed z and bottom layers'
            ds['thkcello'] = thickness

        ds = _apply_gfdl_depth_correction(
            ds,
            path,
            combine=combine,
            parallel=parallel,
            compat=compat,
            chunks=chunks,
        )

        ds = truncate_to_depth(ds, depth, path, keep=keep)
        ds = _finalize_loaded_dataset(ds, requested)
    except Exception:
        LOGGER.exception("Failed while post-processing dataset from %s.", path)
        return None

    return ds

load_CMIP6 = load_cmip6
