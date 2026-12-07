"""Shared coordinate and grid operations."""
from __future__ import annotations

import glob
import logging
from pathlib import Path
from typing import Iterable, Literal, Mapping, Optional, Sequence
import numpy as np
import xarray as xr

LOGGER = logging.getLogger(__name__)

CANONICAL_COORDS = (
    "time",
    "lev",
    "x",
    "y",
    "lon",
    "lat",
    "bnds",
    "vertex",
    "lev_bounds",
    "lon_bounds",
    "lat_bounds",
    "time_bounds",
)

# Coordinate alias definitions adapted from xMIP and modified for this study.
# Copyright 2022 xMIP Contributors; https://github.com/jbusecke/xMIP (Apache-2.0).
DIMENSION_ALIASES: dict[str, tuple[str, ...]] = {
    "x": ("i", "ni", "xh", "nlon", "longitude", "lon"),
    "y": ("j", "nj", "yh", "nlat", "latitude", "lat"),
    "lev": ("k", "deptht", "olevel", "zlev", "olev", "depth", "depth_std"),
    "bnds": ("axis_nbounds", "d2", "nbnd", "nbnds", "nv"),
    "vertex": ("nvertex", "vertices", "nvertices", "nb"),
}

COORDINATE_ALIASES: dict[str, tuple[str, ...]] = {
    "lon": ("longitude", "nav_lon", "XC"),
    "lat": ("latitude", "nav_lat", "YC"),
    "lev_bounds": ("Z_bnds", "deptht_bounds", "lev_bnds", "olevel_bounds", "zlev_bnds", "depth_bnds"),
    "lon_bounds": (
        "XC_bnds",
        "bounds_lon",
        "bounds_nav_lon",
        "lon_bnds",
        "x_bnds",
        "vertices_longitude",
        "longitude_bnds",
    ),
    "lat_bounds": (
        "YC_bnds",
        "bounds_lat",
        "bounds_nav_lat",
        "lat_bnds",
        "y_bnds",
        "vertices_latitude",
        "latitude_bnds",
    ),
    "time_bounds": ("time_bnds",),
}

VARIABLE_ALIASES: dict[str, tuple[str, ...]] = {
    "thetao": ("THETA", "temperature"),
    "so": ("SALT", "salinity", "absolute_salinity", "SA"),
    "areacello": ("rA", "cell_area"),
    "deptho": ("Depth",),
}

DEPTH_SELECTION_MODE: dict[str, str] = {
    "IPSL-CM6A-LR": "upper_bound",
}

VERTICAL_SCALE_FALLBACK_TO_METERS: dict[str, float] = {
    # CESM2 commonly stores vertical coordinates in cm when the target depth is passed in m.
    "CESM2": 0.01,
}

DepthArg = str | float | int

DepthKeep = Literal["above", "below"]

def match_files(pattern: str) -> list[str]:
    """Return sorted files matching ``pattern``."""
    return sorted(glob.glob(pattern))

def _path_string(path: str | Path) -> str:
    return str(Path(path))

def _deduplicate_names(names: Iterable[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(names))

def _rename_first_match(
    ds: xr.Dataset,
    aliases: Mapping[str, Sequence[str]],
    *,
    namespace: str,
) -> xr.Dataset:
    """Rename the first matching alias for each canonical target name."""
    rename_map: dict[str, str] = {}

    if namespace == "dimension":
        available_names = set(ds.dims)
    else:
        available_names = set(ds.variables) | set(ds.dims)

    for target, candidates in aliases.items():
        if target in available_names:
            continue

        matches = [candidate for candidate in candidates if candidate in available_names]
        if not matches:
            continue

        if len(matches) > 1:
            LOGGER.warning(
                "More than one %s alias matched target %r: %s. Using %r.",
                namespace,
                target,
                matches,
                matches[0],
            )
        rename_map[matches[0]] = target

    if rename_map:
        ds = ds.rename(rename_map)
    return ds

def _ensure_dimension_coordinates(ds: xr.Dataset) -> xr.Dataset:
    """Promote bare dimensions to explicit coordinates when possible."""
    updates: dict[str, xr.DataArray | np.ndarray] = {}
    for dim in ds.dims:
        if dim not in ds.coords:
            updates[dim] = np.arange(ds.sizes[dim])
    if updates:
        ds = ds.assign_coords(updates)
    return ds

def _ensure_lon_lat(ds: xr.Dataset) -> xr.Dataset:
    """Create ``lon``/``lat`` from ``x``/``y`` when they are missing."""
    coord_updates: dict[str, xr.DataArray] = {}

    if "lon" not in ds.coords and "x" in ds.coords:
        coord_updates["lon"] = ds["x"]
    if "lat" not in ds.coords and "y" in ds.coords:
        coord_updates["lat"] = ds["y"]

    if coord_updates:
        ds = ds.assign_coords(coord_updates)
    return ds

def _set_standard_coords(ds: xr.Dataset) -> xr.Dataset:
    """Mark canonical grid variables as coordinates when present."""
    coord_names = [name for name in CANONICAL_COORDS if name in ds.variables and name not in ds.coords]
    if coord_names:
        ds = ds.set_coords(coord_names)
    return ds

def standardize_dataset(ds: xr.Dataset) -> xr.Dataset:
    """Standardize names and coordinates to the canonical project schema."""
    ds = _rename_first_match(ds, DIMENSION_ALIASES, namespace="dimension")
    ds = _rename_first_match(ds, COORDINATE_ALIASES, namespace="coordinate")
    ds = _rename_first_match(ds, VARIABLE_ALIASES, namespace="variable")

    if "x" not in ds.dims and "lon" in ds.dims:
        ds = ds.rename({"lon": "x"})
    if "y" not in ds.dims and "lat" in ds.dims:
        ds = ds.rename({"lat": "y"})

    ds = _ensure_dimension_coordinates(ds)
    ds = _ensure_lon_lat(ds)
    ds = _set_standard_coords(ds)
    return ds

def _canonical_transpose(ds: xr.Dataset) -> xr.Dataset:
    """Transpose to a consistent and predictable dimension order."""
    preferred_order = [dim for dim in ("time", "lev", "y", "x") if dim in ds.dims]
    remaining_dims = [dim for dim in ds.dims if dim not in preferred_order]
    return ds.transpose(*preferred_order, *remaining_dims)

def _open_mfdataset(
    files: Sequence[str],
    *,
    combine: str = "by_coords",
    parallel: bool = False,
    compat: str = "no_conflicts",
    chunks: Optional[Mapping[str, int]] = None,
    data_vars: str = "all",
    coords: str = "different",
    join: str = "outer",
    combine_attrs: str = "override",
    decode_times=None,
) -> xr.Dataset:
    """Open multiple NetCDF files with project defaults."""
    if not files:
        raise FileNotFoundError("No files were provided to open_mfdataset().")

    kwargs: dict[str, object] = {
        "combine": combine,
        "parallel": parallel,
        "compat": compat,
        "data_vars": data_vars,
        "coords": coords,
        "join": join,
        "combine_attrs": combine_attrs,
    }
    if chunks is not None:
        kwargs["chunks"] = chunks
    if decode_times is not None:
        kwargs["decode_times"] = decode_times

    try:
        return xr.open_mfdataset(sorted(files), **kwargs)
    except ImportError as exc:
        if "dask" not in str(exc).lower():
            raise

        LOGGER.warning(
            "dask is not available; falling back to manual multi-file combination for %d files.",
            len(files),
        )
        decode_kwargs = {"decode_times": decode_times} if decode_times is not None else {}
        opened = [xr.open_dataset(filepath, **decode_kwargs) for filepath in sorted(files)]

        if combine == "by_coords":
            return xr.combine_by_coords(
                opened,
                compat=compat,
                data_vars=data_vars,
                coords=coords,
                join=join,
                combine_attrs=combine_attrs,
            )

        return xr.merge(
            opened,
            compat=compat,
            join=join,
            combine_attrs=combine_attrs,
        )

def _standardize_dataarray(data: xr.DataArray) -> xr.DataArray:
    """Standardize one variable against the canonical project schema.

    Auxiliary files can contain extra variables/coordinates with their own grid
    dimensions. Standardizing the selected DataArray in isolation avoids conflicts
    with unrelated variables in the source file.
    """
    temp_name = data.name or "__data__"
    standardized = standardize_dataset(data.to_dataset(name=temp_name))
    result = standardized[temp_name]
    if data.name is None:
        result = result.rename(None)
    return result

def _open_standardized(
    files: Sequence[str],
    *,
    combine: str = "by_coords",
    parallel: bool = False,
    compat: str = "no_conflicts",
    chunks: Optional[Mapping[str, int]] = None,
    data_vars: str = "all",
    coords: str = "different",
    join: str = "outer",
    combine_attrs: str = "override",
    decode_times=None,
) -> xr.Dataset:
    ds = _open_mfdataset(
        files,
        combine=combine,
        parallel=parallel,
        compat=compat,
        chunks=chunks,
        data_vars=data_vars,
        coords=coords,
        join=join,
        combine_attrs=combine_attrs,
        decode_times=decode_times,
    )
    return standardize_dataset(ds)

def _reference_3d_variable_name(ds: xr.Dataset) -> Optional[str]:
    for preferred in ("thetao", "so", "temp"):
        if preferred in ds and "lev" in ds[preferred].dims:
            return preferred

    for name, data in ds.data_vars.items():
        if "lev" in data.dims:
            return name
    return None

def _broadcast_like_reference(ds: xr.Dataset, data: xr.DataArray) -> xr.DataArray:
    reference_name = _reference_3d_variable_name(ds)
    if reference_name is None:
        return data
    return data.broadcast_like(ds[reference_name])

def _mask_like_reference(ds: xr.Dataset, data: xr.DataArray) -> xr.DataArray:
    reference_name = _reference_3d_variable_name(ds)
    if reference_name is None:
        return data

    reference = ds[reference_name]
    if "time" in reference.dims:
        reference = reference.isel(time=0, drop=True)
    return data.where(reference.notnull())

def _find_bounds_dim(bounds: xr.DataArray) -> Optional[str]:
    for dim in bounds.dims:
        if dim == "bnds" or bounds.sizes[dim] == 2:
            return dim
    return None

def _length_scale_to_meters(units: str | None) -> Optional[float]:
    if not units:
        return None

    normalized = units.strip().lower()
    mapping = {
        "m": 1.0,
        "meter": 1.0,
        "meters": 1.0,
        "metre": 1.0,
        "metres": 1.0,
        "cm": 0.01,
        "centimeter": 0.01,
        "centimeters": 0.01,
        "centimetre": 0.01,
        "centimetres": 0.01,
        "km": 1000.0,
        "kilometer": 1000.0,
        "kilometers": 1000.0,
        "kilometre": 1000.0,
        "kilometres": 1000.0,
        "mm": 0.001,
        "millimeter": 0.001,
        "millimeters": 0.001,
        "millimetre": 0.001,
        "millimetres": 0.001,
    }
    return mapping.get(normalized)

def _infer_vertical_scale_to_meters(path: str | Path, data: xr.DataArray) -> float:
    scale = _length_scale_to_meters(data.attrs.get("units"))
    if scale is not None:
        return scale

    path_str = _path_string(path)
    for token, fallback_scale in VERTICAL_SCALE_FALLBACK_TO_METERS.items():
        if token in path_str:
            return fallback_scale
    return 1.0

def _infer_1d_bounds_from_centers(coord: xr.DataArray) -> np.ndarray:
    values = np.asarray(coord.values, dtype=float)
    if values.ndim != 1:
        raise ValueError(f"Expected 1D coordinate for bounds inference, got {coord.name!r}.")
    if values.size < 2:
        raise ValueError(f"Cannot infer bounds from fewer than two points for {coord.name!r}.")

    mids = 0.5 * (values[:-1] + values[1:])
    first = values[0] - 0.5 * (values[1] - values[0])
    last = values[-1] + 0.5 * (values[-1] - values[-2])
    return np.concatenate([[first], mids, [last]])

def _level_bounds_in_meters(ds: xr.Dataset, path: str | Path) -> tuple[xr.DataArray, xr.DataArray]:
    """Return 1D upper/lower level bounds in meters."""
    if "lev" not in ds.coords:
        raise KeyError("Dataset is missing the canonical 'lev' coordinate.")

    if "lev_bounds" in ds:
        bounds = ds["lev_bounds"]
        bounds_dim = _find_bounds_dim(bounds)
        if bounds_dim is not None:
            upper = bounds.isel({bounds_dim: 0}, drop=True)
            lower = bounds.isel({bounds_dim: 1}, drop=True)

            if "time" in upper.dims:
                upper = upper.isel(time=0, drop=True)
                lower = lower.isel(time=0, drop=True)

            scale = _infer_vertical_scale_to_meters(path, upper)
            return upper * scale, lower * scale

    scale = _infer_vertical_scale_to_meters(path, ds["lev"])
    edges = _infer_1d_bounds_from_centers(ds["lev"])

    upper = xr.DataArray(edges[:-1], dims=("lev",), coords={"lev": ds["lev"]}) * scale
    lower = xr.DataArray(edges[1:], dims=("lev",), coords={"lev": ds["lev"]}) * scale
    return upper, lower

def _finalize_loaded_dataset(ds: xr.Dataset, requested_variables: Sequence[str]) -> xr.Dataset:
    """Keep requested variables and project-level support variables only."""
    keep = set(requested_variables)
    keep.update({"areacello", "thkcello"})

    if "deptho" in ds:
        keep.add("deptho")

    drop_vars = [name for name in ds.data_vars if name not in keep]
    if drop_vars:
        ds = ds.drop_vars(drop_vars)

    return _canonical_transpose(ds)

def _depth_selection_mask(
    ds: xr.Dataset,
    path: str | Path,
    depth: float,
    *,
    keep: DepthKeep = "above",
) -> xr.DataArray:
    """Return a 1D boolean mask of levels to keep."""
    if keep == "below":
        _, lower_m = _level_bounds_in_meters(ds, path)
        return lower_m > depth

    root = _path_string(path)
    lev_scale = _infer_vertical_scale_to_meters(path, ds["lev"])
    mode = "upper_bound" if any(
        token in root for token, value in DEPTH_SELECTION_MODE.items() if value == "upper_bound"
    ) else "center"

    if mode == "upper_bound" and "lev_bounds" in ds:
        bounds = ds["lev_bounds"]
        bounds_dim = _find_bounds_dim(bounds)
        if bounds_dim is not None:
            upper = bounds.isel({bounds_dim: 0}, drop=True)
            if "time" in upper.dims:
                upper = upper.isel(time=0, drop=True)
            bounds_scale = _infer_vertical_scale_to_meters(path, upper)
            return upper * bounds_scale <= depth

    return ds["lev"] * lev_scale <= depth

def truncate_to_depth(
    ds: xr.Dataset,
    depth: DepthArg,
    path: str | Path,
    *,
    keep: DepthKeep = "above",
) -> xr.Dataset:
    """Truncate the water column to ``depth`` meters.

    Parameters
    ----------
    keep : {"above", "below"}
        * "above": keep water from the surface down to ``depth``
        * "below": keep water from ``depth`` down to the bottom
    """
    if depth == "full":
        return ds
    if "lev" not in ds.dims or "thkcello" not in ds:
        return ds

    depth_m = float(depth)
    level_mask = _depth_selection_mask(ds, path, depth_m, keep=keep).compute()

    if not bool(level_mask.any()):
        if keep == "above":
            raise ValueError(f"Requested depth {depth_m} m is shallower than the first model level.")
        raise ValueError(f"Requested depth {depth_m} m is deeper than the last model level.")

    ds = ds.copy()
    original_thkcello = ds["thkcello"]

    vars_with_lev = [name for name, data in ds.data_vars.items() if "lev" in data.dims]
    for name in vars_with_lev:
        ds[name] = ds[name].where(level_mask)

    retained_indices = np.flatnonzero(level_mask.values)
    thk_scale = _infer_vertical_scale_to_meters(path, original_thkcello)
    reference_name = _reference_3d_variable_name(ds)

    if keep == "above":
        last_lev_index = int(retained_indices[-1])
        bottom = ds["thkcello"].isel(lev=last_lev_index)
        cum_thickness_m = (original_thkcello * thk_scale).where(level_mask).sum("lev")

        excess_m = cum_thickness_m - depth_m
        deficit_m = (depth_m - cum_thickness_m).clip(min=0)
        excess_native = excess_m / thk_scale
        deficit_native = deficit_m / thk_scale

        if reference_name is not None and "time" in ds[reference_name].dims:
            valid_cols = ds[reference_name].isel(lev=last_lev_index, time=0).notnull()
        elif reference_name is not None:
            valid_cols = ds[reference_name].isel(lev=last_lev_index).notnull()
        else:
            valid_cols = xr.ones_like(bottom, dtype=bool)

        adjusted_bottom = bottom.where(~(excess_m > 0), bottom - excess_native.where(excess_m > 0, 0))
        adjusted_bottom = adjusted_bottom.where(
            ~(needs := (cum_thickness_m < depth_m) & cum_thickness_m.notnull() & valid_cols),
            adjusted_bottom + deficit_native.where(needs, 0),
        ).clip(min=0)

        ds["thkcello"].loc[{"lev": ds["lev"].isel(lev=last_lev_index)}] = adjusted_bottom

    else:
        first_lev_index = int(retained_indices[0])
        top = ds["thkcello"].isel(lev=first_lev_index)

        excluded_thickness_m = (original_thkcello * thk_scale).where(~level_mask).sum("lev")
        remove_m = (depth_m - excluded_thickness_m).clip(min=0)
        remove_native = remove_m / thk_scale

        if reference_name is not None and "time" in ds[reference_name].dims:
            valid_cols = ds[reference_name].isel(lev=first_lev_index, time=0).notnull()
        elif reference_name is not None:
            valid_cols = ds[reference_name].isel(lev=first_lev_index).notnull()
        else:
            valid_cols = xr.ones_like(top, dtype=bool)

        trimmed_top = top.where(
            ~(valid_cols & (remove_m > 0)),
            top - remove_native.where(valid_cols & (remove_m > 0), 0),
        ).clip(min=0)

        ds["thkcello"].loc[{"lev": ds["lev"].isel(lev=first_lev_index)}] = trimmed_top

    ds["thkcello"] = ds["thkcello"].where(level_mask)
    return ds

