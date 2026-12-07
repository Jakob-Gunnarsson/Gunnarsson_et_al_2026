"""Load and preprocess EN4, IAP and ECCO observations."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal, Mapping, Optional, Sequence
import numpy as np
import xarray as xr
try:
    import gsw
except ImportError:
    gsw = None

from preprocessing.grid import (
    DepthArg,
    DepthKeep,
    _broadcast_like_reference,
    _deduplicate_names,
    _finalize_loaded_dataset,
    _find_bounds_dim,
    _infer_1d_bounds_from_centers,
    _length_scale_to_meters,
    _mask_like_reference,
    _open_standardized,
    _path_string,
    _set_standard_coords,
    _standardize_dataarray,
    match_files,
    standardize_dataset,
    truncate_to_depth,
)

LOGGER = logging.getLogger(__name__)

EARTH_RADIUS = 6_371_000.0

DEFAULT_EN4_VARIABLES: tuple[str, ...] = ("thetao", "so")

DEFAULT_IAP_VARIABLES: tuple[str, ...] = ("thetao", "so")

DEFAULT_ECCO_VARIABLES: tuple[str, ...] = ("thetao", "so")

DEFAULT_ECCO_CHUNKS: dict[str, int] = {
    "k": 50,
    "tile": 13,
    "j": 90,
    "j_g": 90,
    "i": 90,
    "i_g": 90,
}

ObsSource = Literal["EN4", "IAP", "ECCO"]

def _infer_obs_vertical_scale_to_meters(data: xr.DataArray) -> float:
    return _length_scale_to_meters(data.attrs.get("units")) or 1.0

def _is_en4_path(path: str | Path) -> bool:
    path_str = _path_string(path)
    return "EN4" in path_str or "EN.4" in path_str

def _is_iap_path(path: str | Path) -> bool:
    return "IAP" in _path_string(path)

def _normalize_obs_source(source: Optional[str], path: str | Path) -> ObsSource:
    if source is None:
        if _is_en4_path(path):
            return "EN4"
        if _is_iap_path(path):
            return "IAP"
        if _is_ecco_path(path):
            return "ECCO"
        raise ValueError(
            "Could not infer observational source from path. "
            "Pass source='EN4', source='IAP', or source='ECCO'."
        )

    normalized = source.strip().upper()
    if normalized in {"EN4", "EN.4"}:
        return "EN4"
    if normalized == "IAP":
        return "IAP"
    if normalized == "ECCO":
        return "ECCO"

    raise ValueError(
        f"Unsupported observational source {source!r}. "
        "Expected 'EN4', 'IAP', or 'ECCO'."
    )

def _requested_en4_variables(variables: Sequence[str]) -> tuple[str, ...]:
    """Return EN4 variables that must be loaded, including conversion auxiliaries."""
    requested = set(variables)

    # The EN4 conversion routine converts both SP -> SA and pt -> CT together.
    if "thetao" in requested or "so" in requested:
        requested.update({"thetao", "so"})

    return tuple(sorted(requested))

def _compute_teos10_pressure(ds: xr.Dataset) -> xr.DataArray:
    """Compute sea pressure [dbar] from depth [m] and latitude for TEOS-10 conversion."""
    if gsw is None:
        raise ImportError(
            "TEOS-10 conversion requires the optional 'gsw' package. "
            "Install it with `pip install gsw` or `conda install -c conda-forge gsw`."
        )

    missing = [name for name in ("lev", "lat") if name not in ds.coords]
    if missing:
        raise KeyError(f"Cannot compute pressure for TEOS-10 conversion; missing coordinates: {missing}.")

    z, lat = xr.broadcast(-ds["lev"], ds["lat"])
    pressure = xr.apply_ufunc(
        gsw.p_from_z,
        z,
        lat,
        dask="parallelized",
        output_dtypes=[np.float64],
    )
    pressure.name = "pressure"
    pressure.attrs.update(
        {
            "long_name": "sea pressure",
            "units": "dbar",
        }
    )
    return pressure

def _temperature_celsius(data: xr.DataArray) -> xr.DataArray:
    """Return temperature in degC if the input is in Kelvin."""
    units = str(data.attrs.get("units", "")).strip().lower()

    if units in {"k", "kelvin"}:
        out = data - 273.15
        out.attrs = dict(data.attrs)
        out.attrs["units"] = "degC"
        return out

    return data

def _convert_en4_to_teos10(ds: xr.Dataset) -> xr.Dataset:
    """Convert EN4 Practical Salinity and potential temperature to TEOS-10 variables."""
    if gsw is None:
        raise ImportError(
            "EN4 TEOS-10 conversion requires the optional 'gsw' package. "
            "Install it with `pip install gsw` or `conda install -c conda-forge gsw`."
        )

    if "so" not in ds:
        raise KeyError("EN4 TEOS-10 conversion requires salinity ('so').")
    if "thetao" not in ds:
        raise KeyError("EN4 TEOS-10 conversion requires temperature ('thetao').")
    for coord in ("lon", "lat", "lev"):
        if coord not in ds.coords:
            raise KeyError(f"EN4 TEOS-10 conversion requires coordinate {coord!r}.")

    ds = ds.copy()

    sp = ds["so"]
    pt = _temperature_celsius(ds["thetao"])

    valid = sp.notnull() & pt.notnull()
    valid = valid & (sp >= 0.0) & (sp <= 50.0)
    valid = valid & (pt >= -5.0) & (pt <= 50.0)

    sp = sp.where(valid)
    pt = pt.where(valid)

    pressure = _compute_teos10_pressure(ds)

    absolute_salinity = xr.apply_ufunc(
        gsw.SA_from_SP,
        sp,
        pressure,
        ds["lon"],
        ds["lat"],
        dask="parallelized",
        output_dtypes=[np.float64],
    )

    conservative_temperature = xr.apply_ufunc(
        gsw.CT_from_pt,
        absolute_salinity,
        pt,
        dask="parallelized",
        output_dtypes=[np.float64],
    )

    absolute_salinity = absolute_salinity.transpose(*ds["so"].dims).where(valid)
    conservative_temperature = conservative_temperature.transpose(*ds["thetao"].dims).where(valid)

    absolute_salinity.attrs.update(ds["so"].attrs)
    absolute_salinity.attrs.update(
        {
            "long_name": "Absolute Salinity",
            "units": "g kg-1",
            "teos10_name": "SA",
        }
    )

    conservative_temperature.attrs.update(ds["thetao"].attrs)
    conservative_temperature.attrs.update(
        {
            "long_name": "Conservative Temperature",
            "units": "degC",
            "teos10_name": "CT",
        }
    )

    ds["so"] = absolute_salinity
    ds["thetao"] = conservative_temperature
    ds.attrs["thermodynamic_variables"] = "TEOS-10 Absolute Salinity and Conservative Temperature"
    return ds

def _load_en4_main_dataset(
    path: str | Path,
    year: int,
    variables: Sequence[str],
    *,
    combine: str,
    parallel: bool,
    compat: str,
    chunks: Optional[Mapping[str, int]],
) -> Optional[xr.Dataset]:
    pattern = f"{_path_string(path)}/EN*.f.analysis*.{year}??.nc"
    files = match_files(pattern)
    if not files:
        return None

    load_vars = set(_requested_en4_variables(variables))

    ds = _open_standardized(
        files,
        combine=combine,
        parallel=parallel,
        compat=compat,
        chunks=chunks,
    )

    keep = load_vars | {"thetao", "so"}
    drop_vars = [name for name in ds.data_vars if name not in keep]
    if drop_vars:
        ds = ds.drop_vars(drop_vars)

    return ds

def _coords_equal(left: xr.DataArray, right: xr.DataArray) -> bool:
    if left.shape != right.shape:
        return False

    try:
        return bool(np.allclose(left.values, right.values, equal_nan=True))
    except TypeError:
        return bool(np.array_equal(left.values, right.values))

def _select_dataarray(ds: xr.Dataset, candidates: Sequence[str], *, role: str) -> xr.DataArray:
    for name in candidates:
        if name in ds.data_vars:
            return ds[name]

    if len(ds.data_vars) == 1:
        return next(iter(ds.data_vars.values()))

    raise KeyError(
        f"Could not identify {role}. Tried {list(candidates)}. "
        f"Available variables: {list(ds.data_vars)}."
    )

def _is_iap_salinity_file(filepath: str | Path) -> bool:
    name = Path(filepath).name.lower()
    parent = Path(filepath).parent.name.lower()
    return "salinity" in name or parent in {"so", "salinity"}

def _is_iap_temperature_file(filepath: str | Path) -> bool:
    name = Path(filepath).name.lower()
    parent = Path(filepath).parent.name.lower()

    is_temperature = (
        "temp" in name
        or "temperature" in name
        or "in-situ" in name
        or "insitu" in name
        or parent in {"temp", "temperature", "in-situ_temp", "insitu_temp"}
    )

    return is_temperature and "salinity" not in name

def _interp_iap_temperature_to_salinity_grid(
    temperature: xr.DataArray,
    salinity: xr.DataArray,
) -> xr.DataArray:
    """Interpolate IAP in-situ temperature to the IAP Absolute Salinity grid."""
    interp_coords: dict[str, xr.DataArray] = {}

    for dim in ("lev", "y", "x"):
        if dim not in temperature.dims or dim not in salinity.dims:
            continue
        if dim not in temperature.coords or dim not in salinity.coords:
            continue
        if not _coords_equal(temperature[dim], salinity[dim]):
            interp_coords[dim] = salinity[dim]

    if interp_coords:
        temperature = temperature.interp(interp_coords)

    coord_updates = {
        dim: salinity[dim]
        for dim in ("lev", "y", "x")
        if dim in temperature.dims and dim in salinity.coords
    }
    if coord_updates:
        temperature = temperature.assign_coords(coord_updates)

    return temperature

def _load_iap_main_dataset(
    path: str | Path,
    year: int,
    variables: Sequence[str],
    *,
    combine: str,
    parallel: bool,
    compat: str,
    chunks: Optional[Mapping[str, int]],
) -> Optional[xr.Dataset]:
    pattern = f"{_path_string(path)}/*/*year_{year}*.nc"
    candidates = match_files(pattern)
    if not candidates:
        return None

    requested = set(variables)

    salinity_files = [filepath for filepath in candidates if _is_iap_salinity_file(filepath)]
    temperature_files = [filepath for filepath in candidates if _is_iap_temperature_file(filepath)]

    pieces: list[xr.Dataset] = []
    salinity: Optional[xr.DataArray] = None

    # IAP salinity is already Absolute Salinity.
    if "so" in requested or "thetao" in requested:
        if not salinity_files:
            LOGGER.warning("No IAP salinity files found in %s for year %s.", path, year)
            return None

        ds_salinity = _open_standardized(
            salinity_files,
            combine=combine,
            parallel=parallel,
            compat=compat,
            chunks=chunks,
        )

        salinity = _select_dataarray(
            ds_salinity,
            ("so", "salinity", "absolute_salinity", "SA"),
            role="IAP Absolute Salinity",
        )
        salinity = salinity.rename("so")
        salinity.attrs.update(
            {
                "long_name": "Absolute Salinity",
                "units": "g kg-1",
                "teos10_name": "SA",
            }
        )
        pieces.append(salinity.to_dataset())

    # IAP temperature is in-situ temperature. It becomes thetao only after TEOS-10 conversion.
    if "thetao" in requested:
        if not temperature_files:
            LOGGER.warning("No IAP temperature files found in %s for year %s.", path, year)
            return None

        ds_temperature = _open_standardized(
            temperature_files,
            combine=combine,
            parallel=parallel,
            compat=compat,
            chunks=chunks,
        )

        temperature = _select_dataarray(
            ds_temperature,
            ("temp", "temperature", "thetao"),
            role="IAP in-situ temperature",
        )
        temperature = temperature.rename("temp")

        if salinity is not None:
            temperature = _interp_iap_temperature_to_salinity_grid(temperature, salinity)

        temperature.attrs.update(
            {
                "long_name": "in-situ temperature",
                "units": temperature.attrs.get("units", "degC"),
            }
        )
        pieces.append(temperature.to_dataset())

    if not pieces:
        return None

    return xr.merge(pieces, compat=compat)

def _convert_iap_to_teos10(ds: xr.Dataset) -> xr.Dataset:
    """Convert IAP Absolute Salinity and in-situ temperature to Conservative Temperature."""
    if gsw is None:
        raise ImportError(
            "IAP TEOS-10 conversion requires the optional 'gsw' package. "
            "Install it with `pip install gsw` or `conda install -c conda-forge gsw`."
        )

    if "so" not in ds:
        raise KeyError("IAP TEOS-10 conversion requires Absolute Salinity ('so').")
    if "temp" not in ds:
        raise KeyError("IAP TEOS-10 conversion requires in-situ temperature ('temp').")

    for coord in ("lat", "lev"):
        if coord not in ds.coords:
            raise KeyError(f"IAP TEOS-10 conversion requires coordinate {coord!r}.")

    ds = ds.copy()

    absolute_salinity = ds["so"]
    in_situ_temperature = _temperature_celsius(ds["temp"])

    valid = absolute_salinity.notnull() & in_situ_temperature.notnull()
    valid = valid & (absolute_salinity >= 0.0) & (absolute_salinity <= 50.0)
    valid = valid & (in_situ_temperature >= -5.0) & (in_situ_temperature <= 50.0)

    absolute_salinity = absolute_salinity.where(valid)
    in_situ_temperature = in_situ_temperature.where(valid)

    pressure = _compute_teos10_pressure(ds)

    conservative_temperature = xr.apply_ufunc(
        gsw.CT_from_t,
        absolute_salinity,
        in_situ_temperature,
        pressure,
        dask="parallelized",
        output_dtypes=[np.float64],
    )

    conservative_temperature = conservative_temperature.transpose(*in_situ_temperature.dims).where(valid)
    conservative_temperature.name = "thetao"
    conservative_temperature.attrs.update(
        {
            "long_name": "Conservative Temperature",
            "units": "degC",
            "teos10_name": "CT",
            "source": "computed from IAP Absolute Salinity and in-situ temperature",
        }
    )

    ds["thetao"] = conservative_temperature
    ds["so"].attrs.update(
        {
            "long_name": "Absolute Salinity",
            "units": "g kg-1",
            "teos10_name": "SA",
        }
    )
    ds.attrs["thermodynamic_variables"] = "TEOS-10 Absolute Salinity and Conservative Temperature"
    return ds

def _add_regular_grid_areacello(ds: xr.Dataset, *, source_name: str) -> xr.Dataset:
    """Calculate horizontal cell area from 1D regular lon/lat coordinates."""
    if "areacello" in ds:
        ds["areacello"] = _standardize_dataarray(ds["areacello"])
        return ds

    if "lon" not in ds.coords or "lat" not in ds.coords:
        return ds

    lon = ds["lon"]
    lat = ds["lat"]

    if lon.ndim != 1 or lat.ndim != 1:
        LOGGER.warning("Skipping %s areacello generation because lon/lat are not 1D.", source_name)
        return ds

    lon_edges = _infer_1d_bounds_from_centers(lon)
    lat_edges = _infer_1d_bounds_from_centers(lat)

    dlon = np.abs(np.diff(np.deg2rad(lon_edges)))
    dphi = np.abs(np.diff(np.sin(np.deg2rad(lat_edges))))

    area = (
        EARTH_RADIUS**2
        * xr.DataArray(dphi, dims=("y",), coords={"y": ds["y"]})
        * xr.DataArray(dlon, dims=("x",), coords={"x": ds["x"]})
    )

    area.name = "areacello"
    area.attrs.update(
        {
            "long_name": "horizontal cell area",
            "units": "m2",
            "source": f"computed from {source_name} regular lon/lat grid",
        }
    )

    ds["areacello"] = area
    return ds

def _add_obs_vertical_metrics_from_bounds(ds: xr.Dataset, *, source_name: str) -> xr.Dataset:
    bounds = ds["lev_bounds"]
    bounds_dim = _find_bounds_dim(bounds)
    if bounds_dim is None:
        raise ValueError(f"Could not determine bounds dimension of {source_name} 'lev_bounds'.")

    upper = bounds.isel({bounds_dim: 0}, drop=True)
    lower = bounds.isel({bounds_dim: 1}, drop=True)

    if "time" in upper.dims:
        upper = upper.isel(time=0, drop=True)
        lower = lower.isel(time=0, drop=True)

    scale = _infer_obs_vertical_scale_to_meters(upper)
    thickness = (lower - upper) * scale
    thickness.name = "thkcello"
    thickness.attrs.update(
        {
            "long_name": "cell thickness",
            "units": "m",
            "source": f"computed from {source_name} vertical bounds",
        }
    )

    ds["thkcello"] = _mask_like_reference(ds, _broadcast_like_reference(ds, thickness))
    return ds

def _add_obs_vertical_metrics_from_centers(ds: xr.Dataset, *, source_name: str) -> xr.Dataset:
    lev = ds["lev"]
    scale = _infer_obs_vertical_scale_to_meters(lev)
    edges = _infer_1d_bounds_from_centers(lev)

    thickness_values = np.diff(edges) * scale
    bounds_values = np.stack([edges[:-1] * scale, edges[1:] * scale], axis=1)

    thickness = xr.DataArray(
        thickness_values,
        dims=("lev",),
        coords={"lev": ds["lev"]},
        name="thkcello",
        attrs={
            "long_name": "cell thickness",
            "units": "m",
            "source": f"computed from {source_name} vertical grid centers",
        },
    )

    bounds = xr.DataArray(
        bounds_values,
        dims=("lev", "bnds"),
        coords={"lev": ds["lev"], "bnds": np.array([0, 1], dtype=int)},
        name="lev_bounds",
        attrs={
            "long_name": "vertical cell bounds",
            "units": "m",
            "source": f"computed from {source_name} vertical grid centers",
        },
    )

    ds = ds.assign_coords(bnds=np.array([0, 1], dtype=int))
    ds = ds.assign_coords(lev_bounds=bounds)
    ds["thkcello"] = _mask_like_reference(ds, _broadcast_like_reference(ds, thickness))
    ds = _set_standard_coords(ds)
    return ds

def _add_obs_vertical_metrics_from_bottoms(ds: xr.Dataset, *, source_name: str) -> xr.Dataset:
    """Calculate vertical metrics when ``lev`` represents layer bottom depths."""
    lev = ds["lev"]
    scale = _infer_obs_vertical_scale_to_meters(lev)

    bottom = lev
    top = bottom.shift(lev=1, fill_value=0)

    mid_values = ((bottom + top) / 2).values
    thickness_values = ((bottom - top) * scale).values
    bounds_values = np.stack([(top * scale).values, (bottom * scale).values], axis=1)

    thickness = xr.DataArray(
        thickness_values,
        dims=("lev",),
        coords={"lev": mid_values},
        name="thkcello",
        attrs={
            "long_name": "cell thickness",
            "units": "m",
            "source": f"computed from {source_name} vertical grid bottoms",
        },
    )

    bounds = xr.DataArray(
        bounds_values,
        dims=("lev", "bnds"),
        coords={"lev": mid_values, "bnds": np.array([0, 1], dtype=int)},
        name="lev_bounds",
        attrs={
            "long_name": "vertical cell bounds",
            "units": "m",
            "source": f"computed from {source_name} vertical grid bottoms",
        },
    )

    ds = ds.assign_coords(lev=("lev", mid_values), bnds=np.array([0, 1], dtype=int))
    ds = ds.assign_coords(lev_bounds=bounds)
    ds["thkcello"] = _mask_like_reference(ds, _broadcast_like_reference(ds, thickness))
    ds = _set_standard_coords(ds)
    return ds

def _add_obs_vertical_metrics(
    ds: xr.Dataset,
    *,
    source_name: str,
    lev_position: Literal["center", "bottom"] = "center",
) -> xr.Dataset:
    """Calculate ``thkcello`` and ``lev_bounds`` from an observational vertical grid."""
    if "thkcello" in ds:
        ds["thkcello"] = _standardize_dataarray(ds["thkcello"])
        return ds

    if "lev" not in ds.coords:
        raise KeyError(f"{source_name} dataset is missing the canonical 'lev' coordinate.")

    if "lev_bounds" in ds:
        return _add_obs_vertical_metrics_from_bounds(ds, source_name=source_name)

    if lev_position == "bottom":
        return _add_obs_vertical_metrics_from_bottoms(ds, source_name=source_name)

    return _add_obs_vertical_metrics_from_centers(ds, source_name=source_name)

def _is_ecco_path(path: str | Path) -> bool:
    return "ECCO" in _path_string(path).upper()

def _positive_down_depth(values: np.ndarray) -> np.ndarray:
    """Return depth values positive downward."""
    values = np.asarray(values, dtype=float)
    if np.nanmedian(values) < 0:
        return -values
    return values

def _standardize_ecco_vertical_coordinate(ds: xr.Dataset) -> xr.Dataset:
    """Use ECCO's physical Z coordinate as canonical positive-down lev."""
    if "Z" in ds and "lev" in ds.dims:
        lev_values = _positive_down_depth(ds["Z"].values)

        attrs = dict(ds["Z"].attrs)
        attrs.update(
            {
                "standard_name": "depth",
                "long_name": "depth",
                "units": "m",
                "positive": "down",
            }
        )

        ds = ds.assign_coords(
            lev=xr.DataArray(
                lev_values,
                dims=("lev",),
                name="lev",
                attrs=attrs,
            )
        )

    if "lev_bounds" in ds:
        bounds = ds["lev_bounds"]
        bounds_values = _positive_down_depth(bounds.values)

        # If bounds were originally negative, converting to positive-down can reverse
        # upper/lower order for some files. Sort each pair so bound 0 is shallower.
        bounds_dim = _find_bounds_dim(bounds)
        if bounds_dim is not None:
            axis = bounds.get_axis_num(bounds_dim)
            bounds_values = np.sort(bounds_values, axis=axis)

        ds = ds.assign_coords(
            lev_bounds=xr.DataArray(
                bounds_values,
                dims=bounds.dims,
                coords={dim: ds.coords[dim] for dim in bounds.dims if dim in ds.coords},
                name="lev_bounds",
                attrs={
                    **bounds.attrs,
                    "units": "m",
                    "positive": "down",
                },
            )
        )

    return ds

def _add_ecco_metrics(ds: xr.Dataset) -> xr.Dataset:
    """Add canonical ECCO area, depth and thickness metrics."""
    if "areacello" in ds:
        ds["areacello"] = _standardize_dataarray(ds["areacello"])

    if "thkcello" not in ds:
        if "drF" in ds:
            thkcello = _broadcast_like_reference(ds, ds["drF"])
            thkcello = thkcello.rename("thkcello")
            thkcello.attrs.update(
                {
                    "long_name": "vertical cell thickness",
                    "units": "m",
                    "source": "ECCO drF broadcast to tracer grid",
                }
            )
            ds["thkcello"] = _mask_like_reference(ds, thkcello)

    if "deptho" in ds:
        ds["deptho"] = _standardize_dataarray(ds["deptho"])

    return ds

def load_obs(
    path: str | Path,
    year: int,
    depth: DepthArg = "full",
    variables: Optional[Sequence[str]] = None,
    *,
    source: Optional[str] = None,
    keep: DepthKeep = "above",
    combine: str = "by_coords",
    parallel: bool = False,
    compat: str = "no_conflicts",
    chunks: Optional[Mapping[str, int]] = None,
) -> Optional[xr.Dataset]:
    """Load and harmonize one year of observational ocean data."""
    obs_source = _normalize_obs_source(source, path)

    if obs_source == "ECCO":
        return load_ecco(
            path,
            year,
            depth=depth,
            variables=variables,
            keep=keep,
            combine=combine,
            parallel=True if parallel is False else parallel,
            compat="override" if compat == "no_conflicts" else compat,
            chunks=chunks,
        )

    if variables is None:
        default_variables = DEFAULT_EN4_VARIABLES if obs_source == "EN4" else DEFAULT_IAP_VARIABLES
    else:
        default_variables = variables

    requested = _deduplicate_names(default_variables)

    try:
        if obs_source == "EN4":
            ds = _load_en4_main_dataset(
                path,
                year,
                requested,
                combine=combine,
                parallel=parallel,
                compat=compat,
                chunks=chunks,
            )
        else:
            ds = _load_iap_main_dataset(
                path,
                year,
                requested,
                combine=combine,
                parallel=parallel,
                compat=compat,
                chunks=chunks,
            )
    except Exception:
        LOGGER.exception("Failed to open %s files from %s for year %s.", obs_source, path, year)
        return None

    if ds is None:
        LOGGER.warning("No matching %s files found in %s for year %s.", obs_source, path, year)
        return None

    try:
        if obs_source == "EN4":
            if "thetao" in requested or "so" in requested:
                ds = _convert_en4_to_teos10(ds)
            ds = _add_regular_grid_areacello(ds, source_name="EN4")
            ds = _add_obs_vertical_metrics(ds, source_name="EN4", lev_position="center")
        else:
            if "thetao" in requested:
                ds = _convert_iap_to_teos10(ds)
            ds = _add_regular_grid_areacello(ds, source_name="IAP")
            ds = _add_obs_vertical_metrics(ds, source_name="IAP", lev_position="bottom")

        ds = truncate_to_depth(ds, depth, path, keep=keep)
        ds = _finalize_loaded_dataset(ds, requested)
    except Exception:
        LOGGER.exception("Failed while post-processing %s dataset from %s.", obs_source, path)
        return None

    return ds

def load_ecco(
    path: str | Path,
    year: int,
    depth: DepthArg = "full",
    variables: Optional[Sequence[str]] = None,
    *,
    keep: DepthKeep = "above",
    combine: str = "by_coords",
    parallel: bool = True,
    compat: str = "override",
    chunks: Optional[Mapping[str, int]] = None,
) -> Optional[xr.Dataset]:
    """Load and harmonize one year of ECCO v4r4 monthly TEMP/SALT output.

    Expected directory structure is the standard ECCO product layout, e.g.

    Version4/Release4/
        *GEOMETRY*/*GEOMETRY*.nc
        *TEMP_SALINITY*MONTHLY*/*2010*.nc
    """
    requested = _deduplicate_names(variables or DEFAULT_ECCO_VARIABLES)

    if chunks is None:
        chunks = DEFAULT_ECCO_CHUNKS

    root = _path_string(path)

    grid_files = match_files(f"{root}/*GEOMETRY*/*GEOMETRY*.nc")
    ts_files = match_files(f"{root}/*TEMP_SALINITY*MONTHLY*/*{year}*.nc")

    if not grid_files:
        LOGGER.warning("No ECCO geometry files found in %s.", path)
        return None

    if not ts_files:
        LOGGER.warning("No ECCO TEMP/SALINITY files found in %s for year %s.", path, year)
        return None

    try:
        ecco_grid = _open_standardized(
            grid_files,
            combine=combine,
            parallel=False,
            compat=compat,
            chunks=chunks,
            data_vars="all",
            coords="minimal",
        )

        ecco_ts = _open_standardized(
            ts_files,
            combine=combine,
            parallel=parallel,
            compat=compat,
            chunks=chunks,
            data_vars="minimal",
            coords="minimal",
        )

        ds = xr.merge((ecco_grid, ecco_ts), compat="override")
        ds = standardize_dataset(ds)
        ds = _standardize_ecco_vertical_coordinate(ds)
        ds = _add_ecco_metrics(ds)

        ds = truncate_to_depth(ds, depth, path, keep=keep)
        ds = _finalize_loaded_dataset(ds, requested)

    except Exception:
        LOGGER.exception("Failed while loading ECCO dataset from %s for year %s.", path, year)
        return None

    return ds

load_OBS = load_obs
