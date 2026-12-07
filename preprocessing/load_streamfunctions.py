from __future__ import annotations

import glob
import re
from pathlib import Path
from typing import Literal

import numpy as np
import xarray as xr

PsiVariable = Literal["msftmz", "msftyz"]
RHO0 = 1035.0

BASIN_ALIASES = {
    "atlantic": {"a", "atlantic", "atlantic_arctic", "atlantic_arctic_ocean", "atlantic_ocean"},
    "indo_pacific": {"i", "ip", "indo_pacific", "indian_pacific", "indian_pacific_ocean", "indo_pacific_ocean"},
    "global": {"g", "global", "global_ocean", "world_ocean"},
}

# Explicit, known project fixes only.
REVERSED_BASIN_MODELS = {"FGOALS-f3-L", "FGOALS-g3"}
VOLUME_TRANSPORT_MODELS = {("E3SM-1-0", "msftmz")}

# CNRM-CM6-1 msftyz contains y indices instead of physical grid latitude.
# Replacement latitude values copied from the historical ESMValCore CNRM-CM6-1 msftyz fix:
# https://raw.githubusercontent.com/ESMValGroup/ESMValCore/a83425bc39515f538603dfc68734480805a0aaff/esmvalcore/cmor/_fixes/cmip6/cnrm_cm6_1.py
CNRM_CM6_1_MSFTYZ_LAT = np.array([-78.31010985, -78.12948353, -77.94582993, -77.75905569,
            -77.56906686, -77.37576547, -77.17905289, -76.97882346,
            -76.7749755 , -76.56740085, -76.35598816, -76.14062679,
            -75.92120235, -75.69759868, -75.46970003, -75.23738747,
            -75.00054051, -74.74718467, -74.50211201, -74.25207444,
            -73.99695178, -73.73662761, -73.47098739, -73.19991796,
            -72.92330808, -72.6410544 , -72.353054  , -72.05921232,
            -71.75943931, -71.45365132, -71.14177225, -70.82373504,
            -70.49948169, -70.16895926, -69.83213178, -69.48896532,
            -69.13944282, -68.78355532, -68.42130258, -68.05269661,
            -67.67775775, -67.29650582, -66.90862274, -66.51325989,
            -66.11151886, -65.70331573, -65.28856659, -64.86719513,
            -64.43910217, -64.00422668, -63.56246948, -63.11375427,
            -62.65800095, -62.19512558, -61.72504807, -61.24769211,
            -60.76297379, -60.27082062, -59.77114868, -59.2638855 ,
            -58.74895477, -58.22628403, -57.69579697, -57.15742874,
            -56.61111069, -56.05677032, -55.49434662, -54.92377472,
            -54.34499359, -53.75794983, -53.1625824 , -52.55883789,
            -51.94667435, -51.32603455, -50.69688416, -50.0591774 ,
            -49.41287994, -48.75795746, -48.09438705, -47.42214203,
            -46.74119949, -46.051548  , -45.35317612, -44.6460762 ,
            -43.93025208, -43.20571136, -42.47245789, -41.73051071,
            -40.97989655, -40.22064209, -39.45278549, -38.67636108,
            -37.89142609, -37.09803009, -36.29623795, -35.48611832,
            -34.66775131, -33.84122086, -33.00661469, -32.16403961,
            -31.31359863, -30.4554081 , -29.58959389, -28.7162838 ,
            -27.83562279, -26.94775391, -26.05283546, -25.15103149,
            -24.24251175, -23.32746124, -22.40606308, -21.47851562,
            -20.54502296, -19.605793  , -18.66210938, -17.71509743,
            -16.76747131, -15.82362843, -14.88963032, -13.97249222,
            -13.07900047, -12.21489906, -11.3851366 , -10.59480476,
            -9.84941292,  -9.1537075 ,  -8.50995922,  -7.91714287,
            -7.3714118 ,  -6.86724281,  -6.39854765,  -5.95941591,
            -5.54450321,  -5.1491704 ,  -4.76948118,  -4.40214634,
            -4.04443884,  -3.69411659,  -3.3493495 ,  -3.00865722,
            -2.67085862,  -2.33502841,  -2.00046086,  -1.66663659,
            -1.33319354,  -0.99990022,  -0.66662848,  -0.33332792,
             0.        ,   0.33332792,   0.66662848,   0.99990022,
             1.33319354,   1.66663659,   2.00046086,   2.33502841,
             2.67085862,   3.00865722,   3.3493495 ,   3.69411659,
             4.04443884,   4.40214634,   4.76948118,   5.1491704 ,
             5.54450321,   5.95941591,   6.39854765,   6.86724281,
             7.3714118 ,   7.91714287,   8.50995922,   9.1537075 ,
             9.84941292,  10.59480476,  11.3851366 ,  12.21489906,
            13.07900047,  13.97249222,  14.88963032,  15.82362843,
            16.76747131,  17.71509743,  18.66210938,  19.605793  ,
            20.54499518,  21.4779822 ,  22.40397865,  23.32236149,
            24.23251133,  25.13383794,  26.0257901 ,  26.90785984,
            27.77958485,  28.64055043,  29.49038969,  30.32878485,
            31.15546609,  31.97021166,  32.77284639,  33.56324014,
            34.3413056 ,  35.1069964 ,  35.86030526,  36.60126   ,
            37.32992187,  38.04638267,  38.750761  ,  39.44320076,
            40.12386792,  40.79294734,  41.45064064,  42.09716415,
            42.73274625,  43.35762528,  43.97204697,  44.57626374,
            45.17053258,  45.75511325,  46.33026766,  46.89625695,
            47.45334275,  48.0017845 ,  48.54183939,  49.07376113,
            49.59779916,  50.11419933,  50.62320079,  51.12503869,
            51.61994169,  52.10813175,  52.58982474,  53.06522926,
            53.53454666,  53.99797104,  54.45568858,  54.90787732,
            55.35470726,  55.79633995,  56.23292769,  56.66461435,
            57.09153389,  57.51381116,  57.93155986,  58.34488469,
            58.75387887,  59.15862474,  59.55919177,  59.95563977,
            60.34801363,  60.73634652,  61.12065795,  61.50095275,
            61.87722169,  62.24944061,  62.6175688 ,  62.98155002,
            63.3413111 ,  63.6967619 ,  64.04779419,  64.39428222,
            64.73608175,  65.07303015,  65.40494546,  65.73162743,
            66.05285733,  66.36839722,  66.67799154,  66.98136628,
            67.27823129,  67.5682795 ,  67.85118942,  68.12662456,
            68.39423657,  68.65366673,  68.90454521,  69.14649675,
            69.37914038,  69.6020903 ,  69.81496214,  70.01737144,
            70.20893729,  70.38928469,  70.55804591,  70.71486276,
            70.85938872,  70.9912902 ,  71.11024871,  71.21595922,
            71.30812349,  71.38640637,  71.45032307,  71.49904241,
            71.53102143,  71.53102144], dtype=float)


class PsiLoadError(ValueError):
    pass


def _model_name(path: str | Path) -> str:
    p = Path(path)
    return (p.parent.parent.name if p.parent.name in ("historical", "piControl") else p.parent.name) if re.fullmatch(r"r\d+i\d+p\d+f\d+", p.name) else p.name


def _basin_labels(ds: xr.Dataset, variable: str) -> list[str]:
    """Decode basin labels from the common CMIP6 metadata forms."""
    n = ds.sizes["basin"]

    # String-valued basin/sector/region coordinate.
    for name in ("basin", "sector", "region", "3basin"):
        if name not in ds or ds[name].size != n:
            continue
        values = np.asarray(ds[name].values)
        if values.dtype.kind in "USO":
            if values.ndim == 2:
                labels = ["".join(str(x.decode() if isinstance(x, bytes) else x) for x in row).strip() for row in values]
            else:
                labels = [x.decode().strip() if isinstance(x, bytes) else str(x).strip() for x in values.ravel()]
            if len(labels) == n:
                return labels

    basin = ds["basin"]
    values = np.asarray(basin.values).ravel()
    attrs = [basin.attrs, ds[variable].attrs]
    attrs += [ds[name].attrs for name in ("sector", "region", "3basin") if name in ds]

    for a in attrs:
        if "flag_values" in a and "flag_meanings" in a:
            flags = np.asarray(a["flag_values"]).astype(float).astype(int).ravel()
            meanings = str(a["flag_meanings"]).split()
            mapping = dict(zip(flags, meanings))
            try:
                return [mapping[int(float(v))] for v in values]
            except (KeyError, ValueError):
                pass

        if "requested" in a:
            mapping = {
                int(float(number)): label
                for label, number in re.findall(r"([A-Za-z_-]+)\s*=\s*([0-9.]+)", str(a["requested"]))
            }
            if mapping:
                try:
                    return [mapping[int(float(v))] for v in values]
                except (KeyError, ValueError):
                    pass

        # IPSL style: "1=Global 2=Atlantic 3=Indo-Pacific"
        pairs = re.findall(r"(\d+)\s*=\s*([A-Za-z -]+)", str(a.get("long_name", "")))
        if pairs:
            mapping = {int(number): label.strip() for number, label in pairs}
            try:
                return [mapping[int(float(v))] for v in values]
            except (KeyError, ValueError):
                pass

    raise PsiLoadError("Could not decode basin labels.")


def load_psi(
    path: str | Path,
    year: int,
    *,
    variable: PsiVariable = "msftyz",
    experiment: str = "historical",
) -> xr.Dataset:
    """Load one CMIP6 overturning-streamfunction file for one year."""
    if variable not in ("msftmz", "msftyz"):
        raise ValueError("variable must be 'msftmz' or 'msftyz'")

    path = Path(path)
    model = _model_name(path)

    # One yearly file only.
    patterns = [
        path / variable / f"{variable}_Omon_{model}_{experiment}_*_{year}01-{year}12.nc",
        path / f"{variable}_Omon_{model}_{experiment}_*_{year}01-{year}12.nc",
    ]
    files = sorted({f for pattern in patterns for f in glob.glob(str(pattern))})

    if not files:
        raise FileNotFoundError(f"No {variable} file found for {model}, {year}.")
    if len(files) > 1:
        raise PsiLoadError(f"More than one {variable} file found for {model}, {year}: {files}")

    ds = xr.open_dataset(files[0])

    # Variable must be explicit.
    if variable not in ds:
        raise PsiLoadError(f"{variable!r} not found in {files[0]}")

    # Standard dimension names.
    aliases = {
        "lev": ("olev", "olevel", "depth", "deptht", "zlev", "depth_std"),
        "basin": ("region", "basin_index", "3basin"),
        "y": ("j", "nj", "yh", "nlat", "latitude", "lat", "gridlatitude", "grid_latitude", "rlat", "j-mean", "j_mean", "j-meanbasin", "j_meanbasin"),
    }
    for target, names in aliases.items():
        if target not in ds.dims:
            found = [name for name in names if name in ds.dims]
            if len(found) != 1:
                raise PsiLoadError(f"Could not identify {target!r} dimension. Found: {found}")
            ds = ds.rename({found[0]: target})

    required = {"time", "lev", "basin", "y"}
    if not required.issubset(ds[variable].dims):
        raise PsiLoadError(f"Unexpected {variable} dimensions: {ds[variable].dims}")

    # Remove irrelevant dimensions (e.g. IPSL x=1).
    squeeze = [d for d in ds.dims if d not in required and ds.sizes[d] == 1]
    if squeeze:
        ds = ds.squeeze(squeeze, drop=True)

    # Keep only the requested calendar year.
    ds = ds.where(ds.time.dt.year == year, drop=True)
    if ds.sizes.get("time", 0) == 0:
        raise PsiLoadError(f"No time records for {year}.")

    # Depth -> metres, positive downward.
    units = str(ds.lev.attrs.get("units", "")).strip().lower()
    scale = {
        "m": 1.0, "meter": 1.0, "meters": 1.0, "metre": 1.0, "metres": 1.0,
        "cm": 0.01, "centimeter": 0.01, "centimeters": 0.01,
        "centimetre": 0.01, "centimetres": 0.01,
        "km": 1000.0, "kilometer": 1000.0, "kilometers": 1000.0,
        "kilometre": 1000.0, "kilometres": 1000.0,
    }.get(units)
    if scale is None:
        raise PsiLoadError(f"Unsupported depth units: {ds.lev.attrs.get('units')!r}")

    lev = np.asarray(ds.lev.values, dtype=float) * scale
    if np.nanmedian(lev) < 0:
        lev = -lev
    ds = ds.assign_coords(lev=("lev", lev, {"units": "m", "positive": "down"})).sortby("lev")

    # Physical latitude. Never invent it.
    lat = None
    for name in ("nav_lat", "geolat", "latitude", "gridlatitude", "grid_latitude", "lat", "rlat", "j-meanbasin", "j_meanbasin", "y"):
        if name not in ds:
            continue
        candidate = ds[name].squeeze(drop=True)
        if candidate.ndim != 1 or candidate.size != ds.sizes["y"]:
            continue
        try:
            values = np.asarray(candidate.values, dtype=float)
        except (TypeError, ValueError):
            continue
        if (
            np.all(np.isfinite(values))
            and values.min() >= -90
            and values.max() <= 90
            and not np.allclose(values, np.arange(values.size))
            and not np.allclose(values, np.arange(1, values.size + 1))
        ):
            lat = values
            break

    if lat is None and model == "CNRM-CM6-1" and variable == "msftyz":
        if ds.sizes["y"] != CNRM_CM6_1_MSFTYZ_LAT.size:
            raise PsiLoadError(
                f"Unexpected CNRM-CM6-1 msftyz y size: {ds.sizes['y']} "
                f"(expected {CNRM_CM6_1_MSFTYZ_LAT.size})."
            )
        lat = CNRM_CM6_1_MSFTYZ_LAT.copy()

    if lat is None:
        raise PsiLoadError("Could not identify a physical latitude coordinate.")

    ds = ds.assign_coords(
        y=("y", np.arange(ds.sizes["y"])),
        lat=("y", lat, {"units": "degrees_north"}),
    )

    # Basin labels -> atlantic / indo_pacific / global.
    labels = _basin_labels(ds, variable)
    if model in REVERSED_BASIN_MODELS:
        labels = list(reversed(labels))

    def normalise(label: str) -> str:
        return re.sub(r"_+", "_", str(label).strip().lower().replace("-", "_").replace(" ", "_"))

    canonical = []
    for label in labels:
        name = normalise(label)
        canonical.append(next((basin for basin, names in BASIN_ALIASES.items() if name in names), None))

    indices, names = [], []
    for basin in ("atlantic", "indo_pacific", "global"):
        matches = [i for i, name in enumerate(canonical) if name == basin]
        if len(matches) == 1:
            indices.append(matches[0])
            names.append(basin)
        elif len(matches) > 1:
            raise PsiLoadError(f"Ambiguous {basin} basin labels: {labels}")

    if "atlantic" not in names:
        raise PsiLoadError(f"Atlantic basin not found. Decoded labels: {labels}")

    ds = ds.isel(basin=indices).assign_coords(basin=("basin", names))

    # Streamfunction -> Sverdrup.
    psi = ds[variable]
    psi_units = str(psi.attrs.get("units", "")).lower().replace(" ", "")

    if (model, variable) in VOLUME_TRANSPORT_MODELS or psi_units in {"m3s-1", "m3/s", "m^3s-1", "m**3s-1"}:
        psi = psi / 1e6
    elif psi_units in {"kgs-1", "kg/s", "kgs^-1", "kgs**-1"}:
        psi = psi / RHO0 / 1e6
    elif psi_units not in {"sv", "sverdrup", "sverdrups"}:
        raise PsiLoadError(f"Unsupported streamfunction units: {ds[variable].attrs.get('units')!r}")

    psi = psi.rename("psi")
    psi.attrs.update({
        "units": "Sv",
        "source_variable": variable,
        "source_model": model,
    })

    out = psi.to_dataset().assign_coords(lat=ds.lat)
    return out.transpose("time", "lev", "basin", "y")


def load_msftyz(path: str | Path, year: int, **kwargs) -> xr.Dataset:
    return load_psi(path, year, variable="msftyz", **kwargs)


def load_msftmz(path: str | Path, year: int, **kwargs) -> xr.Dataset:
    return load_psi(path, year, variable="msftmz", **kwargs)