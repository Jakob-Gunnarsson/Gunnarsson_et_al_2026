"""annual density regridding.

Run from the project root; see README.md before running.
"""


import numpy as np
import xarray as xr

from scipy.interpolate import griddata

x_t = np.linspace(-180, 180, 360)
y_t = np.linspace(-90, 90, 180)
X_t, Y_t = np.meshgrid(x_t, y_t)

def regrid_2d(a, lon, lat):
    lon = ((lon + 180) % 360) - 180

    seam = 2.0
    seam_left = lon > 180 - seam
    seam_right = lon < -180 + seam

    points = np.column_stack([lon.ravel(), lat.ravel()])
    values = a.ravel()

    # Important: only remove bad coordinates, NOT NaN data
    coord_ok = np.isfinite(points).all(axis=1)
    points = points[coord_ok]
    values = values[coord_ok]

    if np.any(seam_left):
        p = np.column_stack([
            (lon[seam_left] - 360).ravel(),
            lat[seam_left].ravel()
        ])
        v = a[seam_left].ravel()

        ok = np.isfinite(p).all(axis=1)
        points = np.concatenate([points, p[ok]])
        values = np.concatenate([values, v[ok]])

    if np.any(seam_right):
        p = np.column_stack([
            (lon[seam_right] + 360).ravel(),
            lat[seam_right].ravel()
        ])
        v = a[seam_right].ravel()

        ok = np.isfinite(p).all(axis=1)
        points = np.concatenate([points, p[ok]])
        values = np.concatenate([values, v[ok]])

    out = griddata(points, values, (X_t, Y_t), method="linear")
    return out.astype("float32")


def regrid_da(da):
    lon = da.lon
    lat = da.lat

    if lon.ndim == 1 and lat.ndim == 1:
        lon2d, lat2d = np.meshgrid(lon.values, lat.values)
        lon = xr.DataArray(lon2d, dims=("y", "x"))
        lat = xr.DataArray(lat2d, dims=("y", "x"))

    out = xr.apply_ufunc(
        regrid_2d,
        da,
        lon,
        lat,
        input_core_dims=[["y", "x"], ["y", "x"], ["y", "x"]],
        output_core_dims=[["y_new", "x_new"]],
        vectorize=True,
        dask="parallelized",
        output_dtypes=[np.float32],
        dask_gufunc_kwargs={
            "output_sizes": {
                "y_new": len(y_t),
                "x_new": len(x_t),
            }
        },
    )

    out = out.rename({"y_new": "y", "x_new": "x"})
    out = out.assign_coords(y=y_t, x=x_t)
    out.attrs = da.attrs
    out.name = da.name

    return out

years = range(2010, 2011)


depth_common = np.array([
    5, 10, 20, 30, 50, 75, 100, 125, 150, 200,
    250, 300, 400, 500, 600, 700, 800, 900, 1000,
    1100, 1200, 1300, 1400, 1500, 1750, 2000, 2250,
    2500, 2750, 3000, 3500, 4000, 4500, 5000, 5500
])

depth_new = xr.DataArray(depth_common, dims="depth", name="depth")

vars3d = ["rho", "rho_t", "rho_s"]

def preprocess(ds):
    return ds[["rho", "rho_t", "rho_s", "areacello", "thkcello"]]

out = []

def interp1d(y, z, znew):
    m = np.isfinite(y) & np.isfinite(z)
    if m.sum() < 2:
        return np.full(znew.size, np.nan, dtype=np.float32)

    return np.interp(
        znew,
        z[m],
        y[m],
        left=np.nan,
        right=np.nan
    ).astype(np.float32)
