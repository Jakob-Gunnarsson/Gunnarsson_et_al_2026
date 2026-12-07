"""Prepare common-grid local DCOM composites and basin zonal means."""
from pathlib import Path
import argparse
import glob
import time
import dask
import numpy as np
import pandas as pd
import xarray as xr
from scipy.interpolate import griddata

period = '1992-2014'
start_year, end_year = 1992, 2014

def regrid_dataset(ds):
    out = {}
    for var in ds.data_vars:
            out[var] = regrid_regular(ds[var])

    # Merge back into a Dataset
    out_ds = xr.Dataset(out)

    out_ds = out_ds.assign_attrs(ds.attrs)

    return out_ds

def regrid_regular(input_da):
    # Detect coordinate names
    lon_name = 'lon' if 'lon' in input_da.coords else 'longitude'
    lat_name = 'lat' if 'lat' in input_da.coords else 'latitude'

    if lon_name not in input_da.coords or lat_name not in input_da.coords:
        lon, lat = np.meshgrid(input_da.x, input_da.y)
        input_da = input_da.assign_coords(lon=(("y", "x"), lon), lat=(("y", "x"), lat))
        lon_name = 'lon'
        lat_name = 'lat'

    lon, lat = xr.broadcast(input_da[lon_name], input_da[lat_name])
    lon = lon.transpose(*input_da.dims).values
    lat = lat.transpose(*input_da.dims).values
    data = input_da.values

    # Ensure lon in [-180, 180]
    lon = ((lon + 180) % 360) - 180

    # Duplicate data near the seam to allow wraparound interpolation
    seam_threshold = 2  # degrees
    seam_mask_left = lon > (180 - seam_threshold)
    seam_mask_right = lon < (-180 + seam_threshold)

    # Flatten all arrays
    points = np.column_stack((lon.ravel(), lat.ravel()))
    values = data.ravel()

    # Duplicate wraparound points (lon ± 360)
    if np.any(seam_mask_left):
        points = np.concatenate([points, np.column_stack(((lon[seam_mask_left] - 360).ravel(), lat[seam_mask_left].ravel()))])
        values = np.concatenate([values, data[seam_mask_left].ravel()])
    if np.any(seam_mask_right):
        points = np.concatenate([points, np.column_stack(((lon[seam_mask_right] + 360).ravel(), lat[seam_mask_right].ravel()))])
        values = np.concatenate([values, data[seam_mask_right].ravel()])

    # Target regular grid
    x_t = np.linspace(-180, 180, 360)  # lon
    y_t = np.linspace(-90, 90, 180)    # lat
    X_t, Y_t = np.meshgrid(x_t, y_t)

    # Interpolate
    interpolated = griddata(points, values, (X_t, Y_t), method='linear')

    # Create DataArray
    regridded_da = xr.DataArray(
        interpolated,
        dims=("y", "x"),
        coords={"x": x_t, "y": y_t},
        attrs=input_da.attrs
    )

    return regridded_da

def make_simple_basin_masks(
    template_da
):

    lon = (
        (
            template_da.x.values
            + 180
        )
        % 360
    ) - 180

    lat = template_da.y.values

    lon2d, lat2d = np.meshgrid(
        lon,
        lat
    )

    wet = np.isfinite(
        template_da.values
    )

    atlantic = (
        (lon2d >= -100)
        &
        (lon2d <= 20)
        &
        (lat2d >= -65)
        &
        (lat2d <= 75)
    )

    masks = {

        "Global":
            wet,

        "Indo-Pacific":
            wet
            & (~atlantic),

        "Atlantic":
            wet
            & atlantic,
    }

    return {

        name:
            xr.DataArray(
                mask,

                dims=(
                    "y",
                    "x"
                ),

                coords={
                    "y": template_da.y,
                    "x": template_da.x,
                },

                name=name
            )

        for name, mask
        in masks.items()
    }

def basin_zonal_mean(
    da,
    mask
):

    return (
        da
        .where(mask)
        .mean(
            "x",
            skipna=True
        )
    )



def write_zonal(composite, mean, output_dir):
    basin_masks = make_simple_basin_masks(mean['Dcom'])
    basins = ['Global', 'Indo-Pacific', 'Atlantic']
    zonal = xr.concat([xr.Dataset({name: basin_zonal_mean(composite[name] * 100.0, basin_masks[basin])
                                    for name in ('Dcom', 'Dcom_s', 'Dcom_t')})
                       for basin in basins], dim=xr.IndexVariable('basin', basins))
    zonal.to_netcdf(output_dir / 'figure2_zonal_cm.nc')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assemble', action='store_true', help='calculate zonal means from saved composites')
    args = parser.parse_args()
    if args.assemble:
        output_dir = Path('outputs/global/normalized')
        with xr.open_dataset(output_dir / 'figure2_composite.nc') as composite, \
             xr.open_dataset(output_dir / 'figure2_model_mean.nc') as mean:
            write_zonal(composite.load(), mean.load(), output_dir)
        print('Wrote Figure 2 zonal means from saved composites')
        return
    models = sorted(pd.read_csv('outputs/global/normalized/model_groups_1992-2014.csv',
                                index_col='model').index.tolist())

    # The original takes the final months after opening all annual files.
    # Audit all timestamps, then read those same months one model at a time.
    years = range(start_year, end_year + 1)
    clims = []
    folder = Path('outputs/local/annual')
    cache = Path('outputs/local/climatologies')
    cache.mkdir(parents=True, exist_ok=True)
    with dask.config.set(scheduler="single-threaded"):
        for i, model in enumerate(models):
            start = time.monotonic()
            cached = cache / f"{model}.nc"
            if cached.exists():
                with xr.open_dataset(cached) as previous:
                    clims.append(previous.load())
                print(f"{i + 1}/{len(models)} {model}: cached")
                continue
            files = sorted(glob.glob(str(folder / f"Dcom_{model}*.nc")))
            times = []
            for file in files:
                with xr.open_dataset(file) as ds:
                    times.extend(zip(ds.time.dt.year.values.tolist(), ds.time.dt.month.values.tolist()))
            expected = [(year, month) for year in years for month in range(1, 13)]
            if sorted(times)[-len(expected):] != expected:
                raise ValueError(f"{model}: final timestamps do not match {period}")
            subset = [file for file in files if any(file.endswith(f"_{year}01-{year}12.nc") for year in years)]
            if len(subset) != len(years):
                raise ValueError(f"{model}: expected {len(years)} annual files, found {len(subset)}")
            with xr.open_mfdataset(subset, parallel=False) as ds:
                selected_times = list(zip(ds.time.dt.year.values.tolist(), ds.time.dt.month.values.tolist()))
                if selected_times != expected:
                    raise ValueError(f"{model}: unexpected order or duplicate timestamps")
                clim = ds.isel(time=slice(-len(expected), None)).mean("time").load()
            temporary = cached.with_suffix(".partial.nc")
            clim.to_netcdf(temporary)
            temporary.replace(cached)
            clims.append(clim)
            print(f"{i + 1}/{len(models)} {model}: {time.monotonic() - start:.1f}s")

    # Original model-specific trimming and regridding
    clims[5] = clims[5].isel(y=slice(1, -1)) #'CMCC-ESM2'
    clims[6] = clims[6].isel(x=slice(1, -1)) #'CNRM-CM6-1'
    clims[15] = clims[15].isel(x=slice(1, -1)) #'IPSL-CM6A-LR'
    regridded_models = [regrid_dataset(clims[i]) for i in range(len(models))]
    Dcom_stacked = xr.concat(regridded_models, dim='model')

    diagnostic_file = 'outputs/global/normalized/diagnostics_global_1992-2014.csv'
    df = pd.read_csv(diagnostic_file, header=[0, 1], index_col=0)
    df = df.loc[f'{start_year}-01-01':f'{end_year}-12-31']
    model_com = df['com'].drop(columns=['EN4', 'IAP', 'ECCO'], errors='ignore')
    if set(model_com.columns) != set(models) or (model_com.count() != len(years) * 12).any():
        raise ValueError('Global diagnostics do not cover the 26 models')
    model_com = model_com[models]
    means = model_com.mean()
    q50 = means.quantile(0.5)
    upper = means[means > q50].index.tolist()
    lower = means[means < q50].index.tolist()
    upper_idx = np.where(means > q50)[0].tolist()
    lower_idx = np.where(means < q50)[0].tolist()
    print(upper)
    print(lower)

    Dcom_stacked['Dcom_res'] = Dcom_stacked['Dcom'] - (Dcom_stacked['Dcom_s'] + Dcom_stacked['Dcom_t'])
    model_maps = Path('outputs/supplementary/local_dcom_models_1992-2014.nc')
    if not model_maps.exists():
        ordered_models = pd.read_csv('outputs/global/normalized/model_groups_1992-2014.csv', index_col='model').index
        fields = Dcom_stacked.assign_coords(model=models).sel(model=ordered_models).Dcom
        model_maps.parent.mkdir(parents=True, exist_ok=True)
        fields.to_netcdf(model_maps)
    Dcom_clim_mean = Dcom_stacked.mean(dim='model', skipna=False)

    u_stacked = Dcom_stacked.isel(model = upper_idx)
    l_stacked = Dcom_stacked.isel(model = lower_idx)
    Dcom_composite = u_stacked.mean(dim='model', skipna=False) - l_stacked.mean(dim='model', skipna=False)
    output_dir = Path('outputs/global/normalized')
    output_dir.mkdir(parents=True, exist_ok=True)
    if not (output_dir / 'figure2_composite.nc').exists():
        Dcom_composite.to_netcdf(output_dir / 'figure2_composite.nc')
    if not (output_dir / 'figure2_model_mean.nc').exists():
        Dcom_clim_mean.to_netcdf(output_dir / 'figure2_model_mean.nc')
    if not (output_dir / 'figure2_groups.csv').exists():
        pd.DataFrame({'model': models, 'group': ['high' if m in upper else 'low' for m in models]}).to_csv(
            output_dir / 'figure2_groups.csv', index=False)

    write_zonal(Dcom_composite, Dcom_clim_mean, output_dir)
    print('Wrote Figure 2 composites and zonal means')


if __name__ == '__main__':
    main()
