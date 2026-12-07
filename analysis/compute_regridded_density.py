"""Time-average and regrid one model's density anomalies"""
import argparse
from pathlib import Path

import dask
import numpy as np
import xarray as xr

from analysis.model_groups import MODELS
from diagnostics.density_regrid import depth_common, depth_new, interp1d, preprocess, regrid_da
from analysis.compute_density_anomaly import OUTPUT


def calculate_model(model, args):
    if (args.start, args.end) != (1992, 2014) and args.output is None:
        raise ValueError('A non-manuscript period requires a separate --output directory')
    paths = [args.input / model / f'{year}.nc' for year in range(args.start, args.end + 1)]
    missing = [str(path) for path in paths if not path.exists()]
    if not paths or missing:
        raise FileNotFoundError(f'Missing annual inputs: {missing}')
    root = args.output or Path('outputs/density/regridded')
    target = root / f'{model}.nc'
    if target.exists():
        raise FileExistsError(f'Output already exists: {target}')
    # Limit the high-resolution GFDL file chunks to keep the 23-year mean in memory.
    chunks = ({'time': 1, 'lev': -1, 'y': 120, 'x': 120} if model == 'GFDL-CM4'
              else {'time': -1, 'lev': -1})
    ds = xr.open_mfdataset(paths, combine='by_coords', chunks=chunks,
                           preprocess=preprocess, parallel=False, data_vars='minimal',
                           coords='minimal', compat='override')
    try:
        months = list(zip(ds.time.dt.year.values.tolist(), ds.time.dt.month.values.tolist()))
        expected = [(year, month) for year in range(args.start, args.end + 1) for month in range(1, 13)]
        if months != expected:
            raise ValueError('Annual input timestamps are incomplete or out of order')
        mean = ds.mean('time')
        zc = mean.thkcello.cumsum('lev') - 0.5 * mean.thkcello
        zc = zc.where(mean.thkcello > 0)
        interpolated = xr.Dataset({
            name: xr.apply_ufunc(interp1d, mean[name], zc, depth_new,
                input_core_dims=[['lev'], ['lev'], ['depth']], output_core_dims=[['depth']],
                vectorize=True, dask='parallelized', output_dtypes=[np.float32])
            for name in ['rho', 'rho_t', 'rho_s']
        }).assign_coords(depth=depth_common).astype('float32')
        interpolated = interpolated.chunk({'depth': 1, 'y': -1, 'x': -1})
        result = xr.Dataset({name: regrid_da(interpolated[name])
                             for name in ['rho', 'rho_t', 'rho_s']}).astype('float32')
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix('.partial.nc')
        result.to_netcdf(temporary)
        temporary.replace(target)
        print(f'Wrote {target}', flush=True)
    finally:
        ds.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', nargs='?')
    parser.add_argument('--start', type=int, default=1992)
    parser.add_argument('--end', type=int, default=2014)
    parser.add_argument('--input', type=Path, default=OUTPUT, help='annual input directory')
    parser.add_argument('--output', type=Path, help='separate regridded output directory')
    args = parser.parse_args()
    for model in ([args.model] if args.model else MODELS):
        calculate_model(model, args)


if __name__ == '__main__':
    # Avoid concurrent NetCDF/HDF5 access; the numerical operations are unchanged.
    with dask.config.set(scheduler='single-threaded'):
        main()
