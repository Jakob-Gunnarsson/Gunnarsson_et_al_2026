"""Combine the 1992–2014 regridded fields"""
import argparse
from pathlib import Path

import xarray as xr

from analysis.model_groups import model_groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='write composites to a separate directory')
    args = parser.parse_args()
    ranking = Path('outputs/global/normalized/diagnostics_global_1992-2014.csv')
    means, low, high = model_groups(1992, 2014, ranking)
    root = Path('outputs/density/regridded')
    destination = args.output or Path('outputs/density/composite')
    paths = [root / f'{model}.nc'
             for model in means.index]
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f'Missing regridded fields: {missing}')
    datasets = [xr.open_dataset(path) for path in paths]
    try:
        combined = xr.concat(datasets, dim=xr.IndexVariable('model', means.index))
        lon, lat = xr.broadcast(combined.x, combined.y)
        def box(lon1, lon2, lat1, lat2):
            return (lon >= lon1) & (lon <= lon2) & (lat >= lat1) & (lat <= lat2)
        marginal = (box(-6, 37, 30, 46) | box(9, 31, 53, 66) |
                    box(27, 42, 40, 48) | box(32, 44, 12, 30) |
                    box(47, 57, 22, 31))
        ocean = combined.where(~marginal)
        difference = ocean.sel(model=high).mean('model', skipna=False) - ocean.sel(model=low).mean('model', skipna=False)
        mean = ocean.mean('model', skipna=False)
        destination.mkdir(parents=True, exist_ok=True)
        for name, field in [('model_difference_delta_rho.nc', difference), ('model_mean_delta_rho.nc', mean)]:
            target = destination / name
            if target.exists():
                with xr.open_dataset(target) as saved:
                    xr.testing.assert_allclose(saved.load(), field.compute())
                continue
            temporary = target.with_suffix('.partial.nc')
            field.to_netcdf(temporary)
            temporary.replace(target)
        print('Wrote 1992–2014 density composites with 1992–2014 groups')
    finally:
        for dataset in datasets:
            dataset.close()


if __name__ == '__main__':
    main()
