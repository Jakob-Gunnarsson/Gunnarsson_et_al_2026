"""Calculate upper-ocean observational local DCOM."""
import os
import argparse
from pathlib import Path

import dask
import gsw
import numpy as np
import pandas as pd
import xarray as xr
from xgcm import Grid
from xgcm.autogenerate import generate_grid_ds

from analysis.model_groups import OBSERVATIONS
from preprocessing.load_observations import load_obs

DATA = Path(os.path.expandvars('$CMIP6_DATA/observations'))
OUT = Path('outputs/local/observations')


def calculate_year(source, year, output):
    target = OUT / source / f'{year}.nc'
    target = output or target
    if target.exists():
        with xr.open_dataset(target) as existing:
            if existing.sizes.get('time') != 12 or 'Dcom' not in existing:
                raise ValueError(f'Incomplete existing checkpoint {target}')
        print(f'Existing {target}')
        return
    with dask.config.set(scheduler='single-threaded'):
        ds = load_obs(DATA / source, year=year, depth=2000)
        if ds is None or ds.sizes.get('time') != 12:
            raise ValueError(f'Missing monthly input for {source} {year}')
        raw_time = ds.time.values
        months = (pd.to_datetime(raw_time).to_period('M') if np.issubdtype(raw_time.dtype, np.datetime64)
                  else pd.PeriodIndex([f'{int(t) // 100:04d}-{int(t) % 100:02d}' for t in raw_time], freq='M'))
        if not months.equals(pd.period_range(f'{year}-01', periods=12, freq='M')):
            raise ValueError(f'Unexpected months for {source} {year}: {months}')
        if source == 'IAP':
            # Restore nominal layer widths where both tracers are valid in each month.
            bounds = ds.lev_bounds
            thickness = (bounds.isel(bnds=1, drop=True).clip(max=2000) -
                         bounds.isel(bnds=0, drop=True).clip(max=2000)).clip(min=0)
            ds['thkcello'] = thickness.where((thickness > 0) & ds.thetao.notnull() & ds.so.notnull())
        ds = generate_grid_ds(ds.chunk({'time': 1}), {'Z': 'lev'})
        grid = Grid(ds, coords={'Z': {'center': 'lev', 'left': 'lev_left'}}, metrics={('Z',): ['thkcello']})
        height = grid.integrate(xr.ones_like(ds.thkcello), 'Z')
        height = height.where(height != 0)
        wet_height = ds.thkcello.where(ds.thetao.notnull() & ds.so.notnull()).sum('lev')
        ds = ds.where(wet_height > 1999.9)
        z = ds.thetao * 0 + ds.thkcello.cumsum('lev') - .5 * ds.thkcello
        center = grid.integrate(z, 'Z') / height
        t = grid.integrate(ds.thetao, 'Z') / height
        s = grid.integrate(ds.so, 'Z') / height
        h = gsw.dynamic_enthalpy(ds.so, ds.thetao, z) - gsw.dynamic_enthalpy(ds.so, ds.thetao, center)
        mixed = gsw.dynamic_enthalpy(ds.so * 0 + s, t, z) - gsw.dynamic_enthalpy(ds.so * 0 + s, t, center)
        result = (grid.integrate((mixed - h) / 9.81, 'Z') / height).where(wet_height > 1999.9).rename('Dcom').compute()
        if not np.isfinite(result).any():
            raise ValueError('No valid local values')
        result.attrs.update(units='m', description='Figure 2 upper-ocean local DCOM; tracer-covered thickness >1999.9 m')
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix('.partial.nc')
        result.to_netcdf(temporary)
        temporary.replace(target)
        print(f'Wrote {target}', flush=True)
        ds.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', nargs='?', choices=['IAP', 'EN4', 'ECCO'])
    parser.add_argument('year', nargs='?', type=int)
    parser.add_argument('--output', type=Path, help='separate checkpoint path for a verification run')
    args = parser.parse_args()
    if args.output and (args.source is None or args.year is None):
        parser.error('--output requires a single source and year')
    for source in ([args.source] if args.source else OBSERVATIONS):
        for year in ([args.year] if args.year is not None else range(1992, 2015)):
            calculate_year(source, year, args.output)


if __name__ == '__main__':
    main()
