"""Calculate one model-year of Figure 3 density anomalies with the current loader."""
import os
import argparse
from pathlib import Path
import re

import dask
import gsw
import xarray as xr

from analysis.model_groups import MODELS
from preprocessing.load_cmip6 import load_cmip6

DATA = Path(os.path.expandvars('$CMIP6_DATA'))
OUTPUT = Path('outputs/density/annual')


def calculate_year(model, year, output):
    output = output or OUTPUT
    members = sorted(p for p in (DATA / model / 'historical').iterdir()
                     if p.is_dir() and re.fullmatch(r'r1i1p1f\d+', p.name))
    if len(members) != 1:
        raise ValueError(f'{model}: expected one original member, found {members}')
    target = output / model / f'{year}.nc'
    if target.exists():
        with xr.open_dataset(target) as saved:
            months = list(zip(saved.time.dt.year.values.tolist(), saved.time.dt.month.values.tolist()))
            if months != [(year, month) for month in range(1, 13)] or not {'rho', 'rho_s', 'rho_t', 'thkcello', 'areacello'} <= set(saved.data_vars):
                raise ValueError(f'Invalid checkpoint: {target}')
        print(f'Existing {target}')
        return
    with dask.config.set(scheduler='single-threaded'):
        ds = load_cmip6(members[0], year=year, depth='full')
        if ds is None:
            raise RuntimeError('Loader failed')
        try:
            months = list(zip(ds.time.dt.year.values.tolist(), ds.time.dt.month.values.tolist()))
            if months != [(year, month) for month in range(1, 13)]:
                raise ValueError(f'Expected 12 chronological months, found {months}')
            chunks = {'time': 1, 'y': 120, 'x': 120} if model == 'GFDL-CM4' else {'time': 1}
            ds = ds.chunk(chunks)
            zc = ds.thkcello.cumsum('lev') - 0.5 * ds.thkcello
            zc = zc.where(ds.thkcello > 0)
            weights = (ds.areacello * ds.thkcello).fillna(0)
            sm = ds.so.weighted(weights).mean(('lev', 'y', 'x'))
            tm = ds.thetao.weighted(weights).mean(('lev', 'y', 'x'))
            mixed = gsw.density.rho(sm, tm, zc)
            result = xr.Dataset({
                'rho': gsw.density.rho(ds.so, ds.thetao, zc) - mixed,
                'rho_s': gsw.density.rho(ds.so, tm, zc) - mixed,
                'rho_t': gsw.density.rho(sm, ds.thetao, zc) - mixed,
                'areacello': ds.areacello, 'thkcello': ds.thkcello,
            })
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix('.partial.nc')
            # Match the GFDL regrid's spatial reads to the file layout. This
            # changes storage only, not the diagnostic values or precision.
            encoding = ({name: {'chunksizes': (1, ds.sizes['lev'], 120, 120)}
                         for name in ['rho', 'rho_s', 'rho_t', 'thkcello']}
                        if model == 'GFDL-CM4' else {})
            result.to_netcdf(temporary, encoding=encoding)
            temporary.replace(target)
            print(f'Wrote {target}', flush=True)
        finally:
            ds.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', nargs='?')
    parser.add_argument('year', nargs='?', type=int)
    parser.add_argument('--output', type=Path, help='separate annual output directory')
    args = parser.parse_args()
    if args.output and (args.model is None or args.year is None):
        parser.error('--output requires a single source and year')
    for model in ([args.model] if args.model else MODELS):
        for year in ([args.year] if args.year is not None else range(1992, 2015)):
            calculate_year(model, year, args.output)


if __name__ == '__main__':
    main()
