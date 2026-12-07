"""Calculate the 0–2000 m local DCOM and thermal/haline components."""
import argparse
import os
from pathlib import Path
import dask
import xarray as xr
from diagnostics.local_dcom import calculate, column_height
from analysis.model_groups import MODELS
from preprocessing.load_cmip6 import load_cmip6


def calculate_year(model, year):
    root = Path(os.environ['CMIP6_DATA']) / model / 'historical'
    members = sorted(root.glob('r1i1p1f*'))
    if len(members) != 1:
        raise ValueError(f'Expected one historical member in {root}: {members}')
    target = Path('outputs/local/annual') / f'Dcom_{model}_{year}01-{year}12.nc'
    if target.exists():
        with xr.open_dataset(target) as saved:
            months = list(zip(saved.time.dt.year.values.tolist(), saved.time.dt.month.values.tolist()))
            if months != [(year, month) for month in range(1, 13)] or not {'Dcom', 'Dcom_t', 'Dcom_s'} <= set(saved.data_vars):
                raise ValueError(f'Invalid checkpoint: {target}')
        print(f'Existing {target}')
        return
    with dask.config.set(scheduler='single-threaded'):
        ds = load_cmip6(members[0], year, depth=2000)
        if ds is None:
            raise RuntimeError(f'Cannot load {model} {year}')
        try:
            months = list(zip(ds.time.dt.year.values.tolist(), ds.time.dt.month.values.tolist()))
            if months != [(year, month) for month in range(1, 13)]:
                raise ValueError('Incomplete monthly input')
            if model == 'MIROC6':
                # The manuscript selection uses the original (uncorrected) thickness mask.
                reference = load_cmip6(members[0], year, depth=2000, corrected_metrics=False)
                try:
                    reference, old_height = column_height(reference)
                    mask = (old_height > 1999.9).compute()
                finally:
                    reference.close()
            else:
                mask = None
            result = calculate(ds, mask).compute()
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
    parser.add_argument('year', nargs='?', type=int)
    args = parser.parse_args()
    for model in ([args.model] if args.model else MODELS):
        for year in ([args.year] if args.year is not None else range(1992, 2015)):
            calculate_year(model, year)


if __name__ == '__main__':
    main()
