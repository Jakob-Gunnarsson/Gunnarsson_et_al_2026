"""Calculate 1992–2014 depth-decomposition diagnostics, one model-year at a time.

Per-year files allow long calculations to resume without reprocessing completed
model-years. Run from the project root; see README.md for the input paths.
"""
import os
import argparse
import fcntl
from pathlib import Path
import re
import time

import dask
import pandas as pd
import xarray as xr

from analysis.model_groups import model_groups
from diagnostics.depth_decomposition import depth_anomalies, split_at_depth
from diagnostics.dcom import compute_DCOM
from preprocessing.load_cmip6 import load_cmip6
from preprocessing.load_observations import load_obs

DATA = Path(os.path.expandvars('$CMIP6_DATA'))
OUTPUT = Path('outputs/decomposition/annual')
OBSERVATIONS = ['EN4', 'IAP', 'ECCO']
METRICS = ['DCOM', 'DCOM_T', 'DCOM_S', 'DCOM_upper_T', 'DCOM_upper_S',
           'DCOM_deep_T', 'DCOM_deep_S', 'DCOM_residual_TS', 'DCOM_residual']


def calculate(model, year):
    if model in OBSERVATIONS:
        ds = load_obs(DATA / 'observations' / model, year=year, depth='full')
    else:
        root = DATA / model / 'historical'
        members = sorted(p for p in root.iterdir() if p.is_dir() and re.match(r'r1i1p1f*', p.name))
        if len(members) != 1:
            raise ValueError(f'{model}: expected one original r1i1p1f* member; found {members}')
        ds = load_cmip6(members[0], year=year, depth='full')
    if ds is None:
        raise RuntimeError(f'Could not load {model} for {year}')
    try:
        # IAP stores integer YYYYMM codes instead of datetime coordinates.
        if model == 'IAP':
            months = ds.time.values.tolist()
            expected = [year * 100 + month for month in range(1, 13)]
        else:
            months = list(zip(ds.time.dt.year.values.tolist(), ds.time.dt.month.values.tolist()))
            expected = [(year, month) for month in range(1, 13)]
        if months != expected:
            raise ValueError(f'{model} {year}: expected 12 chronological months, got {months}')
        # The high-resolution GFDL grid otherwise exceeds available memory.
        # Spatial chunking can change floating-point reduction order.
        chunks = {'time': 1, 'y': 120, 'x': 120} if model == 'GFDL-CM4' else {'time': 1}
        ds = ds.chunk(chunks)
        split, upper = split_at_depth(ds, split_depth=2000.0)
        tm, tu, td = depth_anomalies(split.thetao, upper, split.areacello, split.thkcello)
        sm, su, sd = depth_anomalies(split.so, upper, split.areacello, split.thkcello)
        full = compute_DCOM(split, split.thetao, split.so, decomposition=True)
        thermal = compute_DCOM(split, split.thetao, sm, decomposition=True)
        haline = compute_DCOM(split, tm, split.so, decomposition=True)
        upper_t = compute_DCOM(split, tm + tu, sm, decomposition=True)
        deep_t = compute_DCOM(split, tm + td, sm, decomposition=True)
        upper_s = compute_DCOM(split, tm, sm + su, decomposition=True)
        deep_s = compute_DCOM(split, tm, sm + sd, decomposition=True)
        result = xr.Dataset({
            'DCOM': full, 'DCOM_T': thermal, 'DCOM_S': haline,
            'DCOM_upper_T': upper_t, 'DCOM_upper_S': upper_s,
            'DCOM_deep_T': deep_t, 'DCOM_deep_S': deep_s,
            'DCOM_residual_TS': full - thermal - haline,
            'DCOM_residual': full - upper_t - upper_s - deep_t - deep_s,
        }).compute()
        index = pd.to_datetime([f'{year}-{month}-01' for month in range(1, 13)])
        return pd.DataFrame({name: result[name].values for name in METRICS}, index=index)
    finally:
        ds.close()


def assemble(output=None):
    target = output or Path('outputs/decomposition/diagnostics_depth_decomposition.csv')
    means, _, _ = model_groups(1992, 2014, Path('outputs/global/diagnostics_global_1992-2014.csv'))
    models = means.index.tolist() + OBSERVATIONS
    def checkpoint(model, year):
        return OUTPUT / model / f'{year}.csv'

    missing = [str(checkpoint(model, year)) for model in models for year in range(1992, 2015)
               if not checkpoint(model, year).is_file()]
    if missing:
        raise FileNotFoundError(f'{len(missing)} model-year checkpoints missing; first: {missing[:5]}')

    series = {}
    for model in models:
        years = []
        for year in range(1992, 2015):
            path = checkpoint(model, year)
            frame = pd.read_csv(path, index_col=0, parse_dates=True)
            expected = pd.date_range(f'{year}-01-01', f'{year}-12-01', freq='MS')
            if not frame.index.equals(expected) or list(frame.columns) != METRICS:
                raise ValueError(f'Incomplete or incompatible checkpoint: {path}')
            years.append(frame)
        series[model] = pd.concat(years)

    result = pd.concat(series, axis=1).swaplevel(0, 1, axis=1).sort_index(axis=1)
    if target.exists():
        existing = pd.read_csv(target, header=[0, 1], index_col=0, parse_dates=True)
        pd.testing.assert_frame_equal(existing, result, check_exact=False, rtol=1e-12, atol=1e-15, check_freq=False, check_names=False)
        print(f'Verified existing {target}')
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix('.csv.partial')
    result.to_csv(temporary, index_label='time')
    temporary.replace(target)
    print(f'Wrote {target}: {len(result)} months, {len(models)} sources')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assemble', action='store_true', help='assemble existing checkpoints only')
    parser.add_argument('--model', help='CMIP6 model or EN4, IAP, ECCO')
    parser.add_argument('--year', type=int, choices=range(1992, 2015))
    parser.add_argument('--start', type=int, choices=range(1992, 2015))
    parser.add_argument('--end', type=int, choices=range(1992, 2015))
    parser.add_argument('--all', action='store_true', help='process every model and 1992–2014 year')
    parser.add_argument('--output', type=Path, default=OUTPUT, help='separate checkpoint directory')
    args = parser.parse_args()
    if args.assemble:
        if args.model or args.year or args.start or args.end or args.all:
            parser.error('--assemble cannot be combined with calculation selection')
        assemble(None if args.output == OUTPUT else args.output)
        return
    if args.all or not (args.model or args.year or args.start or args.end):
        if args.model or args.year or args.start or args.end:
            parser.error('--all cannot be combined with model or year selections')
        from analysis.model_groups import MODELS
        models = MODELS + OBSERVATIONS
        years = range(1992, 2015)
    else:
        if args.model is None:
            parser.error('provide --model and --year or --start/--end, or --all')
        if args.year is not None and args.start is None and args.end is None:
            years = [args.year]
        elif args.year is None and args.start is not None and args.end is not None and args.start <= args.end:
            years = range(args.start, args.end + 1)
        else:
            parser.error('select one --year or a valid --start/--end range')
        models = [args.model]
    args.output.mkdir(parents=True, exist_ok=True)
    # A single writer avoids racing on model-year checkpoint files.
    with (args.output / '.lock').open('a') as lock, dask.config.set(scheduler='single-threaded'):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for model in models:
            for year in years:
                target = args.output / model / f'{year}.csv'
                if target.exists():
                    previous = pd.read_csv(target, index_col=0, parse_dates=True)
                    expected = pd.date_range(f'{year}-01-01', f'{year}-12-01', freq='MS')
                    if not previous.index.equals(expected) or list(previous.columns) != METRICS:
                        raise ValueError(f'Incomplete or incompatible checkpoint: {target}')
                    print(f'{model} {year}: existing {target}', flush=True)
                    continue
                start = time.perf_counter()
                frame = calculate(model, year)
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary = target.with_suffix('.csv.partial')
                frame.to_csv(temporary, index_label='time')
                temporary.replace(target)
                print(f'{model} {year}: wrote {target} (current loader calculation) in {time.perf_counter()-start:.1f}s', flush=True)
    if (args.all or not (args.model or args.year or args.start or args.end)) and args.output == OUTPUT:
        assemble()


if __name__ == '__main__':
    main()
