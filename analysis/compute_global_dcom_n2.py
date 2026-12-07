"""Calculate monthly global DCOM and N² from annual input files."""
import os
import argparse
import fcntl
from pathlib import Path
import time

import dask
import numpy as np
import pandas as pd
import xarray as xr

import diagnostics.dcom as diagnostic
from diagnostics.buoyancy_frequency import figure1_n2
from preprocessing.load_cmip6 import load_cmip6
from preprocessing.load_observations import load_obs
from analysis.model_groups import MODELS, OBSERVATIONS, OBSERVATION_START

DATA = Path(os.path.expandvars('$CMIP6_DATA'))
OUTPUT = Path('outputs/global/annual')



def assemble(start, end, output_root):
    expected = pd.date_range(f'{start}-01-01', f'{end}-12-01', freq='MS')
    sources = MODELS + OBSERVATIONS
    columns = pd.MultiIndex.from_product([['com', 'N2'], sources])
    df = pd.DataFrame(index=expected, columns=columns, dtype=float)
    for model in sources:
        first = max(start, OBSERVATION_START.get(model, start))
        frames = []
        for year in range(first, end + 1):
            path = OUTPUT / model / f'{year}.csv'
            frame = pd.read_csv(path, parse_dates=['time']).set_index('time')
            months = pd.date_range(f'{year}-01-01', periods=12, freq='MS')
            if (not frame.index.equals(months) or list(frame.columns) != ['com', 'N2'] or
                    not np.isfinite(frame.to_numpy()).all()):
                raise ValueError(f'Invalid global diagnostic checkpoint: {path}')
            frames.append(frame)
        if frames:
            replacement = pd.concat(frames)
            for variable in ('com', 'N2'):
                df.loc[replacement.index, (variable, model)] = replacement[variable]
    comparison = df.loc['1992-01-01':'2014-12-31', 'com'].drop(columns=OBSERVATIONS)
    if len(comparison) != 276 or comparison.shape[1] != 26 or not np.isfinite(comparison.to_numpy()).all():
        raise ValueError('Incomplete model DCOM for 1992–2014')
    means = comparison.mean().sort_values()
    low = means < means.median()
    if low.sum() != 13:
        raise ValueError('Median split does not yield 13 models per group')
    groups = pd.DataFrame({'DCOM_mean': means, 'group': np.where(low, 'low', 'high'),
                           'figure1_number': np.arange(1, 27)})
    root = output_root
    root.mkdir(parents=True, exist_ok=True)
    target = root / f'diagnostics_global_{start}-{end}.csv'
    temporary = target.with_suffix('.csv.partial')
    df.sort_index(axis=1).to_csv(temporary, index_label='time')
    temporary.replace(target)
    groups.to_csv(root / 'model_groups_1992-2014.csv', index_label='model')
    print(f'Wrote {target} and 1992–2014 model ranking; ECCO uses the approved nominal thickness')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', nargs='?', help='CMIP6 model or EN4, IAP, ECCO')
    parser.add_argument('--assemble', action='store_true', help='assemble existing annual checkpoints only')
    parser.add_argument('--start', type=int)
    parser.add_argument('--end', type=int, default=2014)
    parser.add_argument('--output-root', type=Path)
    args = parser.parse_args()
    if args.start is not None and args.end < args.start:
        parser.error('invalid year range')
    if args.assemble:
        if args.model is not None or args.output_root is not None or args.end < 2014 or (args.start is not None and args.start > 1992):
            parser.error('--assemble requires all sources and a period including 1992–2014')
        for first in ([args.start] if args.start is not None else [1850, 1992]):
            assemble(first, args.end, OUTPUT.parent)
        return
    output = args.output_root or OUTPUT
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.lock').open('a') as lock, dask.config.set(scheduler='single-threaded'):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for model in ([args.model] if args.model else MODELS + OBSERVATIONS):
            first = args.start if args.start is not None else OBSERVATION_START.get(model, 1850)
            if first < OBSERVATION_START.get(model, 1850):
                parser.error(f'{model} is unavailable before {OBSERVATION_START.get(model, 1850)}')
            for year in range(first, args.end + 1):
                path = output / model / f'{year}.csv'
                expected = pd.date_range(f'{year}-01-01', periods=12, freq='MS')
                if path.exists():
                    frame = pd.read_csv(path, parse_dates=['time'])
                    if (list(frame.columns) != ['time', 'com', 'N2'] or
                            not pd.DatetimeIndex(frame.time).equals(expected) or
                            not np.isfinite(frame[['com', 'N2']].to_numpy()).all()):
                        raise ValueError(f'Invalid checkpoint: {path}')
                    print(f'{model} {year}: existing {path}', flush=True)
                    continue
                start = time.perf_counter()
                if model in ('EN4', 'IAP', 'ECCO'):
                    ds = load_obs(DATA / 'observations' / model, year=year, depth='full')
                else:
                    members = sorted((DATA / model / 'historical').glob('r1i1p1f*'))
                    if len(members) != 1:
                        raise ValueError(f'{model}: expected one r1i1p1f* member, found {members}')
                    ds = load_cmip6(members[0], year=year, depth='full')
                if ds is None:
                    raise RuntimeError(f'Cannot load {model} {year}')
                try:
                    if model == 'IAP':
                        months = ds.time.values.tolist()
                        expected_months = [year * 100 + month for month in range(1, 13)]
                    else:
                        months = list(zip(ds.time.dt.year.values.tolist(), ds.time.dt.month.values.tolist()))
                        expected_months = [(year, month) for month in range(1, 13)]
                    if months != expected_months:
                        raise ValueError(f'{model} {year}: incomplete monthly input')
                    chunks = {'time': 1, 'y': 120, 'x': 120} if model == 'GFDL-CM4' else {'time': 1}
                    ds = ds.chunk(chunks)
                    if model == 'ECCO':
                        ds = ds.assign(areacello=ds.areacello.astype('float64'))
                    com = diagnostic.compute_DCOM(ds, ds.thetao, ds.so)
                    n2 = figure1_n2(ds)
                    result = xr.Dataset({'com': com, 'N2': n2}).compute()
                    values = np.column_stack([result.com.values, result.N2.values])
                    if values.shape != (12, 2) or not np.isfinite(values).all():
                        raise ValueError(f'{model} {year}: incomplete or nonfinite results')
                    path.parent.mkdir(parents=True, exist_ok=True)
                    temporary = path.with_suffix('.csv.partial')
                    pd.DataFrame({'time': expected, 'com': values[:, 0], 'N2': values[:, 1]}).to_csv(temporary, index=False)
                    temporary.replace(path)
                    print(f'{model} {year}: wrote {path} in {time.perf_counter()-start:.1f}s', flush=True)
                finally:
                    ds.close()

    if args.model is None and args.start is None and args.end == 2014 and args.output_root is None:
        for first in (1850, 1992):
            assemble(first, 2014, OUTPUT.parent)


if __name__ == '__main__':
    main()
