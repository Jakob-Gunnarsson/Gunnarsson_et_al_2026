"""Calculate volume centers and normalize global DCOM by geometry."""
import argparse
import fcntl
import os
import time
from pathlib import Path
import dask
import numpy as np
import pandas as pd
from analysis.model_groups import MODELS, OBSERVATIONS, model_groups
from preprocessing.load_cmip6 import load_cmip6
from preprocessing.load_observations import load_obs

DATA = Path(os.path.expandvars('$CMIP6_DATA'))
OUTPUT = Path('outputs/global/volume_center')

def calculate(ds, model):
    """S2's volume-weighted mean of native cell-center depth."""
    bottom = ds.thkcello.cumsum('lev')
    center = bottom.shift(lev=1, fill_value=0) + ds.thkcello / 2
    if 'time' not in center.dims:
        center = center.expand_dims(time=ds.thetao.time).broadcast_like(ds.thetao)
    area = ds.areacello.astype('float64') if model == 'ECCO' else ds.areacello
    weights = area * ds.thkcello
    dims = ('tile', 'x', 'y', 'lev') if 'tile' in center.dims else ('x', 'y', 'lev')
    if 'tile' in center.dims:
        weights = weights.where(ds.thetao.isel(time=0).notnull())
    return center.weighted(weights.fillna(0)).mean(dims)

def calculate_checkpoints(args):
    if args.end < args.start:
        raise ValueError('end precedes start')
    models = args.model or MODELS + OBSERVATIONS
    root = OUTPUT
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.lock').open('a') as lock, dask.config.set(scheduler='single-threaded'):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for model in models:
            for year in range(args.start, args.end + 1):
                path = root / model / f'{year}.csv'
                dates = pd.date_range(f'{year}-01-01', periods=12, freq='MS')
                if path.exists():
                    old = pd.read_csv(path, parse_dates=['time'])
                    if (list(old.columns) != ['time', 'zv'] or not pd.DatetimeIndex(old.time).equals(dates)
                            or not np.isfinite(old.zv).all()):
                        raise ValueError(f'Invalid checkpoint: {path}')
                    continue
                start = time.monotonic()
                if model in ('EN4', 'IAP', 'ECCO'):
                    ds = load_obs(DATA / 'observations' / model, year=year, depth='full')
                else:
                    members = sorted((DATA / model / 'historical').glob('r1i1p1f*'))
                    if len(members) != 1:
                        raise ValueError(f'{model}: expected one reference member, got {members}')
                    ds = load_cmip6(members[0], year=year, depth='full',
                                    corrected_metrics=True)
                if ds is None:
                    raise RuntimeError(f'Cannot load {model} {year}')
                try:
                    if model == 'IAP':
                        months = ds.time.values.tolist()
                        expected = [year * 100 + month for month in range(1, 13)]
                    else:
                        months = list(zip(ds.time.dt.year.values.tolist(), ds.time.dt.month.values.tolist()))
                        expected = [(year, month) for month in range(1, 13)]
                    if months != expected:
                        raise ValueError(f'Incomplete months for {model} {year}')
                    chunks = {'time': 1, 'y': 120, 'x': 120} if model == 'GFDL-CM4' else {'time': 1}
                    data = ds.chunk(chunks)
                    zv = calculate(data, model).compute()
                    values = np.asarray(zv.values)
                    if values.shape != (12,) or not np.isfinite(values).all() or (values <= 0).any():
                        raise ValueError(f'Invalid zv for {model} {year}')
                    path.parent.mkdir(parents=True, exist_ok=True)
                    temporary = path.with_suffix('.csv.partial')
                    pd.DataFrame({'time': dates, 'zv': values}).to_csv(temporary, index=False)
                    temporary.replace(path)
                    print(f'{model} {year}: {values.mean():.6f} m in {time.monotonic()-start:.1f}s', flush=True)
                finally:
                    ds.close()

def assemble():
    root = Path('outputs/global/normalized')
    reference = Path('outputs/global')
    models = model_groups(1992, 2014, reference / 'diagnostics_global_1992-2014.csv')[0].index.tolist()
    expected = pd.date_range('1992-01-01', '2014-12-01', freq='MS')
    series = {}
    sources = models + ['EN4', 'IAP', 'ECCO']
    for model in sources:
        frames = []
        for year in range(1992, 2015):
            path = OUTPUT / model / f'{year}.csv'
            frame = pd.read_csv(path, parse_dates=['time']).set_index('time')
            if (not frame.index.equals(pd.date_range(f'{year}-01-01', periods=12, freq='MS')) or
                    list(frame.columns) != ['zv'] or not np.isfinite(frame.zv).all()):
                raise ValueError(f'Incomplete or invalid {path}')
            frames.append(frame.zv)
        series[model] = pd.concat(frames)
    zv = pd.DataFrame(series)
    if not zv.index.equals(expected) or (zv <= 0).any().any():
        raise ValueError('Incomplete or nonpositive volume-center depth')
    means = zv.mean()
    factors = means['ECCO'] / means
    assert factors['ECCO'] == 1.0
    root.mkdir(parents=True, exist_ok=True)
    zv.to_csv(root / 'volume_center_monthly_1992-2014.csv', index_label='time')
    pd.DataFrame({'zv_mean_m': means, 'factor': factors}).to_csv(root / 'normalization_factors_1992-2014.csv', index_label='model')

    for period in ('1850-2014', '1992-2014'):
        table = pd.read_csv(reference / f'diagnostics_global_{period}.csv', header=[0, 1], index_col=0, parse_dates=True)
        for model in sources:
            table[('com', model)] *= factors[model]
        table.to_csv(root / f'diagnostics_global_{period}.csv', index_label='time')
    decomposition = pd.read_csv('outputs/decomposition/diagnostics_depth_decomposition.csv',
                                header=[0, 1], index_col=0, parse_dates=True)
    for metric, model in decomposition.columns:
        if model in sources:
            decomposition[(metric, model)] *= factors[model]
    decomposition.to_csv(root / 'diagnostics_depth_decomposition.csv', index_label='time')
    means, low, high = model_groups(1992, 2014, root / 'diagnostics_global_1992-2014.csv')
    groups = pd.DataFrame({'DCOM_mean': means, 'group': ['low' if m in low else 'high' for m in means.index],
                           'figure1_number': np.arange(1, 27)})
    groups.to_csv(root / 'model_groups_1992-2014.csv', index_label='model')
    print(f'Wrote {len(zv)} months, {len(sources)} normalization factors and ranked model groups to {root}')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assemble', action='store_true', help='assemble existing checkpoints only')
    parser.add_argument('--model', action='append')
    parser.add_argument('--start', type=int, default=1992)
    parser.add_argument('--end', type=int, default=2014)
    args = parser.parse_args()
    if args.assemble and (args.model or args.start != 1992 or args.end != 2014):
        parser.error('--assemble requires all sources and the manuscript period')
    if not args.assemble:
        calculate_checkpoints(args)
    if args.assemble or (not args.model and (args.start, args.end) == (1992, 2014)):
        assemble()


if __name__ == '__main__':
    main()
