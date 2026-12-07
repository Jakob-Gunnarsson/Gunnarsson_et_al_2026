"""Calculate and assemble model and observational density profiles."""
import argparse
import fcntl
import os
import time
from pathlib import Path
import dask
import gsw
import numpy as np
import pandas as pd
import xarray as xr
from analysis.model_groups import MODELS, OBSERVATIONS, model_groups
from diagnostics.density_regrid import interp1d
from preprocessing.load_cmip6 import load_cmip6
from preprocessing.load_observations import load_obs

DATA = Path(os.path.expandvars('$CMIP6_DATA'))
MODEL_OUTPUT = Path('outputs/profiles/model_annual')
OBS_OUTPUT = Path('outputs/profiles/observation_annual')
MODEL_DEPTH = np.array([0, 10, 20, 30, 50, 75, 100, 125, 150, 200, 250, 300, 400, 500,
                  600, 700, 800, 900, 1000, 1100, 1200, 1300, 1400, 1500, 1750,
                  2000, 2250, 2500, 2750, 3000, 3500, 4000, 4500, 5000, 5500])
OBS_DEPTH = np.array([5, 10, 20, 30, 50, 75, 100, 125, 150, 200, 250, 300, 400, 500,
                  600, 700, 800, 900, 1000, 1100, 1200, 1300, 1400, 1500, 1750,
                  2000, 2250, 2500, 2750, 3000, 3500, 4000, 4500, 5000, 5500])

def calculate_model_profiles(model, args):
    if args.end < args.start:
        raise ValueError('end year precedes start year')
    members = sorted((DATA / model / 'historical').glob('r1i1p1f*'))
    if len(members) != 1:
        raise ValueError(f'{model}: expected one r1i1p1f* member: {members}')
    MODEL_OUTPUT.mkdir(parents=True, exist_ok=True)
    with (MODEL_OUTPUT / '.lock').open('a') as lock, dask.config.set(scheduler='single-threaded'):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for year in range(args.start, args.end + 1):
            path = MODEL_OUTPUT / model / f'{year}.nc'
            expected = [(year, month) for month in range(1, 13)]
            if path.exists():
                with xr.open_dataset(path) as old:
                    months = list(zip(old.time.dt.year.values.tolist(), old.time.dt.month.values.tolist()))
                    if months != expected or 'b' not in old or old.b.dims != ('time', 'lev'):
                        raise ValueError(f'Invalid profile checkpoint {path}')
                print(f'{model} {year}: existing {path}', flush=True)
                continue
            start = time.perf_counter()
            ds = load_cmip6(members[0], year=year, depth='full')
            if ds is None:
                raise RuntimeError(f'Cannot load {model} {year}')
            try:
                months = list(zip(ds.time.dt.year.values.tolist(), ds.time.dt.month.values.tolist()))
                if months != expected:
                    raise ValueError(f'{model} {year}: incomplete monthly inputs')
                if model == 'CESM2':
                    ds = ds.assign_coords(lev=ds.lev / 100)
                chunks = {'time': 1, 'y': 120, 'x': 120} if model == 'GFDL-CM4' else {'time': 1}
                ds = ds.chunk(chunks)
                weights = (ds.areacello * ds.thkcello).fillna(0)
                salt_mean = ds.so.weighted(weights).mean(('lev', 'y', 'x'))
                temp_mean = ds.thetao.weighted(weights).mean(('lev', 'y', 'x'))
                density = gsw.density.rho(ds.so, ds.thetao, ds.lev)
                mixed = gsw.density.rho(salt_mean, temp_mean, ds.lev)
                buoyancy = 9.81 * (1035 - density) / 1035
                mixed_buoyancy = 9.81 * (1035 - mixed) / 1035
                profile = (mixed_buoyancy - buoyancy).weighted(ds.areacello.fillna(0)).mean(('y', 'x'))
                result = profile.transpose('time', 'lev').rename('b').to_dataset().compute()
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary = path.with_suffix('.partial.nc')
                result.to_netcdf(temporary)
                temporary.replace(path)
                print(f'{model} {year}: wrote {path} in {time.perf_counter()-start:.1f}s', flush=True)
            finally:
                ds.close()

def assemble_model_profiles():
    profiles = {}
    expected = [(year, month) for year in range(1992, 2015) for month in range(1, 13)]
    for model in sorted(model_groups(1992, 2014, Path('outputs/global/diagnostics_global_1992-2014.csv'))[0].index):
        paths = [MODEL_OUTPUT / model / f'{year}.nc' for year in range(1992, 2015)]
        missing = [str(path) for path in paths if not path.exists()]
        if missing:
            raise FileNotFoundError(f'{model}: missing profile checkpoint {missing[0]}')
        with xr.open_mfdataset(paths, combine='by_coords', parallel=False) as ds:
            months = list(zip(ds.time.dt.year.values.tolist(), ds.time.dt.month.values.tolist()))
            if months != expected or ds.b.dims != ('time', 'lev'):
                raise ValueError(f'{model}: incomplete profile input')
            profile = (ds.b.mean('time').interp(lev=MODEL_DEPTH) * (1035 / 9.81)).compute()
            profiles[('rho', model)] = profile.values
    frame = pd.DataFrame(profiles, index=pd.Index(MODEL_DEPTH, name='depth'))
    target = MODEL_OUTPUT.parent / 'figure1_model_density_profiles_1992-2014.csv'
    temporary = target.with_suffix('.csv.partial')
    frame.to_csv(temporary)
    temporary.replace(target)
    print(f'Wrote {target}: {len(profiles)} models, {len(MODEL_DEPTH)} depths')

def calculate_observation_anomaly(model, year, output_root):
    root = output_root or OBS_OUTPUT
    path = root / model / f'{year}.nc'
    if path.exists():
        with xr.open_dataset(path) as previous:
            if previous.sizes.get('time') != 12 or not {'rho', 'thkcello', 'areacello'} <= set(previous.data_vars):
                raise ValueError(f'Invalid observation anomaly checkpoint: {path}')
        print(f'Existing {path}', flush=True)
        return
    with dask.config.set(scheduler='single-threaded'):
        ds = load_obs(DATA / "observations" / model, year=year, depth='full')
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
                raise ValueError(f'{model} {year}: incomplete monthly inputs')
            ds = ds.chunk({'time': 1})
            z = (ds.thkcello.cumsum('lev') - 0.5 * ds.thkcello).where(ds.thkcello > 0)
            area = ds.areacello.astype('float64') if model == 'ECCO' else ds.areacello
            weights = (area * ds.thkcello).fillna(0)
            dimensions = ('lev', 'y', 'x', 'tile') if model == 'ECCO' else ('lev', 'y', 'x')
            sm = ds.so.weighted(weights).mean(dimensions)
            tm = ds.thetao.weighted(weights).mean(dimensions)
            rho = gsw.rho(ds.so, ds.thetao, z) - gsw.rho(sm, tm, z)
            result = xr.Dataset({'rho': rho, 'thkcello': ds.thkcello, 'areacello': ds.areacello})
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix('.partial.nc')
            result.to_netcdf(temporary)
            temporary.replace(path)
            print(f'Wrote {path}', flush=True)
        finally:
            ds.close()

def calculate_observation_profile(model, args):
    if args.end < args.start:
        raise ValueError('end year precedes start year')
    root = args.input_root or OBS_OUTPUT
    paths = [root / model / f'{y}.nc' for y in range(args.start, args.end + 1)]
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f'Missing anomaly checkpoint: {missing[0]}')
    depths = np.array([args.depth]) if args.depth is not None else OBS_DEPTH
    with dask.config.set(scheduler='single-threaded'):
        chunks = {'time': 1, 'lev': -1, 'y': 60, 'x': 120}
        if model == 'ECCO':
            chunks['tile'] = 1
        with xr.open_mfdataset(paths, combine='by_coords', parallel=False,
                               data_vars='minimal', coords='minimal', compat='override',
                               chunks=chunks) as ds:
            if model == 'IAP':
                months = ds.time.values.tolist()
                expected = [year * 100 + month for year in range(args.start, args.end + 1) for month in range(1, 13)]
            else:
                months = list(zip(ds.time.dt.year.values.tolist(), ds.time.dt.month.values.tolist()))
                expected = [(year, month) for year in range(args.start, args.end + 1) for month in range(1, 13)]
            if months != expected:
                raise ValueError('Incomplete observation anomaly timestamps')
            mean = ds[['rho', 'thkcello', 'areacello']].mean('time')
            z = (mean.thkcello.cumsum('lev') - 0.5 * mean.thkcello).where(mean.thkcello > 0)
            depth = xr.DataArray(depths, dims='depth', name='depth')
            field = xr.apply_ufunc(interp1d, mean.rho, z, depth,
                input_core_dims=[['lev'], ['lev'], ['depth']], output_core_dims=[['depth']],
                vectorize=True, dask='parallelized', output_dtypes=[float])
            dimensions = ('tile', 'y', 'x') if model == 'ECCO' else ('y', 'x')
            area = mean.areacello.astype('float64') if model == 'ECCO' else mean.areacello
            profile = field.assign_coords(depth=depths).weighted(area.fillna(0)).mean(dimensions).compute()
    if args.depth is not None:
        print(model, f'{args.start}–{args.end}', 'depths and anomalies:', list(zip(depths, profile.values)))
    else:
        root = args.output_root or OBS_OUTPUT.parent
        target = root / f'figure1_{model}_density_profile_{args.start}-{args.end}.nc'
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix('.partial.nc')
        profile.rename('rho').to_netcdf(temporary)
        temporary.replace(target)
        print(f'Wrote {target}')

def assemble_profiles():
    args = argparse.Namespace(ecco_profile=None, output=None)
    root = Path('outputs/profiles')
    models = pd.read_csv(root / 'figure1_model_density_profiles_1992-2014.csv',
                         header=[0, 1], index_col=0)
    if len(models.columns) != 26 or not (models.columns.get_level_values(0) == 'rho').all():
        raise ValueError('Expected 26 model density profiles')
    profiles = [models]
    for source in ['EN4', 'IAP', 'ECCO']:
        path = (args.ecco_profile if source == 'ECCO' and args.ecco_profile else
                root / f'figure1_{source}_density_profile_1992-2014.nc')
        with xr.open_dataset(path) as ds:
            values = ds.rho.load()
        if values.dims != ('depth',) or not values.notnull().any():
            raise ValueError(f'Invalid profile: {path}')
        profiles.append(pd.DataFrame({('rho', source): values.values}, index=values.depth.values))
    result = pd.concat(profiles, axis=1).sort_index()
    result.index.name = 'depth'
    target = args.output or root / 'figure1_density_profiles_1992-2014.csv'
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix('.csv.partial')
    result.to_csv(temporary)
    temporary.replace(target)
    print(f'Wrote {target}: 26 models and 3 observations')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assemble', action='store_true', help='assemble existing checkpoints')
    parser.add_argument('--model', choices=MODELS + OBSERVATIONS)
    parser.add_argument('--start', type=int, default=1992)
    parser.add_argument('--end', type=int, default=2014)
    args = parser.parse_args()
    if args.end < args.start:
        parser.error('end year precedes start year')
    if args.assemble and (args.model or (args.start, args.end) != (1992, 2014)):
        parser.error('--assemble requires all sources and the manuscript period')
    if not args.assemble:
        for model in ([args.model] if args.model else MODELS):
            if model in MODELS:
                calculate_model_profiles(model, args)
        for model in ([args.model] if args.model in OBSERVATIONS else [] if args.model else OBSERVATIONS):
            for year in range(args.start, args.end + 1):
                calculate_observation_anomaly(model, year, None)
    if args.assemble or (not args.model and (args.start, args.end) == (1992, 2014)):
        assemble_model_profiles()
        for model in OBSERVATIONS:
            profile = OBS_OUTPUT.parent / f'figure1_{model}_density_profile_1992-2014.nc'
            if not profile.exists():
                options = argparse.Namespace(start=1992, end=2014, depth=None, input_root=None, output_root=None)
                calculate_observation_profile(model, options)
        assemble_profiles()


if __name__ == '__main__':
    main()
