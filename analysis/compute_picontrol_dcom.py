"""Monthly full-depth piControl DCOM using the historical diagnostic.

Only the listed verified models are supported; other models require
their own input and geometry checks before being added.
"""
import os

import argparse
import csv
import fcntl
import json
from pathlib import Path
import time

import dask
import numpy as np
import pandas as pd
import xarray as xr

from diagnostics.dcom import compute_DCOM
from preprocessing.load_cmip6 import load_cmip6, _add_areacello, _add_thkcello
from preprocessing.grid import standardize_dataset, _finalize_loaded_dataset

DATA = Path(os.path.expandvars('$CMIP6_DATA'))
MODELS = {
    'FGOALS-f3-L': (600, 1099, 'noleap', (30, 218, 360)),
    'SAM0-UNICON': (1, 700, 'noleap', (60, 384, 320)),
    'ACCESS-ESM1-5': (101, 1100, 'proleptic_gregorian', (50, 300, 360)),
    'CMCC-ESM2': (1850, 2349, 'noleap', (50, 362, 292)),
    'BCC-ESM1': (1850, 2014, 'noleap', (40, 232, 360)),
    'MPI-ESM1-2-LR': (1850, 2849, 'proleptic_gregorian', (40, 220, 256)),
    'IPSL-CM6A-LR': (1850, 3849, 'standard', (75, 332, 362)),
    'EC-Earth3': (2259, 2759, 'proleptic_gregorian', (75, 292, 362)),
    'UKESM1-0-LL': (1960, 3059, '360_day', (75, 330, 360)),
    'HadGEM3-GC31-LL': (1850, 3849, '360_day', (75, 330, 360)),
    'CESM2': (1, 1200, 'noleap', (60, 384, 320)),
    'CIESM': (1, 500, 'noleap', (60, 384, 320)),
    'CanESM5': (5201, 6200, 'noleap', (45, 291, 360)),
    'TaiESM1': (201, 700, 'noleap', (60, 384, 320)),
    'NESM3': (1000, 1499, 'noleap', (46, 292, 362)),
    'CNRM-CM6-1': (1850, 2349, 'standard', (75, 294, 362)),
    'MRI-ESM2-0': (1850, 2550, 'proleptic_gregorian', (61, 363, 360)),
    'GISS-E2-1-G': (4150, 5000, 'noleap', (40, 180, 288)),
    'E3SM-1-0': (1, 500, 'noleap', (60, 180, 360)),
    'MCM-UA-1-0': (1, 500, 'noleap', (18, 80, 192)),
    'CAMS-CSM1-0': (3150, 3399, 'noleap', (50, 200, 360)),
    'MIROC6': (3200, 3999, 'standard', (63, 256, 360)),
    'NorESM2-MM': (1200, 1699, 'noleap', (70, 385, 360)),
    # The earlier grid is processed by compute_picontrol_kiost.
    'KIOST-ESM': (3189, 3338, 'noleap', (52, 180, 360)),
}
MONTHLY_THICKNESS = {'BCC-ESM1', 'MPI-ESM1-2-LR', 'IPSL-CM6A-LR',
                     'EC-Earth3', 'UKESM1-0-LL', 'HadGEM3-GC31-LL'}
FIXED_METRIC = {'CESM2': 'volcello', 'CIESM': 'volcello', 'CanESM5': 'thkcello', 'TaiESM1': 'thkcello', 'MCM-UA-1-0': 'thkcello', 'MIROC6': 'thkcello', 'NorESM2-MM': 'thkcello', 'KIOST-ESM': None}
MONTHLY_METRIC = {'CNRM-CM6-1': 'thkcello', 'MRI-ESM2-0': 'masscello'}
HYBRID_MONTHLY = {'GISS-E2-1-G': 'masscello', 'E3SM-1-0': 'thkcello'}
TAI_REPORT = Path('outputs/picontrol/coverage/TaiESM1.json')
FACTORS = Path('outputs/global/normalized/normalization_factors_1992-2014.csv')


def pair(root, year, calendar, geometry, monthly_metric, padded, months):
    files = []
    year_text = f'{year:04d}' if padded else str(year)
    for variable in (('thetao', 'so', monthly_metric) if monthly_metric else ('thetao', 'so')):
        matches = list((root / variable).glob(f'*_{year_text}01-{year_text}12.nc'))
        if len(matches) != 1:
            raise ValueError(f'{year}: expected one {variable} file, found {len(matches)}')
        files.append(matches[0])
    coder = xr.coders.CFDatetimeCoder(use_cftime=True)
    with xr.open_dataset(files[0], decode_times=coder) as raw:
        t = standardize_dataset(raw)
        for path in files[1:]:
            with xr.open_dataset(path, decode_times=coder) as other:
                s = standardize_dataset(other)
                for coordinate in ('time', 'lev', 'lat', 'lon'):
                    np.testing.assert_array_equal(t[coordinate].values, s[coordinate].values)
                if 'time_bounds' in t and 'time_bounds' in s:
                    np.testing.assert_array_equal(t.time_bounds.values, s.time_bounds.values)
                if s.time.dt.calendar != calendar:
                    raise ValueError(f'{year}: metric or tracer calendar mismatch')
                if path == files[-1] and monthly_metric:
                    units = {'thkcello': 'm', 'masscello': 'kg m-2'}[monthly_metric]
                    if s[monthly_metric].attrs.get('units') != units:
                        raise ValueError(f'{year}: unexpected {monthly_metric} units')
        for coordinate in ('lat', 'lon'):
            if coordinate == 'lon':
                diff = (t[coordinate].values - geometry[coordinate] + 180) % 360 - 180
                np.testing.assert_allclose(diff, 0, rtol=0, atol=1e-5, equal_nan=True)
            else:
                np.testing.assert_allclose(t[coordinate].values, geometry[coordinate], rtol=0, atol=1e-5, equal_nan=True)
        for coordinate in ('x', 'y'):
            np.testing.assert_array_equal(t[coordinate].values, geometry[coordinate])
        if 'lev' in geometry:
            np.testing.assert_array_equal(t.lev.values, geometry['lev'])
        if (t.time.dt.calendar != calendar or
                t.time.dt.year.values.tolist() != [year] * len(months) or
                t.time.dt.month.values.tolist() != months):
            raise ValueError(f'{year}: incorrect calendar or monthly coverage')
    return files


def calculate_model(args):
    first, last, calendar, shape = MODELS[args.model]
    args.start = first if args.start is None else args.start
    args.end = last if args.end is None else args.end
    args.output = args.output or Path('outputs/picontrol/annual') / args.model
    member = 'r1i1p1f2' if args.model in ('UKESM1-0-LL', 'CNRM-CM6-1') else 'r1i1p1f1'
    root = DATA / args.model / 'piControl' / member
    padded = args.model in FIXED_METRIC or args.model in MONTHLY_METRIC
    monthly_metric = MONTHLY_METRIC.get(args.model, HYBRID_MONTHLY.get(
        args.model, 'thkcello' if args.model in MONTHLY_THICKNESS else None))
    missing = []
    if args.model == 'TaiESM1':
        report = json.loads(TAI_REPORT.read_text())
        missing = report['thetao']['missing_months']
        if (missing != report['so']['missing_months'] or len(missing) != 121 or
                report['thetao_only'] or report['so_only']):
            raise ValueError('TaiESM1 paired-coverage report does not match expected gaps')
    if not first <= args.start <= args.end <= last:
        raise ValueError(f'{args.model} period is {first}–{last}')
    factors = pd.read_csv(FACTORS).set_index('model')
    factor = float(factors.loc[args.model, 'factor'])
    geometry = {}
    fixed_metric = FIXED_METRIC.get(args.model, 'thkcello')
    for metric in (('areacello',) if monthly_metric or args.model in ('NESM3', 'KIOST-ESM') else ('areacello', fixed_metric)):
        paths = list((root / metric).glob('*.nc'))
        if len(paths) != 1:
            raise ValueError(f'Expected one fixed {metric} field')
        with xr.open_dataset(paths[0], decode_times=False) as ds:
            ds = standardize_dataset(ds)
            for coordinate in ('lat', 'lon', 'x', 'y'):
                values = ds[coordinate].values
                if coordinate in geometry:
                    if args.model == 'MIROC6' and coordinate in ('lat', 'lon'):
                        delta = values - geometry[coordinate]
                        if coordinate == 'lon':
                            delta = (delta + 180) % 360 - 180
                        np.testing.assert_allclose(delta, 0, atol=2e-5, rtol=0)
                    else:
                        np.testing.assert_array_equal(values, geometry[coordinate])
                else:
                    geometry[coordinate] = values
            if args.model in FIXED_METRIC and metric != 'areacello':
                geometry['lev'] = ds.lev.values
            if ds[metric].attrs.get('units') != {'areacello': 'm2', 'thkcello': 'm', 'volcello': 'm3'}[metric]:
                raise ValueError(f'Unexpected units for {metric}')
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / '.lock').open('a') as lock, dask.config.set(scheduler='single-threaded'):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for year in range(args.start, args.end + 1):
            months = [month for month in range(1, 13) if f'{year:04d}-{month:02d}' not in missing]
            partial = args.model == 'E3SM-1-0' and year == 166
            path = args.output / (f'{year:04d}_valid_months.csv' if partial else f'{year:04d}.csv')
            saved_months = [month for month in months if not (partial and month == 7)]
            if path.exists():
                result = pd.read_csv(path)
                if (list(result.columns) != ['year', 'month', 'dcom_m', 'normalized_dcom_m'] or
                    result.year.tolist() != [year] * len(saved_months) or result.month.tolist() != saved_months or
                    not np.isfinite(result[['dcom_m', 'normalized_dcom_m']].values).all() or
                    not np.allclose(result.normalized_dcom_m, result.dcom_m * factor, rtol=1e-12, atol=1e-14)):
                    raise ValueError(f'Invalid checkpoint: {path}')
                print(f'{year}: verified existing checkpoint', flush=True)
                continue
            start = time.monotonic()
            files = pair(root, year, calendar, geometry, monthly_metric, padded, months)
            year_text = f'{year:04d}' if padded else year
            if args.model == 'E3SM-1-0':
                # Legacy tracers call the two-element bounds dimension 'bound',
                # but the control thickness file calls it 'bnds'. Normalize only
                # that dimension before applying the same loader metric steps.
                parts = []
                for file in files:
                    part = standardize_dataset(xr.open_dataset(
                        file, chunks={'time': 1}, decode_times=xr.coders.CFDatetimeCoder(use_cftime=True)))
                    if 'bound' in part.dims:
                        part = part.rename({'bound': 'bnds'})
                    parts.append(part)
                ds = xr.merge(parts, compat='no_conflicts')
                settings = dict(combine='by_coords', parallel=False, compat='no_conflicts', chunks=None)
                ds = _add_areacello(ds, root, **settings)
                ds = _add_thkcello(ds, root, year_text, **settings)
                ds = _finalize_loaded_dataset(ds, ['thetao', 'so'])
            else:
                ds = load_cmip6(root, year=year_text, depth='full', variables=['thetao', 'so'],
                                decode_times=xr.coders.CFDatetimeCoder(use_cftime=True))
            if ds is None:
                raise ValueError(f'{year}: historical loader failed')
            try:
                if (ds.time.dt.year.values.tolist() != [year] * len(months) or
                        ds.time.dt.month.values.tolist() != months or
                        tuple(ds.sizes[dim] for dim in ('lev', 'y', 'x')) != shape):
                    raise ValueError(f'{year}: loaded grid or time is invalid')
                ds = ds.chunk({'time': 1})
                com = compute_DCOM(ds, ds.thetao, ds.so).compute().values
                if partial:
                    if (float(ds.thkcello.isel(time=6).max().compute()) != 0 or
                            com.shape != (12,) or not np.isnan(com[6])):
                        raise ValueError('E3SM 0166: unexpected July thickness or diagnostic')
                    com = np.delete(com, 6)
                    print('E3SM 0166: July source thickness is zero; month excluded', flush=True)
                if com.shape != (len(saved_months),) or not np.isfinite(com).all():
                    raise ValueError(f'{year}: invalid DCOM result')
                result = pd.DataFrame({'year': year, 'month': saved_months,
                                       'dcom_m': com, 'normalized_dcom_m': com * factor})
                temporary = path.with_suffix('.csv.partial')
                result.to_csv(temporary, index=False)
                temporary.replace(path)
                print(f'{year}: {len(saved_months)} months; {time.monotonic()-start:.1f} s', flush=True)
            finally:
                ds.close()


def assemble():
    root = Path('outputs/picontrol/annual')
    factors = pd.read_csv(FACTORS).set_index('model')['factor']
    report = json.loads(TAI_REPORT.read_text())
    missing_tai = set(report['thetao']['missing_months'])
    assert missing_tai == set(report['so']['missing_months']) and len(missing_tai) == 121
    assert not report['thetao_only'] and not report['so_only']
    rows = []
    for model, (first, last, _, _) in MODELS.items():
        segments = [('KIOST-ESM-early', 2689, 3188), (model, first, last)] if model == 'KIOST-ESM' else [(model, first, last)]
        raw, normalized = [], []
        for directory, start, end in segments:
            for year in range(start, end + 1):
                partial = model == 'E3SM-1-0' and year == 166
                path = root / directory / (f'{year:04d}_valid_months.csv' if partial else f'{year:04d}.csv')
                months = [m for m in range(1, 13) if not (partial and m == 7) and
                          not (model == 'TaiESM1' and f'{year:04d}-{m:02d}' in missing_tai)]
                with path.open(newline='') as f:
                    reader = csv.DictReader(f)
                    if reader.fieldnames != ['year', 'month', 'dcom_m', 'normalized_dcom_m']:
                        raise ValueError(f'Unexpected checkpoint columns: {path}')
                    values = list(reader)
                if [int(v['year']) for v in values] != [year] * len(months) or [int(v['month']) for v in values] != months:
                    raise ValueError(f'Unexpected monthly coverage: {path}')
                x = np.array([float(v['dcom_m']) for v in values])
                y = np.array([float(v['normalized_dcom_m']) for v in values])
                if not (np.isfinite(x).all() and np.isfinite(y).all() and
                        np.allclose(y, x * factors[model], rtol=1e-12, atol=1e-14)):
                    raise ValueError(f'Invalid values or normalization: {path}')
                raw.extend(x); normalized.extend(y)
        rows.append({'model': model, 'first_year': segments[0][1], 'last_year': last,
                     'months': len(raw), 'missing_months': 1 if model == 'E3SM-1-0' else len(missing_tai) if model == 'TaiESM1' else 0,
                     'dcom_m': np.mean(raw), 'normalized_dcom_m': np.mean(normalized)})
        print(model, len(raw), f'{np.mean(normalized):.9f} m', flush=True)
    out = Path('outputs/supplementary/picontrol_24_model_means.csv')
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print('Wrote', out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assemble', action='store_true', help='assemble validated monthly checkpoints only')
    parser.add_argument('--model', choices=MODELS)
    parser.add_argument('--start', type=int)
    parser.add_argument('--end', type=int)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.assemble:
        if args.model or args.start is not None or args.end is not None or args.output is not None:
            parser.error('--assemble cannot be combined with model, year or output selections')
        assemble()
        return
    if args.model is None and (args.start is not None or args.end is not None or args.output is not None):
        parser.error('select a model when specifying years or an output')
    for model in ([args.model] if args.model else MODELS):
        selected = argparse.Namespace(model=model, start=args.start, end=args.end, output=args.output)
        calculate_model(selected)
    if args.model is None or (args.model == 'KIOST-ESM' and args.start is None and args.end is None and args.output is None):
        from analysis.compute_picontrol_kiost import calculate_early
        calculate_early(2689, 3188)
    if args.model is None:
        assemble()


if __name__ == '__main__':
    main()
