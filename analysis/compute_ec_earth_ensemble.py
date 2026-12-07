"""Compute Figure 1 global DCOM for available EC-Earth3 members and years."""
import os
import argparse
import fcntl
import json
from pathlib import Path

import dask
import numpy as np
import pandas as pd
import xarray as xr

from diagnostics.dcom import compute_DCOM
from preprocessing.load_cmip6 import load_cmip6

ROOT = Path(os.path.expandvars('$CMIP6_DATA/EC-Earth3/historical'))
REFERENCE = Path(os.path.expandvars('$CMIP6_DATA/EC-Earth3/historical/r1i1p1f1'))
OUTPUT = Path('outputs/ensemble/ec_earth3')


def unavailable_inputs(root, year):
    """Report absent or empty annual temperature/salinity files without filling data."""
    problems = []
    for variable in ('thetao', 'so'):
        paths = sorted((root / variable).glob(f'{variable}_*Omon*_{year}01-{year}12.nc'))
        if not paths:
            problems.append(f'{root / variable}: no annual file for {year}')
        problems.extend(f'{path}: empty' for path in paths if path.stat().st_size == 0)
    return problems


def assemble(args):
    if args.start > args.end:
        raise ValueError('start year exceeds end year')
    members = sorted({REFERENCE.name, *(p.name for p in ROOT.glob('r*i1p1f1')
        if list((p / 'thetao').glob('*_201401-201412.nc')))})
    expected = pd.date_range(f'{args.start}-01-01', f'{args.end}-12-01', freq='MS')
    columns = {}
    missing_inputs = []
    for member in members:
        frames = []
        for year in range(args.start, args.end + 1):
            path = OUTPUT / member / f'{year}.csv'
            if path.exists():
                frame = pd.read_csv(path, parse_dates=['time'])
                if not np.isfinite(frame.DCOM).all():
                    raise ValueError(f'{path}: nonfinite DCOM')
            else:
                marker = path.with_suffix('.missing.json')
                root = REFERENCE if member == REFERENCE.name else ROOT / member
                if not args.allow_missing or not marker.exists():
                    raise FileNotFoundError(f'{member}: missing checkpoint: {path}')
                record = json.loads(marker.read_text())
                problems = unavailable_inputs(root, year)
                if record.get('member') != member or record.get('year') != year or not problems:
                    raise ValueError(f'{marker}: invalid or no longer missing inputs')
                missing_inputs.append({'member': member, 'year': year, 'problems': '; '.join(problems)})
                frame = pd.DataFrame({'time': pd.date_range(f'{year}-01-01', periods=12, freq='MS'),
                                      'DCOM': np.nan})
            frames.append(frame)
        data = pd.concat(frames, ignore_index=True).set_index('time')
        if not data.index.equals(expected):
            raise ValueError(f'{member}: incomplete monthly DCOM')
        columns[member] = data.DCOM
    output = OUTPUT.parent / f'ec_earth3_global_dcom_{args.start}-{args.end}.csv'
    pd.DataFrame(columns).to_csv(output, index_label='time')
    print(f'Wrote {output}: {len(expected)} months, {len(members)} members')
    if args.allow_missing:
        manifest = OUTPUT.parent / f'ec_earth3_missing_inputs_{args.start}-{args.end}.csv'
        pd.DataFrame(missing_inputs, columns=['member', 'year', 'problems']).to_csv(manifest, index=False)
        print(f'Wrote {manifest}: {len(missing_inputs)} unavailable member-years')




def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assemble', action='store_true', help='assemble existing checkpoints only')
    parser.add_argument('--allow-missing', action='store_true', help='allow recorded unavailable inputs in assembly')
    parser.add_argument('--member', action='append', help='limit to these members')
    parser.add_argument('--start', type=int, default=1850)
    parser.add_argument('--end', type=int, default=2014)
    args = parser.parse_args()
    if args.assemble:
        if args.member:
            parser.error('--assemble uses all available members')
        assemble(args)
        return
    members = args.member or sorted({REFERENCE.name, *(p.name for p in ROOT.glob('r*i1p1f1')
        if list((p / 'thetao').glob('*_201401-201412.nc')))})
    if args.end < args.start:
        parser.error('end year precedes start year')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    lock = (OUTPUT / '.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    # Calculate the original Figure 1 comparison period first for every member.
    years = sorted(range(args.start, args.end + 1),
                   key=lambda year: (not 2004 <= year <= 2014, -year))
    ref = load_cmip6(REFERENCE, year=2014, depth='full')
    if ref is None:
        raise RuntimeError('Cannot load the r1 reference grid')
    try:
        area = ref.areacello.load()
        lat, lon = ref.lat.values, ref.lon.values
        x, y = ref.x.values, ref.y.values
        for year in years:
            for member in members:
                root = REFERENCE if member == REFERENCE.name else ROOT / member
                target = OUTPUT / member / f'{year}.csv'
                if target.exists():
                    old = pd.read_csv(target, parse_dates=['time'])
                    expected = pd.date_range(f'{year}-01-01', periods=12, freq='MS')
                    if list(old.columns) != ['time', 'DCOM'] or not pd.DatetimeIndex(old.time).equals(expected):
                        raise ValueError(f'Invalid checkpoint: {target}')
                    print(f'{member} {year}: existing {target}', flush=True)
                    continue
                problems = unavailable_inputs(root, year)
                marker = target.with_suffix('.missing.json')
                if problems:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    marker.write_text(json.dumps({'member': member, 'year': year,
                                                  'problems': problems}, indent=2) + '\n')
                    print(f'{member} {year}: unavailable inputs: {problems}', flush=True)
                    continue
                with dask.config.set(scheduler='single-threaded'):
                    ds = load_cmip6(root, year=year, depth='full')
                    if ds is None:
                        raise RuntimeError(f'Cannot load {member} {year}')
                    try:
                        months = list(zip(ds.time.dt.year.values.tolist(), ds.time.dt.month.values.tolist()))
                        if months != [(year, m) for m in range(1, 13)]:
                            raise ValueError(f'{member} {year}: incomplete dates')
                        if (not np.array_equal(ds.x.values, x) or not np.array_equal(ds.y.values, y)
                            or not np.allclose(ds.lat.values, lat, atol=2e-5, rtol=0, equal_nan=True)
                            or not np.allclose(ds.lon.values, lon, atol=2e-5, rtol=0, equal_nan=True)):
                            raise ValueError(f'{member} {year}: grid differs from verified r1 grid')
                        # Use the explicitly approved r1 area on its verified index grid.
                        ds['areacello'] = xr.DataArray(area.values, dims=('y', 'x'),
                            coords={'y': ds.y, 'x': ds.x}, attrs=area.attrs)
                        ds = ds.chunk({'time': 1})
                        values = compute_DCOM(ds, ds.thetao, ds.so).compute().values
                        if values.shape != (12,) or not np.isfinite(values).all():
                            raise ValueError(f'{member} {year}: nonfinite or incomplete DCOM')
                    finally:
                        ds.close()
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary = target.with_suffix('.csv.partial')
                pd.DataFrame({'time': pd.date_range(f'{year}-01-01', periods=12, freq='MS'),
                              'DCOM': values}).to_csv(temporary, index=False)
                temporary.replace(target)
                if marker.exists():
                    marker.unlink()
                print(f'{member} {year}: wrote {target}', flush=True)
    finally:
        ref.close()
        lock.close()


if __name__ == '__main__':
    main()
