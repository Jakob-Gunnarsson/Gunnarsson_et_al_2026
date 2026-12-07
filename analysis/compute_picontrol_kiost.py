"""KIOST piControl 2689–3188 on its earlier regular grid.

Use the historical gridarea and level-bound thickness procedures. The early
tracer files omit level bounds, so use the identical published control bounds.
"""
import os
import argparse
import fcntl
from pathlib import Path
import subprocess
import time

import dask
import numpy as np
import pandas as pd
import xarray as xr

from diagnostics.dcom import compute_DCOM
from analysis.compute_picontrol_dcom import FACTORS, pair
from preprocessing.load_cmip6 import _add_thkcello
from preprocessing.grid import _finalize_loaded_dataset, standardize_dataset

SOURCE = Path(os.path.expandvars('$CMIP6_DATA/KIOST-ESM/piControl/r1i1p1f1'))
HISTORICAL = Path(os.path.expandvars('$CMIP6_DATA/KIOST-ESM/historical/r1i1p1f1'))
OUTPUT = Path('outputs/picontrol/annual/KIOST-ESM-early')


def calculate_early(start_year, end_year):
    if not 2689 <= start_year <= end_year <= 3188:
        raise ValueError('Expected years within 2689–3188')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    historical = next((HISTORICAL / 'thetao').glob('*185001-185012.nc'))
    early = next((SOURCE / 'thetao').glob('*268901-268912.nc'))
    later = next((SOURCE / 'thetao').glob('*318901-318912.nc'))
    metric = next((SOURCE / 'thkcello_reference').glob('*.nc'))
    with xr.open_dataset(historical, decode_times=False) as h, \
            xr.open_dataset(metric, decode_times=False) as m, \
            xr.open_dataset(later, decode_times=False) as l:
        np.testing.assert_array_equal(h.lev, m.lev)
        np.testing.assert_array_equal(h.lev, l.lev)
        np.testing.assert_array_equal(h.lev_bnds, m.lev_bnds)
        np.testing.assert_array_equal(h.lev_bnds, l.lev_bnds)
        levels = h.lev.values.copy()
        bounds = h.lev_bnds.load()

    # Match the two CDO operations recorded in the historical area file.
    area_file = OUTPUT / 'areacello.nc'
    if not area_file.exists():
        raw_area = OUTPUT / 'gridarea.nc'
        subprocess.run(['cdo', '-s', 'gridarea', str(early), str(raw_area)], check=True)
        subprocess.run(['cdo', '-s', 'expr,areacello=cell_area', str(raw_area), str(area_file)], check=True)
    with xr.open_dataset(area_file) as a:
        area = standardize_dataset(a).load()
    geometry = {c: area[c].values for c in ('lat', 'lon', 'x', 'y')}
    geometry['lev'] = levels
    factor = float(pd.read_csv(FACTORS).set_index('model').loc['KIOST-ESM', 'factor'])

    with (OUTPUT / '.lock').open('a') as lock, dask.config.set(scheduler='single-threaded'):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for year in range(start_year, end_year + 1):
            path = OUTPUT / f'{year:04d}.csv'
            if path.exists():
                result = pd.read_csv(path)
                if (list(result.columns) != ['year', 'month', 'dcom_m', 'normalized_dcom_m'] or
                    result.year.tolist() != [year] * 12 or result.month.tolist() != list(range(1, 13)) or
                    not np.isfinite(result[['dcom_m', 'normalized_dcom_m']].values).all() or
                    not np.allclose(result.normalized_dcom_m, result.dcom_m * factor, rtol=1e-12, atol=1e-14)):
                    raise ValueError(f'Invalid checkpoint: {path}')
                continue
            start = time.monotonic()
            files = pair(SOURCE, year, 'noleap', geometry, None, True, list(range(1, 13)))
            parts = [standardize_dataset(xr.open_dataset(p, chunks={'time': 1},
                     decode_times=xr.coders.CFDatetimeCoder(use_cftime=True))) for p in files]
            ds = xr.merge(parts, compat='no_conflicts')
            try:
                np.testing.assert_array_equal(ds.lev.values, levels)
                ds['lev_bounds'] = xr.DataArray(bounds.values, dims=('lev', 'bnds'),
                                                coords={'lev': ds.lev})
                ds['areacello'] = area.areacello
                ds = _add_thkcello(ds, OUTPUT, year, combine='by_coords', parallel=False,
                                   compat='no_conflicts', chunks=None)
                ds = _finalize_loaded_dataset(ds, ['thetao', 'so'])
                if tuple(ds.sizes[d] for d in ('lev', 'y', 'x')) != (52, 200, 360):
                    raise ValueError(f'{year}: wrong grid')
                values = compute_DCOM(ds, ds.thetao, ds.so).compute().values
                if values.shape != (12,) or not np.isfinite(values).all():
                    raise ValueError(f'{year}: invalid DCOM')
                result = pd.DataFrame({'year': year, 'month': range(1, 13),
                                       'dcom_m': values, 'normalized_dcom_m': values * factor})
                tmp = path.with_suffix('.csv.partial')
                result.to_csv(tmp, index=False)
                tmp.replace(path)
                print(f'{year}: 12 months; {time.monotonic()-start:.1f} s', flush=True)
            finally:
                ds.close()
                for part in parts:
                    part.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start', type=int, default=2689)
    parser.add_argument('--end', type=int, default=3188)
    args = parser.parse_args()
    calculate_early(args.start, args.end)


if __name__ == '__main__':
    main()
