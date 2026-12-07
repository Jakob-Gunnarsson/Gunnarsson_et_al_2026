"""Validate and split downloaded piControl tracers into annual NetCDF files.

Originals remain in raw/{thetao,so}; annual files go in destination/{thetao,so}.
Missing months are recorded, never filled. Existing annual files are checked, not replaced.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gc
import hashlib
import json
import os
from pathlib import Path
import re
import time

import numpy as np
import xarray as xr

TIME_CODER = xr.coders.CFDatetimeCoder(use_cftime=True)


def month_strings(time_coord):
    years = np.asarray(time_coord.dt.year.values, dtype=int)
    months = np.asarray(time_coord.dt.month.values, dtype=int)
    keys = years * 12 + months - 1
    if len(set(keys)) != len(keys) or np.any(np.diff(keys) <= 0):
        raise ValueError('Time axis has duplicated or non-monotonic months')
    return keys


def month_name(k):
    return f'{k // 12:04d}-{k % 12 + 1:02d}'


def split_file(path, variable, destination, checkpoint_dir=None):
    # Keep raw encodings when writing: some CMIP files have incompatible
    # fill-value encodings on decoded time bounds. Decode separately to inspect.
    with xr.open_dataset(path, decode_times=False, mask_and_scale=False) as raw:
        ds = xr.decode_cf(raw, decode_times=TIME_CODER)
        if ds.attrs.get('experiment_id') != 'piControl':
            raise ValueError(f'Not labelled piControl: {path}')
        if variable not in ds or 'time' not in ds[variable].dims:
            raise ValueError(f'{path} lacks a time-dependent {variable}')
        keys = month_strings(ds.time)
        if not len(keys):
            raise ValueError(f'No months: {path}')
        dates = re.search(r'_(\d{6})[-_](\d{6})$', path.stem)
        if dates:
            actual = (month_name(keys[0]).replace('-', ''), month_name(keys[-1]).replace('-', ''))
            if actual != dates.groups():
                raise ValueError(f'Filename dates {dates.groups()} disagree with time coordinates {actual}: {path}')
        calendar = ds.time.encoding.get('calendar', 'standard')
        # Grid coordinates do not include time and are used for tracer compatibility checks.
        coords = {name: coord.load() for name, coord in ds[variable].coords.items()
                  if 'time' not in coord.dims}
        dims = tuple(dim for dim in ds[variable].dims if dim != 'time')
        prefix = path.stem.rsplit('_', 1)[0]
        folder = destination / variable
        folder.mkdir(parents=True, exist_ok=True)
        unusable = []
        for year in np.unique(keys // 12):
            indices = np.flatnonzero(keys // 12 == year)
            first, last = keys[indices[0]], keys[indices[-1]]
            output = folder / f'{prefix}_{first // 12:04d}{first % 12 + 1:02d}-{last // 12:04d}{last % 12 + 1:02d}.nc'
            marker = None
            if checkpoint_dir is not None:
                marker = checkpoint_dir / (hashlib.sha256(str(output).encode()).hexdigest() + '.json')
                source_stat = path.stat()
                identity = {'source': str(path), 'source_size': source_stat.st_size,
                            'source_mtime_ns': source_stat.st_mtime_ns, 'variable': variable,
                            'months': keys[indices].tolist()}
                if marker.exists() and output.exists():
                    try:
                        previous = json.loads(marker.read_text())
                        out_stat = output.stat()
                        if (previous.get('identity') == identity and
                            previous.get('output_size') == out_stat.st_size and
                            previous.get('output_mtime_ns') == out_stat.st_mtime_ns):
                            unusable.extend(previous['unusable'])
                            print(f'Checkpoint validated {output}', flush=True)
                            continue
                    except (OSError, ValueError, KeyError, TypeError):
                        pass
            subset = raw.isel(time=indices).load()
            decoded = xr.decode_cf(subset, decode_times=TIME_CODER)
            data = np.asarray(decoded[variable].values)
            axis = decoded[variable].dims.index('time')
            valid = np.isfinite(data).any(axis=tuple(i for i in range(data.ndim) if i != axis))
            invalid = keys[indices[~valid]].tolist()
            unusable.extend(invalid)
            if output.exists():
                with xr.open_dataset(output, decode_times=False, mask_and_scale=False) as saved:
                    xr.testing.assert_equal(subset[variable], saved[variable].load())
                    xr.testing.assert_equal(subset.time, saved.time.load())
            else:
                temp = output.with_name(output.name + f'.partial-{os.getpid()}-{time.time_ns()}')
                subset.to_netcdf(temp, engine='netcdf4')
                with xr.open_dataset(temp, decode_times=False, mask_and_scale=False) as saved:
                    xr.testing.assert_equal(subset[variable], saved[variable].load())
                    xr.testing.assert_equal(subset.time, saved.time.load())
                os.link(temp, output)  # Atomic; never replace an existing annual file.
                temp.unlink()
            if marker is not None:
                checkpoint_dir.mkdir(parents=True, exist_ok=True)
                out_stat = output.stat()
                checkpoint = {'identity': identity, 'output_size': out_stat.st_size,
                              'output_mtime_ns': out_stat.st_mtime_ns, 'unusable': invalid}
                tmp = marker.with_name(marker.name + f'.{os.getpid()}.tmp')
                tmp.write_text(json.dumps(checkpoint) + '\n')
                os.replace(tmp, marker)
            print(f'Validated {output}', flush=True)
            del subset, decoded, data, valid
            gc.collect()
        return keys.tolist(), calendar, dims, coords, unusable


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('raw', type=Path)
    p.add_argument('destination', type=Path)
    p.add_argument('--report', type=Path, help='Write the coverage report without overwriting an existing file')
    p.add_argument('--variables', nargs='+', default=['thetao', 'so'],
                   help='Monthly variables to split; use one geometry variable per invocation')
    p.add_argument('--checkpoint-dir', type=Path, help='Reuse unchanged annual files after full source comparison')
    p.add_argument('--isolate-files', action='store_true', help='release memory after each source file')
    p.add_argument('--source-range', help='validate only the exact YYYYMM-YYYYMM source range')
    args = p.parse_args()
    if args.source_range and not re.fullmatch(r'\d{6}-\d{6}', args.source_range):
        p.error('--source-range must have the form YYYYMM-YYYYMM')
    records = {}
    reference_dims = reference_coords = reference_calendar = None
    for variable in args.variables:
        # Fixed Ofx metrics may coexist with monthly Omon files in raw/.
        files = sorted((args.raw / variable).glob(f'{variable}_Omon_*.nc'))
        if args.source_range:
            files = [path for path in files if path.stem.endswith('_' + args.source_range)]
            if len(files) != 1:
                raise ValueError(f'Expected exactly one {variable} source for {args.source_range}, found {len(files)}')
        if not files:
            raise ValueError(f'No complete original files for {variable}')
        all_keys = []
        unusable = []
        for path in files:
            if args.isolate_files or 'GFDL-CM4' in args.raw.parts:
                # Large files can retain substantial NetCDF/HDF5 memory between sources.
                with ProcessPoolExecutor(max_workers=1) as pool:
                    result = pool.submit(split_file, path, variable, args.destination, args.checkpoint_dir).result()
            else:
                result = split_file(path, variable, args.destination, args.checkpoint_dir)
            keys, calendar, dims, coords, invalid = result
            if reference_dims is None:
                reference_dims, reference_coords, reference_calendar = dims, coords, calendar
            else:
                if dims != reference_dims or calendar != reference_calendar or coords.keys() != reference_coords.keys():
                    raise ValueError(f'Incompatible grid or calendar in {path}')
                for name in coords:
                    xr.testing.assert_equal(coords[name], reference_coords[name])
            all_keys.extend(keys)
            unusable.extend(invalid)
        all_keys.sort()
        if len(set(all_keys)) != len(all_keys):
            raise ValueError(f'Overlapping source files for {variable}')
        missing = sorted(set(range(all_keys[0], all_keys[-1] + 1)) - set(all_keys))
        records[variable] = {'first': month_name(all_keys[0]), 'last': month_name(all_keys[-1]),
                             'months': len(all_keys), 'missing_months': [month_name(k) for k in missing],
                             'all_missing_tracer_months': [month_name(k) for k in sorted(unusable)],
                             'source_files': [f.name for f in files]}
        records[variable]['_keys'] = sorted(set(all_keys) - set(unusable))
    usable = {variable: set(records[variable].pop('_keys')) for variable in args.variables}
    if 'thetao' in usable and 'so' in usable:
        t, s = usable['thetao'], usable['so']
        records['paired_months'] = len(t & s)
        records['thetao_only'] = [month_name(k) for k in sorted(t - s)]
        records['so_only'] = [month_name(k) for k in sorted(s - t)]
    records['calendar'] = reference_calendar
    report = json.dumps(records, indent=2) + '\n'
    if args.report:
        with args.report.open('x') as f:
            f.write(report)
    print(report, flush=True)


if __name__ == '__main__':
    main()
