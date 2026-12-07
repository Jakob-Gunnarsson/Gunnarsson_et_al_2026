"""Exploratory Atlantic overturning versus normalized 1992–2014 DCOM.

Uses monthly extrema of the Atlantic overturning streamfunction.
Run from the project root; results are written under outputs/amoc.
"""
import os
from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from preprocessing.load_streamfunctions import load_psi

DATA = Path(os.path.expandvars('$CMIP6_DATA'))
SCI = Path('outputs/amoc/reference')
ROOT = Path('outputs/global/normalized')
OUT = Path('outputs/amoc')
LATITUDES = [-30, -20, -10, 0, 10, 20, 26, 30, 40, 50, 60]
DIAGNOSTICS = ['DCOM', 'DCOM_upper_T', 'DCOM_upper_S', 'DCOM_deep_T', 'DCOM_deep_S']
LABELS = ['Global\n$D_{COM}$', 'Upper\nthermal', 'Upper\nhaline', 'Deep\nthermal', 'Deep\nhaline']
EXPECTED = pd.period_range('1992-01', '2014-12', freq='M')


def metrics_for_year(ds):
    # The reference takes the monthly extrema before calculating time means.
    psi = ds.psi.sel(basin='atlantic').sel(lev=slice(500, None))
    psi = psi.where(psi.lat >= -30, drop=True).load()
    lat = psi.lat.values
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='All-NaN slice encountered')
        a = psi.transpose('time', 'lev', 'y').values
        result = {
            'upper_north': np.nanmax(a[:, :, lat >= 0], axis=(1, 2)),
            'upper_basin': np.nanmax(a, axis=(1, 2)),
            'abyssal_basin': np.nanmin(a, axis=(1, 2)),
        }
        actual_lat = {}
        for target in LATITUDES:
            i = int(np.argmin(abs(lat - target)))
            actual_lat[target] = float(lat[i])
            # Do not extrapolate outside the grid or match a remote grid row.
            if (target < lat.min() and target != -30) or target > lat.max() or abs(lat[i] - target) > 2:
                result[f'upper_{target}'] = np.full(len(a), np.nan)
                result[f'abyssal_{target}'] = np.full(len(a), np.nan)
            else:
                result[f'upper_{target}'] = np.nanmax(a[:, :, i], axis=1)
                result[f'abyssal_{target}'] = np.nanmin(a[:, :, i], axis=1)
    return result, actual_lat


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    groups = pd.read_csv(ROOT / 'model_groups_1992-2014.csv').set_index('model')
    models = groups.sort_values('figure1_number').index
    table = pd.read_csv(ROOT / 'diagnostics_depth_decomposition.csv', header=[0, 1],
                        index_col=0, parse_dates=True).loc['1992':'2014']
    assert table.index.to_period('M').equals(EXPECTED)
    global_table = pd.read_csv(ROOT / 'diagnostics_global_1992-2014.csv', header=[0, 1],
                               index_col=0, parse_dates=True).loc['1992':'2014']
    assert global_table.index.to_period('M').equals(EXPECTED)
    diagnostics = pd.DataFrame({key: table[key][models].mean() * 100 for key in DIAGNOSTICS})
    assert table.loc[:, pd.IndexSlice[DIAGNOSTICS, models]].notna().all().all()
    # The main Figure 1 global table and Figure 4 decomposition were calculated
    # separately and differ slightly. Use the Figure 1 series for total DCOM.
    difference = diagnostics.DCOM - global_table['com'][models].mean() * 100
    print(f'Maximum total DCOM table difference: {difference.abs().max():.8f} cm', flush=True)
    diagnostics['DCOM'] = global_table['com'][models].mean() * 100

    reference_path = SCI / 'atlantic_psi_max_v2.csv'
    reference = (pd.read_csv(reference_path, header=[0, 1], index_col=0, parse_dates=True)
                 if reference_path.exists() else None)
    rows, coordinates, checks, availability = [], [], [], []
    for model in models:
        members = sorted((DATA / model / 'historical').glob('r1i1p1f*'))
        candidates = [(m, v) for m in members for v in ('msftmz', 'msftyz')
                      if list((m / v).glob(f'{v}_Omon_{model}_historical_*_????01-????12.nc'))]
        if len(candidates) != 1:
            availability.append(dict(model=model, status=f'{len(candidates)} member/variable candidates'))
            continue
        member, variable = candidates[0]
        months, actual_lat = [], None
        try:
            for year in range(1992, 2015):
                ds = load_psi(member, year, variable=variable)
                time = pd.PeriodIndex([str(t)[:7] for t in ds.time.values], freq='M')
                if not time.equals(pd.period_range(f'{year}-01', f'{year}-12', freq='M')):
                    raise ValueError(f'{year}: incomplete or duplicate monthly time coordinates')
                results, lat = metrics_for_year(ds)
                ds.close()
                if actual_lat is None:
                    actual_lat = lat
                elif not np.allclose(list(actual_lat.values()), list(lat.values())):
                    raise ValueError(f'{year}: latitude grid changed')
                monthly = pd.DataFrame(results, index=time)
                if reference is not None and year >= 2004 and model in reference['AMOC_max'].columns:
                    ref = reference.loc[str(year), pd.IndexSlice[['AMOC_max', 'AMOC_26N'], model]]
                    checks.append(dict(model=model, year=year,
                        max_error_sv=float(np.max(abs(monthly.upper_north.to_numpy() - ref['AMOC_max'][model].to_numpy()))),
                        lat26_error_sv=float(np.max(abs(monthly['upper_26'].to_numpy() - ref['AMOC_26N'][model].to_numpy())))))
                months.append(monthly)
            monthly = pd.concat(months)
            assert monthly.index.equals(EXPECTED)

            means = monthly.mean().where(monthly.count() == len(EXPECTED))
            for column in means.index:
                if (column.startswith('upper_') and means[column] <= 0) or (column.startswith('abyssal_') and means[column] >= 0):
                    means[column] = np.nan
            rows.append(pd.concat([pd.Series({'model': model, 'member': member.name, 'variable': variable}), means]))
            coordinates.append({'model': model, **{str(k): v for k, v in actual_lat.items()}})
            availability.append(dict(model=model, status='complete', member=member.name, variable=variable))
            print(model, member.name, variable, 'complete', flush=True)
        except (ValueError, OSError, KeyError, IndexError, AssertionError) as exc:
            availability.append(dict(model=model, status=f'{type(exc).__name__}: {exc}', member=member.name, variable=variable))
            print(model, 'excluded:', exc, flush=True)

    metrics = pd.DataFrame(rows).set_index('model')
    combined = groups[['figure1_number', 'group']].join(diagnostics).join(metrics).sort_values('figure1_number')
    combined.to_csv(OUT / 'model_metrics.csv')
    pd.DataFrame(coordinates).to_csv(OUT / 'selected_latitudes.csv', index=False)
    pd.DataFrame(availability).to_csv(OUT / 'availability.csv', index=False)
    pd.DataFrame(checks).to_csv(OUT / 'notebook_comparison.csv', index=False)
    if checks:
        assert pd.DataFrame(checks)[['max_error_sv', 'lat26_error_sv']].max().max() < 2.1e-6

    metric_order = ['upper_north', 'upper_basin'] + [f'upper_{i}' for i in LATITUDES] + \
                   ['abyssal_basin'] + [f'abyssal_{i}' for i in LATITUDES]
    correlations = []
    for metric in metric_order:
        for diagnostic in DIAGNOSTICS:
            pair = combined[[metric, diagnostic]].dropna()
            n = len(pair)
            if n < 4 or pair.nunique().min() < 2:
                correlations.append(dict(metric=metric, diagnostic=diagnostic, n=n, r=np.nan, p=np.nan,
                                         loo_min=np.nan, loo_max=np.nan, most_influential_model=''))
                continue
            r, p = pearsonr(pair[metric], pair[diagnostic])
            loo = {model: pearsonr(pair.drop(model)[metric], pair.drop(model)[diagnostic]).statistic for model in pair.index}
            influential = max(loo, key=lambda model: abs(loo[model] - r))
            correlations.append(dict(metric=metric, diagnostic=diagnostic, n=n, r=r, p=p,
                                     loo_min=min(loo.values()), loo_max=max(loo.values()),
                                     most_influential_model=influential))
    corr = pd.DataFrame(correlations)
    corr.to_csv(OUT / 'correlations.csv', index=False)
    plot_correlations(corr)
    print('Outputs:', OUT)


def plot_correlations(corr):
    metric_order = ['upper_north', 'upper_basin'] + [f'upper_{i}' for i in LATITUDES] + \
                   ['abyssal_basin'] + [f'abyssal_{i}' for i in LATITUDES]

    def latitude_label(value):
        return 'Equator' if value == 0 else f'{abs(value)}°{"N" if value > 0 else "S"}'

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 8.2), sharex=True,
                             gridspec_kw={'width_ratios': [1, 1]})
    image = None
    for ax, title, names, labels in [
        (axes[0], 'Upper cell: maximum', metric_order[:2 + len(LATITUDES)], ['North basin', '30°S–north'] + [latitude_label(i) for i in LATITUDES]),
        (axes[1], 'Abyssal cell: minimum', metric_order[2 + len(LATITUDES):], ['30°S–north'] + [latitude_label(i) for i in LATITUDES]),
    ]:
        matrix = corr.pivot(index='metric', columns='diagnostic', values='r').reindex(index=names, columns=DIAGNOSTICS)
        counts = corr[corr.diagnostic == 'DCOM'].set_index('metric').n.reindex(names)
        image = ax.imshow(matrix, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
        ax.set_yticks(range(len(names)), [f'{label} (n={n})' for label, n in zip(labels, counts)])
        ax.set_xticks(range(5), LABELS, rotation=45, ha='right', rotation_mode='anchor')
        ax.set_title(title, fontsize=11)
        ax.tick_params(length=0, labelsize=8)
        for (i, j), value in np.ndenumerate(matrix.to_numpy()):
            if np.isfinite(value):
                ax.text(j, i, f'{value:.2f}', ha='center', va='center', fontsize=8,
                        color='white' if abs(value) > .55 else 'black')
    fig.colorbar(image, cax=fig.add_axes([.90, .30, .015, .38]), label='Pearson r')
    fig.suptitle('Atlantic overturning and global stratification, 1992–2014', fontsize=12)
    fig.subplots_adjust(left=.13, right=.87, bottom=.19, top=.93, wspace=.48)
    fig.savefig(OUT / 'amoc_dcom_correlations.pdf')
    plt.close(fig)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--plot-only', action='store_true')
    if parser.parse_args().plot_only:
        plot_correlations(pd.read_csv(OUT / 'correlations.csv'))
    else:
        main()
