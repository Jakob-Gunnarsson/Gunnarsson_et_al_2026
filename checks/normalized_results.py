"""Check completed volume-center factors and normalized figure inputs."""
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from analysis.model_groups import model_groups


def main():
    root = Path('outputs/global/normalized')
    old = Path('outputs/global')
    zv = pd.read_csv(root / 'volume_center_monthly_1992-2014.csv', index_col=0, parse_dates=True)
    factors = pd.read_csv(root / 'normalization_factors_1992-2014.csv', index_col='model')
    assert zv.index.equals(pd.date_range('1992-01-01', '2014-12-01', freq='MS'))
    assert len(zv.columns) == 29 and np.isfinite(zv.to_numpy()).all() and (zv > 0).all().all()
    np.testing.assert_allclose(factors.zv_mean_m.loc[zv.columns], zv.mean(), rtol=0, atol=1e-9)
    np.testing.assert_allclose(factors.factor.loc[zv.columns], zv.ECCO.mean() / zv.mean(), rtol=0, atol=1e-14)
    assert factors.loc['ECCO', 'factor'] == 1
    observations = ('EN4', 'IAP', 'ECCO')
    models = [name for name in zv.columns if name not in observations]
    for period in ('1850-2014', '1992-2014'):
        reference = pd.read_csv(old / f'diagnostics_global_{period}.csv', header=[0, 1], index_col=0)
        normalized = pd.read_csv(root / f'diagnostics_global_{period}.csv', header=[0, 1], index_col=0)
        for source in models + list(observations):
            for variable in ('com', 'N2'):
                np.testing.assert_allclose(normalized[variable][source],
                    reference[variable][source] * (factors.loc[source, 'factor'] if variable == 'com' else 1), rtol=1e-14, equal_nan=True)
                if source == 'ECCO':
                    np.testing.assert_array_equal(normalized[variable][source], reference[variable][source])
    print('Global DCOM factors and unnormalized N2 verified for all sources in both tables; ECCO unchanged')
    means, low, high = model_groups(1992, 2014, root / 'diagnostics_global_1992-2014.csv')
    table = pd.read_csv(root / 'model_groups_1992-2014.csv', index_col='model')
    assert means.index.equals(table.index) and table.figure1_number.tolist() == list(range(1, 27))
    assert table.group.tolist() == ['low'] * 13 + ['high'] * 13
    _, old_low, old_high = model_groups(1992, 2014, old / 'diagnostics_global_1992-2014.csv')
    print(f'Volume center: 276 months, 26 models and 3 observations; ECCO mean={zv.ECCO.mean():.6f} m')
    print(f'Model factors range {factors.loc[models, "factor"].min():.8f}–{factors.loc[models, "factor"].max():.8f}')
    print(f'Normalized low group entrants: {sorted(set(low)-set(old_low))}; high group entrants: {sorted(set(high)-set(old_high))}')
    figure2_groups = pd.read_csv(root / 'figure2_groups.csv').set_index('model').group
    assert set(figure2_groups[figure2_groups == 'high'].index) == set(high)
    assert set(figure2_groups[figure2_groups == 'low'].index) == set(low)

    original = pd.read_csv('outputs/decomposition/diagnostics_depth_decomposition.csv', header=[0, 1], index_col=0)
    decomposition = pd.read_csv(root / 'diagnostics_depth_decomposition.csv', header=[0, 1], index_col=0)
    for variable, model in original.columns:
        expected = original[(variable, model)] * factors.loc[model, 'factor']
        np.testing.assert_allclose(decomposition[(variable, model)], expected, rtol=1e-13, atol=1e-15)
        if model == 'ECCO':
            np.testing.assert_array_equal(decomposition[(variable, model)], original[(variable, model)])
    closure = decomposition['DCOM'] - sum(decomposition[v] for v in
        ['DCOM_upper_T', 'DCOM_upper_S', 'DCOM_deep_T', 'DCOM_deep_S', 'DCOM_residual'])
    assert closure.abs().to_numpy().max() < 1e-12
    with xr.open_dataset(root / 'figure2_composite.nc') as ds:
        residual = abs(ds.Dcom - ds.Dcom_s - ds.Dcom_t - ds.Dcom_res).max(skipna=True)
        assert float(residual) < 1e-12
    with xr.open_dataset(Path('outputs/density/composite/model_difference_delta_rho.nc')) as composite:
        for variable in ('rho', 'rho_t', 'rho_s'):
            groups = []
            for members in (low, high):
                fields = []
                for model in members:
                    with xr.open_dataset(Path('outputs/density/regridded') / f'{model}.nc') as ds:
                        for dim in ('depth', 'y', 'x'):
                            np.testing.assert_array_equal(ds[dim], composite[dim])
                        fields.append(ds[variable].values)
                groups.append(np.mean(np.stack(fields), axis=0))
            expected = groups[1] - groups[0]
            x, y = np.meshgrid(composite.x.values, composite.y.values)
            def box(x1, x2, y1, y2):
                return (x >= x1) & (x <= x2) & (y >= y1) & (y <= y2)
            marginal = (box(-6, 37, 30, 46) | box(9, 31, 53, 66) | box(27, 42, 40, 48) |
                        box(32, 44, 12, 30) | box(47, 57, 22, 31))
            expected[:, marginal] = np.nan
            np.testing.assert_allclose(composite[variable].values, expected, rtol=0, atol=2e-7, equal_nan=True)
    for number in range(1, 5):
        assert (Path('outputs/final_figures') / f'figure{number}.pdf').is_file()
    print(f'Scaled decomposition, Figure 2 closure and three Figure 3 composites verified; Figure 4 closure={closure.abs().to_numpy().max():.3g} m')


if __name__ == '__main__':
    main()
