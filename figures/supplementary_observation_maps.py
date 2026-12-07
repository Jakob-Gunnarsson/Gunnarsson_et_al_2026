"""Create the observational climatology and model biases on Figure 2's grid."""
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cmocean
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
from scipy.interpolate import griddata
import xarray as xr

OUT = Path('outputs/supplementary')
FIGURES = Path('outputs/final_figures')
CANDIDATES = Path('outputs/local/observations')
SOURCES = ('EN4', 'IAP', 'ECCO')


def climatology(source):
    fields = []
    coordinates = None
    for year in range(1992, 2015):
        path = CANDIDATES / source / f'{year}.nc'
        with xr.open_dataset(path) as ds:
            field = ds.Dcom.load()
        raw = field.time.values
        months = (pd.to_datetime(raw).to_period('M') if np.issubdtype(raw.dtype, np.datetime64)
                  else pd.PeriodIndex([f'{int(t) // 100:04d}-{int(t) % 100:02d}' for t in raw], freq='M'))
        if not months.equals(pd.period_range(f'{year}-01', periods=12, freq='M')):
            raise ValueError(f'Unexpected timestamps in {path}')
        for name in ('lat', 'lon', 'x', 'y', 'tile'):
            if name in field.coords:
                if coordinates is not None and name in coordinates:
                    np.testing.assert_array_equal(field[name], coordinates[name])
        if coordinates is None:
            coordinates = {name: field[name].values for name in ('lat', 'lon', 'x', 'y', 'tile') if name in field.coords}
        if not np.isfinite(field.values).reshape(12, -1).any(axis=1).all():
            raise ValueError(f'Empty monthly field in {path}')
        fields.append(field.assign_coords(time=pd.date_range(f'{year}-01-01', periods=12, freq='MS')))
    combined = xr.concat(fields, dim='time', join='exact')
    assert combined.sizes['time'] == 276
    mean = combined.mean('time', skipna=True)
    # Original observation workflow removes the final IAP longitude column.
    if source == 'IAP':
        mean = mean.isel(x=slice(None, -1))
    return mean


def regrid_observation(field):
    # Original observation workflow accepts regular grids and ECCO's tiles.
    if 'lat' in field.coords and 'lon' in field.coords:
        lat, lon = field.lat, field.lon
        if lat.ndim == 1 and lon.ndim == 1:
            lon, lat = np.meshgrid(lon.values, lat.values)
        else:
            lat, lon = lat.transpose(*field.dims).values, lon.transpose(*field.dims).values
    else:
        lon, lat = np.meshgrid(field.x.values, field.y.values)
    values = field.values
    if values.shape != lon.shape or values.shape != lat.shape:
        raise ValueError('Observation coordinates do not match the local DCOM grid')
    lon = (lon + 180) % 360 - 180
    points = np.column_stack((lon.ravel(), lat.ravel()))
    flat = values.ravel()
    valid = np.isfinite(points).all(axis=1)
    points, flat = points[valid], flat[valid]
    for mask, shift in ((lon > 178, -360), (lon < -178, 360)):
        seam = np.column_stack(((lon[mask] + shift).ravel(), lat[mask].ravel()))
        valid = np.isfinite(seam).all(axis=1)
        points = np.concatenate([points, seam[valid]])
        flat = np.concatenate([flat, values[mask].ravel()[valid]])
    x = np.linspace(-180, 180, 360)
    y = np.linspace(-90, 90, 180)
    return xr.DataArray(griddata(points, flat, np.meshgrid(x, y), method='linear'),
                        dims=('y', 'x'), coords={'y': y, 'x': x})


def decorate(ax):
    ax.add_feature(cfeature.LAND.with_scale('50m'), facecolor='0.8', edgecolor='black', linewidth=.2, zorder=2)
    ax.set_extent([-180, 180, -78, 90], crs=ccrs.PlateCarree())


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    models = pd.read_csv('outputs/global/normalized/model_groups_1992-2014.csv', index_col='model').index.tolist()
    cached = OUT / 'observational_products_1992-2014.nc'
    if cached.exists():
        with xr.open_dataset(cached) as ds:
            products = ds.Dcom.load()
    else:
        fields = []
        for source in SOURCES:
            fields.append(regrid_observation(climatology(source)))
            print(f'Regridded 276-month climatology for {source}', flush=True)
        products = xr.concat(fields, dim=pd.Index(SOURCES, name='source'), join='exact')
    products.name = 'Dcom'
    products.attrs.update(units='m', period='1992-2014', description='Individual observational local DCOM climatologies')
    if not (OUT / 'observational_products_1992-2014.nc').exists():
        products.to_netcdf(OUT / 'observational_products_1992-2014.nc')
    obs = products.mean('source', skipna=False).rename('Dcom')
    expected_mask = np.isfinite(products.values).all(axis=0)
    np.testing.assert_array_equal(np.isfinite(obs.values), expected_mask)
    assert expected_mask.any()
    obs.attrs.update(units='m', period='1992-2014', description='Equal-weight EN4, IAP, ECCO mean; all three finite')
    if not (OUT / 'observational_climatology_1992-2014.nc').exists():
        obs.to_netcdf(OUT / 'observational_climatology_1992-2014.nc')
    with xr.open_dataset(OUT / 'local_dcom_models_1992-2014.nc') as ds:
        model_fields = ds.Dcom.load()
    assert model_fields.model.values.tolist() == models
    for coord in ('x', 'y'):
        np.testing.assert_array_equal(obs[coord], model_fields[coord])
    bias = (model_fields - obs).rename('Dcom_bias')
    np.testing.assert_array_equal(np.isfinite(bias.values), np.isfinite(model_fields.values) & expected_mask)
    bias.attrs.update(units='m', period='1992-2014', description='Model minus equal-weight observation climatology')
    if not (OUT / 'local_dcom_bias_1992-2014.nc').exists():
        bias.to_netcdf(OUT / 'local_dcom_bias_1992-2014.nc')

    proj = ccrs.PlateCarree(central_longitude=200)
    fig, ax = plt.subplots(figsize=(9, 4.5), subplot_kw={'projection': proj})
    plot = ax.pcolormesh(obs.x, obs.y, obs * 100, transform=ccrs.PlateCarree(),
                         cmap=cmocean.cm.dense, vmin=0, vmax=70, shading='auto', rasterized=True)
    decorate(ax)
    ax.set_title(r'EN4, IAP and ECCO: 1992–2014 mean local $D_{COM}$')
    fig.colorbar(plot, ax=ax, orientation='horizontal', pad=.05, shrink=.8, extend='max', label=r'Local $D_{COM}$ [cm]')
    fig.savefig(FIGURES / 'supplementary_local_observations.pdf', bbox_inches='tight')
    plt.close(fig)

    limit = 5 * np.ceil(np.nanquantile(np.abs(bias.values * 100), .99) / 5)
    with PdfPages(FIGURES / 'supplementary_local_bias.pdf') as pdf:
        for start in range(0, len(models), 6):
            rows = (min(6, len(models) - start) + 1) // 2
            fig, axes = plt.subplots(rows, 2, figsize=(11, 2.55 * rows + .4), subplot_kw={'projection': proj}, squeeze=False)
            for i, ax in enumerate(axes.flat):
                index = start + i
                if index >= len(models):
                    ax.set_visible(False)
                    continue
                plot = ax.pcolormesh(bias.x, bias.y, bias.isel(model=index) * 100,
                                     transform=ccrs.PlateCarree(), cmap=cmocean.cm.balance,
                                     vmin=-limit, vmax=limit, shading='auto', rasterized=True)
                decorate(ax)
                ax.set_title(f'{index + 1}: {models[index]}', loc='left', fontsize=10)
            fig.colorbar(plot, ax=axes.ravel().tolist(), orientation='horizontal', pad=.04, shrink=.7,
                         label=r'Model minus observations local $D_{COM}$ [cm]', extend='both')
            pdf.savefig(fig, bbox_inches='tight')
            plt.close(fig)
    print(f'Common observational cells: {expected_mask.sum()}; bias color range ±{limit:g} cm')


if __name__ == '__main__':
    main()
