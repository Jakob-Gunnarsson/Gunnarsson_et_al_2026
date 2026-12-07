"""Plot cached Figure 2 model climatologies on their native grids."""
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cmocean
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
import xarray as xr




def main():
    output = Path('outputs/supplementary')
    output.mkdir(parents=True, exist_ok=True)
    groups = pd.read_csv('outputs/global/normalized/model_groups_1992-2014.csv', index_col='model')
    models = groups.index.tolist()
    proj = ccrs.PlateCarree(central_longitude=200)
    figures = Path('outputs/final_figures')
    figures.mkdir(parents=True, exist_ok=True)
    with PdfPages(figures / 'supplementary_local_models.pdf') as pdf:
        for start in range(0, 26, 6):
            rows = (min(6, len(models) - start) + 1) // 2
            fig, axes = plt.subplots(rows, 2, figsize=(11, 2.55 * rows + .4),
                                     subplot_kw={'projection': proj}, squeeze=False)
            for i, ax in enumerate(axes.flat):
                number = start + i
                if number >= len(models):
                    ax.set_visible(False)
                    continue
                model = models[number]
                path = Path('outputs/local/climatologies') / f'{model}.nc'
                with xr.open_dataset(path) as ds:
                    field = ds.Dcom.load()
                lon_name = 'lon' if 'lon' in field.coords else 'longitude'
                lat_name = 'lat' if 'lat' in field.coords else 'latitude'
                if lon_name in field.coords and lat_name in field.coords:
                    lon, lat = field[lon_name], field[lat_name]
                    if lon.ndim == 2:
                        lon, lat = lon.transpose(*field.dims), lat.transpose(*field.dims)
                else:
                    lon, lat = field.x, field.y
                print(f'Plotting {model}: field {field.shape}, coordinates {lon.shape} and {lat.shape}', flush=True)
                # Cartopy's inferred polar corners can exceed 90° and wrap a
                # single cell over the map, painting through missing cells.
                coordinates, _ = ax._wrap_args(lon, lat, field * 100,
                                               transform=ccrs.PlateCarree(), shading='auto')
                plot = ax.pcolormesh(coordinates[0], np.clip(coordinates[1], -90, 90), field * 100,
                                     transform=ccrs.PlateCarree(), cmap=cmocean.cm.dense,
                                     vmin=0, vmax=70, shading='flat', rasterized=True)
                ax.add_feature(cfeature.LAND.with_scale('50m'), facecolor='0.8', edgecolor='black', linewidth=.2, zorder=2)
                ax.set_extent([-180, 180, -78, 90], crs=ccrs.PlateCarree())
                ax.set_title(f'{number + 1}: {models[number]}', loc='left', fontsize=10)
            fig.colorbar(plot, ax=axes.ravel().tolist(), orientation='horizontal', pad=.04, shrink=.7,
                         label=r'1992–2014 mean local $D_{COM}$ [cm]', extend='max')
            pdf.savefig(fig, bbox_inches='tight')
            plt.close(fig)
    print('26 native-grid model maps; shared color limits 0–70 cm')


if __name__ == '__main__':
    main()
