"""Split cells at 2000 m and form conservative depth tracer anomalies."""

import numpy as np
import xarray as xr

from diagnostics.dcom import global_mean


def split_at_depth(ds, split_depth=2000.0):
    """Represent the upper/deep parts of each native cell on one vertical grid."""

    wet = ds['thetao'].notnull() & ds['so'].notnull()
    cell_thickness = ds['thkcello'].astype('float64').where(wet, 0.0)
    depth_cellbottom = cell_thickness.cumsum(dim="lev")
    depth_celltop = depth_cellbottom - cell_thickness

    thk_upper = (split_depth - depth_celltop).clip(min=0.0)
    thk_upper = xr.where(thk_upper < cell_thickness, thk_upper, cell_thickness)
    thk_deep = cell_thickness - thk_upper

    def interleave(upper, deep):
        pieces = xr.concat([upper, deep], dim="piece")
        pieces = pieces.stack(lev_split=("lev", "piece"))
        pieces = pieces.reset_index("lev_split", drop=True).rename(lev_split="lev")
        pieces = pieces.assign_coords(lev=np.arange(pieces.sizes['lev']))
        return pieces.transpose(*ds['thetao'].dims)

    cell_area = ds['areacello']
    if "lev" in cell_area.dims:
        cell_area = cell_area.isel(lev=0, drop=True)

    ds_split = xr.Dataset({
        'thetao': interleave(ds['thetao'], ds['thetao']),
        'so': interleave(ds['so'], ds['so']),
        'thkcello': interleave(thk_upper, thk_deep),
        'areacello': cell_area,
    })

    # Omit dry/zero-thickness pieces from all tracer means and DCOM integrals.
    ds_split['thetao'] = ds_split['thetao'].where(ds_split['thkcello'] > 0)
    ds_split['so'] = ds_split['so'].where(ds_split['thkcello'] > 0)
    ds_split.attrs = ds.attrs.copy()

    # Pieces are ordered U0,D0,U1,D1,...; zero-volume pieces carry no weight.
    upper_mask = ds_split['lev'] % 2 == 0

    return ds_split, upper_mask

def depth_anomalies(var, upper_mask, cell_area, cell_thickness):
    """Return the global mean and the two conservative tracer anomalies."""

    var_mean = global_mean(var, cell_area, cell_thickness, decomposition=True)
    anomaly = var - var_mean

    # Zeros outside each layer keep the denominator equal to the full volume V.
    anomaly_upper = anomaly.where(upper_mask, 0.0).where(var.notnull())
    anomaly_deep = anomaly.where(~upper_mask, 0.0).where(var.notnull())

    anomaly_upper = anomaly_upper - global_mean(anomaly_upper, cell_area, cell_thickness, decomposition=True)
    anomaly_deep = anomaly_deep - global_mean(anomaly_deep, cell_area, cell_thickness, decomposition=True)

    return var_mean, anomaly_upper, anomaly_deep
