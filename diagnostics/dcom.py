"""Volume-weighted global DCOM calculated from TEOS-10 dynamic enthalpy."""

import gsw


def global_mean(variable, area, thickness, *, mask=None, decomposition=False):
    """Average over volume, retaining the two established weighting treatments."""
    if decomposition:
        # Decomposition uses float64 areas and the current variable's wet mask.
        volume = (area.astype('float64') * thickness).where(variable.notnull())
        dimensions = [dim for dim in ('tile', 'x', 'y', 'lev') if dim in volume.dims]
    else:
        volume = area * thickness
        if 'tile' in variable.dims:
            volume = volume.where(mask)
            dimensions = ('tile', 'x', 'y', 'lev')
        else:
            dimensions = ('x', 'y', 'lev')
    return variable.weighted(volume.fillna(0)).mean(dimensions)


def compute_DCOM(ds, theta, salt, *, decomposition=False):
    """Compute global DCOM from the actual and globally mixed tracer states."""
    thickness = ds.thkcello
    bottom = thickness.cumsum(dim='lev')
    depth = bottom.shift(lev=1, fill_value=0) + thickness / 2
    if 'time' not in depth.dims:
        depth = depth.expand_dims(time=ds.thetao.coords['time']).broadcast_like(ds.thetao)

    # The tiled ECCO global calculation uses the first-month tracer mask.
    mask = ds.thetao.isel(time=0).notnull() if 'tile' in ds.thetao.dims and not decomposition else None

    def mean(variable):
        return global_mean(variable, ds.areacello, thickness, mask=mask, decomposition=decomposition)

    center = mean(depth)
    # Approximate pressure in dbar by depth in metres, as in the original calculation.
    enthalpy = gsw.dynamic_enthalpy(salt, theta, depth) - gsw.dynamic_enthalpy(salt, theta, center)
    mixed_theta = theta if 'lev' not in theta.dims else mean(theta)
    mixed_salt = salt if 'lev' not in salt.dims else mean(salt)
    mixed_enthalpy = (gsw.dynamic_enthalpy(salt * 0 + mixed_salt, mixed_theta, depth) -
                      gsw.dynamic_enthalpy(salt * 0 + mixed_salt, mixed_theta, center))
    return mean(mixed_enthalpy - enthalpy) / 9.81
