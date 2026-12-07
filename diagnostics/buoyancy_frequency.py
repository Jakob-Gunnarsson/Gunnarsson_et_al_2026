"""Volume-averaged squared buoyancy frequency."""
import gsw
import xarray as xr
from xgcm import Grid
from xgcm.autogenerate import generate_grid_ds


def figure1_n2(ds, precise_metrics=True):
    """Original Figure 1 xgcm gradient and full-column volume mean."""
    ds = generate_grid_ds(ds, {'Z': 'lev'})
    grid = Grid(ds, coords={'Z': {'center': 'lev', 'left': 'lev_left'}},
                metrics={('Z',): ['thkcello']})
    depth = ds.thkcello.cumsum('lev') - 0.5 * ds.thkcello
    # Approximate pressure in dbar by depth in metres.
    thermal = -9.81 * gsw.alpha(ds.so, ds.thetao, depth) * grid.interp(
        grid.derivative(ds.thetao, 'Z', boundary='extend'), 'Z')
    haline = 9.81 * gsw.beta(ds.so, ds.thetao, depth) * grid.interp(
        grid.derivative(ds.so, 'Z', boundary='extend'), 'Z')
    # Promote only the ECCO integration metric; derivatives and depth retain
    # the original input precision and nominal layer thickness.
    integration_grid = (Grid(ds.assign(thkcello=ds.thkcello.astype('float64')),
                             coords={'Z': {'center': 'lev', 'left': 'lev_left'}},
                             metrics={('Z',): ['thkcello']}) if 'tile' in ds.dims and precise_metrics else grid)
    height = integration_grid.integrate(xr.ones_like(ds.thkcello), 'Z')
    area = ds.areacello.where(height != 0)
    horizontal = [dim for dim in ('tile', 'y', 'x') if dim in area.dims]
    return ((integration_grid.integrate(thermal + haline, 'Z') * area).sum(horizontal) /
            (height * area).sum(horizontal))


