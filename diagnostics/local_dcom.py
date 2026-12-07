"""Local 0–2000 m DCOM and thermal/haline components."""
import gsw
import xarray as xr


def column_height(ds):
    ds = ds.chunk({'time': 1})
    height = ds.thkcello.sum('lev')
    return ds, height.where(height != 0)


def calculate(ds, original_mask=None):
    ds, height = column_height(ds)
    thickness = ds.thkcello
    ds = ds.where(height > 1999.9)

    def integrate(variable):
        return (variable * thickness).sum('lev')

    depth = ds.thetao * 0 + ds.thkcello.cumsum('lev') - 0.5 * ds.thkcello
    center = integrate(depth) / height
    mean_theta = integrate(ds.thetao) / height
    mean_salt = integrate(ds.so) / height

    def local(theta, salt):
        mixed_theta = integrate(theta) / height
        mixed_salt = integrate(salt) / height
        enthalpy = gsw.dynamic_enthalpy(salt, theta, depth) - gsw.dynamic_enthalpy(salt, theta, center)
        mixed_enthalpy = (gsw.dynamic_enthalpy(salt * 0 + mixed_salt, mixed_theta, depth) -
                          gsw.dynamic_enthalpy(salt * 0 + mixed_salt, mixed_theta, center))
        return integrate((mixed_enthalpy - enthalpy) / 9.81) / height

    result = xr.Dataset({'Dcom': local(ds.thetao, ds.so),
                         'Dcom_t': local(ds.thetao, ds.so * 0 + mean_salt),
                         'Dcom_s': local(ds.thetao * 0 + mean_theta, ds.so)}).where(height > 1999.9)
    return result.where(original_mask) if original_mask is not None else result


