import glob
import numpy as np
import xarray as xr
from scipy.optimize import curve_fit

R_E = 6371.0  # km

def gc_dist(lat1, lon1, lat2, lon2):
    p1, p2 = np.deg2rad(lat1), np.deg2rad(lat2)
    dl = np.deg2rad(lon2 - lon1)
    return R_E * np.arccos(np.clip(np.sin(p1)*np.sin(p2) + np.cos(p1)*np.cos(p2)*np.cos(dl), -1, 1))

def correlogram_field(z, lat, lon, npairs=2_000_000, bin_km=50, max_km=3000, seed=0):
    """Correlation vs distance for one 2-D field (via the semivariogram)."""
    ok = np.isfinite(z)
    z, la, lo = z[ok], lat[ok], lon[ok]
    rng = np.random.default_rng(seed)
    i, j = rng.integers(0, z.size, npairs), rng.integers(0, z.size, npairs)
    d = gc_dist(la[i], lo[i], la[j], lo[j])
    g = 0.5 * (z[i] - z[j])**2
    edges = np.arange(0, max_km + bin_km, bin_km)
    idx = np.digitize(d, edges) - 1
    gam = np.array([g[idx == k].mean() if np.any(idx == k) else np.nan for k in range(len(edges) - 1)])
    return 0.5 * (edges[1:] + edges[:-1]), 1 - gam / z.var()

def correlogram_anom(za, lat, lon, npts=1500, bin_km=50, max_km=3000, seed=0):
    """Correlation of anomaly time series between pairs of points vs distance. za: (time, npoints) flattened."""
    ok = np.isfinite(za).all(0) & (np.nanstd(za, axis=0) > 0)
    za, la, lo = za[:, ok], lat[ok], lon[ok]
    rng = np.random.default_rng(seed)
    s = rng.choice(za.shape[1], min(npts, za.shape[1]), replace=False)
    a = za[:, s]; a = (a - a.mean(0)) / a.std(0)
    C = (a.T @ a) / a.shape[0]
    D = gc_dist(la[s][:, None], lo[s][:, None], la[s][None, :], lo[s][None, :])
    iu = np.triu_indices(len(s), 1)
    edges = np.arange(0, max_km + bin_km, bin_km)
    idx = np.digitize(D[iu], edges) - 1
    r = np.array([np.nanmean(C[iu][idx == k]) if np.any(idx == k) else np.nan for k in range(len(edges) - 1)])
    return 0.5 * (edges[1:] + edges[:-1]), r

def fit_length(d, r, kind='gauss', dmax=1500):
    m = np.isfinite(r) & (d <= dmax)
    f = (lambda x, L: np.exp(-(x / L)**2)) if kind == 'gauss' else (lambda x, L: np.exp(-x / L))
    return curve_fit(f, d[m], r[m], p0=[500])[0][0]

files = sorted(glob.glob('runs/eORCA1_snow_????/*.nc'))              # one file per year
print(files)
ds = xr.open_mfdataset(files[1:], combine='nested', concat_dim='time',
                       data_vars='minimal', coords='minimal', compat='override')
lat, lon = ds.lat.values, ds.lon.values

hs  = ds.snow_thickness
ok  = (ds.has_output == 1) & (ds.lat > 50)                        # Arctic, columns that ran
rho = ds.snow_density.where(ok & (hs > 0.05))                     # bulk values are noisy for very thin snow
ks  = ds.snow_conductivity.where(ok & (hs > 0.05))

win = {'rho': rho, 'ks': ks}
for name, v in win.items():
    lz = np.log(v.sel(time=v.time.dt.month.isin([11, 12, 1, 2, 3, 4])))
    frac = lz.notnull().mean('time')                              # fraction of winter days with snow

    # (1) winter-mean field: only cells with snow on most winter days (else the mean is biased to late winter)
    zbar = lz.mean('time').where(frac > 0.8).values
    d, r = correlogram_field(zbar, lat, lon)
    print(name, 'mean-field  L_gauss = %.0f km, L_exp = %.0f km' % (fit_length(d, r), fit_length(d, r, 'exp')))

    # (2) anomalies from each cell's monthly climatology (Jan-Apr: snow cover is complete);
    # remaining gaps set to 0 (= climatology) so correlogram_anom's all-finite test keeps the cell
    lz4 = lz.sel(time=lz.time.dt.month.isin([1, 2, 3, 4]))
    za  = lz4.groupby('time.month') - lz4.groupby('time.month').mean('time')

    cover = lz4.notnull().mean('time')
    za  = lz4.groupby('time.month') - lz4.groupby('time.month').mean('time')
    za  = za.fillna(0).where((cover > 0.9) & (frac > 0.8))
    za  = za.values.reshape(za.sizes['time'], -1)
    d2, r2 = correlogram_anom(za, lat.ravel(), lon.ravel())
    print(name, 'anomaly     L_gauss = %.0f km, L_exp = %.0f km' % (fit_length(d2, r2), fit_length(d2, r2, 'exp')))
