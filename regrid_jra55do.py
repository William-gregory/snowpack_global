#!/usr/bin/env python
"""
Regrid JRA55-do (input4MIPs, regular TL319 lat/lon grid) onto the T-points of an
ocean model grid (NEMO eORCA1 or MOM6 OM4), for use as SNOWPACK column forcing.

Method: bilinear interpolation in lon/lat with precomputed weights (periodic in
longitude, clamped at the poles). This matches the default interpolation that
NEMO (SBC weights) and MOM6 (FMS data_override) use for JRA55-do forcing.
Optionally, JRA55-do land points can be excluded using its sea-area fraction
(sftof) so that coastal ocean cells are not contaminated by land values.

Only ocean cells selected by a mask are written (default: cells that see
siconc > 0.15 at some point in the year, from the ocean model's ice output);
everything else is NaN, and rows with no selected cells are dropped.

Output: one file per variable and year, e.g.
    <out_dir>/tas_JRA55do_on_eORCA1_1970.nc   dims (time, y, x)
with 2D lon/lat, the selection mask and the original row index (j_index) of
each retained row. Time values/units are carried over from JRA55-do, so
instantaneous (3hrPt) and 3-h mean (3hr) variables keep their own time stamps.

Example:
    python regrid_jra55do.py --model eORCA1 --years 1970 --out-dir Data/Atm/eORCA1 \
        --jra-mask Data/misc/sftof_input4MIPs_atmosphericState_OMIP_MRI-JRA55-do-1-6-0_gr.nc

    python regrid_jra55do.py --model OM4 --years 1970 --out-dir Data/Atm/OM4 \
        --jra-mask Data/misc/sftof_input4MIPs_atmosphericState_OMIP_MRI-JRA55-do-1-6-0_gr.nc
"""

import argparse
import glob
import os
import re
import sys

import cftime
import netCDF4
import numpy as np
import xarray as xr
from datetime import datetime
import tarfile

ROOT = os.path.dirname(os.path.abspath(__file__))

def hours_since_1958(date, pad=8):
    """Hours since 1958-01-01 00:00:00, as a zero-padded string.

    `date` can be a datetime or a string like '1970-01-01 00:00:00'.
    """
    REF = datetime(1958, 1, 1)
    if isinstance(date, str):
        date = datetime.fromisoformat(date)
    hours = int((date - REF).total_seconds() // 3600)
    return f"{hours:0{pad}d}"

# Ocean model definitions: grid file + T-point lon/lat names + daily ice output
MODELS = {
    "eORCA1": dict(
        grid="/data/users/william.gregory.ext/DAMPEn/Input_Data/NEMO-SI3/domain_cfg.nc",
        lon="glamt", lat="gphit",
        ice="/data/users/william.gregory.ext/eORCA1_JRA55_reference/history/eORCA1_1d_icemod_{year}-{year}.nc",
        ocn="/data/users/william.gregory.ext/eORCA1_JRA55_reference/history/eORCA1_1d_grid_T_{year}-{year}.nc", #for sea-surface salinity
        restart="/data/users/william.gregory.ext/eORCA1_JRA55_spinup/restart/eORCA1_{hours}_restart_ice.nc",
    ),
    "OM4": dict(
        grid="/data/users/william.gregory.ext/OM4_1deg_JRA55_spinup/history/ice.static.nc",
        lon="GEOLON", lat="GEOLAT",
        ice="/data/users/william.gregory.ext/OM4_1deg_JRA55_reference/history/{year}0101.nc.tar",
        ice_member="{year}0101.ice_daily.nc",
        restart="/data/users/william.gregory.ext/OM4_1deg_JRA55_spinup/restart/{year}0101.tar",
        restart_member="ice_model.res.nc",
    ),
}

def model_file(cfg, key, year):
    """Real path of cfg[key] for `year`: fills {year} and {hours} (hours since 1958 at
    1 Jan of `year`) and, for .tar archives, extracts cfg[key + '_member'] once into
    <archive dir>/untarred/<archive stem>/ and returns that file."""
    fill = dict(year=year, hours=hours_since_1958(datetime(year, 1, 1)))
    path = cfg[key].format(**fill)
    if not path.endswith(".tar"):
        return path
    member = cfg.get(key + "_member")
    if member is None:
        sys.exit(f"{path} is a tar archive; set '{key}_member' in MODELS")
    member = member.format(**fill)
    outdir = os.path.join(os.path.dirname(path), "untarred", os.path.basename(path).split(".")[0])
    target = os.path.join(outdir, member)
    if not os.path.exists(target):
        os.makedirs(outdir, exist_ok=True)
        with tarfile.open(path) as tf:
            m = next((x for x in tf.getmembers() if os.path.basename(x.name) == member), None)
            if m is None:
                sys.exit(f"{member} not found in {path}")
            m.name = member                      # drop any ./ or subdirectory prefix
            tf.extract(m, outdir)
    return target

# JRA55-do variables needed by SNOWPACK
# 3hrPt (instantaneous): tas huss uas vas psl ; 3hr (means): rsds rlds prra prsn
DEFAULT_VARS = ["tas", "huss", "uas", "vas", "psl", "rsds", "rlds", "prra", "prsn"]

OUT_TIME_UNITS = "days since 1900-01-01 00:00:00"
TIME_CHUNK = 248  # 31 days of 3-hourly data


# ----------------------------------------------------------------------------
# Ocean grid and selection mask
# ----------------------------------------------------------------------------
def load_ocean_grid(model_cfg):
    with xr.open_dataset(model_cfg["grid"]) as g:
        lon = np.squeeze(g[model_cfg["lon"]].values).astype(np.float64)
        lat = np.squeeze(g[model_cfg["lat"]].values).astype(np.float64)
    return lon, lat


def load_selection_mask(ice_file, mode, min_siconc, shape):
    """Boolean (ny, nx) mask of ocean cells to regrid onto."""
    if mode == "all":
        return np.ones(shape, dtype=bool)
    with xr.open_dataset(ice_file) as d:
        sic = d["siconc"]
        tdim = sic.dims[0]
        ocean = np.isfinite(sic).any(tdim).values
        if mode == "ocean":
            mask = ocean
        else:  # "ice": ever ice-covered during the file period
            mask = ocean & (sic.max(tdim, skipna=True).fillna(0).values > min_siconc)
    if mask.shape != shape:
        sys.exit(f"Ice file {ice_file} shape {mask.shape} != grid shape {shape}")
    return mask


# ----------------------------------------------------------------------------
# Bilinear weights on a regular (possibly non-uniform, e.g. Gaussian) lon/lat grid
# ----------------------------------------------------------------------------
def bilinear_weights(src_lon, src_lat, tgt_lon, tgt_lat, src_ocean=None):
    """
    Returns flat source indices (npts, 4) and weights (npts, 4) such that
    target = sum(src.reshape(-1)[idx] * w, axis=1).
    src_lon: (nlon,) ascending, global/periodic. src_lat: (nlat,) any order.
    src_ocean: optional (nlat, nlon) bool; land source points get zero weight
    (weights renormalised); if all 4 neighbours are land the unmasked weights
    are kept.
    """
    nlon, nlat = src_lon.size, src_lat.size
    if np.any(np.diff(src_lon) <= 0):
        sys.exit("JRA55-do longitudes must be strictly ascending")

    # longitude: periodic
    lon_ext = np.append(src_lon, src_lon[0] + 360.0)
    lon = np.mod(tgt_lon - src_lon[0], 360.0) + src_lon[0]
    i0 = np.clip(np.searchsorted(lon_ext, lon, side="right") - 1, 0, nlon - 1)
    wx = (lon - lon_ext[i0]) / (lon_ext[i0 + 1] - lon_ext[i0])
    i1 = (i0 + 1) % nlon

    # latitude: clamp beyond the outermost source rows
    order = np.argsort(src_lat)
    lat_s = src_lat[order]
    j = np.clip(np.searchsorted(lat_s, tgt_lat, side="right") - 1, 0, nlat - 2)
    wy = np.clip((tgt_lat - lat_s[j]) / (lat_s[j + 1] - lat_s[j]), 0.0, 1.0)
    j0, j1 = order[j], order[j + 1]

    idx = np.stack([j0 * nlon + i0, j0 * nlon + i1,
                    j1 * nlon + i0, j1 * nlon + i1], axis=1)
    w = np.stack([(1 - wx) * (1 - wy), wx * (1 - wy),
                  (1 - wx) * wy, wx * wy], axis=1)

    n_fallback = 0
    if src_ocean is not None:
        wm = w * src_ocean.reshape(-1)[idx]
        s = wm.sum(axis=1)
        ok = s > 1e-12
        w[ok] = wm[ok] / s[ok, None]
        n_fallback = int((~ok).sum())
    return idx, w, n_fallback


def load_jra_ocean_mask(path, min_frac):
    with xr.open_dataset(path) as m:
        name = "sftof" if "sftof" in m else list(m.data_vars)[0]
        frac = np.squeeze(m[name].values).astype(np.float64)
        if np.nanmax(frac) > 1.5:  # percent -> fraction
            frac = frac / 100.0
    return np.nan_to_num(frac) >= min_frac


# ----------------------------------------------------------------------------
# JRA55-do files
# ----------------------------------------------------------------------------
_RANGE = re.compile(r"_(\d{4})\d{8}-(\d{4})\d{8}\.nc$")


def find_jra_files(jra_dir, var, year):
    files = sorted(glob.glob(os.path.join(jra_dir+'/'+var, f"{var}_*.nc")))
    sel = []
    for f in files:
        m = _RANGE.search(f)
        if m is None or int(m.group(1)) <= year <= int(m.group(2)):
            sel.append(f)
    return sel


def coord_name(ds, candidates):
    for c in candidates:
        if c in ds.variables:
            return c
    sys.exit(f"None of {candidates} found in {ds.encoding.get('source')}")


# ----------------------------------------------------------------------------
# Output
# ----------------------------------------------------------------------------
def create_output(path, var, var_attrs, calendar, lon, lat, mask, rows, model, interp_note):
    ny, nx = lon.shape
    nc = netCDF4.Dataset(path, "w", format="NETCDF4")
    nc.createDimension("time", None)
    nc.createDimension("y", ny)
    nc.createDimension("x", nx)

    t = nc.createVariable("time", "f8", ("time",))
    t.units = OUT_TIME_UNITS
    t.calendar = calendar
    t.standard_name = "time"

    for name, arr, attrs in [
        ("lon", lon, dict(units="degrees_east", standard_name="longitude")),
        ("lat", lat, dict(units="degrees_north", standard_name="latitude")),
    ]:
        v = nc.createVariable(name, "f8", ("y", "x"))
        v[:] = arr
        v.setncatts(attrs)
    v = nc.createVariable("mask", "i1", ("y", "x"))
    v[:] = mask.astype(np.int8)
    v.long_name = "1 = cell regridded (selected for SNOWPACK)"
    v = nc.createVariable("j_index", "i4", ("y",))
    v[:] = rows
    v.long_name = "row index in the original ocean grid"

    out = nc.createVariable(var, "f4", ("time", "y", "x"), zlib=True, complevel=4,
                            fill_value=np.float32(np.nan),
                            chunksizes=(TIME_CHUNK, ny, nx))
    out.setncatts({k: v for k, v in var_attrs.items()
                   if k not in ("_FillValue", "missing_value")})
    out.coordinates = "lon lat"

    nc.title = f"JRA55-do {var} regridded to {model} T-points"
    nc.regridding = interp_note
    return nc


# ----------------------------------------------------------------------------
# Main driver
# ----------------------------------------------------------------------------
def regrid_var(var, year, jra_dir, out_dir, model, ocean_lon, ocean_lat,
               mask_rows, rows, sel, jra_ocean, jra_mask_note, cache):
    files = find_jra_files(jra_dir, var, year)
    if not files:
        print(f"  [{var}] no files in {jra_dir} -> skipped")
        return

    ny, nx = mask_rows.shape
    out_path = os.path.join(out_dir, f"{var}_JRA55do_on_{model}_{year}.nc")
    nc = None
    n_written = 0
    tmp = np.full((0,), np.nan)

    try:
        for f in files:
            with xr.open_dataset(f, decode_times=False) as ds:
                ds = ds.drop_isel(time=[0,-1]) #drop time padding
                latn = coord_name(ds, ["lat", "latitude"])
                lonn = coord_name(ds, ["lon", "longitude"])
                src_lat = ds[latn].values.astype(np.float64)
                src_lon = ds[lonn].values.astype(np.float64)
                tname = coord_name(ds, ["time"])
                traw = ds[tname].values
                tunits = ds[tname].attrs["units"]
                cal = ds[tname].attrs.get("calendar", "standard")

                # weights depend only on the source grid; cache across variables
                key = (src_lon.tobytes(), src_lat.tobytes())
                if key not in cache:
                    idx, w, nfb = bilinear_weights(src_lon, src_lat,
                                                   ocean_lon[sel], ocean_lat[sel], jra_ocean)
                    cache[key] = (idx, w)
                    if jra_ocean is not None:
                        print(f"  weights: {idx.shape[0]} cells, {nfb} with only "
                              f"land JRA neighbours (unmasked weights used)")
                idx, w = cache[key]

                dates = cftime.num2date(traw, tunits, cal)
                tin = np.nonzero(np.array([d.year == year for d in dates]))[0]
                if tin.size == 0:
                    continue
                tout = cftime.date2num(dates[tin], OUT_TIME_UNITS, cal)

                da = ds[var]
                if da.dims[-2:] != (latn, lonn):
                    da = da.transpose(..., latn, lonn)

                if nc is None:
                    note = ("bilinear in lon/lat (periodic lon, clamped at poles)"
                            + jra_mask_note + "; source: " + os.path.basename(f))
                    nc = create_output(out_path, var, da.attrs, cal,
                                       ocean_lon[rows], ocean_lat[rows], mask_rows,
                                       rows, model, note)
                    tmp = np.full((TIME_CHUNK, ny, nx), np.nan, dtype=np.float32)

                for s in range(0, tin.size, TIME_CHUNK):
                    ti = tin[s:s + TIME_CHUNK]
                    nt = ti.size
                    src = da.isel({da.dims[0]: ti}).values.astype(np.float64)
                    src = src.reshape(nt, -1)
                    vals = np.einsum("tpk,pk->tp", src[:, idx], w)
                    block = tmp[:nt]
                    block[:] = np.nan
                    block[:, mask_rows] = vals
                    nc["time"][n_written:n_written + nt] = tout[s:s + nt]
                    nc[var][n_written:n_written + nt] = block
                    n_written += nt
    finally:
        if nc is not None:
            nc.close()

    if n_written:
        print(f"  [{var}] {n_written} time steps -> {out_path}")
    else:
        print(f"  [{var}] no time steps in {year} found in {len(files)} file(s)")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=sorted(MODELS))
    p.add_argument("--years", required=True, type=int, nargs="+")
    p.add_argument("--jra-dir", default="/data/users/william.gregory.ext/DAMPEn/FORCING/JRA/padded")
    p.add_argument("--out-dir", default=None,
                   help="default: <jra-dir>/regridded_<model>")
    p.add_argument("--vars", nargs="+", default=DEFAULT_VARS)
    p.add_argument("--grid", help="override ocean grid file")
    p.add_argument("--ice", help="override ice file (may contain {year})")
    p.add_argument("--mask", choices=["ice", "ocean", "all"], default="all",
                   help="cells to regrid: ever ice-covered (default), all ocean, or all")
    p.add_argument("--min-siconc", type=float, default=0.15)
    p.add_argument("--jra-mask", help="JRA55-do sftof file; excludes land source points")
    p.add_argument("--jra-mask-min", type=float, default=0.5,
                   help="minimum JRA sea fraction to count as ocean (default 0.5)")
    a = p.parse_args()

    cfg = dict(MODELS[a.model])
    if a.grid:
        cfg["grid"] = a.grid
    if a.ice:
        cfg["ice"] = a.ice
    out_dir = a.out_dir or os.path.join(a.jra_dir, f"regridded_{a.model}")
    os.makedirs(out_dir, exist_ok=True)

    ocean_lon, ocean_lat = load_ocean_grid(cfg)
    jra_ocean = load_jra_ocean_mask(a.jra_mask, a.jra_mask_min) if a.jra_mask else None
    jra_mask_note = (f", JRA land points (sea fraction < {a.jra_mask_min}) excluded"
                     if a.jra_mask else "")

    for year in a.years:
        ice_file = model_file(cfg, "ice", year)
        mask = load_selection_mask(ice_file, a.mask, a.min_siconc, ocean_lon.shape)
        rows = np.nonzero(mask.any(axis=1))[0]
        mask_rows = mask[rows]
        print(f"{a.model} {year}: {int(mask.sum())} cells selected in {rows.size} rows "
              f"(mask='{a.mask}')")

        # target points in the same order as block[:, mask_rows]
        flat_sel = (rows[:, None] * mask.shape[1] + np.arange(mask.shape[1])[None, :])[mask_rows]
        sel_idx = np.unravel_index(flat_sel, mask.shape)

        cache = {}
        for var in a.vars:
            regrid_var(var, year, a.jra_dir, out_dir, a.model, ocean_lon, ocean_lat,
                       mask_rows, rows, sel_idx, jra_ocean, jra_mask_note, cache)


if __name__ == "__main__":
    main()
