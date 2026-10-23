#!/usr/bin/env python
"""
Map SNOWPACK column output (runs/<model>/output/<cell>_<exp>.smet) back onto the ocean
model grid and save it as NetCDF, e.g. for comparison with the host model's history files.

  python collect_snowpack_outputs.py runs/eORCA1
  python collect_snowpack_outputs.py runs/eORCA1 runs/eORCA1_1971 --out snowpack_eORCA1_1970-1971.nc
  # snow/ice thickness, snow density and snow conductivity, all from the daily profiles:
  python collect_snowpack_outputs.py runs/eORCA1 --out snow_ice_eORCA1.nc \\
      --vars snow_thickness ice_thickness snow_conductivity snow_density

Several run directories (consecutive years made with prepare_snowpack_inputs.py
--continue-from) are joined along time. Output dims: (time, y, x), or (time, cat, y, x)
for --itd categories runs; y/x are the original ocean-grid indices, with 2D lon/lat.

Values are per unit ice area (each SNOWPACK column is 100% ice). Units follow the SMET
headers after applying units_multiplier/offset (SI: m, K, W m-2, ...).
--freq daily (default) averages the 3-h output; each 3-h value is treated as the mean over
the 3 h ending at its time stamp, and daily values are stamped at 12:00 like the
host models' daily means. Cells without SNOWPACK output are NaN; 'complete' flags
columns whose output reaches the end of the period.
"""

import argparse
import csv
import os
import re
import sys
import time as _time
from concurrent.futures import ProcessPoolExecutor

import netCDF4
import numpy as np
import pandas as pd
import xarray as xr

from regrid_jra55do import MODELS

DEFAULT_VARS = [
    "Ice_thickness", "Snow_thickness", "Total_thickness", "Freeboard", "Sea_level",
    "TSS_mod", "T_bottom", "Qs", "Ql", "Qg", "Qr", "OLWR", "ILWR", "ISWR", "RSWR", "pAlbedo",
    "SWE", "Avg_bulk_salinity", "Avg_brine_salinity", "Bulk_salinity", "snow_density", "snow_conductivity",
    "Bottom_salinity_flux", "Top_salinity_flux", "Total_Flooding_Bucket",
]
META = {
    "Ice_thickness": ("m", "sea-ice thickness (per unit ice area)"),
    "Snow_thickness": ("m", "snow thickness on sea ice (per unit ice area)"),
    "Total_thickness": ("m", "ice + snow thickness"),
    "Freeboard": ("m", "freeboard (ice surface above sea level)"),
    "Sea_level": ("m", "sea level relative to the ice base"),
    "TSS_mod": ("K", "modelled surface temperature"),
    "T_bottom": ("K", "temperature at the base of the column"),
    "TA": ("K", "air temperature (forcing)"),
    "Qs": ("W m-2", "sensible heat flux, positive towards the surface"),
    "Ql": ("W m-2", "latent heat flux, positive towards the surface"),
    "Qg": ("W m-2", "heat flux at the base of the column"),
    "Qr": ("W m-2", "heat advected by rain"),
    "OLWR": ("W m-2", "outgoing longwave radiation"),
    "ILWR": ("W m-2", "incoming longwave radiation"),
    "ISWR": ("W m-2", "incoming shortwave radiation"),
    "RSWR": ("W m-2", "reflected shortwave radiation"),
    "pAlbedo": ("1", "parameterised albedo"),
    "SWE": ("kg m-2", "snow water equivalent"),
    "HS_mod": ("m", "modelled snow height"),
    "Bulk_salinity": ("g kg-1 m", "depth-integrated bulk salinity"),
    "Avg_bulk_salinity": ("g kg-1", "mean bulk salinity of the ice"),
    "Avg_brine_salinity": ("g kg-1", "mean brine salinity"),
    "Bottom_salinity_flux": ("", "salt flux at the ice base (SNOWPACK SeaIce::BottomSalFlux)"),
    "Top_salinity_flux": ("", "salt flux at the ice surface (SNOWPACK SeaIce::TopSalFlux)"),
    "Total_Flooding_Bucket": ("", "cumulative flooding (SNOWPACK bucket scheme)"),
    "snow_thickness": ("m", "snow thickness from the profiles: layers above the topmost layer with "
                            "total density >= --ice-density (from .pro)"),
    "ice_thickness": ("m", "ice thickness from the profiles: column below the snow (from .pro)"),
    "snow_density": ("kg m-3", "thickness-weighted mean density of the snow layers (from .pro)"),
    "snow_conductivity": ("W m-1 K-1", "effective thermal conductivity of the snow pack, layers in "
                                       "series: h_s / sum(dz_i / k_i) (from .pro)"),
}
# derived from the daily .pro profiles rather than the .smet time series
PRO_VARS = {"snow_thickness", "ice_thickness", "snow_density", "snow_conductivity"}
# Snow/ice split for the .pro variables. SNOWPACK's own Snow_thickness/Ice_thickness use ice-only
# density > 800 kg m-3, which labels warm briny or drained sea ice (ice-only density ~750-790)
# as snow - by up to the whole ice column. Total density (ice + brine/water) >= 600 kg m-3
# separates snow (<~550, also when wet) from drained/briny ice (>~720) and treats seawater-
# flooded slush as ice, as the host models' snow-ice conversion does.
ICE_DENSITY = 600.0             # kg m-3, default for --ice-density
TIME_UNITS = "days since 1900-01-01 00:00:00"


def read_smet(path, names, freq):
    """One SNOWPACK output .smet -> DataFrame of the requested fields (SI units), or None."""
    if not os.path.exists(path):
        return None
    hdr = {}
    with open(path) as f:
        for n, line in enumerate(f):
            if line.strip() == "[DATA]":
                break
            if "=" in line:
                k, v = line.split("=", 1)
                hdr[k.strip()] = v.split()
        else:
            return None
    fields = hdr["fields"]
    use = [v for v in names if v in fields]
    try:
        df = pd.read_csv(path, sep=r"\s+", skiprows=n + 1, header=None, names=fields,
                         usecols=["timestamp"] + use, na_values=[hdr.get("nodata", ["-999"])[0]])
    except (pd.errors.EmptyDataError, ValueError):
        return None
    if df.empty:
        return None
    df.index = pd.to_datetime(df.pop("timestamp"))
    mult = dict(zip(fields[1:], map(float, hdr.get("units_multiplier", ["1"] * len(fields))[1:])))
    off = dict(zip(fields[1:], map(float, hdr.get("units_offset", ["0"] * len(fields))[1:])))
    for v in use:
        df[v] = df[v] * mult.get(v, 1.0) + off.get(v, 0.0)
    df = df.reindex(columns=names).astype(np.float32)
    if freq == "daily":
        # value at t is the mean over (t - 3h, t]: centre it before binning by day
        df.index = df.index - pd.Timedelta(minutes=90)
        r = df.resample("1D")
        df = r.mean().where(r.count() >= 4)          # need >= half a day of 3-h values
        df.index = df.index + pd.Timedelta(hours=12)
        df = df.dropna(how="all")
    return df[~df.index.duplicated(keep="last")]


def read_pro(path, freq, ice_density=ICE_DENSITY, split="density"):
    """Snow/ice thickness, snow density and effective snow conductivity from a SNOWPACK .pro
    file -> DataFrame, or None. split='density' (SNOWPACK sea-ice runs): snow = the elements
    above the topmost element whose total density (0502: ice + brine/water) is >= ice_density.
    split='height' (run_snow_on_ice.py, ice slab = soil layers): snow = elements above height 0."""
    if not os.path.exists(path):
        return None
    recs, cur = [], None

    def close(c):
        if c is None or any(code not in c for code in ("0501", "0502", "0521")):
            return
        z = np.array(c["0501"]) / 100.0                    # node heights [m]
        rho, k = np.array(c["0502"]), np.array(c["0521"])
        n = min(len(rho), len(k), len(z) - 1)
        dz, rho, k = np.diff(z)[:n], rho[:n], k[:n]
        if split == "height":                              # slab elements lie below z = 0
            top = int((z[1:n + 1] <= 1e-6).sum())
        else:
            dense = np.nonzero(rho >= ice_density)[0]
            top = dense[-1] + 1 if dense.size else 0
        s = slice(top, n)
        hs, hi = dz[s].sum(), dz[:top].sum()
        if hs > 0:
            recs.append((c["t"], hs, hi, (rho[s] * dz[s]).sum() / hs, hs / (dz[s] / k[s]).sum()))
        else:
            recs.append((c["t"], 0.0, hi, np.nan, np.nan))

    with open(path) as fh:
        data = False
        for line in fh:
            if not data:
                data = line.startswith("[DATA]")
                continue
            code = line[:4]
            if code == "0500":
                close(cur)
                cur = {"t": pd.to_datetime(line[5:].strip(), format="%d.%m.%Y %H:%M:%S")}
            elif code in ("0501", "0502", "0521") and cur is not None:
                cur[code] = [float(v) for v in line.rstrip().split(",")[2:]]
        close(cur)
    if not recs:
        return None
    df = pd.DataFrame(recs, columns=["t", "snow_thickness", "ice_thickness", "snow_density",
                                     "snow_conductivity"]).set_index("t")
    df = df.astype(np.float32)
    if freq == "daily":                                     # profiles are snapshots: one per day
        df.index = df.index.normalize() + pd.Timedelta(hours=12)
    return df[~df.index.duplicated(keep="last")]


def _read_job(args):
    """One column -> (key, DataFrame or None). A malformed file makes the column unread (reported,
    and it blocks --delete-raw) instead of stopping the whole collection."""
    try:
        return _read_column(*args)
    except Exception as e:
        print(f"  could not read {args[0]}: {e!r}", flush=True)
        return args[0], None


def _read_column(key, paths, names, freq, ice_density, split):
    smet_names = [n for n in names if n not in PRO_VARS]
    pro_names = [n for n in names if n in PRO_VARS]
    parts = []
    for p in paths:
        d = read_smet(p, smet_names, freq) if smet_names else None
        if pro_names:
            q = read_pro(p[:-5] + ".pro", freq, ice_density, split)
            q = q[pro_names] if q is not None else None
            d = q if d is None else (d if q is None else d.join(q, how="outer"))
        if d is not None and not d.empty:
            parts.append(d.reindex(columns=names))
    if not parts:
        return key, None
    df = pd.concat(parts)
    return key, df[~df.index.duplicated(keep="last")].sort_index()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dirs", nargs="+", help="run directories (consecutive years in order)")
    p.add_argument("--out", help="output NetCDF (default: <first run dir>/snowpack_<model>.nc)")
    p.add_argument("--vars", nargs="+", default=["all"],
                   help="variables to collect: 'all' (default: every SMET output field + the .pro snow "
                        f"variables {sorted(PRO_VARS)}), or a list of names")
    p.add_argument("--delete-raw", action="store_true",
                   help="after the NetCDF is written and checked, delete the raw output (.smet/.pro) and "
                        "forcing (input/*.smet) of the run dirs. Keeps *_final.sno (for --continue-from), "
                        "columns.csv and logs. Refused while a run is unfinished")
    p.add_argument("--overwrite", action="store_true", help="replace --out if it already exists")
    p.add_argument("--force-delete", action="store_true",
                   help="with --delete-raw: delete even if logs/run_status.txt shows unfinished columns")
    p.add_argument("--freq", choices=["daily", "3h"], default="daily")
    p.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    p.add_argument("--ice-density", type=float, default=ICE_DENSITY,
                   help="total density [kg m-3] separating ice from snow for the .pro variables "
                        "(snow_thickness, ice_thickness, snow_density, snow_conductivity)")
    a = p.parse_args()
    t0 = _time.time()

    # --- columns from all run dirs ------------------------------------------------
    cols = {}                       # sno -> dict(j, i, exp, conc, paths=[...])
    for d in a.run_dirs:
        with open(os.path.join(d, "columns.csv")) as fh:
            for r in csv.DictReader(fh):
                c = cols.setdefault(r["sno"], dict(j=int(r["j"]), i=int(r["i"]), exp=r["exp"],
                                                   conc=float(r["conc"]) if r["conc"] not in ("", "nan") else np.nan,
                                                   paths=[]))
                c["paths"].append(os.path.join(d, "output", f"{r['cell']}_{r['exp']}.smet"))
    if not cols:
        sys.exit("no columns found")
    models = {s.split("_j")[0] for s in cols}
    if len(models) != 1 or next(iter(models)) not in MODELS:
        sys.exit(f"cannot infer a single model from column ids: {sorted(models)[:5]}")
    model = models.pop()
    cats = sorted({c["exp"] for c in cols.values()})
    is_cat = [bool(re.fullmatch(r"c\d+", c)) for c in cats]
    by_cat = any(is_cat)                            # --itd categories runs: exp = c1, c2, ...
    if by_cat and not all(is_cat) or not by_cat and len(cats) > 1:
        sys.exit(f"run directories mix different column types: {cats}")
    out = a.out or os.path.join(a.run_dirs[0], f"snowpack_{model}.nc")
    if a.delete_raw and not a.force_delete:
        unfinished = run_unfinished(a.run_dirs)
        if unfinished:
            sys.exit("--delete-raw refused: " + "; ".join(unfinished) + " (wait for the run to finish, or "
                     "pass --force-delete)")
    a.vars = resolve_vars(a.vars, cols)
    print(f"{model}: {len(cols)} columns from {len(a.run_dirs)} run dir(s), {len(a.vars)} variables, "
          f"freq={a.freq}", flush=True)

    # --- read all columns (parallel) ----------------------------------------------
    keys = list(cols)
    # runs from run_snow_on_ice.py (ice slab as soil layers) split snow/ice at height 0
    modes = {os.path.exists(os.path.join(d, "io_template.ini")) for d in a.run_dirs}
    if len(modes) != 1:
        sys.exit("run directories mix SNOWPACK sea-ice runs and run_snow_on_ice.py runs")
    split = "height" if modes.pop() else "density"
    jobs = [(k, cols[k]["paths"], a.vars, a.freq, a.ice_density, split) for k in keys]
    data = {}
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for n, (k, df) in enumerate(ex.map(_read_job, jobs, chunksize=64), 1):
            if df is not None:
                data[k] = df
            if n % 2000 == 0:
                print(f"  read {n}/{len(jobs)} ({_time.time() - t0:.0f} s)", flush=True)
    if not data:
        sys.exit("no SNOWPACK output found (did the runs succeed?)")
    times = pd.DatetimeIndex(sorted(set().union(*(d.index for d in data.values()))))
    print(f"  {len(data)}/{len(cols)} columns have output; {len(times)} time steps "
          f"{times[0]} - {times[-1]}", flush=True)
    for d in a.run_dirs:                                # per run dir, so a missing set shows up
        ks = [k for k in cols if any(p.startswith(os.path.join(d, "output")) for p in cols[k]["paths"])]
        print(f"    {d}: {sum(k in data for k in ks)}/{len(ks)} columns collected", flush=True)
    # columns whose raw files exist but could not be read: never delete those
    def n_rows(p):
        if not os.path.exists(p):
            return 0
        with open(p) as fh:
            return sum(1 for l in fh if l[:1].isdigit())
    unread = [k for k in cols if k not in data and any(n_rows(p) >= 8 for p in cols[k]["paths"])]
    if unread:
        print(f"  WARNING: {len(unread)} columns have raw output that could not be read, e.g. {unread[:3]}",
              flush=True)

    # --- grid -------------------------------------------------------------------------------
    cfg = MODELS[model]
    with xr.open_dataset(cfg["grid"]) as g:
        lon = np.squeeze(g[cfg["lon"]].values).astype(np.float64)
        lat = np.squeeze(g[cfg["lat"]].values).astype(np.float64)
    ny, nx = lat.shape
    ncat = len(cats) if by_cat else 0
    ci = {c: n for n, c in enumerate(cats)}

    if os.path.dirname(out) and not os.path.exists(os.path.dirname(out)):
        os.makedirs(os.path.dirname(out))
    if os.path.exists(out) and not a.overwrite:
        sys.exit(f"{out} already exists: pass --overwrite to replace it (or choose another --out)")
    nc = netCDF4.Dataset(out, "w", format="NETCDF4")
    nc.createDimension("time", len(times))
    if by_cat:
        nc.createDimension("cat", ncat)
    nc.createDimension("y", ny)
    nc.createDimension("x", nx)
    t = nc.createVariable("time", "f8", ("time",))
    t.units, t.calendar, t.standard_name = TIME_UNITS, "standard", "time"
    t[:] = netCDF4.date2num(times.to_pydatetime(), TIME_UNITS, "standard")
    for name, arr, units in [("lon", lon, "degrees_east"), ("lat", lat, "degrees_north")]:
        v = nc.createVariable(name, "f8", ("y", "x"))
        v[:], v.units = arr, units
    sp = ("cat", "y", "x") if by_cat else ("y", "x")
    if by_cat:
        v = nc.createVariable("cat", str, ("cat",))
        for c in cats:
            v[ci[c]] = c

    # status / initial concentration per column
    has = np.zeros((max(ncat, 1), ny, nx), np.int8)
    comp = np.zeros_like(has)
    conc = np.full((max(ncat, 1), ny, nx), np.nan, np.float32)
    for k, c in cols.items():
        q = ci[c["exp"]] if by_cat else 0
        conc[q, c["j"], c["i"]] = c["conc"]
        if k in data:
            has[q, c["j"], c["i"]] = 1
            comp[q, c["j"], c["i"]] = int(data[k].index[-1] >= times[-1] - pd.Timedelta(hours=3))
    for name, arr, desc in [("has_output", has, "1 = SNOWPACK column produced output"),
                            ("complete", comp, "1 = column output reaches the end of the period"),
                            ("initial_conc", conc, "ice concentration of the column/category at the start "
                                                   "of the first run (from the host restart)")]:
        v = nc.createVariable(name, arr.dtype, sp, zlib=True)
        v[:] = arr if by_cat else arr[0]
        v.long_name = desc

    # --- variables, one at a time -------------------------------------------------------------
    jj = np.array([cols[k]["j"] for k in data])
    ii = np.array([cols[k]["i"] for k in data])
    qq = np.array([ci[cols[k]["exp"]] if by_cat else 0 for k in data])
    tpos = {k: times.get_indexer(df.index) for k, df in data.items()}
    shape = (len(times),) + ((ncat,) if by_cat else ()) + (ny, nx)
    chunks = (min(len(times), 31 if a.freq == "daily" else 248),) + ((1,) if by_cat else ()) + (ny, nx)
    for var in a.vars:
        block = np.full((len(times), len(data)), np.nan, np.float32)
        for n, (k, df) in enumerate(data.items()):
            block[tpos[k], n] = df[var].values
        if np.isnan(block).all():
            print(f"  [{var}] not in the output -> skipped")
            continue
        v = nc.createVariable(var, "f4", ("time",) + sp, zlib=True, complevel=4,
                              fill_value=np.float32(np.nan), chunksizes=chunks)
        units, desc = META.get(var, ("", var))
        if split == "height" and var == "snow_thickness":
            desc = "snow thickness on the host-model ice (from .pro)"
        elif split == "height" and var == "ice_thickness":
            desc = "ice slab thickness = host sithick at the last restart (from .pro)"
        v.units, v.long_name, v.coordinates = units, desc, "lon lat"
        full = np.full(shape, np.nan, np.float32)
        if by_cat:
            full[:, qq, jj, ii] = block
        else:
            full[:, jj, ii] = block
        v[:] = full
        del full, block
        print(f"  [{var}] written", flush=True)

    nc.title = f"SNOWPACK sea-ice columns on the {model} grid"
    nc.source_runs = " ".join(os.path.abspath(d) for d in a.run_dirs)
    nc.frequency = a.freq
    if PRO_VARS & set(a.vars) and split == "height":
        nc.snow_ice_split = ("lowercase snow_/ice_ variables: daily .pro snapshots; snow on host-model ice "
                             "(run_snow_on_ice.py): ice = the slab of host sithick, snow = layers above it.")
    elif PRO_VARS & set(a.vars):
        nc.snow_ice_split = (f"lowercase snow_/ice_ variables: daily .pro snapshots; snow = layers above "
                             f"the topmost layer with total density >= {a.ice_density} kg m-3. "
                             "SNOWPACK's Snow_thickness/Ice_thickness use ice-only density > 800 kg m-3 "
                             "and count warm/briny ice as snow.")
    nc.comment = ("Values are per unit ice area (SNOWPACK columns are 100% ice). "
                  "y/x are the original ocean-grid row/column indices.")
    written = [v for v in a.vars if v in nc.variables]
    nc.close()
    print(f"-> {out}  ({_time.time() - t0:.0f} s)")

    if a.delete_raw:
        problems = check_output(out, written, len(times))
        if unread:
            problems.append(f"{len(unread)} columns with raw output were not collected (e.g. {unread[:3]})")
        if problems:
            sys.exit("raw output NOT deleted: " + "; ".join(problems))
        delete_raw(a.run_dirs, {k: cols[k] for k in data})      # only columns that are in the NetCDF


def resolve_vars(names, cols):
    """'all' -> every field of the SNOWPACK .smet output (from the first file found) + PRO_VARS."""
    if "all" not in names:
        return names
    fields = []
    for c in cols.values():
        for p in c["paths"]:
            if os.path.exists(p):
                with open(p) as fh:
                    for line in fh:
                        if line.startswith("fields"):
                            fields = line.split("=", 1)[1].split()[1:]          # drop 'timestamp'
                            break
                        if line.startswith("[DATA]"):
                            break
            if fields:
                break
        if fields:
            break
    extra = [n for n in names if n != "all"]
    out = fields + sorted(PRO_VARS) + extra
    return list(dict.fromkeys(out))                                         # unique, in order


def run_unfinished(run_dirs):
    """Run dirs whose logs/run_status.txt does not yet list every column of columns.csv."""
    msgs = []
    for d in run_dirs:
        with open(os.path.join(d, "columns.csv")) as fh:
            n_cols = sum(1 for _ in csv.DictReader(fh))
        status = os.path.join(d, "logs", "run_status.txt")
        n_done = sum(1 for l in open(status) if l.strip()) if os.path.exists(status) else None
        if n_done is None:
            msgs.append(f"{d}: no logs/run_status.txt")
        elif n_done < n_cols:
            msgs.append(f"{d}: {n_done} of {n_cols} columns finished")
    return msgs


def check_output(path, names, n_times):
    """Reopen the NetCDF: every written variable present, with data, on the full time axis."""
    problems = []
    try:
        with netCDF4.Dataset(path) as nc:
            if nc.dimensions["time"].size != n_times:
                problems.append(f"time axis has {nc.dimensions['time'].size} steps, expected {n_times}")
            for v in names:
                if v not in nc.variables:
                    problems.append(f"{v} missing")
                elif not np.isfinite(nc[v][-1]).any() and not np.isfinite(nc[v][0]).any():
                    problems.append(f"{v} has no data at the first or last time")
    except Exception as e:                                                  # unreadable file
        problems.append(f"cannot read {path}: {e!r}")
    return problems


def delete_raw(run_dirs, cols):
    """Delete the raw .smet/.pro output and the forcing files of the given (collected) columns only."""
    targets = []
    for c in cols.values():
        for p in c["paths"]:
            targets += [p, p[:-5] + ".pro"]
            cell = os.path.basename(p).rsplit("_", 1)[0]                    # <cell>_<exp>.smet
            targets.append(os.path.join(os.path.dirname(os.path.dirname(p)), "input", cell + ".smet"))
    freed = n = 0
    for p in targets:
        if os.path.isfile(p):
            freed += os.path.getsize(p)
            os.remove(p)
            n += 1
    print(f"deleted {n} raw files ({freed / 1e9:.1f} GB); kept *_final.sno, columns.csv and logs")


if __name__ == "__main__":
    main()
