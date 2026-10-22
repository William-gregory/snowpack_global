#!/usr/bin/env python
"""
Build SNOWPACK sea-ice column inputs on an ocean model grid (NEMO eORCA1 / MOM6 OM4):

  <out_dir>/input/<CELL>.smet   meteo forcing: regridded JRA55-do + ocean-to-ice heat flux
  <out_dir>/input/<SNO>.sno     initial snow/ice profile from the sea-ice restart
  <out_dir>/columns.csv         one row per SNOWPACK column (ids, j/i, lat/lon, initial state)
  <out_dir>/io.ini              SNOWPACK config template (per-column values via ${env:...})
  <out_dir>/run_all.sh          runs every column in parallel

Inputs
  - regridded JRA55-do from regrid_jra55do.py: <atm_dir>/<var>_JRA55do_on_<model>_<year>.nc
  - daily ice output (<ocean_model>/..._<year>-<year>.nc) for the heat flux
  - sea-ice restart (<model>_restart_<YYYYMMDD>T<hhmmss>.nc) for the initial state

Forcing (SMET fields; one row per 3-h JRA55-do instantaneous time stamp)
  TA       tas [K] (10 m)
  RH       from huss, tas, psl; w.r.t. water (MeteoIO Magnus constants) -> FORCE_RH_WATER = TRUE
  VW, DW   from uas, vas (speed; meteorological direction the wind blows from)
  ISWR     rsds; 3-h means (centred on hh:30) linearly interpolated to the stamps
  ILWR     rlds; idem
  PSUM     (prra + prsn) * 10800 s: accumulation over the 3 h ending at the stamp [mm]
  PSUM_PH  prra / (prra + prsn) over the same interval (0 = snow, 1 = rain)
  P        psl [Pa]
  GEO_HEAT ocean-to-ice heat flux per unit ice area [W m-2], positive into the ice
           (SNOWPACK's sea-ice bottom flux). Daily mean, held constant over each day;
           nodata where the ocean model has (almost) no ice -> SNOWPACK falls back to
           the constant GEO_HEAT in io.ini.

Initial condition (.sno, layers listed bottom -> top)
  Thickness, snow depth, layer salinity and layer temperature come from the restart.
  Temperatures are recovered by inverting each model's enthalpy definition:
    SI3  (NEMO):  e_i [J m-2] per layer, e_s [J m-2]; salinity sv_i/v_i (uniform in depth)
    SIS2 (MOM6):  enth_ice / enth_snow [J kg-1], sal_ice [g kg-1] per layer
  --itd mean (default): one column per cell, categories merged conserving ice/snow
    volume, salt and enthalpy (thickness = volume per unit ice area).
  --itd categories: one column per thickness category (shared forcing file).
  The host's layer profile is interpolated onto --n-ice-layers SNOWPACK layers, with the
  base at the freezing point of 35 g/kg seawater (SNOWPACK's fixed bottom condition).
  The brine fraction is set from bulk salinity and temperature with the same linear
  liquidus SNOWPACK uses (ASSUR1958, Tf = -0.054 S), capped at --max-brine by cooling the
  layer; the ice fraction conserves the host model's ice mass, but at least MIN_AIR of
  each layer is left as air. Both safeguards (and CHECK_INITIAL_CONDITIONS = FALSE in
  io.ini) are needed for SNOWPACK's brine (Richards) solver to start reliably.

Example
  python prepare_snowpack_inputs.py --model eORCA1 --years 1970 --snowpack /data/users/william.gregory.ext/snowpack_global/snowpack
  runs/eORCA1/run_all.sh 1970-12-31T21:00 8
  # if some columns fail (thick, near-melting summer ice), regenerate them with a lower cap:
  python prepare_snowpack_inputs.py --model eORCA1 --years 1970 \\
      --cells-from runs/eORCA1/failed.txt --max-brine 0.1
  runs/eORCA1/run_all.sh 1970-12-31T21:00 8 runs/eORCA1/failed.txt

Continuing into the next year (starts from each column's final .sno; no restart needed):
  python prepare_snowpack_inputs.py --model eORCA1 --years 1971 --continue-from runs/eORCA1
  runs/eORCA1_1971/run_all.sh 1971-12-31T21:00 8
  python prepare_snowpack_inputs.py --model eORCA1 --years 1972 --continue-from runs/eORCA1_1971
  ...
  python collect_snowpack_outputs.py runs/eORCA1 runs/eORCA1_1971 runs/eORCA1_1972
  Columns that did not reach the end of the previous run are listed in not_continued.txt.
"""

import argparse
import csv
import datetime
import math
import os
import re
import shutil
import sys
import time as _time

import cftime
import netCDF4
import numpy as np
import xarray as xr

from regrid_jra55do import MODELS, ROOT, model_file

if hasattr(xr, "coders"):
    CFTIME_KW = dict(decode_times=xr.coders.CFDatetimeCoder(use_cftime=True))
else:
    CFTIME_KW = dict(use_cftime=True)

NODATA = -999.0
DT_JRA = 10800.0           # JRA55-do 3-hourly interval [s]
MU = 0.054                 # liquidus slope used by SI3, SIS2 and SNOWPACK (ASSUR1958)
OCEAN_SAL = 35.0           # SNOWPACK SeaIce::OceanSalinity
T_BASE = -MU * OCEAN_SAL   # SNOWPACK bottom node temperature [degC]
RHO_ICE_SNP = 917.0        # SNOWPACK Constants::density_ice
RHO_W_SNP = 1000.0         # SNOWPACK Constants::density_water
MAX_THETA_ICE = 0.99       # SNOWPACK ReSolver1d::max_theta_ice
MIN_AIR = 0.03             # min initial air fraction in ice; ~saturated layers stall the brine solver

ATM_VARS = ["tas", "huss", "uas", "vas", "psl", "rsds", "rlds", "prra", "prsn"]
MEAN_VARS = {"rsds", "rlds", "prra", "prsn"}   # 3-h means stamped at hh:30

SMET_FIELDS = ["TA", "RH", "VW", "DW", "ISWR", "ILWR", "PSUM", "PSUM_PH", "P", "GEO_HEAT"]
SMET_FMT = " ".join(["%s", "%.2f", "%.3f", "%.2f", "%.0f", "%.1f", "%.1f", "%.4f", "%.3f", "%.0f", "%.2f"])

# Layer micro-structure written to the .sno (SNOWPACK's values for new sea ice; rounded snow)
ICE_MICRO = dict(rg=5.0, rb=2.5, dd=0.0, sp=1.0, mk=7)
SNOW_MICRO = dict(rg=0.5, rb=0.25, dd=0.0, sp=1.0, mk=0)
ELEM_DZ = 0.02             # target finite-element thickness [m] (sets 'ne')
SNOW_LAYER_DZ = 0.10       # max snow layer thickness [m]
MIN_SNOW = 0.005           # thinner snow is dropped [m]


# ============================================================================
# Restart readers -> per-category intensive state, all arrays (..., ncat, ny, nx)
# ============================================================================
class SI3:
    """NEMO SI3 (LIM3) restart. Constants from NEMO phycst.F90."""
    rhoi, rhos, cpi, cw, L = 917.0, 330.0, 2067.0, 3991.86795711963, 0.334e6

    @classmethod
    def read(cls, path):
        r = xr.open_dataset(path).isel(time_counter=0)
        ei_names = sorted(v for v in r.data_vars if re.fullmatch(r"e_i_l\d+", v))
        es_names = sorted(v for v in r.data_vars if re.fullmatch(r"e_s_l\d+", v))
        a = r.a_i.values
        vi = r.v_i.values                                       # m (cell mean)
        vs = r.v_s.values
        with np.errstate(invalid="ignore", divide="ignore"):
            s = np.where(vi > 0, r.sv_i.values / vi, 0.0)       # g/kg, uniform in depth
            nl = len(ei_names)
            e = np.stack([np.where(vi > 0, r[n].values * nl / vi, 0.0) for n in ei_names])  # J m-3
            es = np.where(vs > 0, sum(r[n].values for n in es_names) / vs, 0.0)            # J m-3
        return dict(a=a, wi=vi, ws=vs, E=e, S=np.broadcast_to(s, e.shape).copy(), Es=es,
                    tsu=r.t_su.values - 273.15, rho_i=cls.rhoi, rho_s=cls.rhos,
                    hi_per_area=vi, hs_per_area=vs)

    @classmethod
    def t_ice(cls, e, s):
        """icevar.F90 (ice_var_glo2eqv): e [J m-3, energy needed to melt], s [g/kg] -> T [degC]."""
        tm = -MU * s
        bb = (cls.cw - cls.cpi) * tm + e / cls.rhoi - cls.L
        t = -(bb + np.sqrt(np.maximum(bb * bb - 4.0 * cls.cpi * cls.L * tm, 0.0))) / (2.0 * cls.cpi)
        return np.clip(t, -100.0, tm)

    @classmethod
    def t_snow(cls, es):
        return np.minimum(-(es / cls.rhos - cls.L) / cls.cpi, 0.0)


class SIS2:
    """MOM6 SIS2 restart. Default constants from SIS2_ice_thm.F90 (ice_thermo_init)."""
    rhoi, rhos, cpi, cw, L = 905.0, 330.0, 2100.0, 4200.0, 3.34e5

    @classmethod
    def read(cls, path):
        r = xr.open_dataset(path).isel(Time=0)
        h2kg = float(r.H_to_kg_m2) if "H_to_kg_m2" in r else 1.0
        a = r.part_size.values[1:]                              # drop open-water category
        hi = r.h_ice.values * h2kg / cls.rhoi                   # m per unit category area
        hs = r.h_snow.values * h2kg / cls.rhos
        return dict(a=a, wi=a * hi, ws=a * hs, E=r.enth_ice.values, S=r.sal_ice.values,
                    Es=r.enth_snow.values.mean(axis=0), tsu=r.T_skin.values,
                    rho_i=cls.rhoi, rho_s=cls.rhos, hi_per_area=a * hi, hs_per_area=a * hs)

    @classmethod
    def t_ice(cls, e, s):
        """Temp_from_En_S with Cp_brine = Cp_ice, enth_liq_0 = 0: e [J kg-1], s [g/kg] -> T [degC]."""
        tf = -MU * s
        bb = 0.5 * ((e - tf * (cls.cw - cls.cpi)) + cls.L)
        t_salty = (bb - np.sqrt(np.maximum(bb * bb - tf * cls.cpi * cls.L, 0.0))) / cls.cpi
        t_fresh = np.minimum((e + cls.L) / cls.cpi, 0.0)
        return np.where(s > 0, np.minimum(t_salty, tf), t_fresh)

    @classmethod
    def t_snow(cls, es):
        return np.minimum((es + cls.L) / cls.cpi, 0.0)


RESTART_READERS = {"eORCA1": SI3, "OM4": SIS2}


def restart_date(path, override, default=None):
    if override:
        return cftime.DatetimeGregorian(*map(int, re.split(r"[-T:]", override)[:4]))
    m = re.search(r"_(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})", os.path.basename(path))
    if m:
        return cftime.DatetimeGregorian(*map(int, m.groups()))
    if default is not None:
        return default
    sys.exit(f"Cannot read a date from {path}; pass --start YYYY-MM-DDTHH")


# ============================================================================
# Columns: merge categories / pick one, then build the SNOWPACK layer profile
# ============================================================================
def column_states(st, model, j, i, itd, min_thick, min_cat_area=0.01):
    """Yield (suffix, area, hi, hs, S_k, T_k, Ts, Tsu) for one cell (host layers top->bottom).
    In 'categories' mode, categories thinner than min_thick or covering < min_cat_area are skipped."""
    a = st["a"][:, j, i]
    wi, ws = st["wi"][:, j, i], st["ws"][:, j, i]
    E, S = st["E"][:, :, j, i], st["S"][:, :, j, i]
    Es, tsu = st["Es"][:, j, i], st["tsu"][:, j, i]
    rdr = RESTART_READERS[model]

    if itd == "mean":
        A = a.sum()
        w = wi / wi.sum()
        e_k = (np.where(wi > 0, E, 0.0) * w).sum(axis=1)
        s_k = (np.where(wi > 0, S, 0.0) * w).sum(axis=1)
        es = (np.where(ws > 0, Es, 0.0) * ws).sum() / ws.sum() if ws.sum() > 0 else 0.0
        yield ("", A, wi.sum() / A, ws.sum() / A, s_k, rdr.t_ice(e_k, s_k),
               float(rdr.t_snow(es)), float((a * tsu).sum() / A))
    else:
        with np.errstate(invalid="ignore", divide="ignore"):
            hcat = np.where(a > 0, wi / a, 0.0)
        for c in np.nonzero((a >= min_cat_area) & (hcat >= min_thick))[0]:
            yield (f"_c{c + 1}", a[c], wi[c] / a[c], ws[c] / a[c], S[:, c], rdr.t_ice(E[:, c], S[:, c]),
                   float(rdr.t_snow(Es[c])) if ws[c] > 0 else 0.0, float(tsu[c]))


def build_layers(hi, hs, s_k, t_k, ts, tsu, rho_host_i, rho_host_s, n_ice, max_brine):
    """SNOWPACK layers bottom->top: list of dicts. Returns (layers, n_clamped)."""
    nl = len(t_k)
    tsu = min(tsu, 0.0)
    has_snow = hs >= MIN_SNOW
    hs = hs if has_snow else 0.0

    # piecewise-linear temperature profile in depth below the snow surface
    zc = [0.0] + ([0.5 * hs] if has_snow else []) + list(hs + (np.arange(nl) + 0.5) * hi / nl) + [hs + hi]
    tc = [tsu] + ([ts] if has_snow else []) + list(t_k) + [T_BASE]
    zs_host = (np.arange(nl) + 0.5) / nl                  # host layer centres (fraction of ice depth)

    layers, n_clamped = [], 0
    n = int(max(1, min(n_ice, hi // ELEM_DZ)))
    dz = hi / n
    for k in range(n - 1, -1, -1):                        # bottom -> top
        zfrac = (k + 0.5) / n
        s = float(np.interp(zfrac, zs_host, s_k))
        t = float(np.interp(hs + zfrac * hi, zc, tc))
        t_max = min(-MU * s / max_brine, -0.02) if s > 0 else -0.02
        if t > t_max:
            t, n_clamped = t_max, n_clamped + 1
        w = MU * s / -t if s > 0 else 0.0                 # brine volume fraction (ASSUR1958)
        ice = min((rho_host_i - RHO_W_SNP * w) / RHO_ICE_SNP, MAX_THETA_ICE, 1.0 - w - MIN_AIR)
        layers.append(dict(L=dz, T=t + 273.15, I=ice, W=w, V=1.0 - ice - w, Sal=s,
                           ne=max(1, math.ceil(dz / ELEM_DZ)), **ICE_MICRO))

    if has_snow:
        ns = max(1, math.ceil(hs / SNOW_LAYER_DZ))
        dzs = hs / ns
        ice = rho_host_s / RHO_ICE_SNP
        for k in range(ns - 1, -1, -1):
            t = min(float(np.interp((k + 0.5) * dzs, zc, tc)), -0.02)
            layers.append(dict(L=dzs, T=t + 273.15, I=ice, W=0.0, V=1.0 - ice, Sal=0.0,
                               ne=max(1, math.ceil(dzs / ELEM_DZ)), **SNOW_MICRO))
    return layers, n_clamped


def write_sno(path, sid, lat, lon, date_str, layers):
    hdr = [
        "SMET 1.1 ASCII", "[HEADER]",
        f"station_id    = {sid}", f"station_name  = {sid}",
        f"latitude      = {lat:.5f}", f"longitude     = {lon:.5f}",
        "altitude      = 0", f"nodata        = {NODATA:.0f}", "tz            = 0",
        "source        = prepare_snowpack_inputs.py (sea-ice restart)",
        f"ProfileDate   = {date_str}", "HS_Last       = 0", "SlopeAngle    = 0", "SlopeAzi      = 0",
        "nSoilLayerData= 0", f"nSnowLayerData= {len(layers)}",
        "SoilAlbedo    = 0.09", "BareSoil_z0   = 0.2", "CanopyHeight   = 0",
        "CanopyLeafAreaIndex = 0", "CanopyDirectThroughfall = 1",
        "ErosionLevel      = 0", "TimeCountDeltaHS  = 0",
        "fields        = timestamp Layer_Thick  T  Vol_Frac_I  Vol_Frac_W  Vol_Frac_V  Vol_Frac_S "
        "Rho_S Conduc_S HeatCapac_S  rg  rb  dd  sp  mk mass_hoar ne CDot metamo Sal h",
        "[DATA]",
    ]
    rows = []
    for l in layers:
        # SNOWPACK requires the volume fractions to sum to 1 within ~1e-6: derive V after rounding
        ice, w = round(l["I"], 6), round(l["W"], 6)
        v = round(1.0 - ice - w, 6)
        rows.append(f"{date_str} {l['L']:.6f} {l['T']:.3f} {ice:.6f} {w:.6f} {v:.6f} 0.000000 "
                    f"0.00 0.00 0.00 {l['rg']:.2f} {l['rb']:.2f} {l['dd']:.2f} {l['sp']:.2f} {l['mk']:d} "
                    f"0.00 {l['ne']:d} 0 0.00 {l['Sal']:.4f} {NODATA:.0f}")
    with open(path, "w") as f:
        f.write("\n".join(hdr + rows) + "\n")


# ============================================================================
# Forcing
# ============================================================================
def read_atm(atm_dir, model, var, years, jj, ii):
    """Concatenate one regridded variable over years at the selected cells -> (times, data[nt, ncell])."""
    times, data = [], []
    for y in years:
        path = os.path.join(atm_dir, f"{var}_JRA55do_on_{model}_{y}.nc")
        if not os.path.exists(path):
            sys.exit(f"Missing {path} (run regrid_jra55do.py --model {model} --years {y} first)")
        with netCDF4.Dataset(path) as nc:
            nc.set_auto_mask(False)
            tv = nc["time"]
            times.append(cftime.num2date(tv[:], tv.units, getattr(tv, "calendar", "standard")))
            jidx = nc["j_index"][:]
            pos = np.full(max(int(jidx.max()), int(jj.max())) + 1, -1)
            pos[jidx] = np.arange(jidx.size)
            kk = pos[jj]
            if np.any(kk < 0):
                sys.exit(f"{path}: some selected cells are outside the regridded rows; regrid with --mask all")
            v = nc[var]
            out = np.empty((v.shape[0], jj.size), np.float32)
            for s in range(0, v.shape[0], 248):
                out[s:s + 248] = v[s:s + 248][:, kk, ii]
            data.append(out)
    return np.concatenate(times), np.concatenate(data)


def daily_heat_flux(model_cfg, years, jj, ii, mode, min_sic):
    """{(y, m, d): flux[ncell]} from the daily ice output (per unit ice area, + = into ice)."""
    out = {}
    for y in years:
        with xr.open_dataset(model_file(model_cfg, "ice", y), **CFTIME_KW) as d:
            tdim = d["siconc"].dims[0]
            tname = "time_counter" if "time_counter" in d.coords else tdim
            if mode == "thermo":
                c = d["siconc_thermo"].values[:, jj, ii]
                f = d["siflsensbot_cellmean"].values[:, jj, ii]
                with np.errstate(invalid="ignore", divide="ignore"):
                    q = np.where(c > min_sic, f / c, np.nan)
            else:
                c = d["siconc"].values[:, jj, ii]
                q = np.where(c > min_sic, d["siflsensbot"].values[:, jj, ii], np.nan)
            for n, t in enumerate(d[tname].values):
                out[(t.year, t.month, t.day)] = q[n]
    return out


def rh_water(q, t, p):
    e = q * p / (0.622 + 0.378 * q)
    tc = t - 273.15
    esat = 610.78 * np.exp(17.08085 * tc / (234.175 + tc))   # MeteoIO vaporSaturationPressureWater
    return np.clip(e / esat, 0.01, 1.0)


def mean_to_stamps(x):
    """3-h means at stamp+1.5h -> values at the stamps (average of the two adjacent means)."""
    y = x.copy()
    y[1:] = 0.5 * (x[:-1] + x[1:])
    return y


def build_forcing(atm_dir, model, model_cfg, years, jj, ii, a, heat_flux=True):
    """JRA55-do -> SNOWPACK forcing fields; heat_flux=False skips GEO_HEAT (and the ice files)."""
    print("reading regridded JRA55-do ...", flush=True)
    raw = {}
    stamps = None
    for var in ATM_VARS:
        t, x = read_atm(atm_dir, model, var, years, jj, ii)
        if var == "tas":
            stamps = t
        if var in MEAN_VARS:
            if t.size != stamps.size or abs((t[0] - stamps[0]).total_seconds() - 5400) > 60:
                sys.exit(f"{var}: expected 3-h means centred 1.5 h after the {stamps.size} tas stamps")
        elif t.size != stamps.size or any(abs((u - v).total_seconds()) > 60 for u, v in ((t[0], stamps[0]), (t[-1], stamps[-1]))):
            sys.exit(f"{var}: time axis differs from tas")
        raw[var] = x
        print(f"  {var:5s} {x.shape}", flush=True)

    f = {}
    f["TA"] = raw["tas"]
    f["RH"] = rh_water(raw.pop("huss"), raw["tas"], raw["psl"])
    uas, vas = raw.pop("uas"), raw.pop("vas")
    f["VW"] = np.hypot(uas, vas)
    f["DW"] = np.mod(270.0 - np.degrees(np.arctan2(vas, uas)), 360.0)
    del uas, vas
    f["ISWR"] = np.maximum(mean_to_stamps(raw.pop("rsds")), 0.0)
    f["ILWR"] = mean_to_stamps(raw.pop("rlds"))
    rain, snow = np.maximum(raw.pop("prra"), 0.0), np.maximum(raw.pop("prsn"), 0.0)
    tot = rain + snow
    psum = np.zeros_like(tot)
    psum[1:] = tot[:-1] * DT_JRA                          # accumulated over (t-3h, t]
    with np.errstate(invalid="ignore", divide="ignore"):
        ph_int = np.where(tot > 1e-10, rain / tot, np.nan)
    ph = np.full_like(tot, np.nan)
    ph[1:] = ph_int[:-1]
    f["PSUM"] = psum
    f["PSUM_PH"] = np.where(np.isnan(ph), (raw["tas"] > 273.15).astype(np.float32), ph)
    f["P"] = raw.pop("psl")
    del rain, snow, tot

    if not heat_flux:
        return stamps, f
    print("reading ocean-to-ice heat flux ...", flush=True)
    daily = daily_heat_flux(model_cfg, years, jj, ii, a.bheat, a.bheat_min_sic)
    gh = np.full_like(f["TA"], np.nan)
    for n, t in enumerate(stamps):
        q = daily.get((t.year, t.month, t.day))
        if q is not None:
            gh[n] = q
    f["GEO_HEAT"] = gh
    return stamps, f


def write_smet(path, sid, lat, lon, tstr, cols):
    hdr = ("SMET 1.1 ASCII\n[HEADER]\n"
           f"station_id   = {sid}\nstation_name = {sid}\n"
           f"latitude     = {lat:.5f}\nlongitude    = {lon:.5f}\naltitude     = 0\n"
           f"nodata       = {NODATA:.0f}\ntz           = 0\n"
           "source       = JRA55-do (regridded) + ocean model ice output\n"
           f"fields       = timestamp {' '.join(SMET_FIELDS)}\n[DATA]\n")
    data = np.where(np.isfinite(cols), cols, NODATA)
    with open(path, "w") as fh:
        fh.write(hdr)
        fh.write("\n".join(SMET_FMT % ((ts,) + tuple(r)) for ts, r in zip(tstr, data.tolist())))
        fh.write("\n")


# ============================================================================
# ini + run script
# ============================================================================
INI_TEMPLATE = """\
; SNOWPACK sea-ice configuration generated by prepare_snowpack_inputs.py
; Per-column values come from environment variables set by run_all.sh:
;   CELL = forcing file id, SNO = initial profile id, EXP = experiment tag, HEMI = N/S
[GENERAL]
BUFFER_SIZE = 370
BUFF_BEFORE = 1.5

[INPUT]
COORDSYS = UPS
COORDPARAM = ${{env:HEMI}}
TIME_ZONE = 0
METEO = SMET
METEOPATH = {inp}
METEOFILE1 = ${{env:CELL}}.smet
SNOW = SMET
SNOWPATH = {inp}
SNOWFILE1 = ${{env:SNO}}

[OUTPUT]
COORDSYS = UPS
COORDPARAM = ${{env:HEMI}}
TIME_ZONE = 0
METEOPATH = {outp}
SNOWPATH = {outp}
EXPERIMENT = ${{env:EXP}}
METEO = SMET
SNOW = SMET
WRITE_PROCESSED_METEO = FALSE
TS_WRITE = TRUE
TS_FORMAT = SMET
TS_START = 0.0
TS_DAYS_BETWEEN = 0.125
PROF_WRITE = TRUE
PROF_FORMAT = PRO
AGGREGATE_PRF = FALSE
PROF_START = 0.0
PROF_DAYS_BETWEEN = 1.0
FIRST_BACKUP = 999999
BACKUP_DAYS_BETWEEN = 999999
AVGSUM_TIME_SERIES = TRUE
CUMSUM_MASS = FALSE
PRECIP_RATES = TRUE
OUT_CANOPY = FALSE
OUT_HAZ = FALSE
OUT_SOILEB = FALSE
OUT_HEAT = TRUE
OUT_T = TRUE
OUT_LW = TRUE
OUT_SW = TRUE
OUT_MASS = TRUE
OUT_METEO = TRUE
OUT_STAB = FALSE

[SNOWPACK]
CALCULATION_STEP_LENGTH = 15
ROUGHNESS_LENGTH = 0.002
HEIGHT_OF_METEO_VALUES = 10      ; JRA55-do tas/huss are 10 m values
HEIGHT_OF_WIND_VALUE = 10
ENFORCE_MEASURED_SNOW_HEIGHTS = FALSE
SW_MODE = INCOMING
ATMOSPHERIC_STABILITY = MO_HOLTSLAG
CANOPY = FALSE
MEAS_TSS = FALSE
CHANGE_BC = FALSE
THRESH_CHANGE_BC = -1.0
SNP_SOIL = FALSE
SOIL_FLUX = TRUE
GEO_HEAT = {geo_heat}                    ; fallback ocean heat flux where the forcing has nodata
FORCING = ATMOS

[SNOWPACKADVANCED]
ASSUME_RESPONSIBILITY = AGREE
VARIANT = SEAICE
ADJUST_HEIGHT_OF_METEO_VALUES = FALSE
ADJUST_HEIGHT_OF_WIND_VALUE = FALSE
SNOW_EROSION = NONE
WIND_SCALING_FACTOR = 1.0
NUMBER_SLOPES = 1
PERP_TO_SLOPE = FALSE
ALLOW_ADAPTIVE_TIMESTEPPING = TRUE
FORCE_RH_WATER = TRUE
THRESH_RH = 0.5
THRESH_DTEMP_AIR_SNOW = 3.0
METAMORPHISM_MODEL = DEFAULT
NEW_SNOW_GRAIN_SIZE = 0.3
STRENGTH_MODEL = DEFAULT
VISCOSITY_MODEL = DEFAULT
SALTATION_MODEL = SORENSEN
ALBEDO_AGING = TRUE
SW_ABSORPTION_SCHEME = MULTI_BAND
HARDNESS_PARAMETERIZATION = MONTI
DETECT_GRASS = FALSE
PLASTIC = FALSE
JAM = FALSE
WATER_LAYER = FALSE
HEIGHT_NEW_ELEM = 0.02
MINIMUM_L_ELEMENT = 0.0025
COMBINE_ELEMENTS = TRUE
ADVECTIVE_HEAT = FALSE
WATERTRANSPORTMODEL_SNOW = RICHARDSEQUATION
WATERTRANSPORTMODEL_SOIL = RICHARDSEQUATION
LB_COND_WATERFLUX = SEAICE

[SNOWPACKSEAICE]
SALINITYPROFILE = NONE
SALINITYTRANSPORT_SOLVER = IMPLICIT
BUOYANCYMODEL = STANDARD
THERMALMODEL = ASSUR1958
CHECK_INITIAL_CONDITIONS = FALSE ; the .sno brine fractions are already consistent with ASSUR1958;
                                 ; TRUE (hydrostatic re-initialisation) makes the brine solver fail

[FILTERS]
TA::filter1 = min_max
TA::arg1::min = 200
TA::arg1::max = 320
RH::filter1 = min_max
RH::arg1::soft = true
RH::arg1::min = 0.05
RH::arg1::max = 1.0
ISWR::filter1 = min_max
ISWR::arg1::soft = true
ISWR::arg1::min = 0
ISWR::arg1::max = 1500
ILWR::filter1 = min_max
ILWR::arg1::soft = true
ILWR::arg1::min = 100
ILWR::arg1::max = 500
VW::filter1 = min_max
VW::arg1::soft = true
VW::arg1::min = 0.0
VW::arg1::max = 50.0
PSUM::filter1 = min
PSUM::arg1::soft = true
PSUM::arg1::min = 0.0

[INTERPOLATIONS1D]
MAX_GAP_SIZE = 86400
PSUM::resample1 = accumulate     ; period must equal CALCULATION_STEP_LENGTH * 60
PSUM::arg1::period = 900
PSUM_PH::resample1 = nearest
PSUM_PH::arg1::extrapolate = true
DW::resample1 = nearest
DW::arg1::extrapolate = true
GEO_HEAT::resample1 = nearest    ; daily means are already held constant over each day
"""

RUN_TEMPLATE = """\
#!/bin/bash
# Run the SNOWPACK columns listed in columns.csv (or only those listed in LIST, one sno id per line).
# usage: ./run_all.sh END_DATE [NPROC] [LIST]     e.g. ./run_all.sh 1970-12-31T21:00 8
# Failed columns are written to failed.txt; regenerate them with e.g.
#   python prepare_snowpack_inputs.py ... --out-dir <this dir> --cells-from failed.txt --max-brine 0.1
#   ./run_all.sh END_DATE NPROC failed.txt
set -u
END=${{1:?give an end date, e.g. 1970-12-31T21:00}}
NPROC=${{2:-4}}
LIST=${{3:-}}
DIR="$(cd "$(dirname "$0")" && pwd)"
SNOWPACK="${{SNOWPACK:-{snowpack}}}"
export DYLD_LIBRARY_PATH="{libs}${{DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}}"   # macOS
export LD_LIBRARY_PATH="{libs}${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}"         # Linux
mkdir -p "$DIR/output" "$DIR/logs"
export DIR END SNOWPACK
# preflight: stop here if the executable is missing, built for another OS, or misses libraries
"$SNOWPACK" -h > "$DIR/logs/preflight.log" 2>&1
if [ $? -ge 126 ] || [ ! -x "$SNOWPACK" ]; then
  echo "Cannot run SNOWPACK at '$SNOWPACK':"; cat "$DIR/logs/preflight.log"
  echo "Set the right executable with:  SNOWPACK=/path/to/snowpack $0 $*"
  echo "(and add its library directories to LD_LIBRARY_PATH if it reports missing .so files)"
  exit 1
fi
if [ -n "$LIST" ]; then
  COLS=$(tail -n +2 "$DIR/columns.csv" | grep -F -f <(sed 's/$/,/' "$LIST"))
  LIST_ABS="$(cd "$(dirname "$LIST")" && pwd)/$(basename "$LIST")"
  RESULT="$DIR/failed.txt"; [ "$LIST_ABS" = "$RESULT" ] && RESULT="$DIR/failed_again.txt"
else
  COLS=$(tail -n +2 "$DIR/columns.csv"); RESULT="$DIR/failed.txt"
fi
echo "$COLS" | cut -d, -f1-4 | tr , ' ' | \\
  xargs -P "$NPROC" -n 4 sh -c 'SNO=$0 CELL=$1 EXP=$2 HEMI=$3 "$SNOWPACK" -c "$DIR/io.ini" -e "$END" \\
      > "$DIR/logs/$0.log" 2>&1 \\
      && ! grep -q "No valid data" "$DIR/logs/$0.log" && [ -s "$DIR/output/$1_$2.smet" ] \\
      && echo "done   $0" || echo "FAILED $0"' 2>/dev/null | tee "$DIR/logs/run_status.txt"
# (SNOWPACK exits with status 0 when it stops on missing forcing, hence the log/output checks)
grep '^FAILED' "$DIR/logs/run_status.txt" | awk '{{print $2}}' > "$RESULT"
echo "$(grep -c '^done' "$DIR/logs/run_status.txt") done, $(wc -l < "$RESULT" | tr -d ' ') failed (listed in $RESULT)"
"""


def find_snowpack(path):
    """Resolve the SNOWPACK executable for this machine (macOS and Linux builds differ)."""
    if path and os.path.isdir(path):                      # accept a build/install folder too
        cands = [os.path.join(path, "snowpack"), os.path.join(path, "bin", "snowpack"),
                 os.path.join(path, "install", "bin", "snowpack")]
    elif path:
        cands = [path]
    else:
        cands = [shutil.which("snowpack") or "",
                 os.path.join(ROOT, "MacOS/snowpack") if sys.platform == "darwin" else "",
                 os.path.join(ROOT, "snowpack/bin/snowpack"), os.path.join(ROOT, "install/bin/snowpack")]
    for c in cands:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return os.path.abspath(c)
    print(f"warning: no SNOWPACK executable found (tried: {', '.join(c for c in cands if c)}); "
          "pass --snowpack or set $SNOWPACK when calling run_all.sh")
    return os.path.abspath(cands[0] or "snowpack")


# ============================================================================
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=sorted(MODELS))
    p.add_argument("--years", required=True, type=int, nargs="+", help="forcing years (consecutive)")
    p.add_argument("--restart", help="default: the 'restart' path in MODELS for the first year")
    p.add_argument("--start", help="override ProfileDate, e.g. 1970-01-01T00")
    p.add_argument("--atm-dir", help="default: Data/Atm/<model>")
    p.add_argument("--out-dir", help="default: runs/<model>")
    p.add_argument("--itd", choices=["mean", "categories"], default="mean")
    p.add_argument("--n-ice-layers", type=int, default=10)
    p.add_argument("--min-conc", type=float, default=0.15, help="min restart ice concentration")
    p.add_argument("--min-thick", type=float, default=0.10, help="min ice thickness per ice area [m]")
    p.add_argument("--hemisphere", choices=["N", "S", "both"], default="both")
    p.add_argument("--cells", nargs="+", metavar="J,I", help="only these cells (original grid indices)")
    p.add_argument("--cells-from", metavar="FILE",
                   help="only the cells named in FILE (e.g. failed.txt from run_all.sh); "
                        "with --cells/--cells-from, columns.csv in --out-dir is updated, not replaced")
    p.add_argument("--max-brine", type=float, default=0.25,
                   help="cap on initial brine volume fraction; warmer layers are cooled to meet it. "
                        "Thick, near-melting (summer) ice can stall SNOWPACK's brine solver at 0.25; "
                        "0.1 works but removes latent heat (cools the ice)")
    p.add_argument("--max-cells", type=int, help="evenly subsample to at most this many cells")
    p.add_argument("--bheat", choices=["thermo", "direct"], default="thermo",
                   help="thermo: siflsensbot_cellmean/siconc_thermo; direct: siflsensbot")
    p.add_argument("--bheat-min-sic", type=float, default=0.15,
                   help="heat flux set to nodata where the (thermo) concentration is below this")
    p.add_argument("--geo-heat-fallback", type=float, default=2.0, help="GEO_HEAT in io.ini [W m-2]")
    p.add_argument("--snowpack", help="SNOWPACK executable (default: 'snowpack' on PATH, else the "
                                      "build in this directory); run_all.sh also honours $SNOWPACK")
    p.add_argument("--continue-from", metavar="RUN_DIR",
                   help="start from the final state (.sno) of a finished SNOWPACK run instead of the "
                        "restart file, e.g. --years 1971 --continue-from runs/eORCA1 "
                        "(default --out-dir: runs/eORCA1_1971)")
    p.add_argument("--ice-file", help="override the daily ice output path pattern (may contain {year})")
    a = p.parse_args()

    years = sorted(a.years)
    if years != list(range(years[0], years[-1] + 1)):
        sys.exit("--years must be consecutive")
    cfg = dict(MODELS[a.model])
    if a.ice_file:
        cfg["ice"] = a.ice_file
    atm_dir = a.atm_dir or os.path.join(ROOT, f"Data/Atm/{a.model}")
    if a.continue_from and not a.out_dir:
        a.out_dir = re.sub(r"_\d{4}$", "", os.path.abspath(a.continue_from).rstrip("/")) + f"_{years[0]}"
    out_dir = os.path.abspath(a.out_dir or os.path.join(ROOT, "runs", a.model))
    if a.continue_from and os.path.abspath(a.continue_from) == out_dir:
        sys.exit("--out-dir must differ from --continue-from (the previous run's files are inputs)")
    inp = os.path.join(out_dir, "input")
    os.makedirs(inp, exist_ok=True)
    os.makedirs(os.path.join(out_dir, "output"), exist_ok=True)
    t0 = _time.time()

    # --- grid + restart -----------------------------------------------------
    with xr.open_dataset(cfg["grid"]) as g:
        lon2d = np.squeeze(g[cfg["lon"]].values).astype(float)
        lat2d = np.squeeze(g[cfg["lat"]].values).astype(float)
    lon2d = np.mod(lon2d + 180.0, 360.0) - 180.0
    cell_list = list(a.cells or [])
    if a.cells_from:
        for line in open(a.cells_from):
            m = re.search(r"_j(\d+)_i(\d+)", line)
            if m:
                cell_list.append(f"{int(m.group(1))},{int(m.group(2))}")

    if a.continue_from:
        prev, pdate, jj, ii = load_previous_run(a.continue_from, a.model, cell_list, a.hemisphere)
        skipped = prev.pop("__skipped__")
        if skipped:
            with open(os.path.join(out_dir, "not_continued.txt"), "w") as fh:
                fh.write("\n".join(skipped) + "\n")
        pdate_str = pdate.strftime("%Y-%m-%dT%H:%M")
        print(f"{a.model}: continuing {sum(map(len, prev.values()))} columns ({jj.size} cells) from "
              f"{os.path.abspath(a.continue_from)}, ProfileDate {pdate_str}")
    else:
        prev = None
        restart = a.restart or model_file(cfg, "restart", years[0])
        jj, ii, pdate, st = select_from_restart(a, cfg, restart, lat2d, years, cell_list)
        pdate_str = pdate.strftime("%Y-%m-%dT%H:%M")
        print(f"{a.model}: {jj.size} cells, ProfileDate {pdate_str}, restart {os.path.basename(restart)}")
    if pdate.year not in (years[0], years[0] - 1):
        print(f"warning: ProfileDate {pdate_str} does not match the first forcing year {years[0]}")

    # --- forcing --------------------------------------------------------------
    stamps, f = build_forcing(atm_dir, a.model, cfg, years, jj, ii, a)
    # pad two rows 6 h and 3 h before the start (copies of the first row, PSUM = 0): MeteoIO's
    # PSUM accumulation needs data before the first SNOWPACK step, including for a continued
    # run that starts at the previous year's last time stamp (= the first padding row)
    pads = [stamps[0] - datetime.timedelta(seconds=k * DT_JRA) for k in (2, 1)]
    if not (pads[1] <= pdate < stamps[-1]):
        sys.exit(f"ProfileDate {pdate_str} is outside the forcing period {pads[1]} - {stamps[-1]}")
    ok = np.isfinite(f["TA"]).all(axis=0)
    if not ok.all():
        print(f"warning: {int((~ok).sum())} cells have missing JRA55-do data and are skipped")
    gh_missing = np.isnan(f["GEO_HEAT"]).mean(axis=0)
    tstr = [t.strftime("%Y-%m-%dT%H:%M") for t in pads + list(stamps)]
    for k in f:
        f[k] = np.concatenate([f[k][:1], f[k][:1], f[k]])
    f["PSUM"][:2] = 0.0

    # --- write ------------------------------------------------------------------
    print("writing .smet / .sno ...", flush=True)
    rows, n_clamp, n_written = [], 0, 0
    for n in range(jj.size):
        if not ok[n]:
            continue
        j, i = int(jj[n]), int(ii[n])
        cell = f"{a.model}_j{j:03d}_i{i:03d}"
        lat, lon = float(lat2d[j, i]), float(lon2d[j, i])
        cols = np.stack([f[k][:, n] for k in SMET_FIELDS], axis=1).astype(np.float64)
        write_smet(os.path.join(inp, cell + ".smet"), cell, lat, lon, tstr, cols)
        if prev is not None:
            for r in prev[cell]:
                shutil.copyfile(r["final_sno"], os.path.join(inp, r["sno"] + ".sno"))
                rows.append([r["sno"], cell, r["exp"], r["hemi"], j, i, f"{lat:.4f}", f"{lon:.4f}",
                             r["conc"], r["h_ice_end"], r["h_snow_end"], r["T_surf_end"],
                             f"{gh_missing[n]:.3f}", r.get("max_brine", ""), 0])
            n_written += 1
            continue
        for suffix, area, hi, hs, s_k, t_k, ts, tsu in column_states(st, a.model, j, i, a.itd, a.min_thick):
            layers, nc = build_layers(hi, hs, s_k, t_k, ts, tsu, st["rho_i"], st["rho_s"],
                                      a.n_ice_layers, a.max_brine)
            n_clamp += nc
            sno = cell + suffix
            write_sno(os.path.join(inp, sno + ".sno"), cell, lat, lon, pdate_str, layers)
            rows.append([sno, cell, suffix.lstrip("_") or "mean", "N" if lat > 0 else "S", j, i,
                         f"{lat:.4f}", f"{lon:.4f}", f"{area:.4f}", f"{hi:.4f}", f"{hs:.4f}",
                         f"{tsu:.2f}", f"{gh_missing[n]:.3f}", a.max_brine, nc])
        n_written += 1
        if n_written % 500 == 0:
            print(f"  {n_written} cells ({_time.time() - t0:.0f} s)", flush=True)
    finish(a, out_dir, inp, rows, cell_list, n_written, n_clamp, gh_missing, ok, stamps, t0)


def select_from_restart(a, cfg, restart, lat2d, years, cell_list):
    """Cells with ice in the restart (plus sanity checks) -> (jj, ii, ProfileDate)."""
    st = RESTART_READERS[a.model].read(restart)
    pdate = restart_date(restart, a.start, None if a.restart else cftime.DatetimeGregorian(years[0], 1, 1))
    A = st["a"].sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        hbar = np.where(A > 0, st["hi_per_area"].sum(axis=0) / A, 0.0)
    with xr.open_dataset(model_file(cfg, "ice", years[0])) as d:
        ocean = np.isfinite(d["siconc"].isel({d["siconc"].dims[0]: 0}).values)
    # sanity: ocean cell (per the ice output) with physical restart values
    sel = ocean & (A >= a.min_conc) & (A <= 1.01) & (hbar >= a.min_thick) & (hbar <= 20.0)
    n_bad = int((~ocean & (A >= a.min_conc)).sum() + (ocean & ((A > 1.01) | (hbar > 20.0))).sum())
    if n_bad:
        print(f"note: {n_bad} cells with unphysical restart values or outside the ocean mask skipped")
    if a.hemisphere != "both":
        sel &= (lat2d > 0) if a.hemisphere == "N" else (lat2d < 0)
    if cell_list:
        want = np.zeros_like(sel)
        for c in cell_list:
            j, i = map(int, c.split(","))
            want[j, i] = True
        if np.any(want & ~sel):
            print("warning: some requested cells have no ice in the restart and are skipped")
        sel &= want
    jj, ii = np.nonzero(sel)
    if a.max_cells and jj.size > a.max_cells:
        k = np.unique(np.linspace(0, jj.size - 1, a.max_cells).round().astype(int))
        jj, ii = jj[k], ii[k]
    if jj.size == 0:
        sys.exit("no cells selected")
    return jj, ii, pdate, st


def smet_last(path, names):
    """Last data row of a SNOWPACK output .smet as {field: value} (SI units), or {}."""
    if not os.path.exists(path):
        return {}
    fields, mult, off, last = None, None, None, None
    with open(path) as fh:
        for line in fh:
            if line.startswith("fields"):
                fields = line.split("=", 1)[1].split()
            elif line.startswith("units_multiplier"):
                mult = list(map(float, line.split("=", 1)[1].split()))
            elif line.startswith("units_offset"):
                off = list(map(float, line.split("=", 1)[1].split()))
            elif line.strip() and line[0].isdigit():
                last = line
    if not fields or not last:
        return {}
    vals = last.split()
    out = {}
    for n in names:
        if n in fields:
            k = fields.index(n)
            out[n] = float(vals[k]) * (mult[k] if mult else 1.0) + (off[k] if off else 0.0)
    return out


def load_previous_run(run_dir, model, cell_list, hemisphere):
    """Final .sno of each column of a finished run -> ({cell: [row, ...]}, ProfileDate, jj, ii).
    Columns whose run failed (no final .sno, or one that stops early) are skipped."""
    run_dir = os.path.abspath(run_dir)
    with open(os.path.join(run_dir, "columns.csv")) as fh:
        rows = list(csv.DictReader(fh))
    if cell_list:
        want = {tuple(map(int, c.split(","))) for c in cell_list}
        rows = [r for r in rows if (int(r["j"]), int(r["i"])) in want]
    if hemisphere != "both":
        rows = [r for r in rows if r["hemi"] == hemisphere]
    if rows and not rows[0]["cell"].startswith(model + "_"):
        sys.exit(f"{run_dir} holds {rows[0]['cell'].split('_j')[0]} columns, not {model}")
    dates = {}
    for r in rows:
        r["final_sno"] = os.path.join(run_dir, "output", f"{r['cell']}_{r['exp']}.sno")
        if os.path.exists(r["final_sno"]):
            with open(r["final_sno"]) as fh:
                for line in fh:
                    if line.startswith("ProfileDate"):
                        dates[r["sno"]] = line.split("=", 1)[1].strip()[:16]
                        break
    if not dates:
        sys.exit(f"no final .sno files in {run_dir}/output - did that run finish?")
    end = max(set(dates.values()), key=list(dates.values()).count)      # the common end date
    keep = [r for r in rows if dates.get(r["sno"]) == end]
    skipped = sorted(r["sno"] for r in rows if dates.get(r["sno"]) != end)
    if skipped:
        print(f"note: {len(skipped)} columns did not reach {end} in {run_dir} and are not continued "
              f"(listed in not_continued.txt)")
    prev = {}
    for r in keep:
        last = smet_last(os.path.join(run_dir, "output", f"{r['cell']}_{r['exp']}.smet"),
                         ["Ice_thickness", "Snow_thickness", "TSS_mod"])
        r["h_ice_end"] = f"{last.get('Ice_thickness', np.nan):.4f}"
        r["h_snow_end"] = f"{last.get('Snow_thickness', np.nan):.4f}"
        r["T_surf_end"] = f"{last.get('TSS_mod', np.nan) - 273.15:.2f}"
        prev.setdefault(r["cell"], []).append(r)
    cells = sorted({(int(r["j"]), int(r["i"])) for r in keep})
    jj = np.array([c[0] for c in cells], dtype=int)
    ii = np.array([c[1] for c in cells], dtype=int)
    y, mo, d, h, mi = map(int, re.split(r"[-T:]", end)[:5])
    prev["__skipped__"] = skipped
    return prev, cftime.DatetimeGregorian(y, mo, d, h, mi), jj, ii


def finish(a, out_dir, inp, rows, cell_list, n_written, n_clamp, gh_missing, ok, stamps, t0):
    """columns.csv, io.ini, run_all.sh and a summary."""
    header = ["sno", "cell", "exp", "hemi", "j", "i", "lat", "lon", "conc", "h_ice", "h_snow",
              "T_surf_C", "geo_heat_missing_frac", "max_brine", "n_layers_cooled"]
    csv_path = os.path.join(out_dir, "columns.csv")
    if cell_list and os.path.exists(csv_path):          # update the regenerated rows only
        with open(csv_path) as fh:
            old = {r[0]: r for r in list(csv.reader(fh))[1:]}
        old.update({str(r[0]): r for r in rows})
        rows = sorted(old.values(), key=lambda r: str(r[0]))
    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)

    # --- ini + run script -------------------------------------------------------------
    with open(os.path.join(out_dir, "io.ini"), "w") as fh:
        fh.write(INI_TEMPLATE.format(inp=inp, outp=os.path.join(out_dir, "output"),
                                     geo_heat=a.geo_heat_fallback))
    snowpack = find_snowpack(a.snowpack)
    bindir = os.path.dirname(snowpack)
    libs = ":".join([bindir, os.path.join(os.path.dirname(bindir), "lib"),
                     os.path.join(ROOT, "meteoio/lib"), os.path.join(ROOT, "snowpack/lib")])
    run = os.path.join(out_dir, "run_all.sh")
    with open(run, "w") as fh:
        fh.write(RUN_TEMPLATE.format(snowpack=snowpack, libs=libs))
    os.chmod(run, 0o755)

    print(f"\n{n_written} forcing files written; columns.csv lists {len(rows)} columns -> {out_dir}")
    print(f"ice layers cooled to keep initial brine fraction <= {a.max_brine}: {n_clamp}")
    print(f"GEO_HEAT nodata (fallback {a.geo_heat_fallback} W m-2 used): "
          f"median {np.median(gh_missing[ok]) * 100:.0f}% of time steps per cell")
    print(f"run with: {run} {stamps[-1].strftime('%Y-%m-%dT%H:%M')} <nproc>   ({_time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()