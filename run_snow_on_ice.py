#!/usr/bin/env python
"""
SNOWPACK as a snow model on host-model sea ice (no SNOWPACK sea-ice module).

Each column is a standard SNOWPACK snow pack on top of an ice "slab": soil layers made of
95 % ice (in the pores of a 2 % matrix) with the host model's ice thickness, whose base is
held at the sea-water freezing temperature. SNOWPACK computes the heat conduction through
ice and snow and evolves the snow (settling, metamorphism, melt, density, conductivity).
The host model decides where and when there is ice, and how thick it is:

  * the run is cut into segments of --update-days days; at the start of every segment the
    slab is rebuilt with the host's daily sithick, keeping SNOWPACK's snow layers as they are
    (the slab temperature profile is carried over, rescaled to the new thickness);
  * when the host concentration drops below --min-conc the column ends (its snow is
    discarded); when the host refreezes it starts again from the host state (slab of
    sithick, snow of sisnthick unless --init-snow none);
  * if a segment fails, the column restarts from the host state at the next segment;
  * with --transport, the host's monthly-mean snow transport is added or removed at each restart
    by scaling all snow layers (see transport_snow).

Ice-base temperature (in this order): the daily host field 'sitempbot' if the ice files contain
it (K or degC); else the freezing point of the daily sea-surface salinity, computed as the host
does it (eORCA1: TEOS-10 from 'sss_abs' in the MODELS 'ocn' file; OM4: -0.054 * 'SSS' from the
'ice' file); else -1.8 degC.

Outputs (compatible with collect_snowpack_outputs.py):
  <out_dir>/output/<cell>_snow.smet|.pro   SNOWPACK output joined over all segments
                                           (no rows while the host has no ice)
  <out_dir>/output/<cell>_final.sno        state at the end of the period (for --continue-from)
  <out_dir>/columns.csv, logs/run_status.txt, logs/column_stats.csv, logs/<cell>.log

Example
  python run_snow_on_ice.py --model eORCA1 --years 1970 --update-days 7 --workers 120
  python run_snow_on_ice.py --model eORCA1 --years 1971 --continue-from runs/eORCA1_snow --workers 120
  python collect_snowpack_outputs.py runs/eORCA1_snow --out snow_eORCA1_1970.nc \\
      --vars snow_thickness ice_thickness snow_density snow_conductivity HS_mod TSS_mod
"""

import argparse
import csv
import datetime as dt
import math
import os
import re
import shutil
import subprocess
import sys
import time as _time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import xarray as xr

from regrid_jra55do import MODELS, ROOT, model_file
from prepare_snowpack_inputs import DT_JRA, NODATA, CFTIME_KW, build_forcing, find_snowpack

T_FREEZE_DEFAULT = -1.8            # degC, ice-base temperature when there is no sitempbot
RHO_ICE, K_ICE, K_SNOW = 917.0, 2.1, 0.3
SLAB_ICE, SLAB_AIR, SLAB_SOIL = 0.95, 0.03, 0.02   # slab volume fractions (ice in a soil matrix)
SLAB_DZ, SLAB_MIN_LAYERS, SLAB_MAX_LAYERS = 0.10, 3, 20
ELEM_DZ = 0.02                     # finite-element thickness in fresh snow layers [m]
# ... and in the ice slab [(depth limit below the ice surface m, element dz m)]. Coarser slab
# elements (10 cm, or graded 2/5/10 cm) changed the snow results (interface T by up to 1-2 degC)
# for little speed-up, so the slab stays at 2 cm; its .pro output is compacted instead
# (compact_profile).
SLAB_ELEM_DZ = [(1e9, 0.02)]
PRO_KEEP_TOP_SLAB = 1              # slab elements kept as they are in the .pro (the rest is merged)


def slab_elem_dz(depth):
    return next(dz for lim, dz in SLAB_ELEM_DZ if depth < lim)
SNOW_RHO, SNOW_LAYER_DZ, MIN_SNOW = 330.0, 0.05, 0.005
HELD_MAX = 3.0                     # kg m-2: most snowfall SNOWPACK can hold back (2 cm x ~150 kg m-3)
OVERHEAT_C = 0.5                   # surface warmer than this = slab has run out of ice to melt
# The slab's soil matrix is given a tiny density: SNOWPACK adds a "wind pumping" conductivity to
# soil (hard-coded SnLaws::wind_pump_soil) proportional to the matrix density, which made the top
# of bare slabs conduct up to ~100 W m-1 K-1. Its heat capacity is scaled to keep rho*c.
RHO_SLAB_MATRIX, C_ICE = 1.0, 2100.0
RCND_I = 2.034396                  # NEMO phycst rcnd_i [W m-1 K-1]
K_MIN_SI3 = 0.10                   # SI3 zkimin
DEFAULT_K_MODEL = {"eORCA1": "si3_p07", "OM4": "sis2"}

# Surface albedo. NEMO_SI3 needs SNOWPACK patched with nemoSI3Albedo() (snowpackCore/Snowpack.cc):
# SI3 ice_alb without ponds, with the eORCA1 namalb values (namelist_ice_cfg over _ref) and the
# fixed cloud fraction over ice (sbc_phy pp_cldf); nn_snwfra = 2 is built in.
DEFAULT_ALBEDO = {"eORCA1": "NEMO_SI3", "OM4": "LEHNING_2"}
SI3_ALBEDO = dict(SI3_ALB_SDRY=0.87, SI3_ALB_SMLT=0.65, SI3_ALB_IDRY=0.70, SI3_ALB_IMLT=0.50,
                  SI3_ALB_HPIV=1.0, SI3_CLOUD_FRA=0.81)
SI3_PATCH_MARKER = b"SI3_ALB_SDRY"     # string only present in a patched libsnowpack


def albedo_ini(albedo):
    """INI lines for the albedo keys of [SNOWPACKADVANCED]."""
    if albedo != "NEMO_SI3":
        return ""
    return "".join(f"{k} = {v}\n" for k, v in SI3_ALBEDO.items())


def snowpack_has_si3(snowpack, libdirs):
    """True if the SNOWPACK executable or a libsnowpack next to it contains the NEMO_SI3 patch."""
    cands = [snowpack] + [os.path.join(d, f) for d in libdirs if os.path.isdir(d)
                          for f in os.listdir(d) if f.startswith("libsnowpack")]
    for c in cands:
        try:
            with open(c, "rb") as fh:
                if SI3_PATCH_MARKER in fh.read():
                    return True
        except OSError:
            pass
    return False


# Ice-base temperature from sea-surface salinity, as each host model computes it
#   eORCA1 (SI3): t_bo = eos_fzp(sss_m), TEOS-10 with absolute salinity (ln_teos10 = .true.)
#   OM4 (SIS2):   T_fr_ocn = T_Freeze(s_surf) = DTFREEZE_DS * S, linear (default -0.054)
TF_FORMULA = {"eORCA1": "teos10", "OM4": "linear"}
SSS_FILE_KEY = {"eORCA1": "ocn", "OM4": "ice"}           # MODELS entry holding the salinity
SSS_NAMES = {"teos10": (["sss_abs", "sos_abs"], ["sos", "sss", "SSS"]),   # (preferred, fallback)
             "linear": (["SSS", "sos", "sss"], [])}


def freezing_point(sss, formula, dtf_ds=-0.054):
    """Sea-water freezing temperature [degC] at the surface from salinity [g/kg or psu]."""
    s = np.asarray(sss, dtype=np.float64)
    if formula == "linear":
        return dtf_ds * s
    zs = np.sqrt(np.abs(s) / 35.16504)                  # NEMO eosbn2.F90 eos_fzp, TEOS-10 branch
    p = ((((1.46873e-03 * zs - 9.64972e-03) * zs + 2.28348e-02) * zs - 3.12775e-02) * zs
         + 2.07679e-02) * zs - 5.87701e-02
    return p * s


def read_sss(cfg, model, years, dates, path_override=None):
    """Daily sea-surface salinity on the host grid for `dates` -> (array or None, description)."""
    formula = TF_FORMULA[model]
    key = SSS_FILE_KEY[model]
    if not path_override and key not in cfg:
        return None, f"no '{key}' file in MODELS"
    pref, fallback = SSS_NAMES[formula]
    by_date, name = {}, None
    for y in years:
        path = path_override.format(year=y) if path_override else model_file(cfg, key, y)
        if not os.path.exists(path):
            return None, f"{path} not found"
        with xr.open_dataset(path, **CFTIME_KW) as d:
            name = next((v for v in pref + fallback if v in d), None)
            if name is None:
                return None, f"none of {pref + fallback} in {path}"
            v = d[name]
            tname = v.dims[0]
            times = d[tname].values
            vals = np.squeeze(v.values).astype(np.float32)
            if vals.ndim == 2:
                vals = vals[None]
            for n, t in enumerate(times):
                by_date[(t.year, t.month, t.day)] = vals[n]
    shape = next(iter(by_date.values())).shape
    sss = np.stack([by_date.get(dd, np.full(shape, np.nan, np.float32)) for dd in dates])
    sss = np.where((sss > 0) & (sss < 50), sss, np.nan)  # land / fill values
    n_missing = sum(dd not in by_date for dd in dates)
    desc = f"{name} with the {'TEOS-10' if formula == 'teos10' else 'SIS2 linear'} freezing point"
    if formula == "teos10" and name in fallback:
        desc += " (practical salinity used as absolute: error < 0.01 degC)"
    if n_missing:
        desc += f"; {n_missing} days without salinity use {T_FREEZE_DEFAULT} degC"
    return sss, desc


# Flooding (snow-ice formation), as the hosts do it: snow that pushes the ice surface below the
# waterline is converted to snow-ice. The host's next-day sithick already contains that snow-ice,
# so here the flooded snow is only removed from the bottom of SNOWPACK's snow pack.
#   (rho_ice, rho_water) of each host: SI3 rhoi / rho0, SIS2 Rho_ice / Rho_ocean
HOST_DENSITIES = {"eORCA1": (917.0, 1026.0), "OM4": (905.0, 1030.0)}
RHO_W_SNP = 1000.0


def flood_snow(snow_rows, fields, hi, rho_i, rho_w):
    """Remove snow mass above what ice of thickness hi can carry with its surface at the waterline,
    (rho_w - rho_i) * hi [kg m-2], from the bottom snow layers. snow_rows: SNOWPACK .sno rows
    (strings, bottom -> top). Returns (new rows, removed mass kg m-2)."""
    iL, iI, iW = fields.index("Layer_Thick"), fields.index("Vol_Frac_I"), fields.index("Vol_Frac_W")
    rows = [r.split() for r in snow_rows]
    mass = [float(r[iL]) * (RHO_ICE * float(r[iI]) + RHO_W_SNP * float(r[iW])) for r in rows]
    excess = sum(mass) - (rho_w - rho_i) * hi
    if excess <= 1e-6:
        return snow_rows, 0.0
    removed = 0.0
    while rows and excess > 1e-9:
        m = mass[0]
        if m <= excess or float(rows[0][iL]) * (1 - excess / m) < 0.0025:   # whole layer floods
            removed += m
            excess -= m
            rows.pop(0)
            mass.pop(0)
        else:                                          # part of the layer: thin it
            rows[0][iL] = f"{float(rows[0][iL]) * (1 - excess / m):.6f}"
            removed += excess
            excess = 0.0
    return [" ".join(r) for r in rows], removed


# Host snow transport (--transport): names of the monthly-mean fields, per model:
# (snow mass tendency from dynamics [kg m-2 s-1], concentration tendencies from dynamics and
#  thermodynamics [s-1], cell-mean snow mass [kg m-2], concentration). Positive tendencies are gains.
# SI3 dmsdyn includes the snow lost by ridging; XPRTs is the SIS2 transport convergence. The third
# field gives the new-ice area: SI3 afxthd is the net of growth and melt, SIS2 LSRCc is the growth
# only (split from melt at each slow step, so more exact than a monthly max(afxthd, 0)).
TRANSPORT_VARS = {"eORCA1": ("dmsdyn", "afxdyn", "afxthd", "sisnmass", "siconc"),
                  "OM4": ("XPRTs", "XPRTc", "LSRCc", "sisnmass", "siconc")}
TRANSPORT_MIN_LAYER = 0.0025       # m: thinner scaled layers are dropped (as in flood_snow)
TRANSPORT_F_MAX = 2.0              # largest scaling of a pack in one restart (the rest is carried over)
TRANSPORT_MIN_MASS = 1.0           # kg m-2: gains onto less snow than this become new layers, not scaling


def read_transport(cfg, model, years, dates, min_conc, shape):
    """Host snow transport per unit ice area, from monthly means: ds/dt = (T_m - s (T_a + N)) / a, with
    s = m / a; zero where a < min_conc. N = max(third field, 0) is the new ice in leads, which dilutes
    the snow and balances ridging's area loss; lateral melt (negative) is left out because it removes
    its snow too. Returns ([month, j, i] kg m-2 s-1, month index of each day)."""
    tm, ta, th, ms, ac = TRANSPORT_VARS[model]
    rates, months = [], {}
    for y in years:
        path = model_file(cfg, "transport", y)
        if not os.path.exists(path):
            sys.exit(f"--transport: missing {path} (set the path with --transport-file)")
        with xr.open_dataset(path, **CFTIME_KW) as d:
            miss = [v for v in (tm, ta, th, ms, ac) if v not in d]
            if miss:
                sys.exit(f"--transport: {path} has no {', '.join(miss)}")
            tdim = d[ac].dims[0]
            tname = "time_counter" if "time_counter" in d.coords else tdim
            for t in d[tname].values:
                months[(t.year, t.month)] = len(months)
            T_m, T_a, T_h, m, a = (np.nan_to_num(d[v].values.astype(np.float64), nan=0.0)
                                   for v in (tm, ta, th, ms, ac))
        if a.shape[1:] != tuple(shape):
            sys.exit(f"--transport: {path} is on a {a.shape[1:]} grid, the daily ice files on {tuple(shape)}")
        ok = a >= min_conc
        safe = np.where(ok, a, 1.0)
        rates.append(np.where(ok, (T_m - m / safe * (T_a + np.maximum(T_h, 0.0))) / safe, 0.0))
    if sum(len(r) for r in rates) != len(months):
        sys.exit("--transport: the monthly files have more than one time per calendar month")
    try:
        month_of = np.array([months[(d[0], d[1])] for d in dates])
    except KeyError as e:
        sys.exit(f"--transport: no monthly mean for {e.args[0]}")
    return np.concatenate(rates), month_of


def transport_snow(snow_rows, fields, dm, t_bottom, t_surf, date):
    """Add dm [kg m-2 per unit ice area] of transported snow to a .sno snow pack (rows: bottom -> top).
    The whole column moves with the ice, so all layers are scaled, which keeps their density and
    grain properties. A gain onto (nearly) bare ice is added as new layers of snow_layers().
    Returns (new rows, applied mass change, mass before)."""
    iL, iI, iW = fields.index("Layer_Thick"), fields.index("Vol_Frac_I"), fields.index("Vol_Frac_W")
    rows = [r.split() for r in snow_rows]
    masses = [float(r[iL]) * (RHO_ICE * float(r[iI]) + RHO_W_SNP * float(r[iW])) for r in rows]
    before = sum(masses)
    if dm > 0 and before < TRANSPORT_MIN_MASS:
        new = snow_layers(dm / SNOW_RHO, t_bottom, t_surf, date)
        if not new:                                    # too little for a layer: carried over by the caller
            return snow_rows, 0.0, before
        added = sum(r["Layer_Thick"] * SNOW_RHO for r in new)
        return snow_rows + [fmt_row(r, fields) for r in new], added, before
    if before <= 0 or dm == 0:
        return snow_rows, 0.0, before
    f = min(max(1.0 + dm / before, 0.0), TRANSPORT_F_MAX)
    kept, after = [], 0.0
    for r, mass in zip(rows, masses):
        thick = float(r[iL]) * f
        if thick < TRANSPORT_MIN_LAYER:
            continue
        r[iL] = f"{thick:.6f}"
        kept.append(" ".join(r))
        after += mass * f
    return kept, after - before, before


# Snowfall blown into leads (NEMO SI3 ice_thd_snwblow): of the snowfall over a grid cell, the
# fraction 1 - (1 - A)^rn_snwblow lands on the ice (A = ice concentration); per unit ice area that
# is a factor (1 - (1 - A)^rn_snwblow) / A on the snowfall. SIS2 has no equivalent (exponent 1).
SNWBLOW_DEFAULT = {"eORCA1": 0.66, "OM4": 1.0}


def snow_on_ice_factor(conc, snwblow):
    """Per-ice-area snowfall factor (1 - (1 - A)^snwblow) / A; 1 where there is no ice."""
    a = np.clip(np.nan_to_num(np.asarray(conc, dtype=np.float64), nan=0.0), 0.0, 1.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        fac = (1.0 - (1.0 - a) ** snwblow) / a
    return np.where(a > 1e-6, np.minimum(fac, 1.0), 1.0)


def k_ice_snowpack(t_k):
    """SNOWPACK's pure-ice conductivity, SnLaws::conductivity_ice [W m-1 K-1]."""
    return 0.4685 + 488.19 / t_k


def host_k(model, t_c, sal, ki):
    """Host-model sea-ice conductivity at temperature t_c [degC] and bulk salinity sal [g/kg]."""
    if model == "sis2":                              # SIS2: constant ICE_CONDUCTIVITY
        return ki
    tt = min(-1e-10, t_c)
    if model == "si3_p07":                           # SI3 ln_cndi_P07 (Pringle et al. 2007)
        k = RCND_I + 0.09 * sal / tt - 0.011 * t_c
    elif model == "si3_u64":                         # SI3 ln_cndi_U64 (Untersteiner 1964)
        k = RCND_I + 0.117 * sal / tt
    else:
        raise ValueError(model)
    return max(k, K_MIN_SI3)

# VW_DRIFT (= VW) is the wind SNOWPACK's snow drift uses; without it SNOW_EROSION silently does nothing
FIELDS = ["TA", "RH", "VW", "VW_DRIFT", "DW", "ISWR", "ILWR", "PSUM", "PSUM_PH", "P", "TSG"]
FMT = " ".join(["%s", "%.2f", "%.3f", "%.2f", "%.2f", "%.0f", "%.1f", "%.1f", "%.4f", "%.3f", "%.0f", "%.2f"])
SNO_FIELDS = ("timestamp Layer_Thick T Vol_Frac_I Vol_Frac_W Vol_Frac_V Vol_Frac_S Rho_S Conduc_S "
              "HeatCapac_S rg rb dd sp mk mass_hoar ne CDot metamo").split()
OLD_DATE = "1900-01-01T00:00"      # deposition date of slab layers (must not be younger than snow)

INI = """\
; SNOWPACK snow on host sea ice, written by run_snow_on_ice.py
; per-column/segment values come from run_snow_on_ice.py via environment variables
[GENERAL]
BUFFER_SIZE = {buffer}               ; days of forcing read per launch (segment + margin)
BUFF_BEFORE = 1.5

[INPUT]
COORDSYS = UPS
COORDPARAM = ${{env:HEMI}}
TIME_ZONE = 0
METEO = SMET
METEOPATH = {inp}
METEOFILE1 = ${{env:CELL}}.smet
SNOW = SMET
SNOWPATH = {state}
SNOWFILE1 = ${{env:CELL}}

[OUTPUT]
COORDSYS = UPS
COORDPARAM = ${{env:HEMI}}
TIME_ZONE = 0
METEOPATH = {work}
SNOWPATH = {work}
EXPERIMENT = seg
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
SNP_SOIL = TRUE                  ; the "soil" is the ice slab
SOIL_FLUX = FALSE                ; Dirichlet base: TSG (ice-base temperature) from the forcing
FORCING = ATMOS

[SNOWPACKADVANCED]
ASSUME_RESPONSIBILITY = AGREE
VARIANT = DEFAULT
SOIL_THERMAL_CONDUCTIVITY = RAW  ; slab conductivity = matrix + ice fraction * k_ice(T)
ADJUST_HEIGHT_OF_METEO_VALUES = FALSE
ADJUST_HEIGHT_OF_WIND_VALUE = FALSE
SNOW_EROSION = {erosion}          ; NONE | REDEPOSIT (wind-packs drifted snow in place) | FREE (removes it)
ALBEDO_PARAMETERIZATION = {albedo}
{albedo_keys}WIND_SCALING_FACTOR = 1.0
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
WATERTRANSPORTMODEL_SNOW = BUCKET
WATERTRANSPORTMODEL_SOIL = BUCKET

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
TSG::resample1 = nearest         ; daily values held constant over each day
"""


# ============================================================================
# .sno handling
# ============================================================================
def slab_layers(hi, t_top, t_base, prev=None, k_target=None):
    """Slab rows (bottom -> top) as dicts. Temperature: the previous slab profile (list of
    (relative depth from top 0..1, T)) rescaled to the new thickness, else linear.
    k_target(T [degC]) -> W m-1 K-1: match the host model's ice conductivity at each layer's
    temperature by lowering the ice fraction (SNOWPACK's slab k = Conduc_S + ice * k_ice(T)),
    and keep the layer's volumetric heat capacity unchanged via the matrix heat capacity."""
    n = int(np.clip(round(hi / SLAB_DZ), SLAB_MIN_LAYERS, SLAB_MAX_LAYERS))
    dz = hi / n
    rows = []
    for k in range(n):                                   # bottom -> top
        rel = 1.0 - (k + 0.5) / n                        # relative depth below the slab top
        if prev:
            d, t = zip(*prev)
            temp = float(np.interp(rel, d, t))
            temp += (t_base - prev[-1][1]) * rel          # move the base to the new base temperature
        else:
            temp = t_top + (t_base - t_top) * rel
        temp = min(temp, 273.15)
        ice, cond = SLAB_ICE, SLAB_SOIL * 2.2
        if k_target is not None:
            kt, ki = k_target(temp - 273.15), k_ice_snowpack(min(temp, 273.14))
            ice = round(min(SLAB_ICE, kt / ki), 6)
            cond = max(kt - ice * ki, 0.0)
        # matrix rho*c = ice-like matrix + the heat capacity of any ice removed to match k
        heat_cap = C_ICE * RHO_ICE * (SLAB_SOIL + SLAB_ICE - ice) / (SLAB_SOIL * RHO_SLAB_MATRIX)
        rows.append(dict(timestamp=OLD_DATE, Layer_Thick=dz, T=temp,
                         Vol_Frac_I=ice, Vol_Frac_W=0.0, Vol_Frac_V=round(1.0 - ice - SLAB_SOIL, 6),
                         Vol_Frac_S=SLAB_SOIL, Rho_S=RHO_SLAB_MATRIX, Conduc_S=cond, HeatCapac_S=heat_cap,
                         rg=10000.0, rb=0.0, dd=0.0, sp=0.0, mk=0, mass_hoar=0.0,
                         ne=max(1, math.ceil(dz / slab_elem_dz((n - k - 1) * dz))), CDot=0.0, metamo=0.0))
    return rows


def snow_layers(hs, t_bottom, t_surf, date):
    if hs < MIN_SNOW:
        return []
    ns = max(1, math.ceil(hs / SNOW_LAYER_DZ))
    fi = SNOW_RHO / RHO_ICE
    return [dict(timestamp=date, Layer_Thick=hs / ns, T=min(t_bottom + (t_surf - t_bottom) * (k + 0.5) / ns, 273.0),
                 Vol_Frac_I=fi, Vol_Frac_W=0.0, Vol_Frac_V=1.0 - fi, Vol_Frac_S=0.0, Rho_S=0.0, Conduc_S=0.0,
                 HeatCapac_S=0.0, rg=0.5, rb=0.25, dd=0.0, sp=1.0, mk=0, mass_hoar=0.0,
                 ne=max(1, math.ceil(hs / ns / ELEM_DZ)), CDot=0.0, metamo=0.0) for k in range(ns)]


def fmt_row(r, fields):
    out = []
    for f in fields:
        v = r.get(f, 0.0)
        if f == "timestamp":
            out.append(str(v))
        elif f in ("mk", "ne"):
            out.append(str(int(v)))
        elif f.startswith("Vol_Frac"):
            out.append(f"{float(v):.6f}")
        else:
            out.append(f"{float(v):.6f}" if f != "T" else f"{float(v):.4f}")
    return " ".join(out)


def write_sno(path, cell, lat, lon, date, slab, snow_rows, snow_fields=None, header=None):
    """snow_rows: dicts (fresh) or raw strings in snow_fields order (carried over from SNOWPACK)."""
    fields = snow_fields or SNO_FIELDS
    if header is None:
        header = [f"station_id    = {cell}", f"station_name  = {cell}", f"latitude      = {lat:.5f}",
                  f"longitude     = {lon:.5f}", "altitude      = 0", f"nodata        = {NODATA:.0f}",
                  "tz            = 0", "HS_Last       = 0", "SlopeAngle    = 0", "SlopeAzi      = 0",
                  "SoilAlbedo    = 0.60", "BareSoil_z0   = 0.001", "CanopyHeight   = 0",
                  "CanopyLeafAreaIndex = 0", "CanopyDirectThroughfall = 1",
                  "ErosionLevel      = 0", "TimeCountDeltaHS  = 0"]
    header = [h for h in header if not re.match(r"\s*(ProfileDate|nSoilLayerData|nSnowLayerData|fields)\b", h)]
    # keep the vol. fractions of carried-over rows summing to 1 (they are written at 6 decimals)
    rows = [fmt_row(r, fields) for r in slab] + [r if isinstance(r, str) else fmt_row(r, fields) for r in snow_rows]
    with open(path, "w") as fh:
        fh.write("SMET 1.1 ASCII\n[HEADER]\n" + "\n".join(header) + "\n")
        fh.write(f"ProfileDate   = {date}\nnSoilLayerData= {len(slab)}\nnSnowLayerData= {len(snow_rows)}\n")
        fh.write("fields        = " + " ".join(fields) + "\n[DATA]\n" + "\n".join(rows) + "\n")


def read_end_state(path):
    """SNOWPACK output .sno -> (header lines, fields, slab profile [(rel depth, T)], snow rows)."""
    with open(path) as fh:
        txt = fh.read()
    head, data = txt.split("[DATA]")
    hdr = [l for l in head.split("\n")[2:] if "=" in l]
    kv = {l.split("=", 1)[0].strip(): l.split("=", 1)[1].strip() for l in hdr}
    fields = kv["fields"].split()
    rows = [l for l in data.split("\n") if l.strip()]
    nsoil = int(float(kv["nSoilLayerData"]))
    it, iL = fields.index("T"), fields.index("Layer_Thick")
    soil = [r.split() for r in rows[:nsoil]]
    thick = np.array([float(r[iL]) for r in soil])[::-1]          # top -> bottom
    temp = np.array([float(r[it]) for r in soil])[::-1]
    mid = (np.cumsum(thick) - 0.5 * thick) / max(thick.sum(), 1e-6)
    prof = list(zip(mid, temp))
    return hdr, fields, prof, rows[nsoil:]


# ============================================================================
# One column
# ============================================================================
PRO_CATEGORICAL = {"0504", "0513"}  # element ID, grain type code: not averaged


def compact_profile(block):
    """One .pro profile block -> the same with the ice slab below its top PRO_KEEP_TOP_SLAB
    elements merged into a single thickness-weighted element. Snow elements, the top of the slab
    and the total ice thickness are unchanged; this removes ~90 % of the .pro volume."""
    lines = block.split("\n")
    parsed = {}
    for n, l in enumerate(lines):
        if l[:4].isdigit() and l[4:5] == ",":
            parts = l.split(",")
            parsed[n] = (parts[0], parts[1], parts[2:])
    z_line = next((n for n, (c, _, _) in parsed.items() if c == "0501"), None)
    if z_line is None:
        return block
    z = [float(v) for v in parsed[z_line][2]]
    n_el = len(z) - 1
    n_slab = sum(1 for v in z[1:] if v <= 1e-6)
    n_merge = n_slab - PRO_KEEP_TOP_SLAB
    if n_merge < 2:
        return block
    dz = [z[e + 1] - z[e] for e in range(n_merge)]
    w = sum(dz)
    for n, (code, cnt, vals) in parsed.items():
        if code == "0501":
            new = [vals[0]] + vals[n_merge:]
        elif len(vals) == n_el:
            head = vals[:n_merge]
            try:
                x = [float(v) for v in head]
                if code in PRO_CATEGORICAL or any(v <= NODATA for v in x):
                    m = head[-1]
                else:
                    m = f"{sum(a * b for a, b in zip(x, dz)) / w:.6g}"
            except ValueError:
                m = head[-1]
            new = [m] + vals[n_merge:]
        else:
            continue                                   # per-snow-layer or summary lines: as they are
        lines[n] = ",".join([code, str(len(new))] + new)
    return "\n".join(lines)


def append_output(src, dst, kind, last):
    """Append SNOWPACK output (smet or pro) to the joined file, skipping times <= last."""
    if not os.path.exists(src):
        return last, []
    with open(src) as fh:
        head, data = fh.read().split("[DATA]", 1)
    new = not os.path.exists(dst)
    out, tss_vals = [], []
    if kind == "smet":
        fields = [l for l in head.split("\n") if l.startswith("fields")][0].split("=")[1].split()
        k = fields.index("TSS_mod") if "TSS_mod" in fields else None   # raw values in degC
        for l in data.split("\n"):
            if not l.strip():
                continue
            t = l.split()[0][:16]
            if last and t <= last:
                continue
            out.append(l)
            last = t
            if k is not None:
                tss_vals.append(float(l.split()[k]))
        body = "\n".join(out)
    else:
        blocks = data.split("\n0500,")
        lead, blocks = blocks[0], blocks[1:]
        if lead.strip().startswith("0500,"):
            blocks = [lead.strip()[5:]] + blocks
        keep = []
        for b in blocks:
            d = dt.datetime.strptime(b[:19], "%d.%m.%Y %H:%M:%S").strftime("%Y-%m-%dT%H:%M")
            if last and d <= last:
                continue
            keep.append(compact_profile("0500," + b.rstrip("\n")))
            last = d
        body = "\n".join(keep)
    with open(dst, "a") as fh:
        if new:
            fh.write(head + "[DATA]\n")
        if body:
            fh.write(body + "\n")
    return last, tss_vals


def read_forcing(path):
    """Column forcing .smet -> (header text incl. [DATA], [(time str, row values as list of str)])."""
    with open(path) as fh:
        head, data = fh.read().split("[DATA]", 1)
    rows = [l.split() for l in data.split("\n") if l.strip()]
    return head + "[DATA]\n", [(r[0][:16], r) for r in rows]


def write_seg_forcing(path, head, rows, t0, t1, held):
    """Forcing for one segment (t0 - 9 h ... t1 + 6 h). Snow held back by SNOWPACK in the previous
    segment ('held', kg m-2) is added to the first precipitation step after t0.
    Returns the snowfall [kg m-2] in (t0, t1]."""
    ip, iph = FIELDS.index("PSUM") + 1, FIELDS.index("PSUM_PH") + 1
    lo = (dt.datetime.strptime(t0, "%Y-%m-%dT%H:%M") - dt.timedelta(hours=9)).strftime("%Y-%m-%dT%H:%M")
    hi = (dt.datetime.strptime(t1, "%Y-%m-%dT%H:%M") + dt.timedelta(hours=6)).strftime("%Y-%m-%dT%H:%M")
    out, snowfall, injected = [], 0.0, held <= 0
    for t, r in rows:
        if t < lo or t > hi:
            continue
        r = list(r)
        if t > t0 and t <= t1:
            psum, ph = max(float(r[ip]), 0.0), min(max(float(r[iph]), 0.0), 1.0)
            if not injected:
                rain = psum * ph
                psum += held
                r[ip], r[iph] = f"{psum:.4f}", f"{(rain / psum if psum > 0 else ph):.3f}"
                injected = True
            snowfall += float(r[ip]) * (1.0 - float(r[iph]))
        out.append(" ".join(r))
    with open(path, "w") as fh:
        fh.write(head + "\n".join(out) + "\n")
    return snowfall


def snow_added(seg_smet, t0, t1):
    """Snow SNOWPACK added to the snow pack in (t0, t1] [kg m-2], from its MS_Snow output
    (a rate per hour, written every 3 h)."""
    if not os.path.exists(seg_smet):
        return 0.0
    with open(seg_smet) as fh:
        head, data = fh.read().split("[DATA]", 1)
    fields = [l for l in head.split("\n") if l.startswith("fields")][0].split("=")[1].split()
    if "MS_Snow" not in fields:
        return 0.0
    k = fields.index("MS_Snow")
    tot = 0.0
    for l in data.split("\n"):
        p = l.split()
        if p and t0 < p[0][:16] <= t1 and float(p[k]) > NODATA:
            tot += float(p[k]) * 3.0
    return tot


def run_column(c):
    """Run all segments of one column. c: dict built in main()."""
    cell, out, work_root = c["cell"], c["out_dir"], c["work_root"]
    work = os.path.join(work_root, cell)
    os.makedirs(work, exist_ok=True)
    state_dir = os.path.join(out, "state")
    ini = os.path.join(work, "io.ini")
    with open(ini, "w") as fh:                         # forcing is read per segment from <work>
        fh.write(INI.format(inp=work, state=state_dir, work=work, buffer=c["update_days"] + 3,
                            erosion=c["erosion"], albedo=c["albedo"], albedo_keys=albedo_ini(c["albedo"])))
    f_head, f_rows = read_forcing(os.path.join(out, "input", cell + ".smet"))
    held = 0.0                                         # snowfall SNOWPACK has not yet added (kg m-2)
    env = dict(os.environ, CELL=cell, HEMI=c["hemi"], **c["libenv"])
    log = open(os.path.join(out, "logs", f"{cell}.log"), "w")
    smet_out = os.path.join(out, "output", f"{cell}_snow.smet")
    pro_out = os.path.join(out, "output", f"{cell}_snow.pro")
    for p in (smet_out, pro_out):
        if os.path.exists(p):
            os.remove(p)
    seg_smet, seg_pro, seg_sno = (os.path.join(work, f"{cell}_seg.{e}") for e in ("smet", "pro", "sno"))
    st = dict(segments=0, failures=0, overheat_steps=0, restarts_from_host=0, flooded_kg_m2=0.0, flood_events=0,
              transport_gain_kg_m2=0.0, transport_loss_kg_m2=0.0, transport_unmet_loss_kg_m2=0.0)
    last_smet = last_pro = None
    carried = c["carry"]                               # state from --continue-from, or None
    dsdt = c["dsdt"]                                   # host snow transport per day, or None
    pending = 0.0                                      # transported gain not yet added (kg m-2)
    tlog = None
    if dsdt is not None:
        tlog = open(os.path.join(out, "logs", f"{cell}_transport.csv"), "w")
        tlog.write("t0,t1,requested_kg_m2,applied_kg_m2,snow_mass_before_kg_m2\n")
    for (d0, t0, t1, new_period) in c["segments"]:
        # transport over this segment, applied at its start (all at once: SNOWPACK has no mass tendency)
        seg_dm = 86400.0 * float(dsdt[d0:d0 + c["update_days"]].sum()) if dsdt is not None else 0.0
        hi = max(c["hi"][d0], c["min_thick"])
        tb = c["tb"][d0]
        kt = None
        if c["k_model"] != "snowpack":
            sal = float(c["sal"][d0])
            kt = lambda t_c, s=sal: host_k(c["k_model"], t_c, s, c["ki"])
        # carry SNOWPACK's own state within an ice period (or from --continue-from at the start);
        # a new ice period (host refreeze) or a failed segment restarts from the host state
        use_carry = carried is not None and (not new_period or c["carry_ok"])
        c["carry_ok"] = False
        if use_carry:
            hdr, fields, prof, snow_rows = carried
            t_top = prof[0][1] if prof else c["ta"][d0]
            slab = slab_layers(hi, t_top, tb, prof, kt)
            n_snow = len(snow_rows)
            if dsdt is not None:                       # before flooding, which depends on the snow mass
                request = pending + seg_dm
                snow_rows, applied, before = transport_snow(snow_rows, fields, request, t_top,
                                                            min(c["ta"][d0], 273.15), t0)
                # a gain that did not fit is carried over; a loss beyond the snow available is not
                pending = max(request - applied, 0.0)
                if applied > 0:
                    st["transport_gain_kg_m2"] += applied
                else:
                    st["transport_loss_kg_m2"] -= applied
                if request < applied:
                    st["transport_unmet_loss_kg_m2"] += applied - request
                tlog.write(f"{t0},{t1},{request:.4f},{applied:.4f},{before:.4f}\n")
            if c["flooding"]:
                snow_rows, removed = flood_snow(snow_rows, fields, hi, *c["rho_iw"])
                if removed > 0:
                    st["flooded_kg_m2"] += removed
                    st["flood_events"] += 1
            if len(snow_rows) != n_snow:
                n_el = len(slab) + len(snow_rows)              # keep header indices within the column
                hdr = [re.sub(r"(ErosionLevel\s*=\s*)(\d+)",
                              lambda m: m.group(1) + str(min(int(m.group(2)), max(n_el - 1, 0))), h)
                       for h in hdr]
            write_sno(os.path.join(state_dir, cell + ".sno"), cell, c["lat"], c["lon"], t0, slab,
                      snow_rows, fields, hdr)
        else:
            hs = c["hs"][d0] if c["init_snow"] else 0.0
            hs = hs if np.isfinite(hs) else 0.0
            t_surf = min(c["ta"][d0], 273.15)
            t_int = tb + (t_surf - tb) * (hi / K_ICE) / (hi / K_ICE + hs / K_SNOW)
            write_sno(os.path.join(state_dir, cell + ".sno"), cell, c["lat"], c["lon"], t0,
                      slab_layers(hi, t_int, tb, k_target=kt), snow_layers(hs, t_int, t_surf, t0))
            st["restarts_from_host"] += 1
            held = 0.0
            pending = seg_dm                           # starts from the host: apply this segment's transport at the next
            if tlog:
                tlog.write(f"{t0},{t1},{seg_dm:.4f},0.0000,{hs * SNOW_RHO:.4f}\n")
        for p in (seg_smet, seg_pro, seg_sno):
            if os.path.exists(p):
                os.remove(p)
        snowfall = write_seg_forcing(os.path.join(work, cell + ".smet"), f_head, f_rows, t0, t1, held)
        r = subprocess.run([c["snowpack"], "-c", ini, "-e", t1], env=env, cwd=work,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        seg_head = f"=== segment {t0} -> {t1} (exit {r.returncode}, held-back snow in {held:.3f} kg/m2)\n"
        st["segments"] += 1
        # SNOWPACK only adds snowfall once it makes a HEIGHT_NEW_ELEM (2 cm) layer and does not save
        # the remainder in its .sno: carry it into the next segment (capped at what it can hold back)
        held = min(max(snowfall - snow_added(seg_smet, t0, t1), 0.0), HELD_MAX)
        last_smet, tss = append_output(seg_smet, smet_out, "smet", last_smet)
        last_pro, _ = append_output(seg_pro, pro_out, "pro", last_pro)
        st["overheat_steps"] += int(sum(v > OVERHEAT_C for v in tss))
        ok = r.returncode == 0 and "No valid data" not in r.stdout and os.path.exists(seg_sno)
        if ok:                                          # the end state must be at the segment end
            with open(seg_sno) as fh:
                ok = t1 in fh.read().split("[DATA]")[0]
        # log: SNOWPACK's warnings/errors for every segment, its full output only when one fails
        msgs = r.stdout if not ok else "".join(l + "\n" for l in r.stdout.split("\n")
                                               if l.startswith(("[W]", "[E]")))
        log.write(seg_head + msgs)
        if ok:
            carried = read_end_state(seg_sno)
        else:
            st["failures"] += 1
            carried = None                              # next segment restarts from the host
            held = 0.0
    if carried is not None and c["ends_with_ice"]:      # keep the end state for --continue-from
        with open(seg_sno) as src, open(os.path.join(out, "output", f"{cell}_final.sno"), "w") as fh:
            fh.write(src.read())
    shutil.rmtree(work, ignore_errors=True)            # this column's scratch folder only
    log.close()
    if tlog:
        tlog.close()
    st["cell"] = cell
    return st


# ============================================================================
# Scheduling
# ============================================================================
def forcing_period(atm_dir, model, years):
    """First and last 3-hourly stamp of the regridded JRA55-do tas files."""
    import cftime
    import netCDF4
    ts = []
    for y in years:
        path = os.path.join(atm_dir, f"tas_JRA55do_on_{model}_{y}.nc")
        if not os.path.exists(path):
            sys.exit(f"Missing {path} (run regrid_jra55do.py --model {model} --years {y} first)")
        with netCDF4.Dataset(path) as nc:
            tv = nc["time"]
            t = cftime.num2date(tv[[0, -1]], tv.units, getattr(tv, "calendar", "standard"))
            ts += [dt.datetime(x.year, x.month, x.day, x.hour, x.minute) for x in t]
    return min(ts), max(ts)


def cell_part(j, i, n):
    """Part (1..n) of grid cell (j, i): a fixed hash, so the same in every run and year."""
    return zlib.crc32(f"{int(j)},{int(i)}".encode()) % n + 1


def make_segments(ice, day_start, last_stamp, update_days):
    """Ice periods (consecutive ice days) cut into segments of update_days.
    Returns [(day index, start time str, end time str, starts a new ice period)]."""
    segs, n = [], len(ice)
    d = 0
    while d < n:
        if not ice[d]:
            d += 1
            continue
        e = d
        while e + 1 < n and ice[e + 1]:
            e += 1
        s = d
        first = True
        while s <= e:
            t_end_day = min(s + update_days, e + 1)
            t1 = day_start[t_end_day] if t_end_day < n else last_stamp
            segs.append((s, day_start[s], t1, first))
            first = False
            s = t_end_day
        d = e + 1
    return segs


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=sorted(MODELS))
    p.add_argument("--years", required=True, type=int, nargs="+")
    p.add_argument("--update-days", type=int, default=7,
                   help="restart interval [days]: the slab is rebuilt with the host's ice thickness")
    p.add_argument("--min-conc", type=float, default=0.15, help="host concentration that counts as ice")
    p.add_argument("--min-thick", type=float, default=0.05, help="minimum slab thickness [m]")
    p.add_argument("--snwblow", type=float, default=None,
                   help="snowfall blown into leads, as NEMO SI3: the fraction of the cell's snowfall reaching "
                        "the ice is 1-(1-A)^snwblow, i.e. per unit ice area x (1-(1-A)^snwblow)/A, with A the "
                        "host's daily concentration. Default: 0.66 (rn_snwblow) for eORCA1, 1 (no loss, as "
                        "SIS2) for OM4. 1 switches it off")
    p.add_argument("--no-rain", action="store_true",
                   help="remove rain from the forcing: it passes straight through snow and ice to the ocean, "
                        "adding neither mass nor heat to the snow (as in SI3 and SIS2). Default: SNOWPACK "
                        "takes rain into the snow pack")
    p.add_argument("--snow-erosion", choices=["NONE", "REDEPOSIT", "FREE"], default="NONE",
                   help="SNOWPACK wind erosion. REDEPOSIT: drifted snow is put back on the column at a "
                        "wind-packed density (mass kept, denser snow). FREE: eroded snow is removed, at a rate "
                        "set by SNOWPACK's alpine 70 m slope length (not physical for sea ice)")
    p.add_argument("--albedo", choices=["auto", "NEMO_SI3", "LEHNING_2"], default="auto",
                   help="snow/ice surface albedo. NEMO_SI3: SI3's scheme (dry 0.87 / melting 0.75 snow, "
                        "blended with the ice albedo under thin snow; needs the patched SNOWPACK). "
                        "LEHNING_2: SNOWPACK's alpine statistical model. auto: NEMO_SI3 for eORCA1, "
                        "LEHNING_2 for OM4")
    p.add_argument("--no-flooding", action="store_true",
                   help="do not remove flooded snow (by default, at each restart snow that would push the "
                        "host's ice below the waterline is removed, as the hosts turn it into snow-ice)")
    p.add_argument("--transport", action="store_true",
                   help="apply the host's monthly-mean snow transport at each restart, per unit ice area "
                        "(eORCA1: dmsdyn, afxdyn, afxthd; OM4: XPRTs, XPRTc, LSRCc; both with sisnmass, "
                        "siconc). Each month's tendency is spread evenly over its days. Logged in "
                        "logs/<cell>_transport.csv")
    p.add_argument("--transport-file", help="monthly host ice output (may contain {year}); default: the daily "
                                            "ice file with _1d_ -> _1m_ (eORCA1) or ice_daily -> ice_month (OM4)")
    p.add_argument("--init-snow", choices=["host", "none"], default="host",
                   help="snow at the start of an ice period: host sisnthick, or none")
    p.add_argument("--ice-k", choices=["auto", "sis2", "si3_p07", "si3_u64", "snowpack"], default="auto",
                   help="ice-slab conductivity: the host model's formula (auto: sis2 for OM4, si3_p07 "
                        "for eORCA1), or 'snowpack' (SNOWPACK's pure-ice value, ~2.2 W m-1 K-1)")
    p.add_argument("--ki", type=float, default=2.03, help="SIS2 ICE_CONDUCTIVITY [W m-1 K-1]")
    p.add_argument("--ice-salinity", type=float, default=5.0,
                   help="bulk ice salinity [g/kg] for the SI3 conductivity when the ice files have no "
                        "'sisali' (default 5 = SI3 rn_sal_gd)")
    p.add_argument("--atm-dir", help="default: Data/Atm/<model>")
    p.add_argument("--ice-file", help="override the daily ice output path pattern (may contain {year})")
    p.add_argument("--sss-file", help="override the file with daily sea-surface salinity (may contain {year}); "
                                      "default: MODELS 'ocn' (eORCA1) or 'ice' (OM4)")
    p.add_argument("--dtfreeze-ds", type=float, default=-0.054,
                   help="SIS2 DTFREEZE_DS [degC per g/kg] for the OM4 ice-base temperature")
    p.add_argument("--out-dir", help="default: runs/<model>_snow")
    p.add_argument("--continue-from", metavar="RUN_DIR", help="carry the snow over from a previous run")
    p.add_argument("--hemisphere", choices=["N", "S", "both"], default="both")
    p.add_argument("--cells", nargs="+", metavar="J,I")
    p.add_argument("--cells-from", metavar="FILE")
    p.add_argument("--max-cells", type=int)
    p.add_argument("--part", metavar="K/N",
                   help="run only part K of N (1-based), to spread one run over N separate jobs. Cells are "
                        "assigned by a fixed hash of (j, i): parts are similar in size and ice type, and a "
                        "cell is in the same part every year (so --continue-from <part K dir> lines up). "
                        "Default --out-dir: runs/<model>_snow_pK")
    p.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    p.add_argument("--snowpack", help="SNOWPACK executable (default: 'snowpack' on PATH, else local build)")
    p.add_argument("--work-dir", help="scratch for running segments (default: <out_dir>/work; a "
                                      "node-local disk is faster on clusters)")
    a = p.parse_args()
    t_start = _time.time()

    years = sorted(a.years)
    if years != list(range(years[0], years[-1] + 1)):
        sys.exit("--years must be consecutive")
    cfg = dict(MODELS[a.model])
    if a.ice_file:
        cfg["ice"] = a.ice_file
    atm_dir = a.atm_dir or os.path.join(ROOT, f"Data/Atm/{a.model}")
    part = None
    if a.part:
        m = re.fullmatch(r"\s*(\d+)\s*/\s*(\d+)\s*", a.part)
        if not m or not 1 <= int(m.group(1)) <= int(m.group(2)):
            sys.exit("--part must be K/N with 1 <= K <= N, e.g. --part 2/4")
        part = (int(m.group(1)), int(m.group(2)))
    default_out = f"{a.model}_snow" + (f"_p{part[0]}" if part else "")
    out = os.path.abspath(a.out_dir or os.path.join(ROOT, "runs", default_out))
    if a.continue_from and os.path.abspath(a.continue_from) == out:
        sys.exit("--out-dir must differ from --continue-from")
    for sub in ("input", "output", "state", "logs"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    work_root = os.path.abspath(a.work_dir or os.path.join(out, "work"))
    os.makedirs(work_root, exist_ok=True)

    # --- host daily fields -----------------------------------------------------------
    with xr.open_dataset(cfg["grid"]) as g:
        lon2d = np.mod(np.squeeze(g[cfg["lon"]].values).astype(float) + 180.0, 360.0) - 180.0
        lat2d = np.squeeze(g[cfg["lat"]].values).astype(float)
    host = {k: [] for k in ("siconc", "sithick", "sisnthick", "sitempbot", "sisali")}
    dates, has_tb, has_sal = [], True, True
    for y in years:
        with xr.open_dataset(model_file(cfg, "ice", y), **CFTIME_KW) as d:
            tdim = d["siconc"].dims[0]
            tname = "time_counter" if "time_counter" in d.coords else tdim
            dates += [(t.year, t.month, t.day) for t in d[tname].values]
            for k in ("siconc", "sithick", "sisnthick"):
                host[k].append(d[k].values.astype(np.float32))
            if "sitempbot" in d:
                tb = d["sitempbot"].values.astype(np.float32)
                if np.nanmedian(tb) > 100:
                    tb = tb - 273.15
                host["sitempbot"].append(tb)
            else:
                has_tb = False
            if "sisali" in d:
                host["sisali"].append(d["sisali"].values.astype(np.float32))
            else:
                has_sal = False
    for k in ("siconc", "sithick", "sisnthick"):
        host[k] = np.concatenate(host[k])
    if has_tb:
        host["sitempbot"] = np.concatenate(host["sitempbot"])
        tb_source = "host sitempbot"
    else:                                              # compute it from sea-surface salinity
        sss, why = read_sss(cfg, a.model, years, dates, a.sss_file)
        if sss is not None:
            host["sitempbot"] = freezing_point(sss, TF_FORMULA[a.model], a.dtfreeze_ds).astype(np.float32)
            has_tb = True
            tb_source = f"from sea-surface salinity: {why}"
        else:
            host["sitempbot"] = []
            tb_source = f"{T_FREEZE_DEFAULT} degC (no sitempbot in the ice files; salinity: {why})"
    if has_sal:
        host["sisali"] = np.concatenate(host["sisali"])
    k_model = DEFAULT_K_MODEL[a.model] if a.ice_k == "auto" else a.ice_k
    if k_model == "sis2":
        print(f"ice conductivity: SIS2 constant {a.ki} W m-1 K-1")
    elif k_model.startswith("si3"):
        print(f"ice conductivity: SI3 {k_model[4:].upper()} formula, salinity "
              + ("from host sisali" if has_sal else f"{a.ice_salinity} g/kg (no sisali in the ice files)"))
    else:
        print("ice conductivity: SNOWPACK pure ice (~2.2 W m-1 K-1)")
    # only schedule days covered by the forcing
    f0, f1 = forcing_period(atm_dir, a.model, years)
    keep = np.array([f0.date() <= dt.date(*d) <= f1.date() for d in dates])
    if not keep.any():
        sys.exit(f"the forcing ({f0} - {f1}) does not overlap the ice files")
    if not keep.all():
        print(f"note: forcing covers {f0:%Y-%m-%d} - {f1:%Y-%m-%d}; host days outside are ignored")
    dates = [d for d, k in zip(dates, keep) if k]
    for k in list(host):
        if len(host[k]):
            host[k] = host[k][keep]
    print(f"ice-base temperature: {tb_source}")
    transport, month_of = None, None
    if a.transport:
        if a.model == "eORCA1":
            cfg["transport"] = a.transport_file or cfg["ice"].replace("_1d_", "_1m_")
        elif a.model == "OM4":
            cfg["transport"] = a.transport_file or cfg["ice"].replace("ice_daily", "ice_month")
        transport, month_of = read_transport(cfg, a.model, years, dates, a.min_conc, host["siconc"].shape[1:])
        print(f"snow transport: monthly {', '.join(TRANSPORT_VARS[a.model][:3])}, applied per unit ice area at restarts")

    conc = np.nan_to_num(host["siconc"], nan=0.0)
    ice_any = (conc >= a.min_conc).any(axis=0) & np.isfinite(host["siconc"][0])
    sel = ice_any.copy()
    if a.hemisphere != "both":
        sel &= (lat2d > 0) if a.hemisphere == "N" else (lat2d < 0)
    cell_list = list(a.cells or [])
    if a.cells_from:
        for line in open(a.cells_from):
            m = re.search(r"_j(\d+)_i(\d+)", line)
            if m:
                cell_list.append(f"{int(m.group(1))},{int(m.group(2))}")
    if a.continue_from and not cell_list:
        # keep the previous run's columns; with --max-cells only those (not a new subsample)
        with open(os.path.join(os.path.abspath(a.continue_from), "columns.csv")) as fh:
            prev = [(int(r["j"]), int(r["i"])) for r in csv.DictReader(fh)]
        if a.max_cells:
            cell_list = [f"{j},{i}" for j, i in prev]
            a.max_cells = None
        else:
            for j, i in prev:
                sel[j, i] |= ice_any[j, i]
    if cell_list:
        want = np.zeros_like(sel)
        for cc in cell_list:
            j, i = map(int, cc.split(","))
            want[j, i] = True
        sel &= want
    jj, ii = np.nonzero(sel)
    if a.max_cells and jj.size > a.max_cells:
        k = np.unique(np.linspace(0, jj.size - 1, a.max_cells).round().astype(int))
        jj, ii = jj[k], ii[k]
    if part:
        n_all = jj.size
        keep = np.array([cell_part(j, i, part[1]) == part[0] for j, i in zip(jj, ii)], dtype=bool)
        jj, ii = jj[keep], ii[keep]
        print(f"part {part[0]}/{part[1]}: {jj.size} of {n_all} cells")
    if jj.size == 0:
        sys.exit("no cells with ice")
    print(f"{a.model}: {jj.size} cells with ice (concentration >= {a.min_conc}) in {years}")

    # --- forcing -----------------------------------------------------------------------
    stamps, f = build_forcing(atm_dir, a.model, cfg, years, jj, ii, None, heat_flux=False)
    stamps = [dt.datetime(t.year, t.month, t.day, t.hour, t.minute) for t in stamps]
    day_of = {dd: n for n, dd in enumerate(dates)}
    if has_tb:
        tb_all = host["sitempbot"][:, jj, ii]
        tb_all = np.where(np.isfinite(tb_all), tb_all, T_FREEZE_DEFAULT)
    else:
        tb_all = np.full((len(dates), jj.size), T_FREEZE_DEFAULT, np.float32)
    tsg = np.empty_like(f["TA"])
    for n, t in enumerate(stamps):
        tsg[n] = tb_all[day_of.get((t.year, t.month, t.day), 0)] + 273.15
    f["TSG"] = tsg
    f["VW_DRIFT"] = f["VW"]
    pads = [stamps[0] - dt.timedelta(seconds=k * DT_JRA) for k in (2, 1)]
    tstr = [t.strftime("%Y-%m-%dT%H:%M") for t in pads + stamps]
    for k in f:
        f[k] = np.concatenate([f[k][:1], f[k][:1], f[k]])
    f["PSUM"][:2] = 0.0
    day_start = [dt.datetime(*d).strftime("%Y-%m-%dT%H:%M") for d in dates]
    stamp_idx = {t.strftime("%Y-%m-%dT%H:%M"): n + 2 for n, t in enumerate(stamps)}
    last_stamp = stamps[-1].strftime("%Y-%m-%dT%H:%M")
    # host day of each forcing row's precipitation interval (t - 3 h, t] (centre at t - 1.5 h)
    mid = [t - dt.timedelta(minutes=90) for t in pads + stamps]
    precip_day = np.array([day_of.get((t.year, t.month, t.day), 0) for t in mid])
    snwblow = SNWBLOW_DEFAULT[a.model] if a.snwblow is None else a.snwblow
    print(f"snowfall blown into leads: " + (f"NEMO-style, rn_snwblow = {snwblow}" if snwblow < 1 else "none"))
    print("rain: " + ("removed from the forcing (--no-rain)" if a.no_rain else "enters the snow pack"))

    # --- inputs per cell -----------------------------------------------------------------
    print("writing forcing ...", flush=True)
    snowpack = find_snowpack(a.snowpack)
    bindir = os.path.dirname(snowpack)
    libs = ":".join([bindir, os.path.join(os.path.dirname(bindir), "lib"),
                     os.path.join(ROOT, "meteoio/lib"), os.path.join(ROOT, "snowpack/lib")])
    albedo = DEFAULT_ALBEDO[a.model] if a.albedo == "auto" else a.albedo
    if albedo == "NEMO_SI3" and not snowpack_has_si3(snowpack, libs.split(":")):
        sys.exit(f"--albedo NEMO_SI3 needs SNOWPACK with the nemoSI3Albedo patch, not found in {snowpack} "
                 "or its libsnowpack (rebuild SNOWPACK after patching snowpackCore/Snowpack.cc), "
                 "or use --albedo LEHNING_2")
    print(f"albedo: {albedo}" + (" (" + ", ".join(f"{k}={v}" for k, v in SI3_ALBEDO.items()) + ")"
                                 if albedo == "NEMO_SI3" else ""))
    libenv = {"LD_LIBRARY_PATH": libs + ":" + os.environ.get("LD_LIBRARY_PATH", ""),
              "DYLD_LIBRARY_PATH": libs + ":" + os.environ.get("DYLD_LIBRARY_PATH", "")}
    jobs, rows = [], []
    for n in range(jj.size):
        j, i = int(jj[n]), int(ii[n])
        cell = f"{a.model}_j{j:03d}_i{i:03d}"
        lat, lon = float(lat2d[j, i]), float(lon2d[j, i])
        if not np.isfinite(f["TA"][:, n]).all():
            print(f"  {cell}: missing forcing, skipped")
            continue
        col = {k: f[k][:, n].astype(np.float64) for k in FIELDS}
        blown = 0.0
        if snwblow < 1 or a.no_rain:                   # snowfall loss into leads; rain to the ocean
            fac = snow_on_ice_factor(host["siconc"][precip_day, j, i], snwblow)
            psum, ph = np.maximum(col["PSUM"], 0.0), np.clip(col["PSUM_PH"], 0.0, 1.0)
            rain, snow = psum * ph, psum * (1.0 - ph)
            if a.no_rain:
                rain = np.where(np.isfinite(rain), 0.0, rain)
            new = rain + snow * fac
            col["PSUM"] = new
            col["PSUM_PH"] = np.where(new > 0, rain / np.where(new > 0, new, 1.0), ph)
            if a.no_rain:                              # also dry rows: PSUM_PH is resampled to the nearest row
                col["PSUM_PH"] = np.where(np.isfinite(col["PSUM_PH"]), 0.0, col["PSUM_PH"])
            tot = np.nansum(snow)
            blown = 1.0 - np.nansum(snow * fac) / tot if tot > 0 else 0.0
        stack = np.stack([col[k] for k in FIELDS], 1)
        data = np.where(np.isfinite(stack), stack, NODATA)
        with open(os.path.join(out, "input", cell + ".smet"), "w") as fh:
            fh.write("SMET 1.1 ASCII\n[HEADER]\n"
                     f"station_id   = {cell}\nstation_name = {cell}\nlatitude     = {lat:.5f}\n"
                     f"longitude    = {lon:.5f}\naltitude     = 0\nnodata       = {NODATA:.0f}\ntz           = 0\n"
                     "source       = JRA55-do (regridded); TSG = host ice-base temperature\n"
                     f"fields       = timestamp {' '.join(FIELDS)}\n[DATA]\n")
            fh.write("\n".join(FMT % ((ts,) + tuple(r)) for ts, r in zip(tstr, data.tolist())) + "\n")
        c_ice = np.nan_to_num(host["siconc"][:, j, i], nan=0.0)
        hi = host["sithick"][:, j, i]
        ice = (c_ice >= a.min_conc) & np.isfinite(hi) & (hi > 0)
        segs = make_segments(ice, day_start, last_stamp, a.update_days)
        if not segs:
            continue
        carry, carry_ok = None, False
        if a.continue_from and ice[0]:
            prev = os.path.join(os.path.abspath(a.continue_from), "output", f"{cell}_final.sno")
            if os.path.exists(prev):
                st = read_end_state(prev)
                pdate = [h for h in st[0] if h.startswith("ProfileDate")]
                if pdate and pdate[0].split("=")[1].strip()[:16] <= day_start[0]:
                    carry, carry_ok = st, True
        ta_day = np.array([f["TA"][stamp_idx.get(ds, 2), n] for ds in day_start])
        jobs.append(dict(cell=cell, hemi="N" if lat > 0 else "S", lat=lat, lon=lon, out_dir=out,
                         work_root=work_root, snowpack=snowpack, libenv=libenv, segments=segs,
                         hi=hi, hs=host["sisnthick"][:, j, i], tb=tb_all[:, n] + 273.15, ta=ta_day,
                         min_thick=a.min_thick, init_snow=a.init_snow == "host", carry=carry,
                         flooding=not a.no_flooding, rho_iw=HOST_DENSITIES[a.model],
                         dsdt=None if transport is None else transport[month_of, j, i] * ice,
                         k_model=k_model, ki=a.ki, update_days=a.update_days, erosion=a.snow_erosion, albedo=albedo,
                         sal=(np.where(np.isfinite(host["sisali"][:, j, i]), host["sisali"][:, j, i],
                                       a.ice_salinity) if has_sal else np.full(len(dates), a.ice_salinity)),
                         carry_ok=carry_ok, ends_with_ice=bool(ice[-1])))
        rows.append([cell, cell, "snow", "N" if lat > 0 else "S", j, i, f"{lat:.4f}", f"{lon:.4f}",
                     f"{c_ice[0]:.4f}", f"{np.nan_to_num(hi[0]):.4f}",
                     f"{np.nan_to_num(host['sisnthick'][0, j, i]):.4f}", int(ice.sum()), len(segs),
                     f"{blown:.4f}"])
    with open(os.path.join(out, "columns.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["sno", "cell", "exp", "hemi", "j", "i", "lat", "lon", "conc", "h_ice", "h_snow",
                    "ice_days", "segments", "snowfall_blown_frac"])
        w.writerows(rows)
    with open(os.path.join(out, "io_template.ini"), "w") as fh:
        fh.write(INI.format(inp="<work>", state=os.path.join(out, "state"), work="<work>",
                           buffer=a.update_days + 3, erosion=a.snow_erosion,
                           albedo=albedo, albedo_keys=albedo_ini(albedo)))
    print(f"  {len(jobs)} columns, {sum(len(jb['segments']) for jb in jobs)} segments "
          f"({_time.time() - t_start:.0f} s)", flush=True)

    # --- run -----------------------------------------------------------------------------
    status = open(os.path.join(out, "logs", "run_status.txt"), "w")
    stats = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(run_column, jb): jb["cell"] for jb in jobs}
        for n, fu in enumerate(as_completed(futs), 1):
            try:
                st = fu.result()
            except Exception as e:                     # driver error for this column
                st = dict(cell=futs[fu], segments=0, failures=-1, overheat_steps=0, restarts_from_host=0,
                          flooded_kg_m2=0.0, flood_events=0)
                print(f"  {futs[fu]}: driver error {e!r}")
            stats.append(st)
            status.write(f"{'done  ' if st['failures'] == 0 else 'FAILED'} {st['cell']} "
                         f"failures={st['failures']}\n")
            status.flush()
            if n % 500 == 0 or n == len(jobs):
                print(f"  {n}/{len(jobs)} columns ({_time.time() - t_start:.0f} s)", flush=True)
    status.close()
    with open(os.path.join(out, "logs", "column_stats.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, ["cell", "segments", "failures", "restarts_from_host", "overheat_steps",
                                "flooded_kg_m2", "flood_events", "transport_gain_kg_m2",
                                "transport_loss_kg_m2", "transport_unmet_loss_kg_m2"])
        w.writeheader()
        w.writerows(stats)
    nf = sum(s["failures"] != 0 for s in stats)
    nh = sum(s["overheat_steps"] > 0 for s in stats)
    print(f"\n{len(stats)} columns: {len(stats) - nf} without failures, {nf} with failed segments "
          f"(those restarted from the host; see logs/column_stats.csv)")
    print(f"columns whose surface exceeded {OVERHEAT_C} degC (slab ran out of ice to melt): {nh}"
          + ("  -> consider a smaller --update-days" if nh else ""))
    if not a.no_flooding:
        fl = [s["flooded_kg_m2"] for s in stats]
        print(f"flooding: snow converted to snow-ice in {sum(v > 0 for v in fl)} columns, "
              f"mean {np.mean(fl):.1f} kg m-2 per column (logs/column_stats.csv)")
    print(f"outputs in {out}/output  ({_time.time() - t_start:.0f} s)")


if __name__ == "__main__":
    main()
