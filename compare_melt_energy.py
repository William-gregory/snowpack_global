import sys
import numpy as np, pandas as pd, xarray as xr

smet_path, si3_pattern, j, i = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
years = range(1970, 1974)
LF = 3.34e5   # J/kg

# --- SNOWPACK: 3-hourly rows -> monthly means, positive = into the surface
with open(smet_path) as fh:
    n_head = next(k for k, l in enumerate(fh) if l.strip() == "[DATA]") + 1
with open(smet_path) as fh:
    fields = next(l for l in fh if l.startswith("fields")).split("=")[1].split()
sp = pd.read_csv(smet_path, sep=r"\s+", skiprows=n_head, names=fields, na_values=[-999, -999.0])
sp.index = pd.to_datetime(sp.timestamp)
sp["melt_kg"] = sp.MS_SN_Runoff - 3.0 * sp.MS_Rain      # per 3-h row: runoff is a sum, rain a rate per hour
g = sp.groupby([sp.index.year, sp.index.month])
snp = g[["ISWR", "Qw", "LWR_net", "Qs", "Ql", "Qr", "Qg0", "TSS_mod", "pAlbedo"]].mean()
snp["melt_Wm2"] = g.melt_kg.sum() * LF / (g.size() * 3 * 3600.0)
snp["melt_kg"] = g.melt_kg.sum()
snp["QM_surf"] = snp[["Qw", "LWR_net", "Qs", "Ql", "Qr"]].sum(axis=1)
snp.index.names = ["year", "month"]

# --- SI3: monthly cell means -> per unit ice area
d = xr.open_mfdataset([si3_pattern.format(year=y) for y in years]).isel(y=j, x=i).load()
a = d.siconc.where(d.siconc >= 0.15)
secs = d.time_counter.dt.days_in_month * 86400.0
si3 = pd.DataFrame({
    "year": d.time_counter.dt.year.values, "month": d.time_counter.dt.month.values,
    "Qw": (d.qsr_ice / a).values, "LWR_net": (d.qlw_ice / a).values,
    "Qs": (d.qsb_ice / a).values, "Ql": (d.qla_ice / a).values,
    "melt_Wm2": (-d.dmsmel / a * LF).values, "melt_kg": (-d.dmsmel / a * secs).values,
    "TSS_mod": d.icettop.values, "alb": d.icealb.values, "conc": d.siconc.values,
    "hs": (d.sisnthick).values,
}).set_index(["year", "month"])
si3["QM_surf"] = si3[["Qw", "LWR_net", "Qs", "Ql"]].sum(axis=1)

# --- month by month, all four summers
pd.set_option("display.width", 200, "display.float_format", "{:7.1f}".format)
cols = ["Qw", "LWR_net", "Qs", "Ql", "QM_surf", "melt_Wm2", "melt_kg", "TSS_mod"]
jja = lambda t: t[t.index.get_level_values("month").isin([6, 7, 8])]
both = jja(snp[cols]).join(jja(si3[cols]), lsuffix="_snp", rsuffix="_si3")
print("Mean of each calendar month over the four years (W m-2, kg m-2, degC)")
m = both.groupby("month").mean()
for c in cols:
    print(f"\n{c}")
    print(pd.DataFrame({"SNOWPACK": m[c + "_snp"], "SI3": m[c + "_si3"], "SNP-SI3": m[c + "_snp"] - m[c + "_si3"]}).T)

# --- JJA means and effective shortwave albedo, per year
print("\nJun-Aug by year")
s, h = jja(snp), jja(si3)
out = pd.DataFrame({
    "ISWR": s.groupby("year").ISWR.mean(),
    "albedo_snp": 1 - s.groupby("year").Qw.sum() / s.groupby("year").ISWR.sum(),
    "albedo_si3": 1 - h.groupby("year").Qw.sum() / s.groupby("year").ISWR.sum(),
    "dQw": s.groupby("year").Qw.mean() - h.groupby("year").Qw.mean(),
    "dLW": s.groupby("year").LWR_net.mean() - h.groupby("year").LWR_net.mean(),
    "dQs": s.groupby("year").Qs.mean() - h.groupby("year").Qs.mean(),
    "dQl": s.groupby("year").Ql.mean() - h.groupby("year").Ql.mean(),
    "Qr_snp": s.groupby("year").Qr.mean(),
    "Qg0_snp": s.groupby("year").Qg0.mean(),
    "QM_snp": s.groupby("year").QM_surf.mean(), "QM_si3": h.groupby("year").QM_surf.mean(),
    "melt_snp": s.groupby("year").melt_Wm2.mean(), "melt_si3": h.groupby("year").melt_Wm2.mean(),
    "hs_si3_Aug": h.xs(8, level="month").hs,
    "conc_Aug": h.xs(8, level="month").conc,
})
pd.set_option("display.float_format", "{:7.2f}".format)
print(out.T)
print("\nFour-summer mean difference (SNOWPACK - SI3, W m-2)")
print(out[["dQw", "dLW", "dQs", "dQl"]].mean().round(2).to_string())
print("  surface total", round((out.QM_snp - out.QM_si3).mean(), 2), "  melt", round((out.melt_snp - out.melt_si3).mean(), 2))

si3["ice_melt_Wm2"] = (-d.dmisum / a * LF).values
si3["hfxsum"] = (d.hfxsum / a).values
pd.set_option("display.float_format", "{:7.2f}".format)
cols = ["QM_surf", "melt_Wm2", "ice_melt_Wm2", "hfxsum", "alb", "hs", "conc"]
print("\nSI3 by summer")
print(jja(si3).groupby("year")[cols].mean().T)
print("\nSI3 by month")
print(jja(si3)[cols])
print("\nSNOWPACK June by year")
print(snp.xs(6, level="month")[["ISWR", "Qw", "Qs", "Ql", "LWR_net", "melt_kg", "TSS_mod", "pAlbedo"]].T)