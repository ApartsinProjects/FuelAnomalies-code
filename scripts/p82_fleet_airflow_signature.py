"""P82: Model A on road cars. Air-flow dependence of the fueling correction (total trim = STFT + LTFT, bank 1) per vehicle.
Data: VED per-sample logs (asynchronous channels: trims forward-filled within a trip), warm samples only (trip time >= 300 s),
MAF > 0; the Opel Corsa log (warm: coolant > 70 C) as the road-car reference.
Per vehicle: MAF deciles (vehicle-specific), median total trim per decile (d, in %), a = median MAF; fit d = c0 + c1 * (abar / a);
Spearman(d, a) over deciles; phi = |c1| / (|c0| + |c1|). Leak-shaped := Spearman <= -0.7 and c1 >= 2 pp (rule fixed here).
PROTOCOL (written before the run)
 INVARIANT: the Opel, processed the same way, is leak-shaped (its warm trim falls from +29.7% at idle to +3.9%, Spearman -0.98).
 Q1 (descriptive) distribution over VED vehicles of Spearman, c0, c1; share leak-shaped.
 Q2 (specificity risk) if most healthy VED vehicles are leak-shaped, the shape is a property of idle trims in general and does not
    isolate leaks on road cars; reported as such.
 Q3 (vehicle property) split each vehicle's trips odd / even: correlation over vehicles of c1 between halves.
 Q4 leak-shaped share among the top quartile of mean total trim versus the rest (expectation: higher if high trims come from leaks).
Output: data/processed/p82_fleet_airflow_signature.json; per-vehicle CSV data/processed/p82_vehicles.csv"""
import os, glob, json, numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.stats import spearmanr
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RAW = os.path.join(ROOT, "data", "raw"); CACHE = os.path.join(ROOT, "data", "processed", "p82_cache")
COLS = {"VehId": "veh", "Trip": "trip", "Timestamp(ms)": "ms", "MAF[g/sec]": "maf",
        "Short Term Fuel Trim Bank 1[%]": "st", "Long Term Fuel Trim Bank 1[%]": "lt"}

def per_file(f):
    out = os.path.join(CACHE, os.path.basename(f).replace(".csv", ".parquet"))
    if os.path.exists(out): return out
    d = pd.read_csv(f, usecols=list(COLS)).rename(columns=COLS).sort_values(["veh", "trip", "ms"])
    d[["st", "lt"]] = d.groupby(["veh", "trip"])[["st", "lt"]].ffill()
    d = d[(d["ms"] >= 300000) & (d["maf"] > 0) & d["st"].notna() & d["lt"].notna()]
    d.assign(tot=d["st"] + d["lt"])[["veh", "trip", "maf", "tot"]].to_parquet(out); return out

def shape(maf, tot):
    if len(maf) < 2000: return None
    q = np.quantile(maf, np.linspace(0, 1, 11)); i = np.clip(np.searchsorted(q, maf, side="right") - 1, 0, 9)
    g = pd.DataFrame({"i": i, "maf": maf, "tot": tot}).groupby("i").agg(a=("maf", "median"), d=("tot", "median"), n=("tot", "size"))
    if len(g) < 8: return None
    a, d = g.a.to_numpy(), g.d.to_numpy(); X = np.c_[np.ones_like(a), a.mean() / a]
    c0, c1 = np.linalg.lstsq(X, d, rcond=None)[0]
    return {"c0": float(c0), "c1": float(c1), "phi": float(abs(c1) / (abs(c0) + abs(c1) + 1e-9)), "rho": float(spearmanr(d, a)[0]),
            "idle_trim": float(d[0]), "high_trim": float(d[-1]), "mean_trim": float(np.mean(tot)), "n": int(len(maf))}

def leak(s): return s is not None and s["rho"] <= -0.7 and s["c1"] >= 2.0

if __name__ == "__main__":
    os.makedirs(CACHE, exist_ok=True)
    files = sorted(glob.glob(os.path.join(RAW, "VED_*_week.csv")))
    with Pool(6) as p:
        for k, _ in enumerate(p.imap_unordered(per_file, files)): print("file", k + 1, "of", len(files), flush=True)
    S = pd.concat([pd.read_parquet(os.path.join(CACHE, os.path.basename(f).replace(".csv", ".parquet"))) for f in files])
    rows = []
    for v, g in S.groupby("veh"):
        s = shape(g.maf.to_numpy(), g.tot.to_numpy())
        if s is None: continue
        odd = g[g.trip % 2 == 1]; even = g[g.trip % 2 == 0]
        so, se = shape(odd.maf.to_numpy(), odd.tot.to_numpy()), shape(even.maf.to_numpy(), even.tot.to_numpy())
        rows.append({"veh": int(v), **s, "leak_shaped": leak(s), "c1_odd": so["c1"] if so else np.nan, "c1_even": se["c1"] if se else np.nan})
    V = pd.DataFrame(rows); V.to_csv(os.path.join(ROOT, "data", "processed", "p82_vehicles.csv"), index=False)
    # Opel reference (invariant)
    o = pd.read_csv(os.path.join(RAW, "opel_corsa", "dataset.csv"), usecols=["MAF", "SHORT_FUEL_TRIM_1", "LONG_FUEL_TRIM_1", "COOLANT_TEMP"]).dropna()
    o = o[(o.COOLANT_TEMP > 70) & (o.MAF > 0)]
    so = shape(o.MAF.to_numpy(), (o.SHORT_FUEL_TRIM_1 + o.LONG_FUEL_TRIM_1).to_numpy()); assert leak(so), so
    top = V.mean_trim >= V.mean_trim.quantile(0.75)
    both = V.dropna(subset=["c1_odd", "c1_even"])
    q = lambda x, p: round(float(np.nanquantile(x, p)), 3)
    res = {"vehicles": int(len(V)), "opel": {k: round(v, 3) for k, v in so.items()},
           "Q1": {"rho_p10_p50_p90": [q(V.rho, .1), q(V.rho, .5), q(V.rho, .9)], "c1_p10_p50_p90": [q(V.c1, .1), q(V.c1, .5), q(V.c1, .9)],
                  "c0_p10_p50_p90": [q(V.c0, .1), q(V.c0, .5), q(V.c0, .9)], "share_leak_shaped": round(float(V.leak_shaped.mean()), 3),
                  "n_leak_shaped": int(V.leak_shaped.sum()), "share_rho_negative": round(float((V.rho < 0).mean()), 3)},
           "Q3_c1_split_half_corr": round(float(np.corrcoef(both.c1_odd, both.c1_even)[0, 1]), 3), "Q3_n": int(len(both)),
           "Q4": {"leak_share_top_quartile_trim": round(float(V.leak_shaped[top].mean()), 3), "leak_share_rest": round(float(V.leak_shaped[~top].mean()), 3),
                  "n_top": int(top.sum())},
           "opel_rho_percentile_in_VED": round(float((V.rho <= so["rho"]).mean()), 3), "opel_c1_percentile_in_VED": round(float((V.c1 >= so["c1"]).mean()), 3)}
    json.dump(res, open(os.path.join(ROOT, "data", "processed", "p82_fleet_airflow_signature.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))
