"""P73: how much fuel do trim-blind estimates miss, and how common are persistent fueling deviations in a real fleet?
Part 1 (data pass, resumable, one parquet per week): for every VED ICE trip, at 1 Hz (p1 resampling), the air-flow
fuel estimate without trims (Eq. 1: MAF/14.7) and the trim-corrected estimate (Eq. 2: MAF/14.7 x (1+(STFT+LTFT)/100)),
both summed over the SAME seconds (those with MAF and LTFT; missing STFT counts as 0, as in p25). Trip ratio
r = Eq.2 / Eq.1 on those seconds, and the trip-mean approximation 1 + (mean STFT + mean LTFT)/100 for comparison.
Part 2 (analysis), vehicles with >= 15 trips that have LTFT on >= 50% of their seconds:
 T1 bias of trim-blind fuel: vehicle bias b = sum(Eq.2)/sum(Eq.1) - 1 over its trips (fuel-weighted); distribution,
    shares of vehicles with |b| > 3, 5, 10%; fleet total; persistence (split-half correlation of b over odd/even trips);
    effect on fuel-economy rankings (Spearman of vehicle L/100km under Eq. 1 and Eq. 2; share of vehicles moving at least
    one decile; within engine type).
 T2 prevalence: vehicle mean LTFT relative to the median of vehicles with the same engine configuration and
    displacement (groups of >= 3 vehicles); share of vehicles whose deviation is at least 3.49 pp (the smallest fault
    measured on the LiU-ICE bench), in either direction and upward; the extra fuel those vehicles carry.
PREDICTIONS (written before the run): median |b| of 2 to 4%; a tail of vehicles above 5%; rankings largely preserved
 (Spearman > 0.9); 5 to 20% of vehicles beyond 3.49 pp from their engine-type peers.
INVARIANTS (asserted): zero trims give r = 1 exactly (synthetic trip); b is between the vehicle's min and max trip ratio;
 the exact and trip-mean ratios agree to within 1% at the median (else the trip-mean shortcut used in p25 is flagged).
Bootstrap intervals resample vehicles (1,000 draws). Output: data/processed/p73_trim_blind_fuel_bias.json"""
import os, sys, glob, json, time, numpy as np, pandas as pd
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); RAW = os.path.join(ROOT, "data", "raw")
sys.path.insert(0, os.path.join(ROOT, "scripts")); from p1_features import resample_trip, maf_to_lph
CACHE = os.path.join(ROOT, "data", "processed", "p73_cache"); os.makedirs(CACHE, exist_ok=True)
def trip_ratio(r):
    maf = r["maf"].to_numpy(); lt = r["ltft1"].to_numpy(); st = np.nan_to_num(r["stft1"].to_numpy(), nan=0.0)
    m = np.isfinite(maf) & np.isfinite(lt)
    if m.sum() < 30: return None
    f1 = maf_to_lph(maf[m]); f2 = f1 * (1 + (st[m] + lt[m]) / 100.0)
    return {"sec_ok": int(m.sum()), "cov": float(m.mean()), "eq1_L": float(f1.sum() / 3600), "eq2_L": float(f2.sum() / 3600),
            "dist_km": float(np.nansum(r["speed"].to_numpy()) / 3600.0), "ltft_mean": float(np.mean(lt[m])),
            "stft_mean": float(np.mean(st[m])), "ratio_tripmean": float(1 + (np.mean(st[m]) + np.mean(lt[m])) / 100.0)}
# invariant: zero trims give ratio 1
_t = pd.DataFrame({"maf": np.full(60, 20.0), "ltft1": np.zeros(60), "stft1": np.zeros(60), "speed": np.full(60, 50.0)})
_x = trip_ratio(_t); assert abs(_x["eq2_L"] / _x["eq1_L"] - 1) < 1e-12
stat = pd.read_excel(os.path.join(RAW, "VED_Static_ICE_HEV.xlsx"))
ice = set(stat.loc[stat["Vehicle Type"] == "ICE", "VehId"]); eng = dict(zip(stat.VehId, stat["Engine Configuration & Displacement"]))
t0 = time.time()
for w in sorted(glob.glob(os.path.join(RAW, "VED_*_week.csv"))):
    out = os.path.join(CACHE, os.path.basename(w).replace(".csv", ".parquet"))
    if os.path.exists(out): continue
    df = pd.read_csv(w); df = df[df.VehId.isin(ice)]; rows = []
    for (vid, trip), g in df.groupby(["VehId", "Trip"], sort=False):
        r = resample_trip(g)
        if r is None: continue
        x = trip_ratio(r)
        if x is None: continue
        rows.append({"VehId": int(vid), "Trip": int(trip), **x})
    pd.DataFrame(rows).to_parquet(out, index=False); print(os.path.basename(w), len(rows), f"{time.time() - t0:.0f}s", flush=True)
T = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(CACHE, "*.parquet")))], ignore_index=True)
T = T[(T["cov"] >= 0.5) & (T.dist_km >= 0.5)].copy(); T["ratio"] = T.eq2_L / T.eq1_L
n_by = T.groupby("VehId").size(); T = T[T.VehId.isin(n_by[n_by >= 15].index)].copy(); T = T.sort_values(["VehId", "Trip"])
R = {"trips": int(len(T)), "vehicles": int(T.VehId.nunique())}
R["exact_vs_tripmean_ratio_abs_diff_pct"] = {"median": round(float(100 * np.median(np.abs(T.ratio - T.ratio_tripmean))), 3),
                                             "p95": round(float(100 * np.quantile(np.abs(T.ratio - T.ratio_tripmean), .95)), 3)}
R["trip_ratio_pct"] = {k: round(float(100 * (np.quantile(T.ratio, q) - 1)), 2) for k, q in (("p05", .05), ("p25", .25), ("median", .5), ("p75", .75), ("p95", .95))}
V = T.groupby("VehId").agg(eq1=("eq1_L", "sum"), eq2=("eq2_L", "sum"), km=("dist_km", "sum"), n=("ratio", "size"),
                           rmin=("ratio", "min"), rmax=("ratio", "max"), ltft=("ltft_mean", "mean"))
V["b"] = V.eq2 / V.eq1 - 1; assert ((V.b + 1 >= V.rmin - 1e-9) & (V.b + 1 <= V.rmax + 1e-9)).all()
V["eng"] = V.index.map(eng)
rng = np.random.default_rng(0); ids = V.index.to_numpy()
def boot(fn):
    vals = [fn(V.loc[rng.choice(ids, len(ids))]) for _ in range(1000)]; return [round(float(np.quantile(vals, .025)), 3), round(float(np.quantile(vals, .975)), 3)]
ab = np.abs(V.b)
R["T1_vehicle_bias_pct"] = {"median": round(float(100 * V.b.median()), 2), "median_abs": round(float(100 * ab.median()), 2),
    "median_abs_ci": [round(100 * x, 2) for x in boot(lambda d: np.median(np.abs(d.b)))], "p05": round(float(100 * V.b.quantile(.05)), 2), "p95": round(float(100 * V.b.quantile(.95)), 2),
    "min": round(float(100 * V.b.min()), 2), "max": round(float(100 * V.b.max()), 2),
    **{f"share_abs_above_{k}pct": round(float((ab > k / 100).mean()), 3) for k in (3, 5, 10)},
    "share_abs_above_5pct_ci": boot(lambda d: (np.abs(d.b) > .05).mean()),
    "fleet_total_bias_pct": round(float(100 * (V.eq2.sum() / V.eq1.sum() - 1)), 2)}
odd = T.groupby("VehId").apply(lambda d: d.eq2_L.iloc[0::2].sum() / d.eq1_L.iloc[0::2].sum() - 1)
even = T.groupby("VehId").apply(lambda d: d.eq2_L.iloc[1::2].sum() / d.eq1_L.iloc[1::2].sum() - 1)
R["T1_persistence_split_half_r"] = round(float(np.corrcoef(odd, even)[0, 1]), 3)
from scipy.stats import spearmanr
V["l100_eq1"] = 100 * V.eq1 / V.km; V["l100_eq2"] = 100 * V.eq2 / V.km
d1 = pd.qcut(V.l100_eq1.rank(method="first"), 10, labels=False); d2 = pd.qcut(V.l100_eq2.rank(method="first"), 10, labels=False)
R["T1_ranking"] = {"spearman_l100_eq1_vs_eq2": round(float(spearmanr(V.l100_eq1, V.l100_eq2).statistic), 3),
                   "share_moving_at_least_one_decile": round(float((d1 != d2).mean()), 3), "share_moving_two_or_more": round(float((np.abs(d1 - d2) >= 2).mean()), 3)}
win = []
for e, g in V.groupby("eng"):
    if len(g) >= 5: win.append(spearmanr(g.l100_eq1, g.l100_eq2).statistic)
R["T1_ranking"]["within_engine_type_spearman_median"] = round(float(np.median(win)), 3) if win else None
R["T1_ranking"]["engine_types_with_5_or_more"] = len(win)
# T2 prevalence relative to engine-type peers
grp = V.groupby("eng")["ltft"]; V["peer_med"] = grp.transform("median"); V["peer_n"] = grp.transform("size")
P = V[V.peer_n >= 3].copy(); P["dev"] = P.ltft - P.peer_med
R["T2_prevalence"] = {"vehicles_with_3plus_peers": int(len(P)), "engine_types": int(P.eng.nunique()),
    "share_dev_abs_ge_3.49pp": round(float((P.dev.abs() >= 3.49).mean()), 3), "share_dev_up_ge_3.49pp": round(float((P.dev >= 3.49).mean()), 3),
    "share_dev_down_le_-3.49pp": round(float((P.dev <= -3.49).mean()), 3),
    "share_abs_ci": boot(lambda d: (np.abs(d.ltft - d.groupby("eng").ltft.transform("median"))[d.groupby("eng").ltft.transform("size") >= 3] >= 3.49).mean()),
    "extra_fuel_pct_of_flagged_up_median": round(float(100 * P.loc[P.dev >= 3.49, "b"].median()), 2) if (P.dev >= 3.49).any() else None,
    "extra_fuel_pct_rest_median": round(float(100 * P.loc[P.dev < 3.49, "b"].median()), 2),
    "raw_share_abs_mean_ltft_ge_3.49": round(float((V.ltft.abs() >= 3.49).mean()), 3), "max_vehicle_mean_ltft": round(float(V.ltft.max()), 2),
    "min_vehicle_mean_ltft": round(float(V.ltft.min()), 2)}
V.reset_index().to_csv(os.path.join(ROOT, "data", "processed", "p73_vehicles.csv"), index=False)
json.dump(R, open(os.path.join(ROOT, "data", "processed", "p73_trim_blind_fuel_bias.json"), "w"), indent=1); print(json.dumps(R, indent=1))
assert R["exact_vs_tripmean_ratio_abs_diff_pct"]["median"] < 1.0, "trip-mean shortcut differs from the exact estimate"
