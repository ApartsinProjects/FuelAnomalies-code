"""P75: signature contrast (Table 4, VED row) under BOTH fuel targets, co-computed in one pass on the same trips
(review item: the trim null is reported only for the trim-blind target Eq. 1).
PROTOCOL (written before the run)
 Same pipeline as attrib_setup/p48: trips trimmed at the 1st/99th percentile of Eq. 1 fuel per 100 km (the SAME trips
 for both targets), expected fuel by gradient-boosted trees on the environment block (5-fold GroupKFold by vehicle),
 excess = observed - expected, then the trim-coverage and >= 15-trip filters (11,304 trips, 136 vehicles).
 Eq. 2 target = Eq. 1 fuel x trip ratio sum(Eq.2)/sum(Eq.1) from the p73 1 Hz pass; trips missing there use the
 trip-mean ratio 1 + (mean STFT + mean LTFT)/100 (as p25).
 Reported per target: r(excess, kinematic score), r(excess, within-vehicle trim z), 95% cluster-bootstrap CIs over
 vehicles, TOST at +/-0.1 (as p48), and the share of trips with the exact ratio.
EXPECTED: kinematic r about 0.27 under both; trim r moves toward positive under Eq. 2 (Eq. 2 adds the trim to the
 target), plausibly by a few hundredths; equivalence at +/-0.1 may or may not survive (reported either way).
INVARIANTS (asserted): the Eq. 1 path reproduces p48 exactly (r = 0.272 and -0.041); the Eq. 1 excess equals
 attrib_setup's excess on every trip.
Output: data/processed/p75_signature_contrast_eq2.json"""
import os, io, glob, json, contextlib, runpy, numpy as np, pandas as pd
from scipy.stats import norm as N
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import cross_val_predict, GroupKFold
from sklearn.preprocessing import StandardScaler
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path(os.path.join(ROOT, "scripts", "attrib_setup.py"))
Wk = g["Wk"]
def cr(x, y, cl, B=2000):   # identical to p48 (fresh seed per call so both targets get the same resamples)
    rng = np.random.default_rng(0)
    x, y, cl = map(np.asarray, (x, y, cl)); u = np.unique(cl); idx = {k: np.flatnonzero(cl == k) for k in u}
    r0 = np.corrcoef(x, y)[0, 1]; bs = np.array([np.corrcoef(x[s], y[s])[0, 1] for s in (np.concatenate([idx[k] for k in rng.choice(u, len(u))]) for _ in range(B))])
    se = bs.std(); p = max(N.sf((r0 + 0.1) / se), N.cdf((r0 - 0.1) / se))
    return {"r": round(float(r0), 3), "ci95": [round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)], "tost_p": round(float(p), 4)}
v = pd.read_parquet(os.path.join(ROOT, "data", "processed", "trip_features.parquet"))
v = v.drop(columns=["speed_std", "accel_p95", "harsh_accel_per_km", "jerk_rms"]).merge(pd.read_parquet(os.path.join(ROOT, "data", "processed", "signature_features.parquet")), on=["VehId", "Trip"], how="left")
lo, hi = v["fuel_per_100km"].quantile([.01, .99]); v = v[(v.fuel_per_100km >= lo) & (v.fuel_per_100km <= hi)].copy()
VF = ["speed_std", "accel_p95", "harsh_accel_per_km", "jerk_rms"]
ENV = ["oat_mean", "ac_w_mean", "heat_w_mean", "dist_km", "dur_min", "weight_lb", "speed_mean", "pct_hwy"]
ex = pd.concat([pd.read_parquet(f) for f in glob.glob(os.path.join(ROOT, "data", "processed", "p73_cache", "*.parquet"))])
ex = ex[(ex.eq1_L > 0)].assign(ratio=lambda d: d.eq2_L / d.eq1_L)[["VehId", "Trip", "ratio"]].drop_duplicates(["VehId", "Trip"])
v = v.merge(ex, on=["VehId", "Trip"], how="left")
v["exact"] = v["ratio"].notna()
v["ratio"] = v["ratio"].fillna(1 + (v["stft1_mean"].fillna(0) + v["ltft1_mean"].fillna(0)) / 100.0)
v["fuel_eq2"] = v["fuel_per_100km"] * v["ratio"]
hgb = lambda: HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_depth=5, random_state=0)
for tgt, col in (("eq1", "fuel_per_100km"), ("eq2", "fuel_eq2")):
    v["excess_" + tgt] = v[col] - cross_val_predict(hgb(), v[ENV], v[col], cv=GroupKFold(5), groups=v.VehId)
v = v[v["ltft1_cov"] >= 0.2].dropna(subset=["ltft1_mean"] + VF).copy()
v = v[v.groupby("VehId")["ltft1_mean"].transform("size") >= 15].copy()
assert np.allclose(v["excess_eq1"].to_numpy(), g["v"]["excess"].to_numpy()), "Eq.1 excess differs from attrib_setup"
kraw = StandardScaler().fit_transform(v[VF]) @ Wk; grp = v.VehId.to_numpy()
cz0 = ((v["ltft1_mean"] - v.groupby("VehId")["ltft1_mean"].transform("mean")) / (v.groupby("VehId")["ltft1_mean"].transform("std") + 1e-9)).to_numpy()
R = {"trips": int(len(v)), "vehicles": int(v.VehId.nunique()), "share_trips_exact_ratio": round(float(v.exact.mean()), 3),
     "median_abs_ratio_minus_1_pct": round(float((v.ratio - 1).abs().median() * 100), 2)}
for tgt in ("eq1", "eq2"):
    R[tgt] = {"kin": cr(v["excess_" + tgt], kraw, grp), "trim": cr(v["excess_" + tgt], cz0, grp)}
p48 = json.load(open(os.path.join(ROOT, "data", "processed", "p48_signature_contrast_real.json")))["VED"]
assert R["eq1"]["kin"]["r"] == p48["kin"]["r"] and R["eq1"]["trim"]["r"] == p48["trim"]["r"], (R["eq1"], p48)
R["checks"] = {"eq1_reproduces_p48": True, "eq1_excess_equals_attrib_setup": True}
json.dump(R, open(os.path.join(ROOT, "data", "processed", "p75_signature_contrast_eq2.json"), "w"), indent=1)
print(json.dumps(R, indent=1))
