"""P74: out-of-sample calibration of the vehicle-level alarm detectors of p70 (review item: thresholds were set on the
same held-out vehicles they were scored on).
PROTOCOL (written before the run)
 Uses the p70 per-vehicle cache (false-alarm counts per threshold and detection delays per onset), the same 200 half
 splits (seeds 1000 + split). For each split, each detector's threshold is chosen on the CALIBRATION half (idx[:V//2])
 so that its realized rate there is one false alarm per calendar vehicle-year, then applied unchanged to the TEST half
 (idx[V//2:]), where the realized false-alarm rate and the detection within 5 / 10 / 30 trips are measured.
 Share of alarms that are true faults (per vehicle-year): incidence pi of vehicles that develop a fault in a year,
 PPV = pi * P_detect_30 / (pi * P_detect_30 + realized_rate), reported at pi = 0.1 for the three step sizes.
EXPECTED: realized test rate near 1 (median 0.8 to 1.3); detection within a few points of p70.
INVARIANT (asserted): calibrating on the test half itself reproduces p70's medians exactly (within 0.001).
Output: data/processed/p74_alarm_out_of_sample.json"""
import os, io, json, contextlib, runpy, numpy as np, pandas as pd
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path(os.path.join(ROOT, "scripts", "attrib_setup.py"))
v = g["v"].sort_values(["VehId", "Trip"]).copy()
v["date"] = pd.to_datetime(v["week"].str.extract(r"VED_(\d{6})_")[0], format="%y%m%d")
seqs, years = [], []
for _, s in v.groupby("VehId"):
    if len(s) >= 45:
        seqs.append(s["ltft1_mean"].to_numpy()); years.append(max((s.date.max() - s.date.min()).days + 7, 7) / 365.25)
years = np.array(years); V = len(seqs); TRIPS_YEAR = float(sum(len(L) for L in seqs) / years.sum())
def zseq(L):
    z = np.full(len(L), np.nan)
    for t in range(20, len(L)):
        r = L[t - 20:t]; z[t] = (L[t] - r.mean()) / (r.std() + 1e-9)
    return z
scored = np.array([(~np.isnan(zseq(L))).sum() for L in seqs])
CACHE = os.path.join(ROOT, "data", "processed", "p70_cache")
assert len([f for f in os.listdir(CACHE) if f.endswith(".npz")]) == V, "p70 cache incomplete"
c0 = np.load(os.path.join(CACHE, "veh_0.npz")); NDET, NSC, REPS, H = c0["d"].shape[0], c0["d"].shape[1], c0["d"].shape[2], c0["d"].shape[3]
FA = np.zeros((NDET, V, H)); D = np.zeros((NDET, NSC, V, REPS, H), np.float32)
for i in range(V):
    c = np.load(os.path.join(CACHE, f"veh_{i}.npz")); FA[:, i] = c["fa"]; D[:, :, i] = c["d"]
NAMES = ("3of5_up", "1of1_2s", "3of5_2s", "EWMA_2s", "CUSUM_2s")
SCEN = ("step_+3.49", "step_+6", "step_+10", "step_-3.49", "step_-6", "step_-10", "ramp10_+6"); WIN = (5, 10, 30); PI = 0.1
def rate(p, ids): return FA[p][ids].sum(0) / scored[ids].sum() * TRIPS_YEAR
def summ(a):
    a = np.asarray(a, float); return {"median": round(float(np.median(a)), 3), "p05": round(float(np.quantile(a, 0.05)), 3), "p95": round(float(np.quantile(a, 0.95)), 3)}
res = {m: {p: {"rate": [], **{(si, w): [] for si in range(NSC) for w in WIN}} for p in range(NDET)} for m in ("in_sample", "out_of_sample")}
for sp in range(200):
    idx = np.random.default_rng(1000 + sp).permutation(V); cal, te = idx[:V // 2], idx[V // 2:]
    for p in range(NDET):
        for m, ids in (("in_sample", te), ("out_of_sample", cal)):
            j = int(np.argmin(np.abs(rate(p, ids) - 1.0)))
            res[m][p]["rate"].append(rate(p, te)[j])
            for si in range(NSC):
                d = D[p, si][te][:, :, j].ravel()
                for w in WIN: res[m][p][(si, w)].append(float(np.mean(d <= w)))
p70 = json.load(open(os.path.join(ROOT, "data", "processed", "p70_alarm_detectors_two_sided.json")))["detectors"]
out = {"vehicles": V, "splits": 200, "incidence_for_ppv": PI, "detectors": {}}
for p, name in enumerate(NAMES):
    for si, sc in enumerate(SCEN):   # invariant: in-sample reproduces p70
        assert abs(np.median(res["in_sample"][p][(si, 5)]) - p70[name][sc]["P_within_5"]["median"]) < 1e-3, (name, sc)
    r = res["out_of_sample"][p]; o = {"false_alarms_per_vehicle_year_test": summ(r["rate"])}
    for si, sc in enumerate(SCEN):
        o[sc] = {f"P_within_{w}": summ(r[(si, w)]) for w in WIN}
        if sc.startswith("step"):
            ppv = [PI * a / (PI * a + b) for a, b in zip(r[(si, 30)], r["rate"])]
            o[sc]["share_of_alarms_true_at_incidence_0.1"] = summ(ppv)
    out["detectors"][name] = o
json.dump(out, open(os.path.join(ROOT, "data", "processed", "p74_alarm_out_of_sample.json"), "w"), indent=1)
for name, o in out["detectors"].items():
    print(name, "test rate", o["false_alarms_per_vehicle_year_test"], {k: (x["P_within_5"]["median"], x["P_within_30"]["median"]) for k, x in o.items() if isinstance(x, dict) and "P_within_5" in x})
print("PPV 3of5_2s", {k: o.get("share_of_alarms_true_at_incidence_0.1") for k, o in out["detectors"]["3of5_2s"].items() if isinstance(o, dict)})
print("done")
