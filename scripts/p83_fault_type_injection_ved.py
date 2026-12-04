"""P83: fault type from the air-flow dependence of the trim, tested on real fleet noise by planting faults in VED trims.
Data: p82 cache (VED per-sample, warm >= 300 s, MAF > 0, total trim = STFT + LTFT bank 1, forward-filled within trip).
Per vehicle (trips in id order): onset at the middle trip; reference = the 20 trips before onset (as the alarm's history),
test = trips from onset. v2: v1 used the whole first half as reference and scaled the leak over samples, which let near-zero
air-flow samples carry most of the offset (kept as p83_cases_v1.csv / p83_v1.log).
Planted faults are added to the test-window total trim, per sample, as an offset whose mean over the reference air-flow deciles is S points:
  leak  : bench-measured shape, offset ~ c0 + c1 * abar / maf with c1 / c0 = 1.9 (LiU-ICE leaks: 6.03 / 2.97, 12.26 / 6.91)
  gain  : flat offset (air-flow sensor gain error), sign + and -
  none  : no offset (control)
Classifier (the bench method, applied against the vehicle's own healthy shape): reference-half MAF deciles; per decile
d = median(test trim) - median(reference trim), a = reference median MAF; fit d = c0 + c1 * abar / a; phi = |c1| / (|c0| + |c1|);
call LEAK if phi > 0.5 and c1 > 0 (threshold fixed in advance, same as p81). A decile needs >= 30 test samples; >= 8 deciles.
Windows: first 5, 20 test trips, and all test trips. Sizes S = 3.49, 6, 10 points (the alarm's fault sizes).
PROTOCOL (written before the run)
 INVARIANT 1 (fit sanity): on noise-free trims (constant), planted gain gives phi < 0.05 and planted leak gives phi > 0.5.
 INVARIANT 2 (control): with no fault, median c1 over vehicles within +/- 0.5 points (reference and test halves agree in shape).
 Q1 leak recall and gain-called-leak rate by size and window. Expectation: leak recall rises with size and window; gain false-leak
    rate stays low (bench: 0 of 48 stretches).
 Q2 the same with the absolute road-car rule of p82 (no reference: rank corr <= -0.7 and c1 >= 2 on the faulted test trims).
Output: data/processed/p83_fault_type_injection_ved.json; per-case CSV data/processed/p83_cases.csv (appended per vehicle)."""
import os, glob, json, numpy as np, pandas as pd
from scipy.stats import spearmanr
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
CACHE = os.path.join(ROOT, "data", "processed", "p82_cache")
OUT = os.path.join(ROOT, "data", "processed", "p83_cases.csv")
COLS = ["veh", "window", "kind", "size", "c0", "c1", "phi", "call_leak", "abs_leak", "n_test"]
RATIO = 1.9; SIZES = (3.49, 6.0, 10.0); WINDOWS = (5, 20, None)

def plant(maf, kind, S, ref_maf):
    """Offset whose mean over the reference air-flow deciles (decile medians, as the bench fit is over bins) is S points.
    Leak: bench shape c0 + c1 * abar / a with c1 / c0 = RATIO, abar = mean of the decile medians, a bounded below by the
    lowest decile median (the bench bins do not extend below their lowest bin)."""
    if kind == "none": return np.zeros_like(maf)
    if kind == "gain+": return np.full_like(maf, S)
    if kind == "gain-": return np.full_like(maf, -S)
    q = np.quantile(ref_maf, np.linspace(0, 1, 11)); med = np.array([np.median(ref_maf[(ref_maf >= q[k]) & (ref_maf <= q[k + 1])]) for k in range(10)])
    abar = med.mean(); shape = lambda a: 1.0 + RATIO * abar / np.maximum(a, med[0])
    return S * shape(maf) / shape(med).mean()

def fit(a, d):
    X = np.c_[np.ones_like(a), a.mean() / a]; c0, c1 = np.linalg.lstsq(X, d, rcond=None)[0]
    return float(c0), float(c1), float(abs(c1) / (abs(c0) + abs(c1) + 1e-9))

def relative(ref, test_maf, test_tot):
    q = np.quantile(ref.maf, np.linspace(0, 1, 11))
    ir = np.clip(np.searchsorted(q, ref.maf, side="right") - 1, 0, 9); it = np.clip(np.searchsorted(q, test_maf, side="right") - 1, 0, 9)
    R = pd.DataFrame({"i": ir, "maf": ref.maf, "tot": ref.tot}).groupby("i").agg(a=("maf", "median"), r=("tot", "median"))
    T = pd.DataFrame({"i": it, "tot": test_tot}).groupby("i").agg(t=("tot", "median"), n=("tot", "size"))
    J = R.join(T, how="inner"); J = J[J.n >= 30]
    if len(J) < 8: return None
    return fit(J.a.to_numpy(), (J.t - J.r).to_numpy())

def absolute(maf, tot):
    q = np.quantile(maf, np.linspace(0, 1, 11)); i = np.clip(np.searchsorted(q, maf, side="right") - 1, 0, 9)
    g = pd.DataFrame({"i": i, "maf": maf, "tot": tot}).groupby("i").agg(a=("maf", "median"), d=("tot", "median"), n=("tot", "size"))
    g = g[g.n >= 30]
    if len(g) < 8: return None
    c0, c1, phi = fit(g.a.to_numpy(), g.d.to_numpy())
    if g.d.nunique() < 2: return False
    rho = spearmanr(g.d, g.a)[0]
    return bool(rho <= -0.7 and c1 >= 2.0)

if __name__ == "__main__":
    # INVARIANT 1: noise-free
    m = np.exp(np.random.default_rng(0).normal(2.5, 0.7, 50000)); ref = pd.DataFrame({"maf": m, "tot": np.zeros_like(m)})
    for kind, cond in (("gain+", lambda p: p < 0.05), ("leak", lambda p: p > 0.5)):
        r = relative(ref, m, plant(m, kind, 6.0, m)); assert cond(r[2]), (kind, r)
    inv1 = {k: relative(ref, m, plant(m, k, 6.0, m)) for k in ("gain+", "leak")}
    S = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(CACHE, "*.parquet")))])
    done = set(pd.read_csv(OUT).veh) if os.path.exists(OUT) else set()
    for v, g in S.groupby("veh"):
        if v in done or len(g) < 2000: continue
        trips = np.sort(g.trip.unique())
        if len(trips) < 10: continue
        half = len(trips) // 2
        if half < 20: continue
        ref = g[g.trip.isin(trips[half - 20:half])]; rows = []
        if len(ref) < 2000: continue
        for W in WINDOWS:
            tt = trips[half:] if W is None else trips[half:half + W]
            if W is not None and len(tt) < W: continue
            te = g[g.trip.isin(tt)]; maf, tot = te.maf.to_numpy(), te.tot.to_numpy()
            for kind in ("none", "gain+", "gain-", "leak"):
                for Sz in ((0.0,) if kind == "none" else SIZES):
                    tf = tot + plant(maf, kind, Sz, ref.maf.to_numpy()); r = relative(ref, maf, tf)
                    if r is None: continue
                    rows.append({"veh": int(v), "window": W or 0, "kind": kind, "size": Sz, "c0": r[0], "c1": r[1], "phi": r[2],
                                 "call_leak": bool(r[2] > 0.5 and r[1] > 0), "abs_leak": absolute(maf, tf), "n_test": len(te)})
        if not rows: rows = [{"veh": int(v), "window": -1}]
        pd.DataFrame(rows, columns=COLS).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
    C = pd.read_csv(OUT); C = C[C.window >= 0]
    ctrl = C[C.kind == "none"]
    res = {"invariant1_noise_free": inv1, "vehicles": int(C.veh.nunique()),
           "invariant2_control_median_c1": {int(w): round(float(x.c1.median()), 3) for w, x in ctrl.groupby("window")},
           "control_called_leak": {int(w): round(float(x.call_leak.mean()), 3) for w, x in ctrl.groupby("window")}}
    assert all(abs(x) <= 0.5 for x in res["invariant2_control_median_c1"].values()), res["invariant2_control_median_c1"]
    tab = C[C.kind != "none"].groupby(["window", "kind", "size"]).agg(n=("veh", "size"), call_leak=("call_leak", "mean"), abs_leak=("abs_leak", "mean"),
                                                                     phi_med=("phi", "median")).round(3).reset_index()
    res["table"] = tab.to_dict("records")
    json.dump(res, open(os.path.join(ROOT, "data", "processed", "p83_fault_type_injection_ved.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "table"}, indent=1)); print(tab.to_string(index=False))
