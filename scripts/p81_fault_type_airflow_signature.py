"""P81 (smoke test for Model A): does the air-flow dependence of the fueling correction identify the fault TYPE?
Physics. Closed loop restores lambda, so the controller's correction (fuel per measured air, r = injected fuel / measured
air) shifts by the share of air the sensor misses. Air-flow sensor gain g: shift = 1/g - 1 at every air flow (flat).
Unmetered-air leak: the leak flow varies far less than engine air flow, so shift ~ leak flow / measured flow, largest
at idle and falling roughly as 1/air flow.
Method. LiU-ICE runs (labelled faults): match each faulted run to the nominal run of its cycle in bins of engine speed x
manifold pressure (12 x 12 quantile grid, samples after fault onset, bins with >= 30 samples in both runs), per bin
d = relative change of r and a = nominal median air flow. Fit d = c0 + c1 * (abar / a) (abar = mean bin air flow).
Feature: inverse-flow share phi = |c1| / (|c0| + |c1|); also Spearman(d, a).
PROTOCOL / PREDICTIONS (written before the run)
 P1 leaks (wltp iml 4 mm, 6 mm): phi > 0.6 and Spearman(d, a) < -0.5.
 P2 air-flow-sensor gains with |g - 1| >= 0.05 (both cycles): phi < 0.4.
 P3 segment-level separation: each post-onset period split into 4 consecutive segments; threshold phi = 0.5 classifies
    leak vs gain fault; accuracy reported with the share of segments per class.
 INVARIANT: nominal run 2 vs nominal run 1 (wltp): |median d| < 1% (no shift to shape).
 Pressure-sensor faults (pim, pic) reported descriptively.
Output: data/processed/p81_fault_type_airflow_signature.json"""
import os, json, numpy as np, pandas as pd
from scipy.stats import spearmanr
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
D = os.path.join(ROOT, "data", "raw", "liuice"); T0 = 135.0

def bins_of(ref):
    se = np.quantile(ref.engine_speed[ref.time > T0], np.linspace(0, 1, 13))
    pe = np.quantile(ref.intake_manifold_pressure[ref.time > T0], np.linspace(0, 1, 13))
    def f(x):
        i = np.clip(np.searchsorted(se, x.engine_speed, side="right") - 1, 0, 11)
        j = np.clip(np.searchsorted(pe, x.intake_manifold_pressure, side="right") - 1, 0, 11)
        return x.assign(bin=i * 12 + j, r=x.injected_fuel_mass / x.air_mass_flow)
    return f

def signature(ref, b, binf, nmin=30):
    agg = dict(r=("r", "median"), n=("r", "size"), a=("air_mass_flow", "median"))
    A = binf(ref[ref.time > T0]).groupby("bin").agg(**agg); B = binf(b).groupby("bin").agg(**agg)
    J = A.join(B, lsuffix="_a", rsuffix="_b", how="inner"); J = J[(J.n_a >= nmin) & (J.n_b >= nmin)]
    if len(J) < 8: return None
    d = ((J.r_b - J.r_a) / J.r_a).to_numpy(); a = J.a_a.to_numpy(); w = np.minimum(J.n_a, J.n_b).to_numpy(float)
    x = a.mean() / a; X = np.c_[np.ones_like(x), x]; W = np.sqrt(w)
    c0, c1 = np.linalg.lstsq(X * W[:, None], d * W, rcond=None)[0]
    return {"bins": int(len(J)), "median_shift_pct": round(float(np.median(d)) * 100, 2), "c0_pct": round(c0 * 100, 2), "c1_pct": round(c1 * 100, 2),
            "phi": round(abs(c1) / (abs(c0) + abs(c1) + 1e-12), 3), "spearman_d_a": round(float(spearmanr(d, a)[0]), 3)}

ld = lambda f: pd.read_csv(os.path.join(D, f))
RUNS = {"wltp": ("wltp_NF.csv", "wltp_f_{k}.csv"), "ftp75": ("ftp75city2_NF.csv", "ftp75city2_f_{k}.csv")}
KINDS = [("leak", "iml_4mm"), ("leak", "iml_6mm")] + [(t, f"{t}_{g}") for t in ("waf", "pim", "pic") for g in ("085", "090", "095", "105", "110", "115")]
res = {"runs": {}, "segments": []}
ref_w = ld("wltp_NF.csv"); res["invariant_NF2"] = signature(ref_w, ld("wltp_NF_2.csv")[lambda x: x.time > T0], bins_of(ref_w))
assert abs(res["invariant_NF2"]["median_shift_pct"]) < 1.0, res["invariant_NF2"]
for cyc, (nf, pat) in RUNS.items():
    ref = ld(nf); binf = bins_of(ref)
    for cls, k in KINDS:
        f = pat.format(k=k)
        if not os.path.exists(os.path.join(D, f)): continue
        run = ld(f); post = run[run.time > T0]
        sig = signature(ref, post, binf); res["runs"][f"{cyc}_{k}"] = {"class": cls, **sig}
        edges = np.quantile(post.time, np.linspace(0, 1, 5))
        for s in range(4):
            seg = post[(post.time >= edges[s]) & (post.time <= edges[s + 1])]
            sg = signature(ref, seg, binf, nmin=10)
            if sg: res["segments"].append({"run": f"{cyc}_{k}", "class": cls, "segment": s, **sg})
        print(cyc, k, sig, flush=True)
R = res["runs"]
leak = [v for v in R.values() if v["class"] == "leak"]
gain = [v for k, v in R.items() if v["class"] == "waf" and k[-3:] in ("085", "090", "095", "105", "110", "115") and abs(int(k[-3:]) / 100 - 1) >= 0.05]
res["P1_leaks_phi_gt_0.6_and_rho_lt_-0.5"] = all(v["phi"] > 0.6 and v["spearman_d_a"] < -0.5 for v in leak)
res["P2_gains_phi_lt_0.4"] = all(v["phi"] < 0.4 for v in gain)
S = [x for x in res["segments"] if x["class"] in ("leak", "waf")]
ok = [(x["phi"] > 0.5) == (x["class"] == "leak") for x in S]
res["P3_segment_accuracy"] = {"accuracy": round(float(np.mean(ok)), 3), "n_leak": sum(x["class"] == "leak" for x in S), "n_gain": sum(x["class"] == "waf" for x in S),
    "leak_recall": round(float(np.mean([x["phi"] > 0.5 for x in S if x["class"] == "leak"])), 3), "gain_specificity": round(float(np.mean([x["phi"] <= 0.5 for x in S if x["class"] == "waf"])), 3)}
json.dump(res, open(os.path.join(ROOT, "data", "processed", "p81_fault_type_airflow_signature.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k not in ("segments",)}, indent=1))
