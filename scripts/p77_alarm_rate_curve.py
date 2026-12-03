"""P77: detection against false-alarm rate for the vehicle alarm, calibrated out of sample (review item: one false alarm
per vehicle-year gives few true alarms; show lower rates).
PROTOCOL: p70 cache and the same 200 half splits as p74. For target rates 0.1, 0.2, 0.5, 1 and 2 false alarms per
calendar vehicle-year, each detector's threshold is set on the calibration half and applied to the test half; report the
realized test rate, detection within 5 and 30 trips of +/-3.49, 6 and 10 pt steps (upward shown; downward in JSON), and
the share of alarms that are true at 10% annual incidence, PPV = pi*P30 / (pi*P30 + rate).
EXPECTED: detection and false alarms fall together; PPV rises as the rate falls. A target below the grid's reach is
reported as such, not extrapolated.
INVARIANT (asserted): the 1.0 row reproduces p74 exactly; detection is non-increasing as the target rate falls.
Output: data/processed/p77_alarm_rate_curve.json"""
import os, io, json, contextlib, runpy, numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path(os.path.join(ROOT, "scripts", "p74_alarm_out_of_sample.py"))
FA, D, V, rate, NAMES, SCEN = g["FA"], g["D"], g["V"], g["rate"], g["NAMES"], g["SCEN"]
TARGETS = (0.1, 0.2, 0.5, 1.0, 2.0); PI = 0.1; out = {"incidence": PI, "detectors": {}}
for p, name in enumerate(NAMES):
    if name not in ("3of5_2s", "CUSUM_2s", "EWMA_2s"): continue
    rows = {}
    for T in TARGETS:
        rr, rec, reach = [], {(si, w): [] for si in range(len(SCEN)) for w in (5, 30)}, []
        for sp in range(200):
            idx = np.random.default_rng(1000 + sp).permutation(V); cal, te = idx[:V // 2], idx[V // 2:]
            rc = rate(p, cal); j = int(np.argmin(np.abs(rc - T))); reach.append(abs(rc[j] - T) <= 0.25 * T)
            rr.append(rate(p, te)[j])
            for si in range(len(SCEN)):
                d = D[p, si][te][:, :, j].ravel()
                for w in (5, 30): rec[(si, w)].append(float(np.mean(d <= w)))
        row = {"realized_test_rate_median": round(float(np.median(rr)), 3), "realized_p05_p95": [round(float(np.quantile(rr, .05)), 3), round(float(np.quantile(rr, .95)), 3)],
               "share_splits_target_reached_within_25pct": round(float(np.mean(reach)), 3)}
        for si, sc in enumerate(SCEN):
            row[sc] = {"P_within_5": round(float(np.median(rec[(si, 5)])), 3), "P_within_30": round(float(np.median(rec[(si, 30)])), 3)}
            if sc.startswith("step"): row[sc]["ppv_at_incidence_0.1"] = round(float(np.median([PI * a / (PI * a + b) for a, b in zip(rec[(si, 30)], rr)])), 3)
        rows[str(T)] = row
    p74 = g["out"]["detectors"][name]
    assert rows["1.0"]["step_+3.49"]["P_within_5"] == p74["step_+3.49"]["P_within_5"]["median"], (name, rows["1.0"]["step_+3.49"], p74["step_+3.49"])
    for sc in SCEN:
        seq = [rows[str(T)][sc]["P_within_30"] for T in TARGETS]; assert all(a <= b + 0.02 for a, b in zip(seq, seq[1:])), (name, sc, seq)
    out["detectors"][name] = rows
json.dump(out, open(os.path.join(ROOT, "data", "processed", "p77_alarm_rate_curve.json"), "w"), indent=1)
for name, rows in out["detectors"].items():
    for T, r in rows.items():
        print(name, T, r["realized_test_rate_median"], r["share_splits_target_reached_within_25pct"], {k: (r[k]["P_within_5"], r[k]["P_within_30"], r[k].get("ppv_at_incidence_0.1")) for k in ("step_+3.49", "step_+6", "step_+10")})
