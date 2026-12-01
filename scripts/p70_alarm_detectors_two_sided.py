"""P70: vehicle-level alarm on the trim axis: two-sided rules, EWMA and CUSUM, downward faults, gradual onsets and
the never-detected share, at a matched realized rate of one false alarm per calendar vehicle-year.
Semi-synthetic: real VED trim sequences (as p69: vehicles with >= 45 trim-covered trips, causal 20-trip reference);
a fueling fault is a trim offset added from a random trip (50 onsets per vehicle, the same onsets as p69).
PROTOCOL (written before the run)
 Detectors, each over its own threshold grid:
  kofn 3 of 5 one-sided up (the p69 headline rule, reference), 1 of 1 two-sided, 3 of 5 two-sided (|z| > h),
  EWMA two-sided (lambda 0.3, |e| > h, reset after alarm), CUSUM two-sided (k 0.5, max(S+, S-) > h, reset).
 Scenarios: step of +3.49, +6, +10, -3.49, -6, -10 pp; ramp reaching +6 pp linearly over 10 trips.
 200 half splits of the vehicles (seeds as p69); on each held-out half every detector's threshold is set so that
 its realized rate on unchanged sequences is one false alarm per calendar vehicle-year; detection = share of onsets
 alarmed within 5, 10 and 30 trips; never detected = no alarm within 30 trips (or before the sequence ends).
EXPECTED: two-sided rules lose a few points on upward steps against the one-sided rule and detect downward steps
 about as well as upward ones; EWMA and CUSUM match or exceed 3 of 5 on small steps; the one-sided rule detects
 downward steps at about its false-alarm level.
INVARIANTS (asserted): (1) the one-sided 3 of 5 rule reproduces p69 (median detection of +3.49 pp within 5 trips
 within 0.01 of the p69 value); (2) the matched rate is within 0.15 of the target for every detector; (3) detection
 does not decrease with horizon or with step size; (4) the one-sided rule detects -10 pp within 5 trips in < 5%.
Per-vehicle results are cached (resumable). Output: data/processed/p70_alarm_detectors_two_sided.json"""
import os, io, json, contextlib, runpy, numpy as np, pandas as pd
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); rng = np.random.default_rng(0)
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path(os.path.join(ROOT, "scripts", "attrib_setup.py"))
v = g["v"].sort_values(["VehId", "Trip"]).copy()
v["date"] = pd.to_datetime(v["week"].str.extract(r"VED_(\d{6})_")[0], format="%y%m%d")
seqs, years = [], []
for _, s in v.groupby("VehId"):
    if len(s) >= 45:
        seqs.append(s["ltft1_mean"].to_numpy()); years.append(max((s.date.max() - s.date.min()).days + 7, 7) / 365.25)
years = np.array(years); V = len(seqs); TRIPS_YEAR = float(sum(len(L) for L in seqs) / years.sum())
H = 190
GK = np.round(0.3 + 0.025 * np.arange(H), 3)          # k-of-n flag thresholds (0.3 to 5.025; same spacing as p69)
GE = np.round(0.2 + 0.02 * np.arange(H), 3)           # EWMA
GC = np.round(0.5 + 0.1 * np.arange(H), 3)            # CUSUM
DET = (("3of5_up", "kofn", 3, 5, False, GK), ("1of1_2s", "kofn", 1, 1, True, GK), ("3of5_2s", "kofn", 3, 5, True, GK),
       ("EWMA_2s", "ewma", 0, 0, True, GE), ("CUSUM_2s", "cusum", 0, 0, True, GC))
SCEN = (("step", 3.49), ("step", 6.0), ("step", 10.0), ("step", -3.49), ("step", -6.0), ("step", -10.0), ("ramp10", 6.0))
REPS = 50; NSPLIT = 200; TARGET = 1.0; WIN = (5, 10, 30)
def zseq(L):
    z = np.full(len(L), np.nan)
    for t in range(20, len(L)):
        r = L[t - 20:t]; z[t] = (L[t] - r.mean()) / (r.std() + 1e-9)
    return z
def alarms(z, kind, k, n, two, G):
    """Alarm indicator for every threshold of G at once: array (T, H)."""
    al = np.zeros((len(z), H), bool)
    if kind == "kofn": buf = np.zeros((H, n), bool)
    else: sp = np.zeros(H); sm = np.zeros(H)
    for t in range(len(z)):
        x = z[t]
        if np.isnan(x): continue
        if kind == "kofn":
            if n > 1: buf[:, :-1] = buf[:, 1:]
            buf[:, -1] = (abs(x) if two else x) > G; a = buf.sum(1) >= k; buf[a] = False
        elif kind == "ewma":
            sp = 0.3 * x + 0.7 * sp; a = np.abs(sp) > G; sp[a] = 0.0
        else:
            sp = np.maximum(0.0, sp + x - 0.5); sm = np.maximum(0.0, sm - x - 0.5); a = np.maximum(sp, sm) > G; sp[a] = 0.0; sm[a] = 0.0
        al[t] = a
    return al
def scalar(z, kind, k, n, two, h):
    al = np.zeros(len(z), bool); buf = []; sp = sm = 0.0
    for t in range(len(z)):
        x = z[t]
        if np.isnan(x): continue
        if kind == "kofn":
            buf.append((abs(x) if two else x) > h); buf = buf[-n:]
            if sum(buf) >= k: al[t] = True; buf = []
        elif kind == "ewma":
            sp = 0.3 * x + 0.7 * sp
            if abs(sp) > h: al[t] = True; sp = 0.0
        else:
            sp = max(0.0, sp + x - 0.5); sm = max(0.0, sm - x - 0.5)
            if max(sp, sm) > h: al[t] = True; sp = sm = 0.0
    return al
Z = [zseq(L) for L in seqs]; scored = np.array([(~np.isnan(z)).sum() for z in Z])
for (name, kind, k, n, two, G) in DET:                 # vectorized simulation equals the scalar rule
    for i in (0, V // 2, V - 1):
        A = alarms(Z[i], kind, k, n, two, G)
        for j in (20, 60, 100, 160): assert (A[:, j] == scalar(Z[i], kind, k, n, two, G[j])).all(), (name, i, j)
T0 = np.array([[int(rng.integers(25, len(seqs[i]) - 12)) for r in range(REPS)] for i in range(V)])   # same draws as p69
CACHE = os.path.join(ROOT, "data", "processed", "p70_cache"); os.makedirs(CACHE, exist_ok=True)
FA = np.zeros((len(DET), V, H)); D = np.full((len(DET), len(SCEN), V, REPS, H), np.inf, dtype=np.float32)
for i in range(V):
    f = os.path.join(CACHE, f"veh_{i}.npz")
    if os.path.exists(f):
        c = np.load(f); FA[:, i] = c["fa"]; D[:, :, i] = c["d"]; continue
    L = seqs[i]
    for p, (name, kind, k, n, two, G) in enumerate(DET): FA[p, i] = alarms(Z[i], kind, k, n, two, G).sum(0)
    for r in range(REPS):
        t0 = T0[i, r]
        for si, (shape, s) in enumerate(SCEN):
            Ls = L.copy()
            if shape == "step": Ls[t0:] += s
            else: Ls[t0:] += s * np.minimum(np.arange(1, len(L) - t0 + 1) / 10.0, 1.0)
            zs = zseq(Ls)
            for p, (name, kind, k, n, two, G) in enumerate(DET):
                A = alarms(zs, kind, k, n, two, G)[t0:]; hit = A.any(0); D[p, si, i, r, hit] = A[:, hit].argmax(0) + 1
    np.savez(f, fa=FA[:, i], d=D[:, :, i]); print("vehicle", i + 1, "of", V, flush=True)
def rate(p, ids): return FA[p][ids].sum(0) / scored[ids].sum() * TRIPS_YEAR
def summ(a):
    a = np.asarray(a, float); return {"median": round(float(np.median(a)), 3), "p05": round(float(np.quantile(a, 0.05)), 3), "p95": round(float(np.quantile(a, 0.95)), 3)}
rec = {p: {"rate": [], "h": [], **{(si, w): [] for si in range(len(SCEN)) for w in WIN}} for p in range(len(DET))}
for sp in range(NSPLIT):
    r = np.random.default_rng(1000 + sp); idx = r.permutation(V); te = idx[V // 2:]
    for p in range(len(DET)):
        rt = rate(p, te); j = int(np.argmin(np.abs(rt - TARGET))); rec[p]["rate"].append(rt[j]); rec[p]["h"].append(DET[p][5][j])
        for si in range(len(SCEN)):
            d = D[p, si][te][:, :, j].ravel()
            for w in WIN: rec[p][(si, w)].append(float(np.mean(d <= w)))
out = {"vehicles": V, "splits": NSPLIT, "onsets_per_vehicle": REPS, "trips_per_calendar_vehicle_year": round(TRIPS_YEAR, 1),
       "target_false_alarms_per_vehicle_year": TARGET, "detectors": {}}
for p, det in enumerate(DET):
    o = {"false_alarms_per_vehicle_year": summ(rec[p]["rate"]), "threshold": summ(rec[p]["h"])}
    assert abs(np.median(rec[p]["rate"]) - TARGET) < 0.15, (det[0], np.median(rec[p]["rate"]))
    for si, (shape, s) in enumerate(SCEN):
        o[f"{shape}_{s:+g}"] = {**{f"P_within_{w}": summ(rec[p][(si, w)]) for w in WIN}, "never_within_30": summ(1 - np.array(rec[p][(si, 30)]))}
        assert all(a <= b + 1e-12 for a, b in zip(rec[p][(si, 5)], rec[p][(si, 10)])) and all(a <= b + 1e-12 for a, b in zip(rec[p][(si, 10)], rec[p][(si, 30)]))
    for w in WIN:
        trios = ((0, 1, 2), (3, 4, 5)) if det[4] else ((0, 1, 2),)
        for trio in trios:
            assert all(a <= b + 1e-12 and b <= c + 1e-12 for a, b, c in zip(*(rec[p][(si, w)] for si in trio))), (det[0], w, trio)
    out["detectors"][det[0]] = o
p69 = json.load(open(os.path.join(ROOT, "data", "processed", "p69_vehicle_alarm_policy.json")))["matched"]["3_of_5"]["step_3.49"]["P_within_5"]["median"]
mine = out["detectors"]["3of5_up"]["step_+3.49"]["P_within_5"]["median"]; out["invariant_reproduces_p69"] = {"p69": p69, "p70": mine}
assert abs(p69 - mine) < 0.01, (p69, mine)
assert out["detectors"]["3of5_up"]["step_-10"]["P_within_5"]["median"] < 0.05
out["paired_gain_over_3of5_2s"] = {}
for p, det in enumerate(DET):
    if det[0] != "3of5_2s":
        out["paired_gain_over_3of5_2s"][det[0]] = {}
        for si, (shape, s) in enumerate(SCEN):
            gd = np.array(rec[p][(si, 5)]) - np.array(rec[2][(si, 5)])
            out["paired_gain_over_3of5_2s"][det[0]][f"{shape}_{s:+g}_within_5"] = {**summ(gd), "share_of_splits_positive": round(float(np.mean(gd > 0)), 3)}
json.dump(out, open(os.path.join(ROOT, "data", "processed", "p70_alarm_detectors_two_sided.json"), "w"), indent=1)
for name, o in out["detectors"].items():
    print(name, "rate", o["false_alarms_per_vehicle_year"]["median"], {k: (x["P_within_5"]["median"], x["P_within_10"]["median"], x["never_within_30"]["median"]) for k, x in o.items() if isinstance(x, dict) and "P_within_5" in x}, flush=True)
print("done")
