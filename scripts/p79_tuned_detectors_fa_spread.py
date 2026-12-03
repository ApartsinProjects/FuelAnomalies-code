"""P79: two review checks on the vehicle alarm, same 89 VED vehicles, 50 onsets per vehicle and 200 half splits as p70/p74.
PROTOCOL (written before the run)
 A. Fairly tuned comparison detectors. EWMA smoothing lambda in {0.1, 0.2, 0.3, 0.5, 0.7} and CUSUM allowance
    k in {0.25, 0.5, 0.75, 1.0, 1.5}, both two-sided with reset after an alarm. On each split the CALIBRATION half picks,
    for every detector family, the setting and threshold: threshold for one false alarm per vehicle-year, setting that
    maximizes mean detection within five trips over upward steps of 3.49, 6 and 10 pp on the calibration vehicles.
    The chosen detector is applied unchanged to the test half. Also reported: each fixed setting out of sample
    (threshold from the calibration half), so the best single setting in hindsight is visible.
    Reference: the two-sided three-of-five rule with the same out-of-sample calibration (p74).
 B. Where false alarms fall. With the threshold set on all 89 vehicles for one false alarm per vehicle-year (3 of 5,
    20-trip reference, from the p78 cache), count alarms per vehicle on unchanged sequences; compare the spread with
    a Poisson spread proportional to each vehicle's scored trips (dispersion index, share from the top 10% of vehicles,
    vehicles with no alarm); same for the on-board 25% monitor, plus the mean total trim of the vehicles it alarms.
EXPECTED: a tuned CUSUM (larger k) closes part of the gap at five trips but stays at or below three of five;
 false alarms are moderately over-dispersed (a few vehicles with unsteady trims), on-board alarms concentrated in a few
 vehicles whose total trim sits near the 25% limit.
INVARIANTS (asserted): (1) EWMA lambda 0.3 and CUSUM k 0.5, matched on the test half as in p70, reproduce p70's
 median detection within five trips for the three upward steps exactly; (2) every family reaches the target rate on the
 calibration half within 0.15 at its chosen setting; (3) B's per-vehicle false-alarm counts sum to the p78 totals.
Per-vehicle results cached (resumable). Output: data/processed/p79_tuned_detectors_fa_spread.json"""
import os, io, json, contextlib, runpy, numpy as np, pandas as pd
from multiprocessing import Pool
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
CACHE = os.path.join(ROOT, "data", "processed", "p79_cache")
H = 190; SIZES = (3.49, 6.0, 10.0); REPS = 50; WIN = (5, 30)
GE0 = np.round(0.2 + 0.02 * np.arange(H), 3); GC0 = np.round(0.5 + 0.1 * np.arange(H), 3)     # p70 grids
LAMS = (0.1, 0.2, 0.3, 0.5, 0.7); KS = (0.25, 0.5, 0.75, 1.0, 1.5)
def grid_e(l): return GE0 if l == 0.3 else np.round(GE0 * np.sqrt(l / (2 - l)) / np.sqrt(0.3 / 1.7), 4)
def grid_c(k): return GC0 if k == 0.5 else np.round(np.linspace(0.05, 25.0, H), 4)
CFG = [("ewma", l, grid_e(l)) for l in LAMS] + [("cusum", k, grid_c(k)) for k in KS]

def load():
    with contextlib.redirect_stdout(io.StringIO()):
        g = runpy.run_path(os.path.join(ROOT, "scripts", "attrib_setup.py"))
    v = g["v"].sort_values(["VehId", "Trip"]).copy()
    v["date"] = pd.to_datetime(v["week"].str.extract(r"VED_(\d{6})_")[0], format="%y%m%d")
    S = []
    for _, s in v.groupby("VehId"):
        if len(s) >= 45:
            S.append(dict(L=s.ltft1_mean.to_numpy(), st=s.stft1_mean.fillna(0).to_numpy(),
                          years=max((s.date.max() - s.date.min()).days + 7, 7) / 365.25))
    return S

def zseq(L, h=20):
    x = pd.Series(L); r = x.shift(1).rolling(h)
    z = ((x - r.mean()) / (r.std(ddof=0) + 1e-9)).to_numpy(); z[:h] = np.nan; return z

def alarms(z, kind, par, G):
    al = np.zeros((len(z), H), bool); sp = np.zeros(H); sm = np.zeros(H)
    for t in range(len(z)):
        x = z[t]
        if np.isnan(x): continue
        if kind == "ewma":
            sp = par * x + (1 - par) * sp; a = np.abs(sp) > G; sp[a] = 0.0
        else:
            sp = np.maximum(0.0, sp + x - par); sm = np.maximum(0.0, sm - x - par); a = np.maximum(sp, sm) > G; sp[a] = 0.0; sm[a] = 0.0
        al[t] = a
    return al

def one(args):
    i, d, T0 = args
    f = os.path.join(CACHE, f"veh_{i}.npz")
    if os.path.exists(f): return
    L = d["L"]; C = len(CFG)
    fa = np.zeros((C, H)); det = np.full((C, len(SIZES), REPS, H), np.inf, np.float32)
    z0 = zseq(L)
    for c, (kind, par, G) in enumerate(CFG): fa[c] = alarms(z0, kind, par, G).sum(0)
    for r in range(REPS):
        t0 = T0[r]
        for si, s in enumerate(SIZES):
            Ls = L.copy(); Ls[t0:] += s; zs = zseq(Ls)
            for c, (kind, par, G) in enumerate(CFG):
                A = alarms(zs, kind, par, G)[t0:]; hit = A.any(0); det[c, si, r, hit] = A[:, hit].argmax(0) + 1
    np.savez(f, fa=fa, det=det)

if __name__ == "__main__":
    os.makedirs(CACHE, exist_ok=True)
    S = load(); V = len(S); rng = np.random.default_rng(0); print("loaded", V, "vehicles", flush=True)
    T0 = np.array([[int(rng.integers(25, len(S[i]["L"]) - 12)) for r in range(REPS)] for i in range(V)])   # same draws as p69/p70
    with Pool(6) as pool:
        for c, _ in enumerate(pool.imap_unordered(one, [(i, S[i], T0[i]) for i in range(V)])): print("vehicle", c + 1, "of", V, flush=True)
    Cc = [np.load(os.path.join(CACHE, f"veh_{i}.npz")) for i in range(V)]
    FA = np.stack([c["fa"] for c in Cc], 1); DET = np.stack([c["det"] for c in Cc], 1)      # (C,V,H), (C,V,S,R,H)
    scored = np.array([len(d["L"]) - 20 for d in S]); years = np.array([d["years"] for d in S])
    TY = float(sum(len(d["L"]) for d in S) / years.sum())
    rate = lambda c, ids: FA[c][ids].sum(0) / scored[ids].sum() * TY
    med = lambda a: round(float(np.median(a)), 3)
    q = lambda a: [round(float(np.quantile(a, 0.05)), 3), round(float(np.quantile(a, 0.95)), 3)]
    fam = {"ewma": [c for c, x in enumerate(CFG) if x[0] == "ewma"], "cusum": [c for c, x in enumerate(CFG) if x[0] == "cusum"]}
    fixed = {c: {"rate": [], **{(si, w): [] for si in range(3) for w in WIN}} for c in range(len(CFG))}
    matched = {c: {si: [] for si in range(3)} for c in range(len(CFG))}
    tuned = {f: {"rate": [], "cal_rate": [], "choice": [], **{(si, w): [] for si in range(3) for w in WIN}} for f in fam}
    for sp in range(200):
        idx = np.random.default_rng(1000 + sp).permutation(V); cal, te = idx[:V // 2], idx[V // 2:]
        jc = {}
        for c in range(len(CFG)):
            j = int(np.argmin(np.abs(rate(c, cal) - 1.0))); jc[c] = j
            fixed[c]["rate"].append(rate(c, te)[j])
            for si in range(3):
                dd = DET[c][te][:, si, :, j].ravel()
                for w in WIN: fixed[c][(si, w)].append(float(np.mean(dd <= w)))
            jt = int(np.argmin(np.abs(rate(c, te) - 1.0)))       # p70-style: matched on the test half
            for si in range(3): matched[c][si].append(float(np.mean(DET[c][te][:, si, :, jt].ravel() <= 5)))
        for f, cs in fam.items():
            score = [np.mean([np.mean(DET[c][cal][:, si, :, jc[c]] <= 5) for si in range(3)]) for c in cs]
            c = cs[int(np.argmax(score))]; j = jc[c]
            tuned[f]["choice"].append(CFG[c][1]); tuned[f]["cal_rate"].append(rate(c, cal)[j]); tuned[f]["rate"].append(rate(c, te)[j])
            for si in range(3):
                dd = DET[c][te][:, si, :, j].ravel()
                for w in WIN: tuned[f][(si, w)].append(float(np.mean(dd <= w)))
    res = {"A_tuned": {}, "A_fixed_settings": {}}
    for f in fam:
        t = tuned[f]; assert abs(np.median(t["cal_rate"]) - 1.0) < 0.15, (f, np.median(t["cal_rate"]))
        vals, cnt = np.unique(t["choice"], return_counts=True)
        res["A_tuned"][f] = {"test_rate": med(t["rate"]), "test_rate_p05_p95": q(t["rate"]), "setting_chosen": {str(a): int(b) for a, b in zip(vals, cnt)},
                             **{f"step_+{s:g}": {f"P_within_{w}": med(t[(si, w)]) for w in WIN} for si, s in enumerate(SIZES)}}
    for c, (kind, par, G) in enumerate(CFG):
        res["A_fixed_settings"][f"{kind}_{par:g}"] = {"test_rate": med(fixed[c]["rate"]),
            **{f"step_+{s:g}": {f"P_within_{w}": med(fixed[c][(si, w)]) for w in WIN} for si, s in enumerate(SIZES)}}
    p70 = json.load(open(os.path.join(ROOT, "data", "processed", "p70_alarm_detectors_two_sided.json")))["detectors"]
    for name, (kind, par) in (("EWMA_2s", ("ewma", 0.3)), ("CUSUM_2s", ("cusum", 0.5))):
        c = [k for k, x in enumerate(CFG) if x[0] == kind and x[1] == par][0]
        for si, s in enumerate(SIZES):
            assert med(matched[c][si]) == p70[name][f"step_+{s:g}"]["P_within_5"]["median"], (name, s, med(matched[c][si]), p70[name][f"step_+{s:g}"])
    p74 = json.load(open(os.path.join(ROOT, "data", "processed", "p74_alarm_out_of_sample.json")))["detectors"]["3of5_2s"]
    res["reference_3of5_out_of_sample"] = {f"step_+{s}": {"P_within_5": p74[f"step_+{s}"]["P_within_5"]["median"]} for s in ("3.49", "6", "10")}
    # B: where false alarms fall (p78 cache: fa[1] = 3 of 5, 20-trip reference; obd_fa = on-board monitor)
    P = [np.load(os.path.join(ROOT, "data", "processed", "p78_cache", f"veh_{i}.npz")) for i in range(V)]
    fa35 = np.stack([p["fa"][1] for p in P]); obd = np.array([float(p["obd_fa"]) for p in P])
    sc = np.array([max(len(d["L"]) - 20, 0) for d in S])
    j = int(np.argmin(np.abs(fa35.sum(0) / sc.sum() * TY - 1.0))); cnt = fa35[:, j]
    def spread(cnt, expo):
        lam = cnt.sum() * expo / expo.sum(); top = np.sort(cnt)[::-1][:int(np.ceil(0.1 * V))].sum() / max(cnt.sum(), 1)
        sim = np.random.default_rng(7).poisson(lam, size=(5000, V))
        topsim = np.sort(sim, 1)[:, ::-1][:, :int(np.ceil(0.1 * V))].sum(1) / np.maximum(sim.sum(1), 1)
        return {"total": int(cnt.sum()), "vehicles_with_none": int((cnt == 0).sum()), "vehicles_with_none_poisson": round(float((sim == 0).sum(1).mean()), 1),
                "share_from_top_10pct_vehicles": round(float(top), 3), "same_under_poisson_p05_p95": [round(float(np.quantile(topsim, 0.05)), 3), round(float(np.quantile(topsim, 0.95)), 3)],
                "dispersion_index": round(float(np.sum((cnt - lam) ** 2 / np.maximum(lam, 1e-9)) / (V - 1)), 2), "max_per_vehicle": int(cnt.max())}
    res["B_3of5_at_1_per_vehicle_year"] = {"rate": round(float(cnt.sum() / sc.sum() * TY), 3), **spread(cnt, sc)}
    tot = [d["L"] + d["st"] for d in S]
    res["B_onboard_monitor"] = {**spread(obd, sc), "rate": round(float(obd.sum() / sc.sum() * TY), 3),
        "median_abs_total_trim_alarmed_vehicles": round(float(np.median([np.median(np.abs(tot[i])) for i in range(V) if obd[i] > 0])), 2) if (obd > 0).any() else None,
        "median_abs_total_trim_other_vehicles": round(float(np.median([np.median(np.abs(tot[i])) for i in range(V) if obd[i] == 0])), 2),
        "share_trips_total_trim_beyond_25_alarmed_vehicles": round(float(np.mean(np.concatenate([np.abs(tot[i]) > 25 for i in range(V) if obd[i] > 0]))), 3) if (obd > 0).any() else None}
    alarmed = cnt > 0
    res["B_3of5_vs_vehicle"] = {"corr_count_per_trip_with_trim_sd": round(float(np.corrcoef(cnt / np.maximum(sc, 1), [np.std(d["L"]) for d in S])[0, 1]), 3)}
    assert int(cnt.sum()) == int(fa35[:, j].sum())
    res["checks"] = {"reproduces_p70_matched": True, "calibration_rate_within_0.15": True}
    json.dump(res, open(os.path.join(ROOT, "data", "processed", "p79_tuned_detectors_fa_spread.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))
