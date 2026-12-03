"""P78: three review checks on the vehicle-level trim alarm, on the same 89 VED vehicles, onsets and 200 half splits as
p70/p74, all thresholds set out of sample (calibration half -> test half) at one false alarm per calendar vehicle-year.
PROTOCOL (written before the run)
 A. Leak-shaped fault. A fixed unmetered-air leak raises the trim in inverse proportion to air flow (the Opel road car:
    +29.7% at idle to +3.9% at high air flow). From the onset, trip t of a vehicle gets offset s * w_t, with
    w_t = (1/q_t) / mean over that vehicle's trips of (1/q_t), q_t = trip fuel per minute (air-flow proxy, Eq. 1),
    w clipped to [0.2, 5], so the vehicle-average offset is about s. Sizes s = 3.49, 6, 10 pp, upward only.
 B. Standard on-board monitor baseline. A lean/rich code is set when the total trim (mean STFT + mean LTFT of the trip,
    plus the injected offset) exceeds +/-25% on two consecutive trips (a two-trip confirmation, typical of the
    fuel-system monitor). Fixed limit, no calibration: its realized false-alarm rate is reported as is.
 C. Persistence rule and history sensitivity (two-sided, flat steps): k of n in {2 of 3, 3 of 5, 4 of 6, 5 of 8} with
    a 20-trip history, and 3 of 5 with 10- and 40-trip histories.
 Detection = share of onsets alarmed within 5 and 30 trips (medians over splits).
EXPECTED: leak-shaped detection a little below flat steps of the same mean size (most trips run above idle);
 the on-board monitor catches 10-pp steps rarely within five trips at a near-zero false-alarm rate; k-of-n choices within
 a few points of each other, longer histories slightly better on small steps.
INVARIANTS (asserted): (1) the 3-of-5, 20-trip, flat-step cells reproduce p74 exactly (P_within_5 medians);
 (2) with s = 0 the leak scenario equals the unchanged sequence (no alarms beyond the false-alarm count);
 (3) leak weights average 1 per vehicle within 0.05 before clipping effects (reported).
Per-vehicle results cached (resumable). Output: data/processed/p78_alarm_shapes_rules_obd.json"""
import os, io, json, contextlib, runpy, numpy as np, pandas as pd
from multiprocessing import Pool
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
CACHE = os.path.join(ROOT, "data", "processed", "p78_cache")
H = 190; GK = np.round(0.3 + 0.025 * np.arange(H), 3)
RULES = (("2of3", 2, 3, 20), ("3of5", 3, 5, 20), ("4of6", 4, 6, 20), ("5of8", 5, 8, 20), ("3of5_h10", 3, 5, 10), ("3of5_h40", 3, 5, 40))
SIZES = (3.49, 6.0, 10.0); REPS = 50; WIN = (5, 30)

def load():
    with contextlib.redirect_stdout(io.StringIO()):
        g = runpy.run_path(os.path.join(ROOT, "scripts", "attrib_setup.py"))
    v = g["v"].sort_values(["VehId", "Trip"]).copy()
    v["date"] = pd.to_datetime(v["week"].str.extract(r"VED_(\d{6})_")[0], format="%y%m%d")
    S = []
    for _, s in v.groupby("VehId"):
        if len(s) >= 45:
            q = (s.fuel_L / s.dur_min).to_numpy(); inv = 1 / q; w = inv / inv.mean()
            S.append(dict(L=s.ltft1_mean.to_numpy(), st=s.stft1_mean.fillna(0).to_numpy(), w=np.clip(w, 0.2, 5.0), wraw_mean=float(w.mean()),
                          years=max((s.date.max() - s.date.min()).days + 7, 7) / 365.25))
    return S

def zseq(L, h):
    x = pd.Series(L); r = x.shift(1).rolling(h)
    z = ((x - r.mean()) / (r.std(ddof=0) + 1e-9)).to_numpy(); z[:h] = np.nan; return z

def kofn(z, k, n):
    al = np.zeros((len(z), H), bool); buf = np.zeros((H, n), bool)
    for t in range(len(z)):
        if np.isnan(z[t]): continue
        if n > 1: buf[:, :-1] = buf[:, 1:]
        buf[:, -1] = abs(z[t]) > GK; a = buf.sum(1) >= k; buf[a] = False; al[t] = a
    return al

def obd(total):
    al = np.zeros(len(total), bool); prev = False
    for t in range(len(total)):
        cur = abs(total[t]) > 25.0
        if cur and prev: al[t] = True; prev = False
        else: prev = cur
    return al

def one(args):
    i, d, T0 = args
    f = os.path.join(CACHE, f"veh_{i}.npz")
    if os.path.exists(f): return
    L, st, w = d["L"], d["st"], d["w"]; R = len(RULES)
    fa = np.zeros((R, H)); det = np.full((R, len(SIZES), REPS, H), np.inf, np.float32)        # C: flat two-sided steps
    fa_leak = np.zeros(H); det_leak = np.full((len(SIZES), REPS, H), np.inf, np.float32)      # A: 3of5, h20, leak shape
    obd_fa = int(obd(L + st)[20:].sum()); det_obd = np.full((len(SIZES), REPS), np.inf, np.float32)   # B
    for p, (_, k, n, h) in enumerate(RULES): fa[p] = kofn(zseq(L, h), k, n).sum(0)
    fa_leak[:] = fa[1]
    for r in range(REPS):
        t0 = T0[r]
        for si, s in enumerate(SIZES):
            Ls = L.copy(); Ls[t0:] += s
            for p, (_, k, n, h) in enumerate(RULES):
                A = kofn(zseq(Ls, h), k, n)[t0:]; hit = A.any(0); det[p, si, r, hit] = A[:, hit].argmax(0) + 1
            Ll = L.copy(); Ll[t0:] += s * w[t0:]
            A = kofn(zseq(Ll, 20), 3, 5)[t0:]; hit = A.any(0); det_leak[si, r, hit] = A[:, hit].argmax(0) + 1
            a = obd(Ls + st)[t0:]
            if a.any(): det_obd[si, r] = a.argmax() + 1
    if True:   # invariant 2: zero-size leak equals the unchanged sequence
        Ll = L.copy(); Ll[T0[0]:] += 0.0 * w[T0[0]:]; assert (kofn(zseq(Ll, 20), 3, 5).sum(0) == fa[1]).all()
    np.savez(f, fa=fa, det=det, fa_leak=fa_leak, det_leak=det_leak, obd_fa=obd_fa, det_obd=det_obd)

if __name__ == "__main__":
    os.makedirs(CACHE, exist_ok=True)
    S = load(); V = len(S); rng = np.random.default_rng(0); print('loaded', V, 'vehicles', flush=True)
    T0 = np.array([[int(rng.integers(25, len(S[i]["L"]) - 12)) for r in range(REPS)] for i in range(V)])   # same draws as p69/p70
    with Pool(6) as pool:
        for c, _ in enumerate(pool.imap_unordered(one, [(i, S[i], T0[i]) for i in range(V)])): print('vehicle', c + 1, 'of', V, flush=True)
    C = [np.load(os.path.join(CACHE, f"veh_{i}.npz")) for i in range(V)]
    scored = {h: np.array([max(len(d["L"]) - h, 0) for d in S]) for h in (10, 20, 40)}
    years = np.array([d["years"] for d in S]); TRIPS_YEAR = float(sum(len(d["L"]) for d in S) / years.sum())
    def rate(fa_rows, ids, h): return fa_rows[ids].sum(0) / scored[h][ids].sum() * TRIPS_YEAR
    FA = np.stack([c["fa"] for c in C], 1)            # (R, V, H)
    DET = np.stack([c["det"] for c in C], 1)          # (R, V, S, REPS, H)
    DL = np.stack([c["det_leak"] for c in C], 0)      # (V, S, REPS, H)
    DO = np.stack([c["det_obd"] for c in C], 0)       # (V, S, REPS)
    OFA = np.array([float(c["obd_fa"]) for c in C])
    res = {"rules": {}, "leak_3of5": {}, "obd_monitor": {}}
    acc = {p: {"rate": [], **{(si, w): [] for si in range(3) for w in WIN}} for p in range(len(RULES))}
    accL = {(si, w): [] for si in range(3) for w in WIN}; accO = {"rate": [], **{(si, w): [] for si in range(3) for w in WIN}}
    for sp in range(200):
        idx = np.random.default_rng(1000 + sp).permutation(V); cal, te = idx[:V // 2], idx[V // 2:]
        for p, (_, k, n, h) in enumerate(RULES):
            j = int(np.argmin(np.abs(rate(FA[p], cal, h) - 1.0))); acc[p]["rate"].append(rate(FA[p], te, h)[j])
            for si in range(3):
                dd = DET[p][te][:, si, :, j].ravel()
                for w in WIN: acc[p][(si, w)].append(float(np.mean(dd <= w)))
            if RULES[p][0] == "3of5":
                for si in range(3):
                    dd = DL[te][:, si, :, j].ravel()
                    for w in WIN: accL[(si, w)].append(float(np.mean(dd <= w)))
        accO["rate"].append(OFA[te].sum() / scored[20][te].sum() * TRIPS_YEAR)
        for si in range(3):
            dd = DO[te][:, si, :].ravel()
            for w in WIN: accO[(si, w)].append(float(np.mean(dd <= w)))
    med = lambda a: round(float(np.median(a)), 3)
    for p, (name, k, n, h) in enumerate(RULES):
        res["rules"][name] = {"test_rate": med(acc[p]["rate"]), **{f"step_+{s:g}": {f"P_within_{w}": med(acc[p][(si, w)]) for w in WIN} for si, s in enumerate(SIZES)}}
    res["leak_3of5"] = {f"leak_{s:g}": {f"P_within_{w}": med(accL[(si, w)]) for w in WIN} for si, s in enumerate(SIZES)}
    res["obd_monitor"] = {"test_rate": med(accO["rate"]), **{f"step_+{s:g}": {f"P_within_{w}": med(accO[(si, w)]) for w in WIN} for si, s in enumerate(SIZES)}}
    res["leak_weight_mean_before_clip"] = {"min": round(min(d["wraw_mean"] for d in S), 3), "max": round(max(d["wraw_mean"] for d in S), 3)}
    res["false_alarms_per_1000_trips_at_1_per_vehicle_year"] = round(1000 / TRIPS_YEAR, 2); res["trips_per_vehicle_year"] = round(TRIPS_YEAR, 1)
    p74 = json.load(open(os.path.join(ROOT, "data", "processed", "p74_alarm_out_of_sample.json")))["detectors"]["3of5_2s"]
    for s in ("3.49", "6", "10"):
        assert res["rules"]["3of5"][f"step_+{s}"]["P_within_5"] == p74[f"step_+{s}"]["P_within_5"]["median"], (s, res["rules"]["3of5"], p74[f"step_+{s}"])
    res["checks"] = {"reproduces_p74": True, "zero_leak_equals_unchanged": True}
    json.dump(res, open(os.path.join(ROOT, "data", "processed", "p78_alarm_shapes_rules_obd.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))
