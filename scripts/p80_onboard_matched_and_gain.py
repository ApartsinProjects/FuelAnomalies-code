"""P80: two review checks on the vehicle alarm, same 89 VED vehicles, 50 onsets per vehicle and 200 half splits as p74/p78.
PROTOCOL (written before the run)
 A. On-board monitor at the matched false-alarm rate. The fuel-system monitor of p78 (total trim = trip mean STFT + LTFT
    beyond a limit on two consecutive trips, reset after a code) with its limit set on the calibration half for one
    false alarm per vehicle-year (grid 5% to 40% in steps of 0.25%) and applied to the test half; detection of
    upward steps of 3.49, 6 and 10 pp added to the long-term trim.
 B. Bench-to-road gain. If a road car's long-term trim moves by only a fraction g of the bench shift, the faults of
    3.49, 6 and 10 pp appear as g times those sizes. Detection of the two-sided three-of-five rule (20-trip reference,
    threshold from the calibration half at one false alarm per vehicle-year) for g = 0.5 and 0.75.
 Detection = share of onsets alarmed within 5 and 30 trips (medians over splits).
EXPECTED: the matched on-board limit sits near 20% and still detects few steps, because a fixed absolute limit is
 dominated by vehicles whose healthy trim sits high; detection falls steeply with g for the smallest fault.
INVARIANTS (asserted): (1) at the 25% limit the on-board false-alarm counts and detection equal p78 exactly;
 (2) g = 1 rows (sizes 3.49, 6, 10) reproduce p78's three-of-five P_within_5 exactly; (3) detection does not
 decrease with step size.
Per-vehicle results cached (resumable). Output: data/processed/p80_onboard_matched_and_gain.json"""
import os, sys, json, numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p78_alarm_shapes_rules_obd import load, zseq, kofn, obd, H, REPS
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
CACHE = os.path.join(ROOT, "data", "processed", "p80_cache")
LIM = np.round(5.0 + 0.25 * np.arange(141), 2); J25 = int(np.where(LIM == 25.0)[0][0])
OSIZES = (3.49, 6.0, 10.0)
GAINS = (0.5, 0.75, 1.0); GSIZES = tuple(sorted({round(g * s, 4) for g in GAINS for s in OSIZES}))
WIN = (5, 30)

def obd_grid(total):
    al = np.zeros((len(total), len(LIM)), bool); prev = np.zeros(len(LIM), bool)
    for t in range(len(total)):
        cur = abs(total[t]) > LIM; a = cur & prev; al[t] = a; prev = cur & ~a
    return al

def one(args):
    i, d, T0 = args
    f = os.path.join(CACHE, f"veh_{i}.npz")
    if os.path.exists(f): return
    L, st = d["L"], d["st"]
    ofa = obd_grid(L + st)[20:].sum(0)
    assert ofa[J25] == obd(L + st)[20:].sum()
    odet = np.full((len(OSIZES), REPS, len(LIM)), np.inf, np.float32)
    gdet = np.full((len(GSIZES), REPS, H), np.inf, np.float32)
    for r in range(REPS):
        t0 = T0[r]
        for si, s in enumerate(OSIZES):
            Ls = L.copy(); Ls[t0:] += s
            A = obd_grid(Ls + st)[t0:]; hit = A.any(0); odet[si, r, hit] = A[:, hit].argmax(0) + 1
        for si, s in enumerate(GSIZES):
            Ls = L.copy(); Ls[t0:] += s
            A = kofn(zseq(Ls, 20), 3, 5)[t0:]; hit = A.any(0); gdet[si, r, hit] = A[:, hit].argmax(0) + 1
    np.savez(f, ofa=ofa, odet=odet, gdet=gdet)

if __name__ == "__main__":
    os.makedirs(CACHE, exist_ok=True)
    S = load(); V = len(S); rng = np.random.default_rng(0); print("loaded", V, "vehicles", flush=True)
    T0 = np.array([[int(rng.integers(25, len(S[i]["L"]) - 12)) for r in range(REPS)] for i in range(V)])
    with Pool(6) as pool:
        for c, _ in enumerate(pool.imap_unordered(one, [(i, S[i], T0[i]) for i in range(V)])): print("vehicle", c + 1, "of", V, flush=True)
    C = [np.load(os.path.join(CACHE, f"veh_{i}.npz")) for i in range(V)]
    P78 = [np.load(os.path.join(ROOT, "data", "processed", "p78_cache", f"veh_{i}.npz")) for i in range(V)]
    OFA = np.stack([c["ofa"] for c in C]); OD = np.stack([c["odet"] for c in C]); GD = np.stack([c["gdet"] for c in C])
    FA35 = np.stack([p["fa"][1] for p in P78])
    for i in range(V):   # invariant 1
        assert OFA[i, J25] == int(P78[i]["obd_fa"]); assert np.array_equal(OD[i][:, :, J25], P78[i]["det_obd"])
    sc = np.array([max(len(d["L"]) - 20, 0) for d in S]); years = np.array([d["years"] for d in S])
    TY = float(sum(len(d["L"]) for d in S) / years.sum())
    rate = lambda fa, ids: fa[ids].sum(0) / sc[ids].sum() * TY
    med = lambda a: round(float(np.median(a)), 3)
    oacc = {"rate": [], "lim": [], **{(si, w): [] for si in range(len(OSIZES)) for w in WIN}}
    gacc = {(si, w): [] for si in range(len(GSIZES)) for w in WIN}
    for sp in range(200):
        idx = np.random.default_rng(1000 + sp).permutation(V); cal, te = idx[:V // 2], idx[V // 2:]
        j = int(np.argmin(np.abs(rate(OFA, cal) - 1.0))); oacc["rate"].append(rate(OFA, te)[j]); oacc["lim"].append(LIM[j])
        for si in range(len(OSIZES)):
            dd = OD[te][:, si, :, j].ravel()
            for w in WIN: oacc[(si, w)].append(float(np.mean(dd <= w)))
        j = int(np.argmin(np.abs(rate(FA35, cal) - 1.0)))
        for si in range(len(GSIZES)):
            dd = GD[te][:, si, :, j].ravel()
            for w in WIN: gacc[(si, w)].append(float(np.mean(dd <= w)))
    res = {"A_onboard_matched": {"limit_pct_median": med(oacc["lim"]), "limit_p05_p95": [float(np.quantile(oacc["lim"], 0.05)), float(np.quantile(oacc["lim"], 0.95))],
                                 "test_rate": med(oacc["rate"]), **{f"step_+{s:g}": {f"P_within_{w}": med(oacc[(si, w)]) for w in WIN} for si, s in enumerate(OSIZES)}},
           "B_gain": {}}
    for g in GAINS:
        res["B_gain"][f"g_{g:g}"] = {f"fault_{s:g}": {"step_pp": round(g * s, 3), **{f"P_within_{w}": med(gacc[(GSIZES.index(round(g * s, 4)), w)]) for w in WIN}} for s in OSIZES}
    p78 = json.load(open(os.path.join(ROOT, "data", "processed", "p78_alarm_shapes_rules_obd.json")))
    for s in OSIZES:   # invariant 2
        assert res["B_gain"]["g_1"][f"fault_{s:g}"]["P_within_5"] == p78["rules"]["3of5"][f"step_+{s:g}"]["P_within_5"], s
    for w in WIN:      # invariant 3
        v = [med(gacc[(si, w)]) for si in range(len(GSIZES))]; assert all(a <= b + 1e-9 for a, b in zip(v, v[1:])), v
    res["checks"] = {"onboard_25pct_equals_p78": True, "gain_1_reproduces_p78": True, "monotone_in_size": True}
    json.dump(res, open(os.path.join(ROOT, "data", "processed", "p80_onboard_matched_and_gain.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))
