"""P76: held-out variance of fleet excess explained by the behaviour block and by the trims, co-computed on ONE panel
under BOTH fuel targets (review item: the trim R2 under Eq. 2, 0.056, was compared with the behaviour R2 under Eq. 1).
PROTOCOL: identical to p64 (same 11,304 trips, same models, same folds); the trim-corrected target uses the trip-mean
ratio 1 + (STFT + LTFT)/100 exactly as p64 did. EXPECTED: behaviour block about 0.09 under both targets; trims below it.
INVARIANT (asserted): the Eq. 1 cells and the Eq. 2 both-trims cell reproduce p64 exactly.
Output: data/processed/p76_axis_r2_both_targets.json"""
import os, json, runpy, io, contextlib
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path(os.path.join(ROOT, "scripts", "p64_axis_r2_panel.py"))
r2x, KIN, eb, ec, R64 = g["r2x"], g["KIN"], g["eb"], g["ec"], g["R"]
R = {"eq1": {"behaviour_block": r2x(KIN, eb), "ltft_only": r2x(["ltft1_mean"], eb), "stft_only": r2x(["stft1_mean"], eb), "both_trims": r2x(["stft1_mean", "ltft1_mean"], eb)},
     "eq2": {"behaviour_block": r2x(KIN, ec), "ltft_only": r2x(["ltft1_mean"], ec), "stft_only": r2x(["stft1_mean"], ec), "both_trims": r2x(["stft1_mean", "ltft1_mean"], ec)}}
assert R["eq1"]["behaviour_block"] == R64["kinematic_block"] and R["eq1"]["both_trims"] == R64["both_trims"] and R["eq2"]["both_trims"] == R64["both_trims_trim_corrected_target"], (R, R64)
R["checks"] = {"reproduces_p64": True}
json.dump(R, open(os.path.join(ROOT, "data", "processed", "p76_axis_r2_both_targets.json"), "w"), indent=1); print(json.dumps(R, indent=1))
