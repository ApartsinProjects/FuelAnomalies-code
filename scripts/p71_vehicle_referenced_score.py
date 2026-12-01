"""P71: the injected tests and the fleet outputs recomputed with the kinematic score referenced to the vehicle's own
trips (the deployed configuration), co-computed with the fleet-referenced tables by the same scripts and one switch.
Runs p58, p52, p68, p53 and p50 with KIN_REF=vehicle (see attrib_setup.py) and stores each output next to the
fleet-referenced one as data/processed/<name>_vehref.json; the fleet-referenced files are restored afterwards.
Invariant (asserted in attrib_setup.py): the vehicle-referenced score has zero mean and unit spread within every vehicle.
Expected: accuracies within one point of the fleet-referenced ones (the injection adds the same effect in score units).
Note: the raw-unit injections M1 and M7 of p52 are defined in fleet feature units and are not comparable under the switch.
Output: data/processed/p71_vehicle_referenced_summary.json"""
import os, sys, json, shutil, subprocess
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); DP = os.path.join(ROOT, "data", "processed")
RUNS = (("p58_factorial_and_baselines.py", "p58_factorial_and_baselines"), ("p52_misspecified_injection.py", "p52_misspecified_injection"),
        ("p68_fleet_outputs_and_roc.py", "p68_fleet_outputs"), ("p53_risk_control_splits.py", "p53_risk_control_splits"), ("p50_deployment_faithful.py", "p50_deployment_faithful"))
env = dict(os.environ, KIN_REF="vehicle")
for script, out in RUNS:
    f = os.path.join(DP, out + ".json"); bak = f + ".fleet"; shutil.copy(f, bak)
    try:
        subprocess.run([sys.executable, os.path.join(ROOT, "scripts", script)], env=env, check=True, capture_output=True)
        shutil.copy(f, os.path.join(DP, out + "_vehref.json"))
    finally:
        shutil.move(bak, f)
    print("done", out, flush=True)
L = lambda n: json.load(open(os.path.join(DP, n + ".json")))
a, b = L("p58_factorial_and_baselines"), L("p58_factorial_and_baselines_vehref"); fa, fb = L("p68_fleet_outputs"), L("p68_fleet_outputs_vehref")
da, db = L("p50_deployment_faithful"), L("p50_deployment_faithful_vehref")
S = {"two_way_accuracy_fleet_vs_vehicle": {k: {r: [a[k][r]["accuracy"], b[k][r]["accuracy"]] for r in a[k]} for k in a if "two_way" in k},
     "headline_fusion_argmax_fleet_vs_vehicle": {k: [da[k], db[k]] for k in ("window_headline_fusion_argmax", "trip_headline_fusion_argmax")},
     "unchanged_trip_outputs_alpha_0.05_fleet_vs_vehicle": {k: [fa[k]["alpha_0.05"], fb[k]["alpha_0.05"]] for k in fa}}
S["max_abs_two_way_accuracy_change"] = round(max(abs(x - y) for k in S["two_way_accuracy_fleet_vs_vehicle"].values() for x, y in k.values()), 3)
assert S["max_abs_two_way_accuracy_change"] <= 0.01, S["max_abs_two_way_accuracy_change"]
json.dump(S, open(os.path.join(DP, "p71_vehicle_referenced_summary.json"), "w"), indent=1); print(json.dumps(S, indent=1))
