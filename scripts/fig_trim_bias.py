"""Figure: per-vehicle difference between trim-blind (Eq. 1) and trim-corrected (Eq. 2) fuel across VED (p73)."""
import os, json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); FIG = os.path.join(ROOT, "figures")
INK = "#1a1a1a"; BLUE = "#2c5f8a"; RED = "#7a2020"; GRAY = "#9a9a9a"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Georgia", "Times New Roman", "DejaVu Serif"], "font.size": 11,
                     "axes.edgecolor": "#888", "axes.linewidth": 0.8, "axes.titlesize": 12, "axes.titleweight": "bold",
                     "svg.fonttype": "none", "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})
V = pd.read_csv(os.path.join(ROOT, "data", "processed", "p73_vehicles.csv")); R = json.load(open(os.path.join(ROOT, "data", "processed", "p73_trim_blind_fuel_bias.json")))
b = 100 * V["b"].to_numpy(); assert len(b) == R["vehicles"]
fig, ax = plt.subplots(figsize=(7, 3.2))
bins = np.arange(-14, 27, 1.0)
cols = [RED if abs(x + 0.5) > 5 else BLUE for x in bins[:-1]]
n, _, patches = ax.hist(b, bins=bins, edgecolor="white", linewidth=0.6)
for p, c in zip(patches, cols): p.set_facecolor(c)
for x in (-5, 5): ax.axvline(x, color=GRAY, lw=0.9, ls="--")
# road car (Opel, p41): fuel-weighted Eq.2/Eq.1 - 1 over its 28 tanks, on the same scale as the histogram
O = json.load(open(os.path.join(ROOT, "data", "processed", "p41_opel_panel.json")))["A"]["per_interval"]
road = 100 * (sum(x["eq2"] for x in O) / sum(x["eq1"] for x in O) - 1)
ax.axvline(road, color=INK, lw=1.0, ls=":")
ax.text(road + 0.3, max(n) * 0.92, f"road car: {road:+.1f}%" + chr(10) + "(Eq. 1 misses 10.6%" + chr(10) + "of pumped fuel)", fontsize=8.5, va="top")
ax.text(-13.5, max(n) * 0.92, f"{R['vehicles']} vehicles\nbeyond ±5%: {100 * R['T1_vehicle_bias_pct']['share_abs_above_5pct']:.0f}%", fontsize=8.5, va="top")
ax.set_xlabel("fuel missed by the trim-blind estimate, % of vehicle fuel (Eq. 2 / Eq. 1 − 1)")
ax.set_ylabel("vehicles")
ax.set_title("Trim-blind fuel estimates across the VED fleet")
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout()
for ext in ("svg", "png"): fig.savefig(os.path.join(FIG, "fig_trim_bias." + ext), bbox_inches="tight", dpi=150)
print("wrote fig_trim_bias")
