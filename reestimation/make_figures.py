"""Figure for the sleep-disorder study (reads results/sleep_results.json)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = json.loads(Path("results/sleep_results.json").read_text(encoding="utf-8"))
out = Path("results/figures"); out.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
names = {"duration": "Sleep", "quality": "Quality", "stress_g": "Stress", "bmi_g": "BMI"}
lab, val, col = [], [], []
for f, t in R["two_way"].items():
    for level, rate in zip(t["levels"], t["rate"]):
        lab.append(f"{names[f]}: {level}"); val.append(100 * rate); col.append("#96396A" if f == "bmi_g" else "0.65")
ax[0].barh(lab, val, color=col); ax[0].invert_yaxis(); ax[0].axvline(100 * R["data"]["rate"], color="#1C7C84", ls="--", lw=1.2)
ax[0].set_title("Share of rows with a sleep disorder (%)"); ax[0].set_xlim(0, 100)
models = [m for m in R["cv"] if m != "null"]
for key, name, c, m in (("in_sample", "In sample", "0.25", "o"), ("naive", "Split by row", "0.55", "D"), ("grouped", "Split by profile", "#96396A", "o"), ("distinct", "132 distinct records", "#1C7C84", "s")):
    ax[1].scatter([R["cv"][k][key]["auc"] for k in models], models, color=c, marker=m, s=46, label=name, zorder=3)
ax[1].invert_yaxis(); ax[1].grid(axis="x", alpha=.3); ax[1].set_title("AUC by validation scheme"); ax[1].legend(frameon=False, fontsize=8, loc="lower left")
fig.tight_layout(); fig.savefig(out / "fig1_rates_auc.png", dpi=170)
