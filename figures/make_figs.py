"""Regenerate the two results figures from the ACT-MOOC reproduction run."""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results", "results.json")
with open(RES, encoding="utf-8") as fh:
    res = json.load(fh)

BG = "#FFFFFF"
ORANGE = "#C55A11"
LIGHT = "#E8B27A"
GREY = "#6E6A63"
DARK = "#3A352E"

plt.rcParams.update({
    "font.size": 6.5, "font.family": "serif",
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.facecolor": BG, "figure.facecolor": BG,
    "savefig.facecolor": BG, "axes.edgecolor": DARK,
    "xtick.color": DARK, "ytick.color": DARK,
    "text.color": DARK, "axes.labelcolor": DARK,
})


def tidy(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(alpha=0.25, lw=0.4, color=GREY)


# ---------------------------------------------------------------- figure 1
t = res["template"]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(4.6, 1.5),
                               gridspec_kw={"width_ratios": [1.0, 1.15]})

h = t["history"]
ax1.plot(range(1, len(h) + 1), h, color=ORANGE, lw=1.5, marker="o", ms=2.8,
         label="learned Q-policy")
ax1.axhline(t["leanest"]["mean_quality"], color=DARK, ls="--", lw=0.9,
            label="leanest fixed")
ax1.axhline(t["fixed_best_band"]["mean_quality"], color=GREY, ls=":", lw=0.9,
            label="best fixed per band")
ax1.set_xlabel("training epoch")
ax1.set_xticks([1, 3, 5, 7, 9, 11])
ax1.set_ylabel("mean rubric quality")
ax1.set_ylim(0.54, 0.76)
ax1.set_title("(a) policy evolution", fontsize=8)
ax1.legend(frameon=False, fontsize=6.2, loc="lower right")
tidy(ax1)

names = ["QL+IL\n(ours)", "QL", "pace", "guide", "rand", "band", "cell"]
means = [t["proposed"]["mean_quality"], t["rl_only"]["mean_quality"],
         t["rules"]["pace"]["mean_quality"], t["rules"]["guideline"]["mean_quality"],
         t["rules"]["random"]["mean_quality"], t["fixed_best_band"]["mean_quality"],
         t["fixed_best_cell"]["mean_quality"]]
peaks = [t["proposed"]["peak_quality"], t["rl_only"]["peak_quality"],
         t["rules"]["pace"]["peak_quality"], t["rules"]["guideline"]["peak_quality"],
         t["rules"]["random"]["peak_quality"], t["fixed_best_band"]["peak_quality"],
         t["fixed_best_cell"]["peak_quality"]]
x = np.arange(len(names))
ax2.bar(x - 0.19, means, width=0.36, color=ORANGE, label="mean")
ax2.bar(x + 0.19, peaks, width=0.36, color=LIGHT, label="peak")
ax2.set_xticks(x)
ax2.set_xticklabels(names, fontsize=5.6)
ax2.set_ylim(0.50, 1.02)
ax2.set_ylabel("rubric quality")
ax2.set_title("(b) selector comparison", fontsize=8)
ax2.legend(frameon=False, fontsize=6.2, ncol=2, loc="upper right")
tidy(ax2)

for ax in (ax1, ax2):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

fig.tight_layout(pad=0.4)
fig.savefig(os.path.join(HERE, "template_evolving.png"), dpi=300, bbox_inches="tight")
fig.savefig(os.path.join(HERE, "template_evolving.pdf"), bbox_inches="tight")

# ---------------------------------------------------------------- figure 2
l = res["llm"]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(4.6, 1.5),
                               gridspec_kw={"width_ratios": [1.0, 1.0]})

keys = ["ga", "random", "grid", "static"]
labels = ["GA\n(ours)", "rand", "grid", "static"]
means = [l[k]["mean_quality"] for k in keys]
peaks = [l[k]["peak_quality"] for k in keys]
x = np.arange(len(keys))
ax1.bar(x - 0.19, means, width=0.36, color=ORANGE, label="mean")
ax1.bar(x + 0.19, peaks, width=0.36, color=LIGHT, label="peak")
ax1.set_xticks(x)
ax1.set_xticklabels(labels, fontsize=6.2)
ax1.set_ylim(0.45, 0.95)
ax1.set_ylabel("rubric quality")
ax1.set_title("(a) decoding search", fontsize=8)
ax1.legend(frameon=False, fontsize=6.2, ncol=2, loc="upper left")
tidy(ax1)

bands = ["low", "medium", "high"]
xa = np.arange(len(bands))
ax2.bar(xa - 0.19, [l["ga"]["by_band"][b] for b in bands], width=0.36,
        color=ORANGE, label="GA genome")
ax2.bar(xa + 0.19, [l["static"]["by_band"][b] for b in bands], width=0.36,
        color=GREY, label="static genome")
ax2.set_xticks(xa)
ax2.set_xticklabels(["low", "medium", "high"], fontsize=6.5)
ax2.set_ylim(0.40, 0.78)
ax2.set_ylabel("mean rubric quality")
ax2.set_title("(b) quality by risk band", fontsize=8)
ax2.legend(frameon=False, fontsize=6.2, loc="upper left")
tidy(ax2)

fig.tight_layout(pad=0.4)
fig.savefig(os.path.join(HERE, "llm_evolving.png"), dpi=300, bbox_inches="tight")
fig.savefig(os.path.join(HERE, "llm_evolving.pdf"), bbox_inches="tight")
print("figures written")
