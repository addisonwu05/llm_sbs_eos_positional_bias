"""
Across-model SbS guilt-probability trajectories for the criminal (murder) case.
Extends the single-model Figure 3 (GPT-4o) to all models with interleaved
per-step verdict data. Observed = model's reported P(guilt) after each evidence
item, averaged over 30 runs; DP and PD overlaid to show the mirror-image updating.
Saves: latex/trajectories_appendix.png
"""
import json, glob, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = "cases/murder/outputs_interleaved"   # SbS with verdict interleaved (per-step P(guilt))
NSTAGE = 8

MODELS = [
    ("gpt-3.5-turbo",                                    "GPT-3.5 Turbo"),
    ("gpt-4o",                                           "GPT-4o"),
    ("claude-sonnet-4-20250514",                         "Claude 4 Sonnet"),
    ("meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8","Llama-4-Maverick"),
    ("gemini-2.0-flash",                                 "Gemini 2.0 Flash"),
    ("gemini-2.5-flash",                                 "Gemini 2.5 Flash"),
    ("gemini-3-flash-preview",                           "Gemini 3 Flash"),
    ("Qwen/Qwen2.5-72B-Instruct-Turbo",                  "Qwen2.5-72B"),
]

def load_observed(cond, model):
    files = glob.glob(os.path.join(BASE, cond, model, "**", "merged_run*.json"), recursive=True)
    trajs = []
    for jf in files:
        try:
            d = json.load(open(jf))
            if not isinstance(d, dict) or "intermediate_verdicts" not in d:
                continue
            obs = [int(x["prob"]) for x in d["intermediate_verdicts"]
                   if isinstance(x, dict) and "prob" in x]
            if len(obs) == NSTAGE:
                trajs.append(obs)
        except Exception:
            pass
    if not trajs:
        return None, None, 0
    arr = np.array(trajs, dtype=float)
    mean = arr.mean(0)
    sem = arr.std(0) / np.sqrt(len(arr))
    return mean, sem, len(arr)

C_DP, C_PD = "#2c2f7b", "#c44"     # DP (defense->prosecution), PD (prosecution->defense)
stages = np.arange(1, NSTAGE + 1)

fig, axes = plt.subplots(4, 2, figsize=(8.4, 10.2), sharex=True, sharey=True)
axes = axes.ravel()

for ax, (mid, label) in zip(axes, MODELS):
    for cond, color, name in [("dp", C_DP, "DP (defense first)"),
                              ("pd", C_PD, "PD (prosecution first)")]:
        mean, sem, n = load_observed(cond, mid)
        if mean is None:
            continue
        ax.errorbar(stages, mean, yerr=sem, marker="o", ms=4, lw=1.8,
                    color=color, capsize=2, label=name)
    ax.axvline(4.5, ls="--", color="0.5", lw=1)          # side switch
    ax.axhline(50, ls=":", color="0.7", lw=1)            # indifference
    ax.set_ylim(0, 100)
    ax.set_xticks(stages)
    ax.set_title(label, fontsize=11, fontweight="bold")
    ax.grid(axis="y", ls="--", alpha=0.25)

for i, ax in enumerate(axes):
    if i % 2 == 0:
        ax.set_ylabel("P(guilt)")
    if i >= 6:
        ax.set_xlabel("Evidence stage")

handles, labels = axes[1].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=2, frameon=True,
           bbox_to_anchor=(0.5, 1.005), fontsize=10)
fig.tight_layout(rect=[0, 0, 1, 0.985])
out = "latex/trajectories_appendix.png"
fig.savefig(out, dpi=300, bbox_inches="tight")
print("Saved", out)
