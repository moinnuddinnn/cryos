"""Render the saved study without retraining."""
import json
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt


def draw(data):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    navy, teal, rust = "#19324a", "#00796b", "#ba4b24"
    a, b, c, d = axes.flat
    for ax, title in zip(axes.flat, ["A   Grouped validation", "B   Learning curve",
                                     "C   Mean absolute TreeSHAP", "D   Descriptor families"]):
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y" if ax in (a, b) else "x", color="#e5eaee")
        ax.set_title(title, loc="left", weight="bold", color=navy, pad=14)
        ax.tick_params(length=0, pad=5, colors=navy)
    for i, trial in enumerate(data["trials"]):
        a.scatter([i]*3, trial["folds"], color="#a9bfd0", s=22)
        a.scatter(i, trial["mean"], color=rust if i == data["best"] else navy, marker="D")
    a.set(xlabel="Trial  ·  diamond = mean, dots = folds", ylabel="RMSE (K)")
    rows, train, test = zip(*data["learning_curve"])
    b.plot(rows, train, "o-", color=teal, label="Training")
    b.plot(rows, test, "o-", color=rust, label="Unseen sets")
    b.set(xlabel="Training rows", ylabel="RMSE (K)", ylim=(0, None))
    b.legend(frameon=False)
    top = sorted(data["mean_absolute_shap"].items(), key=lambda item: item[1])[-8:]
    c.barh([k.replace("_", " ") for k, v in top], [v for k, v in top], color=navy)
    c.set_xlabel("Average contribution magnitude (K)")
    families = sorted(data["families"].items(), key=lambda item: mean(item[1]["permutation"]))
    labels = [k.replace("_", " ") for k, v in families]
    d.scatter([mean(v["permutation"]) for k, v in families], labels, color=teal, label="Shuffle")
    d.scatter([v["ablation"] for k, v in families], labels, color=rust, marker="x", label="Remove and refit")
    d.axvline(0, lw=.8, color=navy)
    d.legend(frameon=False, fontsize=9)
    d.set_xlabel("Change in test RMSE (K)")
    return fig


if __name__ == "__main__":
    draw(json.loads(Path("experiment.json").read_text())).savefig("study.png", dpi=160)
