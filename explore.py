"""Descriptive analysis of the UCI archive, independent of model fitting."""
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from train import dataset


def describe():
    with ZipFile(dataset()) as archive:
        x = pd.read_csv(archive.open("train.csv"))
        elements = pd.read_csv(archive.open("unique_m.csv"))
    y = x.pop("critical_temp")
    if not y.equals(elements.pop("critical_temp")):
        raise ValueError("Unaligned target values")
    elements.pop("material")
    counts = elements.gt(0).sum().sort_values(ascending=False)
    corr = x.corrwith(y, method="spearman").sort_values(key=abs, ascending=False)
    matrix = x.corr(method="spearman")
    pairs = matrix.where(np.triu(np.ones(matrix.shape), 1).astype(bool)).stack()
    return y, counts, corr, pairs.sort_values(key=abs, ascending=False)


def figure(y, counts, corr, pairs):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    a, b, c, d = axes.flat
    navy, teal, orange = "#173455", "#087e81", "#c35128"
    for ax in axes.flat:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, colors=navy)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e1e9ee")
    a.hist(y, bins=np.arange(0, 191, 5), color=navy, rwidth=.91)
    a.axvline(y.median(), color=orange, label=f"Median {y.median():g} K")
    a.legend(frameon=False)
    a.set(xlabel="Transition temperature (K)", ylabel="Rows per 5 K")
    counts.head(8).iloc[::-1].plot.barh(ax=b, color=teal)
    b.set_xlabel("Rows containing element")
    top = corr.head(6).iloc[::-1]
    c.barh([s.replace("_", " ") for s in top.index], top, color=[teal if r>0 else orange for r in top])
    c.set(xlim=(-1, 1), xlabel="Spearman correlation with Tc")
    c.axvline(0, color=navy, lw=.8)
    d.hist(pairs.abs(), bins=np.linspace(0, 1, 21), color=navy, rwidth=.9)
    d.set(xlabel="Absolute Spearman correlation", ylabel="Descriptor pairs")
    for ax, label in zip(axes.flat, ["A   Temperature distribution", "B   Element frequency",
                                      "C   Strongest associations", "D   Redundant information"]):
        ax.set_title(label, loc="left", color=navy, weight="bold", pad=12)
    return fig


if __name__ == "__main__":
    data = describe()
    print(data[1].head(), data[2].head(), data[3].head(), (data[3].abs() >= .9).sum())
    figure(*data).savefig("overview.png", dpi=180)
