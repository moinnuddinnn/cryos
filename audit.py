"""Audit the benchmark with the standard library. Run after train.py."""
import csv
import json
import math
from collections import defaultdict
from io import TextIOWrapper
from pathlib import Path
from statistics import mean, median
from zipfile import ZipFile

from train import dataset, system


def composition(row):
    amounts = {k: float(v) for k, v in row.items() if float(v)}
    if not amounts or any(v < 0 or not math.isfinite(v) for v in amounts.values()):
        raise ValueError("Invalid composition")
    total = sum(amounts.values())
    return tuple(sorted((k, round(v / total, 10)) for k, v in amounts.items()))


def errors(rows, model):
    diffs = sorted(abs(r[model] - r["actual"]) for r in rows)
    if not diffs or not all(map(math.isfinite, diffs)):
        raise ValueError("Invalid predictions")
    return [mean(diffs), math.sqrt(mean(d*d for d in diffs)),
            median(diffs), diffs[math.ceil(.95 * len(diffs)) - 1]]


def dashboard():
    text = Path("CRYOS.html").read_text()
    data, _ = json.JSONDecoder().raw_decode(text.split("const data=", 1)[1])
    metrics = json.loads(Path("metrics.json").read_text())
    if data.keys() != metrics.keys():
        raise ValueError("Missing split")
    for split, result in data.items():
        rows = result["rows"]
        if len(rows) != metrics[split]["test"]:
            raise ValueError("Incomplete dashboard")
        for model, expected in metrics[split]["scores"].items():
            actual = errors(rows, model)
            if any(abs(a-b) > .0002 for a, b in zip(actual, expected[:2])):
                raise ValueError("Dashboard score mismatch")
    return data


def main():
    by_formula = defaultdict(list)
    systems = set()
    with ZipFile(dataset()) as archive, archive.open("unique_m.csv") as file:
        for row in csv.DictReader(TextIOWrapper(file, encoding="utf-8")):
            row.pop("material")
            tc = float(row.pop("critical_temp"))
            key = composition(row)
            by_formula[key].append(tc)
            systems.add(system(dict(key)))
    temps = sorted(t for ts in by_formula.values() for t in ts)
    repeated = [ts for ts in by_formula.values() if len(ts) > 1]
    lines = [
        "# CRYOS data and error audit", "",
        f"{len(temps):,} observations span {min(temps):g}–{max(temps):g} K "
        f"with a median of {median(temps):g} K.",
        f"There are {len(by_formula):,} normalized compositions in {len(systems):,} element sets.",
        f"Of {len(repeated):,} repeated compositions, "
        f"{sum(min(ts) != max(ts) for ts in repeated):,} have differing temperatures.",
        "", "Composition keys use atomic fractions rounded to ten decimal places. "
        "Repeated measurements are retained. Conditions and structure may differ.",
        "", "## Absolute prediction errors in kelvin", "",
        "| Split | Model | Median | 95th percentile |",
        "|---|---|---:|---:|",
    ]
    for split, d in dashboard().items():
        for model in d["scores"]:
            _, _, med, tail = errors(d["rows"], model)
            lines.append(f"| {split} | {model} | {med:.2f} | {tail:.2f} |")
    lines += ["", "Percentiles use nearest rank on held-out predictions rounded to four decimals. "
              "Unseen sets exclude identical element combinations. Related doped materials can still cross splits."]
    Path("AUDIT.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
