"""Reproduce the CRYOS benchmark and interactive held-out predictions."""
import hashlib
import json
import os
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "2"

URL = "https://archive.ics.uci.edu/static/public/464/superconductivty+data.zip"
SHA = "87f4490d73390ff94ee01dbf0d7d32abc80b22f2c803d471765cfc46a9f6371e"


def dataset():
    path = Path("data/uci.zip")
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        with urlopen(URL, timeout=120) as response:
            raw = response.read()
        if hashlib.sha256(raw).hexdigest() != SHA:
            raise ValueError("Unexpected UCI download")
        path.write_bytes(raw)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("Invalid cached archive")
    return path


def system(row):
    return "-".join(sorted(k for k, v in row.items() if v != 0))


def partition(train, test, groups, strict):
    a, b = set(train), set(test)
    if (a & b or not a or not b or len(train) + len(test) != len(groups)
            or a | b != set(range(len(groups)))):
        raise ValueError("Invalid row partition")
    overlap = {groups[i] for i in train} & {groups[i] for i in test}
    if strict and overlap:
        raise ValueError("Element set leakage")
    return overlap


def main():
    import numpy as np
    import pandas as pd
    from sklearn.dummy import DummyRegressor
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.model_selection import GroupShuffleSplit, train_test_split
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    with ZipFile(dataset()) as archive:
        x = pd.read_csv(archive.open("train.csv"))
        formulas = pd.read_csv(archive.open("unique_m.csv"))
    y = x.pop("critical_temp")
    if x.shape != (21263, 81) or not np.array_equal(y, formulas.pop("critical_temp")):
        raise ValueError("Unexpected shape or target mismatch")
    names = formulas.pop("material")
    if not all(np.isfinite(a).all() for a in (x.values, y.values, formulas.values)):
        raise ValueError("Non-finite data")
    groups = formulas.apply(system, axis=1)
    split = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=42)
    splits = {
        "Random rows": train_test_split(np.arange(len(y)), test_size=.2, random_state=42),
        "Unseen element sets": next(split.split(x, y, groups)),
    }
    report = {}
    for title, (train, test) in splits.items():
        overlap = partition(train, test, groups.tolist(), title == "Unseen element sets")
        scores = {}
        rows = pd.DataFrame({"formula": names.iloc[test], "system": groups.iloc[test],
                             "actual": y.iloc[test]})
        models = {
            "Mean": DummyRegressor(),
            "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1)),
            "Boosting": HistGradientBoostingRegressor(random_state=42, max_iter=200),
            "ANN": make_pipeline(StandardScaler(), MLPRegressor(
                hidden_layer_sizes=(128, 64, 32), early_stopping=True,
                max_iter=250, random_state=42)),
        }
        for name, model in models.items():
            model.fit(x.iloc[train], y.iloc[train])
            pred = model.predict(x.iloc[test])
            actual = y.iloc[test]
            rows[name] = pred
            scores[name] = [round(float(z), 4) for z in (
                mean_absolute_error(actual, pred), mean_squared_error(actual, pred)**.5,
                r2_score(actual, pred))]
            print(title, name, scores[name], flush=True)
        report[title] = dict(train=len(train), test=len(test), shared=len(overlap),
                             scores=scores, rows=json.loads(rows.to_json(orient="records", double_precision=4)))
    template = Path("dashboard.html").read_text()
    Path("CRYOS.html").write_text(template.replace("__DATA__", json.dumps(report).replace("<", r"\u003c")))
    for result in report.values():
        del result["rows"]
    Path("metrics.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
