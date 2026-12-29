"""Validate descriptors and build a portable, grouped-calibrated predictor."""
import gzip
import hashlib
import json
from zipfile import ZipFile
from pathlib import Path

from train import dataset, partition, system
from chemistry import FEATURES, ELEMENTS, parse, vector
from experiment import radius


def main():
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import GroupShuffleSplit
    from xgboost import XGBRegressor

    with ZipFile(dataset()) as z:
        frame = pd.read_csv(z.open("train.csv"))
        table = pd.read_csv(z.open("unique_m.csv"))
    y = frame.pop("critical_temp").to_numpy()
    np.testing.assert_array_equal(y, table.pop("critical_temp"))
    names = table.pop("material")
    if list(frame) != FEATURES or frame.shape != (21263, 81):
        raise ValueError("Invalid descriptor schema")
    # UCI unweighted means form a linear system for elemental constants.
    present = table.gt(0).loc[:, list(ELEMENTS)].to_numpy(dtype=float)
    matrix = present / present.sum(1, keepdims=True)
    constants, _, rank, _ = np.linalg.lstsq(matrix, frame.iloc[:, 1::10], rcond=None)
    if rank != len(ELEMENTS):
        raise ValueError("Element constants are underdetermined")
    np.testing.assert_allclose(constants, list(ELEMENTS.values()), atol=1e-8, rtol=1e-8)
    rows, systems = [], []
    mismatches = []
    for i, (formula, row) in enumerate(zip(names, table.to_numpy())):
        if formula == "Ga1Sr2Ca3Cu4O11.":
            formula = formula[:-1]
        amounts = parse(formula)
        source = {k:v for k,v in zip(table.columns, row) if v}
        if amounts.keys() != source.keys() or any(
                not np.isclose(amounts[k], source[k], rtol=1e-12, atol=1e-12) for k in source):
            mismatches.append(i)
        rows.append(vector(source))
        systems.append(system(source))
    x = np.array(rows)
    np.testing.assert_allclose(x, frame.to_numpy(), atol=1e-8, rtol=1e-8)
    if mismatches:
        raise ValueError(f"Formula mismatches: {mismatches[:10]}")
    groups = np.array(systems)

    def split(ids, seed):
        g = groups[ids]
        a, b = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=seed)
                    .split(ids, groups=g))
        partition(a, b, g, True)
        return ids[a], ids[b]

    dev, test = split(np.arange(len(y)), 42)
    fit, cal = split(dev, 73)
    study = json.loads(Path("experiment.json").read_text())
    params = study["trials"][study["best"]]["params"]
    model = XGBRegressor(**params, tree_method="hist", random_state=42, n_jobs=2)
    model.fit(x[fit], y[fit])
    q = radius(abs(y[cal]-model.predict(x[cal])), groups[cal])
    errors = abs(model.predict(x[test])-y[test])
    covered = errors <= q
    coverage = np.mean([covered[groups[test] == g].all() for g in set(groups[test])])
    raw = bytes(model.get_booster().save_raw(raw_format="ubj"))
    metadata = dict(systems=sorted(set(groups[fit])), low=x[fit].min(0).tolist(),
                    high=x[fit].max(0).tolist(), radius=q, formula_mismatches=mismatches,
                    rmse=float(np.mean(errors**2)**.5), group_coverage=float(coverage),
                    sha256=hashlib.sha256(raw).hexdigest())
    Path("predictor.ubj.gz").write_bytes(gzip.compress(raw, mtime=0))
    Path("predictor.json").write_text(json.dumps(metadata, indent=1)+"\n")
    print(q, metadata["rmse"], coverage)


if __name__ == "__main__":
    main()
