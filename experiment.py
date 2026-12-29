"""Grouped XGBoost experiments for CRYOS."""
import json
import math
from pathlib import Path
from zipfile import ZipFile

from train import dataset, partition, system


def radius(errors, groups, coverage=.9):
    """Calibrate simultaneous intervals for the rows of a new element set."""
    maxima = {}
    for error, group in zip(errors, groups, strict=True):
        if not math.isfinite(error) or error < 0:
            raise ValueError("Expected absolute errors")
        maxima[group] = max(maxima.get(group, 0), error)
    k = math.ceil((len(maxima) + 1) * coverage)
    if not 1 <= k <= len(maxima):
        raise ValueError("Insufficient calibration groups or invalid coverage")
    return float(sorted(maxima.values())[k - 1])


def main():
    import numpy as np
    import optuna
    import pandas as pd
    import xgboost as xgb
    from sklearn.model_selection import GroupShuffleSplit, GroupKFold
    from sklearn.metrics import root_mean_squared_error as rmse

    with ZipFile(dataset()) as z:
        frame = pd.read_csv(z.open("train.csv"))
        el = pd.read_csv(z.open("unique_m.csv"))
    y = frame.pop("critical_temp").to_numpy()
    np.testing.assert_array_equal(y, el.pop("critical_temp"))
    groups = el.drop(columns="material").apply(system, axis=1).to_numpy()
    x = frame.to_numpy()
    ids = np.arange(len(y))

    def split(rows, seed):
        g = groups[rows]
        a, b = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=seed)
                    .split(rows, groups=g))
        partition(a, b, g, True)
        return rows[a], rows[b]

    development, test = split(ids, 42)
    fit, cal = split(development, 73)
    folds = []
    for a, b in GroupKFold(3).split(fit, groups=groups[fit]):
        partition(a, b, groups[fit], True)
        folds.append((fit[a], fit[b]))

    def model(params):
        return xgb.XGBRegressor(**params, tree_method="hist", random_state=42, n_jobs=2)

    def objective(trial):
        params = dict(max_depth=trial.suggest_int("max_depth", 4, 8),
                      learning_rate=trial.suggest_float("learning_rate", .04, .18, log=True),
                      n_estimators=trial.suggest_int("n_estimators", 100, 250, step=50),
                      colsample_bytree=trial.suggest_float("colsample_bytree", .6, 1.))
        scores = [float(rmse(y[b], model(params).fit(x[a], y[a]).predict(x[b])))
                  for a, b in folds]
        trial.set_user_attr("folds", scores)
        return sum(scores) / len(scores)

    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=42, n_startup_trials=4))
    study.enqueue_trial(dict(max_depth=6, learning_rate=.08, n_estimators=250, colsample_bytree=1.))
    study.optimize(objective, n_trials=8)
    params = study.best_params
    report = dict(trials=[dict(params=t.params, mean=t.value, folds=t.user_attrs["folds"])
                          for t in study.trials], best=study.best_trial.number)
    report["sizes"] = {name: [len(i), len(set(groups[i]))]
                       for name, i in zip(["fit", "calibration", "test"], [fit, cal, test])}
    run_analysis(report, model, params, x, y, frame.columns, groups, fit, cal, test)


def run_analysis(report, model, params, x, y, columns, groups, fit, cal, test):
    import numpy as np
    import xgboost as xgb
    from sklearn.metrics import root_mean_squared_error as rmse

    fitted = model(params).fit(x[fit], y[fit])
    q = radius(abs(y[cal] - fitted.predict(x[cal])), groups[cal])
    pred = fitted.predict(x[test])
    covered = abs(y[test] - pred) <= q
    sets = np.unique(groups[test])
    score = float(rmse(y[test], pred))
    report["evaluation"] = dict(rmse=score, radius=q, row_coverage=float(covered.mean()),
        group_coverage=float(np.mean([covered[groups[test] == g].all() for g in sets])))
    baseline = model(report["trials"][0]["params"]).fit(x[fit], y[fit])
    report["baseline_rmse"] = float(rmse(y[test], baseline.predict(x[test])))
    rng = np.random.default_rng(42)
    order = rng.permutation(np.unique(groups[fit]))
    curve = []
    for fraction in (.25, .5, .75, 1.):
        rows = fit[np.isin(groups[fit], order[:int(len(order)*fraction)])]
        m = model(params).fit(x[rows], y[rows])
        curve.append([len(rows), float(rmse(y[rows], m.predict(x[rows]))),
                      float(rmse(y[test], m.predict(x[test])))])
    report["learning_curve"] = curve

    sample = rng.choice(test, 512, replace=False)
    values = fitted.get_booster().predict(xgb.DMatrix(x[sample], nthread=2), pred_contribs=True)
    residual = abs(values.sum(axis=1) - fitted.predict(x[sample]))
    if residual.max() > .002:
        raise ValueError("TreeSHAP contributions do not reconstruct predictions")
    report["max_reconstruction_error"] = float(residual.max())
    report["mean_absolute_shap"] = dict(zip(columns, np.abs(values[:, :-1]).mean(0).tolist()))
    report["families"] = {}
    for name in ["atomic_mass", "fie", "atomic_radius", "Density", "ElectronAffinity",
                 "FusionHeat", "ThermalConductivity", "Valence"]:
        mask = columns.str.endswith("_" + name)
        if mask.sum() != 10:
            raise ValueError(name)
        reduced = model(params).fit(x[fit][:, ~mask], y[fit])
        delta = rmse(y[test], reduced.predict(x[test][:, ~mask])) - score
        changes = []
        for _ in range(5):
            perm = x[test].copy()
            perm[:, mask] = x[rng.permutation(test)][:, mask]
            changes.append(float(rmse(y[test], fitted.predict(perm)) - score))
        report["families"][name] = dict(ablation=float(delta), permutation=changes)
    Path("experiment.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
