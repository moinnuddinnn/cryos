"""CPU benchmark. Reuse the original test partitions without tuning on them."""
from train import dataset, partition, system
from zipfile import ZipFile
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from xgboost import XGBRegressor


def neural(x, y, test, groups):
    torch.manual_seed(42)
    torch.set_num_threads(2)
    fit, val = next(GroupShuffleSplit(n_splits=1, test_size=.15, random_state=42)
                    .split(x, y, groups))
    partition(fit, val, groups, True)
    scale = StandardScaler().fit(x[fit])
    features = torch.tensor(scale.transform(x), dtype=torch.float32)
    target = torch.tensor(y, dtype=torch.float32)
    net = nn.Sequential(nn.Linear(x.shape[1], 128), nn.ReLU(), nn.Dropout(.2),
                        nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 32),
                        nn.ReLU(), nn.Linear(32, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=.001)
    best = float("inf")
    history = []
    for epoch in range(100):
        net.train()
        for ids in torch.tensor(fit)[torch.randperm(len(fit))].split(256):
            opt.zero_grad()
            loss = nn.functional.mse_loss(net(features[ids]).flatten(), target[ids])
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            score = (net(features[val]).flatten() - target[val]).square().mean().sqrt().item()
        if not np.isfinite(score):
            raise ValueError("Non-finite validation error")
        history.append(round(score, 5))
        if score < best:
            best, selected = score, epoch
            state = {k: v.clone() for k, v in net.state_dict().items()}
        elif epoch - selected >= 12:
            break
    net.load_state_dict(state)
    with torch.no_grad():
        pred = net(torch.tensor(scale.transform(test), dtype=torch.float32)).flatten().numpy()
    return pred, dict(selected_epoch=selected+1, validation_rmse=history)


def main():
    with ZipFile(dataset()) as z:
        df = pd.read_csv(z.open("train.csv"))
        el = pd.read_csv(z.open("unique_m.csv"))
    y = df.pop("critical_temp").to_numpy()
    np.testing.assert_array_equal(y, el.pop("critical_temp"))
    groups = el.drop(columns="material").apply(system, axis=1).to_numpy()
    x = df.to_numpy()
    grouped = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=42)
    splits = {"Random rows": train_test_split(np.arange(len(y)), test_size=.2, random_state=42),
              "Unseen element sets": next(grouped.split(x, y, groups))}
    results = {}
    for title, (tr, te) in splits.items():
        partition(tr, te, groups, title == "Unseen element sets")
        scores = {}
        for name, model in [
            ("XGBoost", XGBRegressor(n_estimators=250, learning_rate=.08, max_depth=6,
                                     random_state=42, n_jobs=2, tree_method="hist")),
            ("Random forest", RandomForestRegressor(n_estimators=100, max_features=.5,
                                                    random_state=42, n_jobs=2)),
            ("PyTorch", None)]:
            if model is None:
                pred, log = neural(x[tr], y[tr], x[te], groups[tr])
            else:
                pred = model.fit(x[tr], y[tr]).predict(x[te])
            scores[name] = [round(float(metric(y[te], pred)), 4) for metric in
                            (mean_absolute_error, root_mean_squared_error, r2_score)]
            print(title, name, scores[name], flush=True)
        results[title] = {"scores": scores, "network": log}
    Path("comparison.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
