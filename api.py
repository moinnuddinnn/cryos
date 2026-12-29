"""Local CRYOS inference. Run with python -m uvicorn api:app."""
import gzip
import csv
from fractions import Fraction
from statistics import fmean
import hashlib
import json
from pathlib import Path

import numpy as np
import xgboost as xgb
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from chemistry import ELEMENTS, FEATURES, parse, vector
from train import system

ROOT = Path(__file__).parent
META = json.loads((ROOT / "predictor.json").read_text())
RAW = gzip.decompress((ROOT / "predictor.ubj.gz").read_bytes())
if hashlib.sha256(RAW).hexdigest() != META["sha256"]:
    raise RuntimeError("Model checksum mismatch")
MODEL = xgb.Booster()
MODEL.load_model(bytearray(RAW))
MODEL.set_param({"nthread": 2})
if MODEL.num_features() != len(FEATURES):
    raise RuntimeError("Feature count mismatch")
KNOWN = set(META["systems"])
app = FastAPI(title="CRYOS", description="Estimate Tc conditional on superconductivity.")


def ratio(formula):
    # Use exact ratios so MgB2, B4Mg2 and Mg0.5B1 share one key.
    amounts = parse(formula, number=Fraction)
    total = sum(amounts.values())
    return tuple(sorted((symbol, amount / total) for symbol, amount in amounts.items()))


def index_archive():
    index = {}
    with gzip.open(ROOT / "measurements.csv.gz", "rt") as source:
        for formula, tc in csv.reader(source):
            index.setdefault(ratio(formula), []).append(float(tc))
    return index


OBSERVATIONS = index_archive()


def evidence(formula, system_key, tc):
    # The model partitions whole element sets, so all rows for a ratio
    # belong to the same partition. Never feed these labels to the model.
    rows = OBSERVATIONS.get(ratio(formula), ())
    known = system_key in KNOWN
    return {
        "system_in_training": known,
        "composition_in_training": bool(rows and known),
        "training_count": len(rows) if known else 0,
        "archive_count": len(rows),
        "measurements_kelvin": sorted(rows),
        "mean_kelvin": fmean(rows) if rows else None,
        "range_kelvin": [min(rows), max(rows)] if rows else None,
        "absolute_mean_gap_kelvin": abs(tc - fmean(rows)) if rows else None,
        "mae_kelvin": fmean(abs(tc - value) for value in rows) if rows else None,
    }


class Request(BaseModel):
    formula: str = Field(min_length=1, max_length=256, examples=["MgB2"])


def composition(request):
    try:
        return parse(request.formula)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/health")
def health():
    return {"status": "ready", "elements": len(ELEMENTS), "features": len(FEATURES),
            "model": META["sha256"][:12]}


@app.post("/features")
def features(request: Request):
    return dict(zip(FEATURES, vector(composition(request))))


@app.post("/predict")
def predict(request: Request):
    amounts = composition(request)
    values = vector(amounts)
    key = system(amounts)
    warnings = []
    if key not in KNOWN:
        warnings.append("Element set absent from model fitting.")
    outside = [name for name, v, low, high in zip(FEATURES, values, META["low"], META["high"])
               if v < low-1e-8 or v > high+1e-8]
    if outside:
        warnings.append("Descriptors outside training ranges. Extrapolation may be unreliable.")
    tc = float(MODEL.inplace_predict(np.array([values]))[0])
    if tc < 0:
        warnings.append("Negative estimate is physically invalid.")
    q = META["radius"]
    return {"formula": request.formula, "composition": amounts, "system": key,
            "evidence": evidence(request.formula, key, tc),
            "tc_kelvin": round(tc, 4), "interval_kelvin": [round(tc-q, 4), round(tc+q, 4)],
            "outside_features": outside, "warnings": warnings,
            "scope": "Assumes superconductivity. Nominal 90% group coverage, not a formula guarantee."}


def mount_workspace():
    import sqlite3
    from fastapi import Query
    from fastapi.staticfiles import StaticFiles

    db = sqlite3.connect(":memory:", check_same_thread=False)
    db.execute("CREATE TABLE materials(formula TEXT, tc REAL)")
    with gzip.open(ROOT / "measurements.csv.gz", "rt") as data:
        db.executemany("INSERT INTO materials VALUES (?, ?)", csv.reader(data))
    db.commit()
    db.execute("PRAGMA query_only=ON")

    @app.get("/materials")
    def materials(q: str = Query("", max_length=128), page: int = Query(1, ge=1, le=10000)):
        # Case matters in chemistry (Co and CO are different).
        term = q.strip().translate(str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789"))
        where = " FROM materials WHERE instr(replace(formula, ' ', ''), ?) > 0"
        total = db.execute("SELECT count(*)" + where, (term,)).fetchone()[0]
        rows = db.execute("SELECT formula, tc" + where + " ORDER BY rowid LIMIT 20 OFFSET ?",
                          (term, (page-1)*20)).fetchall()
        return {"total": total, "rows": rows}

    temperatures = [row[0] for row in db.execute("SELECT tc FROM materials")]
    counts, edges = np.histogram(temperatures, bins=np.arange(0, 191, 2))

    @app.get("/research")
    def research():
        def read(name):
            return json.loads((ROOT / name).read_text())
        metrics = read("metrics.json")
        other = read("comparison.json")
        return {"histogram": counts.tolist(), "edges": edges.tolist(),
                "scores": {k: v["scores"] | other[k]["scores"] for k,v in metrics.items()},
                "study": read("experiment.json"), "elements": list(ELEMENTS),
                "rmse": META["rmse"], "coverage": META["group_coverage"]}

    dist = ROOT / "web" / "dist"
    if (dist / "index.html").exists():
        app.mount("/", StaticFiles(directory=dist, html=True), name="workspace")


mount_workspace()
