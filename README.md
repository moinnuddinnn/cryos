# CRYOS · Superconducting transition temperatures

![CRYOS home with an interactive azure halftone field](docs/home.png)

CRYOS estimates critical temperature from a chemical formula for materials assumed to be superconductors. It shows when the model has seen a composition before, how much its measurements vary and how far the prediction sits from the measured mean.

![CRYOS prediction lab comparing HgBa2Ca2Cu3O8 with 21 measurements](docs/lab.png)

**One example.** HgBa₂Ca₂Cu₃O₈ has 21 training measurements ranging from 107 to 135.7 K. The prediction is 125.80 K. Its distance from the mean is 0.82 K, while its mean absolute error across those measurements is 8.34 K. The histogram shows the entire UCI archive in two-kelvin bins. The vertical line marks the prediction and the shading marks the portion of its interval within the displayed temperature range.

**Generalization.** On 3,956 rows from 673 held-out element sets, the deployed XGBoost model achieved 13.02 K RMSE. The original random forest benchmark used more training data and achieved 12.10 K. These are exploratory results on a single split. See [evaluation](BENCHMARK.md) and [calibration](STUDY.md).

## Run the web application

From the repository root on Linux x86-64 with Python 3.12 and Node.js 24, run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --timeout 120 --retries 5 -r api-requirements.txt
(cd web && npm ci && npm run build)
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Open [CRYOS](http://127.0.0.1:8000). FastAPI serves the React app and JSON endpoints together. Restart the server after building the UI for the first time. No retraining or external data service is required.

- **Home** uses React, TypeScript and Vite. Anime.js drives the canvas dot field, Motion handles transitions and layout, and Lenis smooths wheel scrolling. Move the pointer over the dots or use Pause animation. Reduced-motion preferences disable the field animation and smooth scrolling.
- **Prediction lab** accepts formulas or periodic-table input and exports a JSON prediction with warnings.
- **Materials** searches the exact case-sensitive formula text recorded in the archive. Try Mg1B2 here or MgB2 in the lab. Open any row to estimate its transition temperature.
- **Research** switches between the two evaluation splits and exports the results as JSON. The chart loads on demand.

The read-only in-memory SQLite index uses measurements.csv.gz, a subset of the UCI archive with the trailing decimal corrected. Rebuild it with `python archive_data.py`. No submitted formulas are saved in SQLite. This workspace is designed for local use.

Run `python -m unittest` and `python check_api.py` for offline and HTTP tests. For the optional browser checks, install Python Playwright and its Chromium browser, then run `python check_web.py` against the running server. Set CHROMIUM_PATH to use an existing Chromium executable.

## Original offline benchmark


Open CRYOS.html locally for an offline model comparison and searchable held-out predictions. No installation is required. Run the offline checks with `python3 -m unittest -v`.

## Reproduce the benchmark

Use Python 3.12 on Linux from this directory.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --timeout 120 --retries 8 -r requirements.txt
.venv/bin/python train.py
.venv/bin/python -m unittest -v
```

The first run downloads the UCI archive with a pinned SHA-256. For offline training with dependencies installed, place the original archive at data/uci.zip. Training regenerates metrics.json and CRYOS.html. The dashboard.html file is a template. GitHub Actions runs offline checks on pushes. Manual workflow runs also retrain.

## Reading the results

Each metrics.json array gives MAE (K), RMSE (K) and R² in that order. Compare a mean predictor, scaled ridge regression, histogram gradient boosting and a scaled scikit-learn neural network (128, 64, 32 ReLU units, Adam, early stopping). Scaling is fitted on training rows only. All models use the same 81 UCI descriptors.

Seed 42 reserves 20% of rows in one evaluation and 20% of distinct element sets in another. The latter groups by all nonzero element columns, ignoring proportions. This keeps stoichiometric variants together but related compounds with different dopants can still span splits. The ANN uses an internal random validation subset of the training rows. Results are single-split estimates. Test sets differ in composition, so the score gap alone cannot establish causation.

The dashboard searches existing predictions only. Formula strings are identifiers. No new formula inference or superconductivity classification is supported. Crystal structure, pressure and measurement conditions are absent. Repeated observations are retained.

## Attribution

Kam Hamidieh (2018), [Superconductivty Data](https://archive.ics.uci.edu/dataset/464/superconductivty+data), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The offline report includes selected measurements, derived groups and model predictions. See the [original paper](https://doi.org/10.1016/j.commatsci.2018.07.052).

## Data quality and error analysis

Read [the audit](AUDIT.md) for repeated compositions and the distribution of absolute errors. Run `python audit.py` after training to regenerate it. The offline tests recompute MAE and RMSE from the dashboard and check that the grouped split rejects leakage.

## Science and exploratory analysis

[Physical background](SCIENCE.md) · [Notebook](exploration.ipynb) · [Extended benchmark](BENCHMARK.md)

![Transition temperatures, elements, and descriptor correlations](overview.png)

The archive contains 11,964 rows with oxygen and 10,838 with copper. Atomic radius range has the largest absolute Spearman correlation with temperature (ρ ≈ 0.755). Of 3,240 descriptor pairs, 51 have |ρ| ≥ 0.90. These full-dataset summaries describe the sample. We kept all descriptors in the benchmark.

### Optional CPU experiments

On Linux x86-64 with Python 3.12, activate the environment described above. The notebook also works in an existing Jupyter frontend with this environment selected as its kernel.

```bash
python -m pip install -r research.txt
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0+cpu
python explore.py
python compare.py
python -m unittest -v
```

The scripts regenerate overview.png and comparison.json. The offline dashboard continues to show the original four models.

## Grouped optimization and uncertainty

[Study and limitations](STUDY.md) · [Raw results](experiment.json) · [Plots](study.png)

With the dependencies from research.txt, run `python experiment.py` followed by `python plot_study.py`. This stage uses XGBoost's built-in TreeSHAP implementation. PyTorch is optional for this stage. Run `python -m unittest` to check the saved study without downloading data.

## Formula prediction API

A serialized CPU model is included. On Linux x86-64 with Python 3.12, run from the repository root in a virtual environment.

```bash
python -m pip install --timeout 120 --retries 5 -r api-requirements.txt
python check_api.py
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Open [interactive API documentation](http://127.0.0.1:8000/docs) or use a second terminal.

```bash
curl -s http://127.0.0.1:8000/predict -H 'Content-Type: application/json' -d '{"formula":"MgB2"}'
```

GET /health reports readiness. POST /features returns the 81 descriptors. POST /predict estimates transition temperature **assuming superconductivity**. A prediction cannot establish whether a compound is stable, synthesizable or superconducting.

Use case-sensitive symbols, positive decimal amounts, subscript digits and parentheses, for example Ba(Fe0.9Co0.1)2As2. Charge notation, hydration separators and symbolic variables are unsupported. Inputs are capped at 256 characters and 12 nested groups. Only the 77 elements in elements.json are supported. Unknown symbols and invalid syntax return HTTP 422.

### Reproduction and limitations

Install requirements.txt alongside api-requirements.txt and run `python build_model.py` to rebuild predictor.ubj.gz and predictor.json. The elemental table is derived from the [UCI dataset](https://archive.ics.uci.edu/dataset/464/superconductivty+data) under the attribution above. The eight entries per element follow the order of the eight property blocks in the feature list. They are dataset-specific constants recovered by solving the full-rank linear system of unweighted elemental means across the archive without temperature labels. This uses descriptor information from the full archive, including test elements. The builder independently recalculates and checks the constants, verifies formula amounts against the numeric table and checks all 1,722,303 descriptors with relative and absolute tolerances of 1e-8. One trailing decimal point in Ga1Sr2Ca3Cu4O11. is removed only on import.

The service refits the selected XGBoost configuration on regenerated features to keep the numerical calculation consistent at inference. The [study](STUDY.md) describes the same grouped partition and calibration procedure. Service RMSE is 13.02 K on 3,956 held-out rows. Symmetric intervals of ±28.90 K covered all recorded rows for 91.38% of 673 held-out element sets. Negative bounds are mathematical artifacts. Coverage is empirical and cannot be promised for any formula. Unseen element sets and features outside fitting ranges trigger warnings. Passing these checks does not establish reliability. The original offline dashboard remains a separate benchmark.

### Training data in the prediction lab

Every prediction and JSON export includes an evidence section. The archive index matches exact atomic fractions, so element order, scale and equivalent decimal notation do not change the match. The deployed model partitions entire element sets together. For a matching ratio, all observations are training rows if its element set is listed in predictor.json, and none are training rows otherwise. This rule must be revisited if the split strategy changes.

The panel reports the absolute gap between the raw prediction and the archive mean, plus the mean of the individual absolute errors. Missing measurements produce null statistics. Archive values are attached after prediction and never supplied to the model. An in-training comparison does not measure out-of-sample performance.
