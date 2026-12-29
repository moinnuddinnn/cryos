# CRYOS · Superconducting transition temperatures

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
