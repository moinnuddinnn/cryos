# Can grouped tuning improve transfer to new element sets?

![Validation, sample size, TreeSHAP and feature family results](study.png)

## Results

Trial 7 reduced mean validation RMSE from 15.879 to 15.671 K. On 3,956 held-out rows the same-budget baseline scored 12.947 K and the selected configuration scored 12.743 K. This modest improvement does not beat the earlier forest (12.099 K), which had access to more training rows. The fit used 14,294 rows across 2,153 element sets. Calibration used 3,013 rows across 539 sets.

Intervals of ±28.39 K covered every measured row for 613 of 673 test sets (91.1%) and 95.0% of test rows. At that width a point estimate gives limited precision, especially for low-temperature materials.

The elemental thermal conductivity range had the largest average absolute contribution. The much smaller effect of removing and refitting the entire family suggests other descriptors can substitute for some of its information.

| Descriptor family | Mean shuffle ΔRMSE (K) | Refit without family ΔRMSE (K) |
|---|---:|---:|
| atomic_mass | +1.916 | +0.520 |
| fie | +1.557 | +0.099 |
| atomic_radius | +0.980 | +0.179 |
| Density | +2.509 | +0.426 |
| ElectronAffinity | +2.468 | +0.022 |
| FusionHeat | +0.831 | +0.310 |
| ThermalConductivity | +11.403 | +0.604 |
| Valence | +3.954 | +0.474 |

## Protocol

We chose XGBoost because its native tree contribution interface supports efficient CPU explanations. The previous random forest remains a separate benchmark. The original seed-42 test partition stays fixed. A second grouped split (seed 73) reserves 20% of the remaining element sets for calibration. Neither calibration nor test rows enter the eight-trial Optuna search.

Trial zero repeats the original XGBoost settings on the reduced training data. The objective is the unweighted mean of three group-disjoint fold RMSEs. The selected model is refitted on all fitting rows. Only the same-budget baseline in this study uses exactly the same rows as the selected model. Earlier scores used the entire development partition.

### How to interpret the plots

- **Validation** shows how much the scores vary across the three folds. The selected cross-validation score is optimistic because it was used for selection.
- **Learning curve** uses nested subsets of 25%, 50%, 75% and 100% of the fitting element sets. The configuration stays fixed. Test scores describe this run and do not select the model.
- **TreeSHAP** averages absolute contributions over 512 randomly sampled test rows. The signed contributions and the bias term must reconstruct each prediction to within 0.002 K. The ranking describes the fitted model, not physical causation.
- **Family perturbations** jointly shuffle ten related columns five times across test rows, preserving relationships inside each family. This can produce implausible combinations across families. Ablation instead retrains without the ten columns. Negative changes indicate lower error. The element count stays available in every refit. FIE means first ionization energy.

### Uncertainty

For each calibration element set, take the largest absolute residual. With m such sets, use the ceil(0.90 × (m + 1))th smallest maximum as the half-width around every point prediction. This targets simultaneous coverage of all recorded rows of a new exchangeable group. Group sizes, selection effects and distribution shift matter. This does not guarantee coverage for a particular formula. The symmetric intervals can extend below zero.

The same test systems have been examined in earlier experiments. Treat these diagnostics as exploratory and reserve independent materials for confirmation.
