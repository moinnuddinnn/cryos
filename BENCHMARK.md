# Seven models on two test sets

Lower MAE and RMSE are better. Higher R² is better. All temperatures and errors are in kelvin. The same seed and outer splits are used throughout.

## Random rows

4,253 test rows. 1,390 element sets occur on both sides.

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Random forest | 5.0826 | 8.9974 | 0.9297 |
| XGBoost | 5.6058 | 9.1967 | 0.9265 |
| Boosting | 5.7795 | 9.4170 | 0.9230 |
| ANN | 6.8539 | 10.7474 | 0.8997 |
| PyTorch | 7.9307 | 12.0594 | 0.8737 |
| Ridge | 13.2187 | 17.4044 | 0.7368 |
| Mean | 29.0996 | 33.9322 | -0.0003 |

PyTorch selected epoch 98 of 100.

## Unseen element sets

3,956 test rows. 0 element sets occur on both sides.

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Random forest | 7.4189 | 12.0987 | 0.8512 |
| XGBoost | 7.7497 | 12.5059 | 0.8411 |
| Boosting | 7.7751 | 12.6057 | 0.8385 |
| PyTorch | 8.6764 | 13.4348 | 0.8166 |
| ANN | 8.6784 | 13.6184 | 0.8115 |
| Ridge | 13.1023 | 17.2871 | 0.6963 |
| Mean | 28.2539 | 31.9161 | -0.0352 |

PyTorch selected epoch 70 of 82.

## Interpretation

Random forest ranks first on both splits in this run. The grouped test has a different mixture of materials. Its higher error is consistent with a harder task, but the difference alone cannot identify why. One split per protocol cannot establish a stable ranking. Repeated grouped validation on training data is the next experiment. Reserve fresh external data for confirmatory evaluation.

## Training details

The forest averages 100 trees, each considering half the features per split. XGBoost fits 250 depth-six trees with learning rate 0.08. PyTorch uses a 128–64–32 ReLU network with 20% dropout after the first hidden activation. AdamW minimizes squared error with batches of 256. The neural model reserves 15% of training element sets for validation, fits its scaler on the remaining rows, and restores the lowest validation RMSE after 12 epochs without improvement or 100 epochs total. That leaves fewer rows for gradient updates than the tree models use. The original scikit-learn ANN uses random internal validation. These results compare training procedures as well as architectures.

See [original scores](metrics.json) and [extended scores and validation curves](comparison.json).
