# CRYOS data and error audit

21,263 observations span 0.00021–185 K with a median of 20 K.
There are 15,164 normalized compositions in 3,365 element sets.
Of 2,422 repeated compositions, 2,375 have differing temperatures.

Composition keys use atomic fractions rounded to ten decimal places. Repeated measurements are retained. Conditions and structure may differ.

## Absolute prediction errors in kelvin

| Split | Model | Median | 95th percentile |
|---|---|---:|---:|
| Random rows | Mean | 29.03 | 59.47 |
| Random rows | Ridge | 10.15 | 34.74 |
| Random rows | Boosting | 3.17 | 20.24 |
| Random rows | ANN | 3.91 | 23.09 |
| Unseen element sets | Mean | 29.52 | 56.48 |
| Unseen element sets | Ridge | 9.83 | 34.57 |
| Unseen element sets | Boosting | 4.25 | 27.24 |
| Unseen element sets | ANN | 4.93 | 31.34 |

Percentiles use nearest rank on held-out predictions rounded to four decimals. Unseen sets exclude identical element combinations. Related doped materials can still cross splits.
