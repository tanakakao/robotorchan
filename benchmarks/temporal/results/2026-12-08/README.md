# Temporal benchmark campaign: 2026-12-08

Source commit: `e56bbed7c72bb1d47470a24595f4c83938648dad`
Successful workflow run: [48178721517](https://github.com/tanakakao/robotorchan/actions/runs/48178721517).

All six ZIP archives were downloaded and their SHA-256 hashes matched the
GitHub artifact metadata. Five contain matching revision.txt files; the forecast
archive records revision in its experiment records instead. The following is
an inventory of the original files, not a claim that all rows are independent.

| Artifact | ID | Bytes | SHA-256 |
| --- | ---: | ---: | --- |
| temporal-forecast-pilot | 16225792222 | 88459 | 838ed754a03e217e488493979e786081866d4c1d558c7c406cac5399574d6c56 |
| temporal-online-classification-pilot | 16224688792 | 65742 | f13821407d7aa7aed747439f74b32f0698bbc08cd51c6e5043d32de14e2e3009 |
| temporal-scalability-pilot | 16226775047 | 11276 | 1e9ca6c1478dbeef7aa52e3ca0f53d031a61a711b361f36c3a2ffd4a7b7bba8c |
| temporal-dynamic-bo-pilot | 16224709010 | 94573 | eda551630c9b3c65b5686e56472d099c03e21d55ee45a65a2192bb55c00e6617 |
| temporal-active-learning-pilot | 16226078558 | 27934 | 25799e4819ea1d7d9a1f2cbe436559918f48655bd319e5861d01f1763b202a43 |
| temporal-real-data-pilot | 16226294095 | 531216 | 2fe82cbe51c22682892fa74f8ab552a1d8be9bc1dcae140c489ac89d7847e8b6 |

## First quantitative result: real-data forecasting

Pooled RMSE across all six horizons and all three chronological periods.
Computed from external_forecast_summary.csv as the square root of the
count-weighted mean of squared horizon RMSEs. Units differ by column.
Counts are forecast-observation pairs, not independent replications.

| Method | CO(GT), n=100 | T, n=144 | RH, n=144 | Power, n=144 |
| --- | ---: | ---: | ---: | ---: |
| persistence | 1.86244 | 4.74554 | 12.29327 | 1.21026 |
| seasonal_naive | 1.11512 | 3.68616 | 14.40927 | 1.18587 |
| ar1 | 1.57430 | 4.33093 | 11.33938 | 1.03829 |
| matern | 1.57834 | 3.67998 | 12.27395 | 1.06517 |
| locally_periodic | 1.33620 | 2.61785 | 9.82074 | 0.89872 |
| state_space | 2.22785 | 6.62781 | 16.74489 | 1.40141 |
| sarimax_ar1 | 1.59108 | 4.30312 | 11.36132 | 1.03710 |
| sarimax_daily | 1.24610 | 2.23729 | 8.13628 | 0.92626 |
| sklearn_matern | 1.52819 | 3.22649 | 11.04358 | 1.03962 |

Seasonal naive leads on CO, daily SARIMAX on temperature and humidity, and
locally periodic GP on power. The state-space GP is not competitive in this
pilot under its current five-step fitting budget. This does not establish
intrinsic inferiority of state-space inference; optimization budgets,
covariance assumptions and parameterizations differ. No significance claim
is made from three periods or overlapping forecast observations.

## Preservation status

The original archives are retrieved and checksum-verified, but not yet
committed as repository files. Artifact links expire; this report preserves
the source identifiers, hashes and first derived quantitative results.
