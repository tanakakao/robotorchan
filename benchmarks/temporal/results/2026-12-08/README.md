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

## Dynamic BO: paired pilot across 36 conditions per method

Arithmetic means over three scenarios, four delay/speed/noise profiles and three
seeds. Cumulative regret is summed over six decisions per trial; lower is better.
Wall time is measured per trial and excludes workflow startup.

| Method | Mean cumulative regret | Mean tracking error | Mean seconds |
| --- | ---: | ---: | ---: |
| window | 0.709870 | 0.277578 | 0.138276 |
| ei | 0.887048 | 0.323849 | 0.155953 |
| random | 0.912741 | 0.315761 | 0.000270 |
| discount | 0.937275 | 0.332208 | 0.160565 |
| ts | 0.943146 | 0.330318 | 0.141806 |
| sobol | 0.958552 | 0.316308 | 0.000354 |
| adaptive | 0.987146 | 0.337719 | 0.141642 |
| full | 0.987542 | 0.337775 | 0.141363 |
| trust | 1.010425 | 0.341017 | 0.159528 |
| restart | 1.114865 | 0.345019 | 0.143242 |
| static | 1.263280 | 0.403142 | 0.112431 |

Window retention has the lowest average regret (43.8% lower than static,
22.2% lower than random). Random remains competitive with many GP methods.
Six decisions and three seeds per condition are not enough to establish
general superiority; analyze the paired profiles before selecting a policy.

## Online regression: predictive quality versus update cost

Arithmetic means of 12 trials per method (four scenarios and three seeds).
Update seconds are the sum over the four batches, excluding initial fit.

| Method | RMSE | NLPD | Update seconds |
| --- | ---: | ---: | ---: |
| weighted | 0.721791 | 1.935467 | 0.120575 |
| full_refit | 0.748967 | 2.042301 | 0.127665 |
| window | 0.757048 | 2.074469 | 0.122062 |
| elapsed | 0.978256 | 1.451893 | 0.002242 |
| streaming | 0.979350 | 1.450848 | 0.001737 |
| adaptive | 1.070710 | 1.606841 | 0.037656 |

Streaming is approximately 73.5 times faster than full refitting on update
time in this pilot, with worse RMSE but better mean NLPD. The likelihood and
optimization budgets differ. This is an accuracy, calibration and computation
trade-off, not an isolated algorithm speedup.

## Scaling: 1,024 training rows

Arithmetic means over three seeds on the CPU isolated-process benchmark.
RSS includes the interpreter, model and libraries; it is not GP-only memory.

| Method | RMSE | Fit seconds | Warm prediction seconds | Peak RSS (MiB) |
| --- | ---: | ---: | ---: | ---: |
| exact | 0.122567 | 3.959408 | 0.004078 | 569.88 |
| local | 0.103499 | 0.407376 | 0.001799 | 508.87 |
| ski | 0.122575 | 5.753250 | 0.131855 | 573.92 |
| state_space | 0.110920 | 8.811024 | 0.000704 | 592.39 |
| svgp | 0.188373 | 2.002436 | 0.002323 | 519.96 |

Local GP is competitive for this short-horizon task; state-space GP has the
fastest repeated prediction, but the slowest fit. SKI does not deliver a
speedup in this configuration. Larger sizes, convergence-matched fitting and
fixed-parameter numerical equivalence remain necessary for broader claims.

## Dynamic constraint screening

Mean over six trials per method (two scenarios, three seeds, six opportunities).

| Method | Violations per trial | Abstentions per trial | Feasible utility per opportunity |
| --- | ---: | ---: | ---: |
| ucb | 4.000 | 0.000 | 0.289697 |
| screen_beta1 | 1.833 | 0.000 | 0.537338 |
| screen_beta4 | 1.333 | 0.667 | 0.505867 |

Screening reduces observed violations but does not eliminate them. Higher
confidence screening may abstain, and is not a formal safety guarantee.

## Hydraulic condition classification: important split limitation

Class counts are ordered from normal to severe and identical across methods.

| Component | Split start | Training counts | Test counts |
| --- | ---: | --- | --- |
| cooler | 440 | 0, 0, 160 | 0, 0, 220 |
| cooler | 1100 | 0, 54, 106 | 0, 220, 0 |
| cooler | 1760 | 27, 66, 67 | 220, 0, 0 |
| pump | 440 | 101, 29, 30 | 87, 51, 82 |
| pump | 1100 | 96, 30, 34 | 81, 82, 57 |
| pump | 1760 | 93, 34, 33 | 98, 41, 81 |
| accumulator | 440 | 121, 39, 0, 0 | 0, 26, 133, 61 |
| accumulator | 1100 | 68, 24, 19, 49 | 0, 98, 122, 0 |
| accumulator | 1760 | 51, 25, 24, 60 | 37, 133, 50, 0 |

The cooler split is a regime-transfer stress test, not a representative
multi-class accuracy benchmark: its first test set has the same single class
as training, and the second test set has only a different class. The first
accumulator split includes unseen classes. Do not interpret aggregate accuracy
as evidence of reliable degradation prediction. Pump is a more informative
multi-class comparison here. The hydraulic condition notebook now includes a training-majority baseline,
unseen test-class counts and per-split probability visualization. Class-aware
chronological validation remains important for deployment.
The data are controlled condition settings, not natural run-to-failure data.

## Real-data notebook execution validation

The later validation revision `679f67935d68b3d783c38d8d902eb50abde5e10e`
completed all 21 CI jobs, Documentation links and Notebook schema validation.
The existing case-studies job executed all 37 real-data notebooks, including
all 13 temporal notebooks, without cell execution failures. This is a separate
validation run from the frozen quantitative campaign above.

- [CI run 48230360931](https://github.com/tanakakao/robotorchan/actions/runs/48230360931)
- [Case-study execution log](https://github.com/tanakakao/robotorchan/actions/runs/48230360931/job/148052363687)
- [Case-study index](../../../../examples/notebooks/case_studies/README.md)

| Temporal notebook | Wall-clock seconds |
| --- | ---: |
| air_quality_decoupled_temporal_al | 7.16 |
| air_quality_forecasting | 13.67 |
| air_quality_future_classification | 5.65 |
| air_quality_narx | 4.20 |
| air_quality_temporal_al | 5.26 |
| beijing_multioutput_forecast | 8.20 |
| beijing_sensor_gap_reconstruction | 7.10 |
| beijing_spatiotemporal_gp | 6.31 |
| household_power_decomposition | 19.18 |
| household_power_forecasting | 28.76 |
| hydraulic_condition_estimation | 25.04 |
| power_online_gp | 19.90 |
| power_scalable_gp | 36.07 |

Times are derived from start/end log timestamps, including kernel startup
and any first-use dataset downloads. They are not model-only timings.
The 13 notebooks ran consecutively in approximately 187 seconds.
Successful execution does not establish model superiority, provenance of
station coordinates or preservation of the original campaign bytes.

## Preservation and final audit status

The six original ZIP files were independently read, SHA-256 checked against
the artifact metadata, and CRC-tested. They contain 80 members and 819200
compressed bytes in total (sum of original ZIP sizes). All five revision.txt
files and all 168 forecast environment revision fields identify the source
commit above. Dynamic BO mean cumulative regrets were recomputed from the 396
raw trial records and match the displayed values to six decimal places.
Independent recomputation from the original JSONL files also confirms every
numeric table above at the displayed precision: pooled forecast RMSE (648
horizon records), online regression (72 trials), scaling at n=1024 (15
trials), constraint screening (18 trials), and hydraulic class counts (45
trials, identical within each target/split). These checks use the original
records, not later CI results.

| Archive | Members | Primary JSONL records |
| --- | ---: | ---: |
| Forecast | 7 | 204 |
| Online/classification | 12 | 504 |
| Scaling | 9 | 88 |
| Dynamic BO and advanced decisions | 13 | 450 |
| Active learning | 8 | 444 |
| Real data | 31 | 482 |

The record counts exclude derived paired-comparison rows and count real-data
experiment blocks rather than individual horizons, channels or predictions.
They must not be interpreted as independent statistical replicates.

Original ZIP files have not yet been committed to the repository. The
restore_campaign.py script restores these exact artifacts, without rerunning
models, using the original ZIP files if available or the authenticated GitHub
CLI otherwise. From the repository root:

```sh
python benchmarks/temporal/restore_campaign.py --source /path/to/original-zips --output benchmarks/temporal/results/2026-12-08/original
```

For long-term storage, preserve the original ZIPs and generated inventory.
Do not substitute results from a later CI revision. The coordinate provenance audit is complete (see below). Permanent repository
storage remains an explicit outstanding acceptance item. No workflow write
privileges have been added.


## Final provenance and scope audit

The three station coordinates used by beijing_spatial.py agree with the
station table in [Sustainability 14, 5104 (2022)](https://doi.org/10.3390/su14095104)
and independently with the station table in
[Changing weekend effects of air pollutants in Beijing](https://pmc.ncbi.nlm.nih.gov/articles/PMC9510312/).

| Station | Longitude | Latitude |
| --- | ---: | ---: |
| Aotizhongxin | 116.397 | 39.982 |
| Changping | 116.230 | 40.217 |
| Dongsi | 116.417 | 39.929 |

These published coordinates are fixed for this campaign; they are not a
survey-grade location guarantee. Other station tables can use different
locations or naming conventions.

The frozen campaign contains 2,172 primary JSONL experiment records across
six archives. All six archive hashes and CRC checks were reverified, and
the published numeric tables were recomputed from their original JSONL
records. Later CI validation (run
[48266902980](https://github.com/tanakakao/robotorchan/actions/runs/48266902980))
also succeeded; it does not replace the frozen campaign.

The evidence establishes pilot-level comparisons under the documented
budgets, not universal superiority or exhaustive coverage of temporal APIs.
In particular, convergence-matched fitting, broader scaling regimes,
GP state-space particle-transition benchmarks, and full sequential
cost/deadline-aware lookahead remain potential follow-up studies.
The safety screening is not a formal safety guarantee, and hydraulic
condition labels are controlled settings rather than remaining useful life.

Phase 18 acceptance: implementation, pilot execution, all thirteen temporal
case-study executions, report recomputation and geographic provenance are
complete. The only outstanding storage task is committing the six original
ZIPs to the development branch and verifying the resulting revision. Keep
the PR open until that task is resolved or the maintainer explicitly accepts
an alternative durable archive location.
