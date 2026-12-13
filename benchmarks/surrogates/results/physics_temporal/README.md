# Physical temporal forecast pilot

The archived results contain 48 records, 84 summary rows and 60 paired
rows. All summary and paired statistics were recomputed from raw.jsonl.
See manifest.json for the source revision and successful CI job.

At 16 observations, mean short/long-horizon RMSE over three seeds:

| Method | Short | Long |
| --- | ---: | ---: |
| Standard GP | 0.05989 | 0.49450 |
| Correct physics GP | 0.08150 | 0.39439 |
| Wrong physics GP | 0.06412 | 0.50101 |
| Physics only | 0.02469 | 0.02955 |

The physical baseline is an exponential decay with the correct coefficient,
not the full truth (which additionally has a sinusoidal discrepancy).
The fixed mean improves long-horizon RMSE relative to the standard GP in
this small experiment, but worsens short-horizon RMSE. Physics only is best
in both horizons. A learned unconstrained discrepancy may extrapolate
poorly even with a useful physical mean. These results do not establish
general superiority. The three GP methods receive the same observations,
while physics only uses the supplied law without fitting observations.
Coverage and NLPD refer to the latent noiseless truth; pointwise Gaussian
intervals are not simultaneous trajectory intervals. Runtime is measured
once per fit/prediction and repeated across the two horizon records.

The supplementary dynamics pilot tests a partially misspecified rate
mean with fixed identical residual covariance hyperparameters at two
Euler resolutions, and propagation of correlated initial conditions and
physical parameters against analytic moments. It is a separate experiment
with different targets and budgets; do not pool its scores with this
archive. Its measured results are archived in [physics_temporal_dynamics](../physics_temporal_dynamics/manifest.json).

## Supplementary dynamics results

All 27 raw records and 44 summary rows were independently checked.
At 8 and 16 Euler steps, standard rate GP RMSE was 0.02220 and 0.01072;
physics rate GP RMSE was 0.02993 and 0.01727; misspecified physics alone
had RMSE 0.09465 at both resolutions (analytic baseline).
At 16 steps physics rate GP reduces error relative to physics alone by
81.8%, but does not outperform standard rate GP. Both GPs use fixed
identical covariance settings, 16 derivative observations and 64 paths.
The comparison does not establish universal advantages or convergence rates.
At 16 steps both GP methods have empirical pointwise coverage 0.8333
over three seeds and four evaluation times per seed.

For the correlated initial state/parameter experiment (256 draws per seed),
variance RMSE was 0.003012 for paired draws, 0.055058 for permuted draws,
and 0.054854 for plug-in means. Terminal variance was 0.102841, 0.195283
and zero respectively, against analytic 0.104. The mean is linear in both
variables, so permuting draws preserves the empirical mean but destroys
the covariance contribution. This is an analytic synthetic check, not
evidence of calibrated posterior uncertainty on real data.

Phase 10 total: 75 raw records, 128 summary rows, 60 paired differences.
The two experiments have different targets and must not be pooled.
