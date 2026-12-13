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
archive. Its measured results will be archived separately after execution.
