# Symbolic equation discovery pilot

The archived run contains 90 records (three seeds, two budgets), including 72 static response and 18 autonomous oscillator records. See [manifest](manifest.json), [raw records](raw.jsonl), [summary](summary.csv), and [paired differences](paired.csv).

## Static prediction (16 target observations, mean of three seeds)

| Discovery scenario | Standard GP RMSE | Symbolic RMSE | Fixed residual GP RMSE | Refined GP RMSE |
| --- | ---: | ---: | ---: | ---: |
| Correct | 0.082278 | 0.000030 | 0.017544 | 0.075846 |
| Missing term | 0.082278 | 0.389755 | 0.128706 | 0.149683 |
| Noisy discovery | 0.082278 | 0.473113 | 0.259923 | 0.095006 |

The correct-library fixed residual GP improves extrapolation RMSE (0.028804 versus 0.172755) and latent marginal NLPD (-2.776 versus -2.159) relative to the standard GP. Refining coefficients on sparse noisy observations can degrade prediction and coverage. Missing terms and noisy discovery can make the standard GP preferable. Reported support and coefficient metrics describe the initial discovery, not the refined GP coefficients.

The symbolic methods receive 32 additional discovery observations; this is not an equal-total-cost comparison. Symbolic-only predictions have no probabilistic scores. Recommendation regret is grid-based, not a sequential BO experiment. Coverage refers to noiseless latent truth, not future noisy observations.

## Autonomous oscillator (16 observations per training trajectory)

All three derivative scenarios recover the support in all three seeds. Independent trajectory RMSE is approximately 1.59e-9 with supplied exact rates, 0.01645 with finite differences, and 0.01639 with noisy finite differences. The latter difference is not evidence that noise improves discovery. The trajectory grid is regular in this pilot; irregular-grid derivatives are covered by unit tests.

Three seeds and one synthetic family per task are insufficient for broad performance claims. Neither Bayesian structure averaging nor calibrated mixture acquisitions are assessed here.

## Reproduction

Run the symbolic benchmark script from the repository root with the parameters in the manifest. The CI artifact also contains revision and environment records. The archived CSV statistics were independently recomputed from the JSONL records.
