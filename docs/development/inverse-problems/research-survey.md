# Research survey and comparison agenda

Initial reading list, not a completed literature review. Phase 1 must verify bibliographic
details, algorithm assumptions, implementation availability and licenses.

| Reference | Relevance |
| --- | --- |
| Stuart (2010), Inverse problems: a Bayesian perspective, Acta Numerica | Bayesian inverse formulation and well-posedness |
| Kennedy and O'Hagan (2001), Bayesian calibration of computer models, JRSS B | Calibration and discrepancy |
| Kaipio and Somersalo (2005), Statistical and Computational Inverse Problems | Observation and approximation error |
| Hoffman and Gelman (2014), The No-U-Turn Sampler, JMLR | HMC/NUTS |
| Del Moral, Doucet and Jasra (2006), Sequential Monte Carlo samplers, JRSS B | Tempered inference |
| Järvenpää et al. (2019), Efficient acquisition rules for model-based approximate Bayesian computation, Bayesian Analysis | GP-assisted likelihood-free acquisition |
| Kandasamy et al. (2017), Query efficient posterior estimation in scientific experiments via Bayesian active learning, Artificial Intelligence | Active posterior estimation |
| Cranmer, Brehmer and Louppe (2020), The frontier of simulation-based inference, PNAS | SBI taxonomy |
| Talts et al. (2018), Validating Bayesian inference algorithms with simulation-based calibration, arXiv:1804.06788 | Calibration testing |
| Vehtari et al. (2021), Rank-normalization, folding, and localization: an improved R-hat, Bayesian Analysis | Sampling diagnostics |

Compare Pyro, PyMC, NumPyro, emcee, sbi, CUQIpy, OpenTURNS and BoTorch.
Use official documentation and primary papers; record version, URL, license, supported
features and actual smoke-test results. Prefer PyTorch-compatible optional adapters.
Do not claim missing competitor functionality without verification. Compare posterior
accuracy and simulator calls, not feature count. Investigate active likelihood estimation,
expected posterior variance reduction and posterior-weighted acquisition; distinguish
parameter inference from ordinary objective optimization and experimental design.

## Phase 1 upstream checks

Versions below are installed distributions in a disposable Python 3.12 CPU environment.
Each listed symbol resolved by import and attribute lookup. Only OpenTURNS also
ran external inference (see [errors and call accounting](phase-1.md)).
Sources are distribution metadata, bundled licenses and implementation docstrings.
Links identify upstream projects. No optional library was added to pyproject.toml.

| Project | Version and license | Smoke symbol | Integration decision |
| --- | --- | --- | --- |
| [BoTorch](https://botorch.org) | 0.18.1 MIT | botorch.models.SingleTaskGP | Keep native posterior and acquisition contracts. PyPI 0.19.0 lies outside the project pin. |
| [Pyro](https://docs.pyro.ai) | 1.9.3 Apache-2.0 | pyro.infer.NUTS | Candidate lazy adapter for differentiable torch targets, explicit unconstrained density. |
| [PyMC](https://github.com/pymc-devs/pymc) | 6.5.1 Apache-2.0 | pymc.sample_smc | Independent SMC reference requires PyTensor model translation. |
| [NumPyro](https://github.com/pyro-ppl/numpyro) | 0.23.0 Apache-2.0 | numpyro.infer.NUTS | JAX reference requires a separate differentiable target. |
| [emcee](https://emcee.readthedocs.io) | 3.1.6 MIT | emcee.EnsembleSampler | Gradient-free comparison. Walkers interact, so account for dependence. |
| [sbi](https://sbi.readthedocs.io/) | 0.28.1 Apache-2.0 | sbi.inference.NPE | Optional posterior estimator. Check training support, proposal corrections and observation coverage before use. |
| [CUQIpy](https://cuqi-dtu.github.io/CUQIpy/) | 1.5.0 Apache-2.0 | cuqi.problem.BayesianProblem | Compare inverse formulations externally, avoid another problem hierarchy. |
| [OpenTURNS](https://www.openturns.org) | 1.28 LGPL-3.0-or-later | openturns.GaussianLinearCalibration | Independent Gaussian QR reference for known error covariance. |

BoTorch wheel requirements include torch >=2.4, gpytorch >=1.15.2 and
linear_operator >=0.6.1. Neither Pyro nor sbi is required by the prototype.
The first unconstrained CPU torch installation selected 2.16.0. Reinstalled
within the repository range before running tests.

### Primary reference checks and assumptions

Crossref returned HTTP 403 through the proxy. DOI, JMLR and arXiv requests
also failed. Publisher metadata and full texts remain independently unverified.
The following cross-checks use upstream source references.

- [Hoffman and Gelman](https://jmlr.org/papers/v15/hoffman14a.html), cited by
  pyro/infer/mcmc/nuts.py. Adaptive trajectory length still requires gradients
  and monitoring divergences.
- [Järvenpää et al.](https://projecteuclid.org/euclid.ba/1537258134), Bayesian
  Analysis 14(2), 595–622 (2019), cited in
  [ELFI ExpIntVar](https://github.com/elfi-dev/elfi/blob/40df4c9/elfi/methods/bo/acquisition.py)
  (BSD-3-Clause, source inspection only). Expected integrated variance targets
  uncertainty in unnormalized ABC posterior mass under a discrepancy surrogate.
  A tolerance changes the target.
- [Talts et al.](https://arxiv.org/abs/1804.06788), cited by sbi/diagnostics/sbc.py.
  Check ranks under repeated joint prior-predictive sampling.
- [Vehtari et al.](https://doi.org/10.1214/20-BA1221), cited in numpyro/diagnostics.py
  and arviz_stats/sampling_diagnostics.py. Folding checks scale disagreement
  missed by location-only diagnostics.

Remaining bibliographic checks cover Stuart (prior support and stability),
Kennedy and O'Hagan (discrepancy confounding), Kaipio and Somersalo (discretization
error), Del Moral et al. (target sequence and invariant moves), Kandasamy et al.
(active log-density estimation) and Cranmer et al. (simulator-based inference).
Keep these as reading leads. No reproduction is claimed.

For Phase 9 compare GP regression on log likelihood at fixed observations with
forward emulation. Exponentiating a Gaussian log-likelihood mean omits the
lognormal variance correction. Compare expected reduction of integrated
unnormalized density variance to weighting local uncertainty by current posterior
mass. The latter may miss undiscovered modes, so retain a space-filling baseline
and report mode mass. Physical parameter EIG instead averages over future data.
