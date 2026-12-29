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
ran external inference (see [errors and call accounting](implementation-status.md#deterministic-smoke-evidence)).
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

Additional bibliographic cross-checks use pinned research bibliographies and
project documentation. These support identification of the papers and book.
The last column records assumptions to test in this project.

| Reference | Source checked | Implication |
| --- | --- | --- |
| [Stuart (2010)](https://doi.org/10.1017/S0962492910000061), Acta Numerica 19, 451–559 | [stuart-bayes-2010](https://github.com/oseledets/bibtex/blob/3d1802c94b669c6286574f2833b13565c9198b7e/stochastic.bib) | Verify prior support and stability under perturbed observations. |
| [Kennedy and O'Hagan (2001)](https://doi.org/10.1111/1467-9868.00294), JRSS B 63, 425–464 | [kennedy_ohagan_2001](https://github.com/CliMA/EnsembleKalmanProcesses.jl/blob/1048768/JOSS/paper.bib) | Vary the discrepancy prior to expose confounding with the physical response. |
| Kaipio and Somersalo (2005), Springer, Applied Mathematical Sciences 160 | [KaSo05](https://github.com/libqueso/queso/blob/6111753d30da95878f1a2223431b60386f195fb8/manual/users/uq.bib) | Check whether discretization errors depend on the inferred parameters before treating them as independent noise. |
| Del Moral, Doucet and Jasra (2006), JRSS B 68(3), 411–436 | [AdvancedPS reference 7](https://github.com/TuringLang/AdvancedPS.jl/blob/e6e615b/README.md) | Specify the sequence of targets, incremental weights and invariant moves at each temperature. |
| [Kandasamy, Schneider and Póczos (2017)](https://doi.org/10.1016/j.artint.2016.11.002), Artificial Intelligence 243, 45–56 | [Kandasamy2017](https://github.com/dflemin3/trappist/blob/1aeb273f49678d685addc540cd4444ff045bc601/Paper/trappist.bib) and [Auton Lab](https://github.com/autonlab/autonlab.github.io/blob/cf3b94d9cda4d8f139eb63e563aca854591d385e/publications/pubdb.bib) | Evaluate active queries by posterior error at equal cost, including undiscovered modes. |
| [Cranmer, Brehmer and Louppe (2020)](https://doi.org/10.1073/pnas.1912789117), PNAS | [sbi documentation](https://github.com/sbi-dev/sbi/blob/d25171f/docs/index.rst) | Record whether an estimator learns a likelihood, ratio or posterior and where its simulation distribution has support. |

For Phase 9 compare GP regression on log likelihood at fixed observations with
forward emulation. Exponentiating a Gaussian log-likelihood mean omits the
lognormal variance correction. Compare expected reduction of integrated
unnormalized density variance to weighting local uncertainty by current posterior
mass. The latter may miss undiscovered modes, so retain a space-filling baseline
and report mode mass. Physical parameter EIG instead averages over future data.

## Phase 5 diagnostics backend

[ArviZ Stats](https://github.com/arviz-devs/arviz-stats) provides rank and
folded split R-hat and bulk and quantile ESS through the NumPy array interface.
Tested the Apache-2.0 distributions 1.4.0 and 0.8.0 (the latter also supports
Python 3.11). Use the array interface to avoid requiring plotting, xarray or
a new diagnostics implementation. Pyro 1.9.3 supplies the HMC and NUTS kernels.
Pyro's own sampler metadata provides acceptance and divergence information.
The optional inverse-sampling extra keeps both libraries outside core imports.
