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
