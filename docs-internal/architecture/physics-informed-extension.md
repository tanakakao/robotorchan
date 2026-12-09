# Physics-informed extension: design and roadmap

Status: Phase 1 design baseline; runtime acceptance requires CI.
Audited main commit: e01de9725cda3b0f08cdc79914608f48d85562f5.

## Existing interfaces and reuse

| Existing source | Observed contract | Decision |
| --- | --- | --- |
| models/standard/single_task.py | SingleTaskGP forwards mean_module, covar_module, input_transform, outcome_transform | Compose physical mean and residual kernel; no duplicate GP |
| models/standard/variational.py | SingleTaskVariationalGP forwards mean and kernel; fit uses stored training data | Reuse; validate transformed training path before claiming transform compatibility |
| models/standard/single_task.py | MixedSingleTaskGP exposes cont_kernel_factory but not mean_module | Evaluate upstream support before extending; do not silently ignore physical mean |
| models/standard/multi_fidelity.py | SingleTaskMultiFidelityGP accepts covar_module | Reuse fidelity coordinates and cost-aware acquisition; add discrepancy only where needed |
| models/base.py | fit, make_mll, raw data retention | Preserve existing contracts |
| temporal/state_space.py, temporal/kalman.py | LinearStateSpace, discretize, kalman_filter, kalman_smoother | Reuse linear dynamics and filtering |
| temporal/particle_filter.py, temporal/online.py | Modules present; detailed behavior not yet verified | Inspect at Phase 11 |
| acquisition/composition.py | Objective and feasibility bridges | Reuse acquisition composition |
| models/factory.py, acquisition/factory.py, optim/factory.py | Existing registries | Extend existing registry only if a distinct public model or acquisition is warranted |
| study/study.py | ask, tell, ask_batch, optimize, available observations | No parallel physics Study |

BoTorch dependency is >=0.18.1,<0.19; Python >=3.11. Keep the existing core dependency set. Optional symbolic or numerical inference backends must be checked for licensing, Python 3.11–3.13, Windows and CPU support before adding extras. No optional backend is approved by this phase.

## Design contracts

- Physical functions consume physical coordinates and return physical units. A mean used inside a GP must instead return model-space values. For affine normalization x=(u-a)/b and standardization z=(y-m)/s, use m_GP(x)=(g(a+b*x)-m)/s. Never apply either transform twice. Start with fixed affine transforms and single-output semantics; reject unsupported combinations explicitly.
- Residual model f=g+delta: a deterministic g is a mean function; uncertain g requires joint uncertainty or a justified independence assumption. Multiplicative and nonlinear correction may require non-Gaussian posterior handling.
- Preserve batch, q, output shapes, dtype/device, autograd and state serialization. Fixed tensor constants should be registered buffers; learned parameters must be registered parameters with appropriate constraints.
- Non-differentiable simulators must not be presented as differentiable acquisition objectives; choose existing compatible search strategies or fit a surrogate.
- Linear operators act on both covariance arguments, cov(Lu,L'u)=L_x L'_x' k. Check kernel differentiability, covariance symmetry and positive semidefiniteness. Distinguish hard structural constraints, virtual observations and soft likelihoods; finite collocation does not guarantee global satisfaction.
- Calibration separates observation noise, parameter uncertainty and structural discrepancy. Report identifiability limitations; no claim of unique parameter recovery.
- Existing fit/posterior contracts take precedence. Test condition_on_observations and fantasize where supported, and reject unsupported lookahead. Register capabilities only after executable evidence.
- Keep components in physics/ as needed, specialized models in models/physics/ only when composition fails, acquisitions in acquisition/. No physics-specific Factory, Study or optimizer. Do not create empty package trees.

## Roadmap and acceptance

| Phase | Scope | Acceptance evidence |
| --- | --- | --- |
| 1 | Audit, contracts, smoke tests | Existing exact/variational mean-kernel composition and exact GP acquisition gradient |
| 2 | Physical means, parameters, features, simulator adapter, coordinate bridge | Unit and transform tests, serialization, fit/posterior |
| 3 | Additive, multiplicative, affine and input-dependent discrepancy | Compare physical-only, GP-only and hybrid; uncertainty semantics |
| 4 | Symmetry, invariance, physical kernels | PSD, symmetry and gradient tests |
| 5 | Derivative observations | Mixed value/derivative analytic checks |
| 6 | Linear operators, representative ODE/PDE, boundary and shape constraints | Analytic residual and constraint tests; distinguish exact/approximate |
| 7 | Bayesian calibration and inverse problems | MAP, approximate/posterior inference and identifiability diagnostics |
| 8 | Physics multi-fidelity | Fidelity bias, cost and target-fidelity evaluation |
| 9 | Symbolic regression and equation discovery adapters | Safe expression conversion, independent validation and residual GP |
| 10 | Physics dynamics and temporal GP | Rollout, state-space and uncertainty checks |
| 11 | Data assimilation and domain adaptation | Reuse filters, test joint state/parameter updates |
| 12 | Physics-informed BO, piBO, ColaBO | Reuse standard acquisitions; compare regret and prior misspecification |
| 13 | Physics-informed AL | Information gain for parameters, models and fields; cost-aware selection |
| 14 | Optional PINN/neural operator interoperability | Explicit posterior and capability contract; no new solver framework |
| 15 | Integrated validation, benchmark and documentation | CI, public API, guide and notebook coverage |

Phase-specific implementation must include tests and documentation together. Final evaluation includes RMSE, NLPD, coverage, extrapolation, equation residual, constraint violation, parameter error, regret, evaluation cost and misspecified physics. Use matched seeds and budgets. MPC, generic PDE solvers, symbolic search engines and standalone PINN training frameworks are out of scope. External backend availability and detailed temporal compatibility remain open gates, not completed features.

## Reading baseline

- Rasmussen and Williams, Gaussian Processes for Machine Learning (2006), chapters 2, 4 and 9: mean/covariance, derivatives.
- Kennedy and O'Hagan (2001), Bayesian Calibration of Computer Models, DOI 10.1111/1467-9868.00294.
- Solak et al. (2003), Derivative observations in Gaussian process models of dynamic systems.
- Álvarez, Luengo and Lawrence (2009), Latent Force Models.
- Brunton, Proctor and Kutz (2016), Discovering governing equations from data by sparse identification of nonlinear dynamical systems, DOI 10.1073/pnas.1517384113.

These are foundational reading candidates; method-level literature verification is required before implementing each phase. This design does not assert that all proposed methods are currently supported.
