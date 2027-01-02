"""Single-objective continuous candidate generation for Study."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from importlib import import_module
from inspect import signature
from math import ceil, floor
from typing import Any

import torch
from botorch.acquisition.logei import qLogExpectedImprovement
from torch import Tensor
from torch.quasirandom import SobolEngine

from robotorchan.acquisition.dynamic import make_dynamic_acquisition
from robotorchan.acquisition.factory import get_acquisition_constructor
from robotorchan.models.base import normalize_feature_dims
from robotorchan.models.standard.single_task import MixedSingleTaskGP, SingleTaskGP
from robotorchan.optim.base import SearchStrategy
from robotorchan.optim.capabilities import OPTIMIZER_CAPABILITIES
from robotorchan.optim.constraints.contracts import CandidateConstraints
from robotorchan.optim.domains.variable_space import MixedVariableSpace
from robotorchan.optim.factory import create_optimizer
from robotorchan.optim.search_factory import create_search_strategy, list_search_strategies
from robotorchan.study.adaptive import AdaptiveAcquisitionRule, AdaptiveAcquisitionSchedule
from robotorchan.study.feasibility import is_feasible
from robotorchan.study.schedule import (
    AcquisitionSchedule,
    AcquisitionStage,
    ModelSchedule,
    ModelStage,
    OptimizerSchedule,
    OptimizerStage,
)
from robotorchan.study.search_space import SearchSpace
from robotorchan.study.trial import Trial


class CandidateGenerator:
    """Connect Study history to existing models, acquisitions, and optimizers."""

    def __init__(
        self,
        space: SearchSpace,
        *,
        direction: str = "maximize",
        model: str | Callable[..., Any] | None = None,
        model_kwargs: Mapping[str, Any] | None = None,
        acquisition: str | Callable[..., Any] = qLogExpectedImprovement,
        acquisition_kwargs: Mapping[str, Any] | None = None,
        acquisition_schedule: AcquisitionSchedule | Sequence[AcquisitionStage] | None = None,
        adaptive_schedule: (
            AdaptiveAcquisitionSchedule | Sequence[AdaptiveAcquisitionRule] | None
        ) = None,
        model_schedule: ModelSchedule | Sequence[ModelStage] | None = None,
        refit_interval: int = 1,
        optimizer_schedule: OptimizerSchedule | Sequence[OptimizerStage] | None = None,
        optimizer: str | SearchStrategy = "botorch",
        optimizer_kwargs: Mapping[str, Any] | None = None,
        n_initial_trials: int = 3,
        seed: int | None = None,
        variable_space: MixedVariableSpace | None = None,
        constraints: CandidateConstraints | None = None,
    ) -> None:
        if direction not in {"maximize", "minimize"}:
            raise ValueError("direction must be 'maximize' or 'minimize'.")
        if type(n_initial_trials) is not int or n_initial_trials < 0:
            raise ValueError("n_initial_trials must be a non-negative integer.")
        self.space = space
        self.variable_space = space.resolve_variable_space(variable_space)
        if model is None:
            model = (
                MixedSingleTaskGP
                if self.variable_space is not None and self.variable_space.categorical_dims
                else SingleTaskGP
            )
        if isinstance(model, str):
            models = import_module("robotorchan.models")
            model = models.get_model_constructor(model)
        if isinstance(acquisition, str):
            acquisition = get_acquisition_constructor(acquisition)
        if not callable(model) or not callable(acquisition):
            raise TypeError("model and acquisition must be registered names or callable.")
        if not isinstance(optimizer, (str, SearchStrategy)):
            raise TypeError("optimizer must be a backend name or SearchStrategy.")
        self.constraints = constraints
        self.direction = direction
        self.model = model
        self.model_kwargs = dict(model_kwargs or {})
        # Reuse explicit constructor contracts, including registered builders.
        # Do not infer parameters through an arbitrary **kwargs signature.
        if self.variable_space is not None:
            expected = set(self.variable_space.categorical_dims)
            if model is MixedSingleTaskGP and not expected:
                raise ValueError("MixedSingleTaskGP requires categorical dimensions.")
            try:
                parameters = signature(model).parameters
            except (TypeError, ValueError):
                parameters = {}
            if expected and "cat_dims" in parameters:
                self._resolve_model_categories(expected)
                if "categorical_values" in parameters:
                    self._resolve_model_category_values()
        self.acquisition = acquisition
        if isinstance(acquisition_schedule, Sequence) and not isinstance(acquisition_schedule, str):
            acquisition_schedule = AcquisitionSchedule(tuple(acquisition_schedule))
        if acquisition_schedule is not None and not isinstance(
            acquisition_schedule, AcquisitionSchedule
        ):
            raise TypeError("acquisition_schedule must be a schedule or sequence of stages.")
        self.acquisition_schedule = acquisition_schedule
        if isinstance(adaptive_schedule, Sequence) and not isinstance(adaptive_schedule, str):
            adaptive_schedule = AdaptiveAcquisitionSchedule(tuple(adaptive_schedule))
        if adaptive_schedule is not None and not isinstance(
            adaptive_schedule, AdaptiveAcquisitionSchedule
        ):
            raise TypeError("adaptive_schedule must be a schedule or sequence of rules.")
        self.adaptive_schedule = adaptive_schedule
        if isinstance(model_schedule, Sequence) and not isinstance(model_schedule, str):
            model_schedule = ModelSchedule(tuple(model_schedule))
        if model_schedule is not None and not isinstance(model_schedule, ModelSchedule):
            raise TypeError("model_schedule must be a schedule or sequence of stages.")
        if isinstance(optimizer_schedule, Sequence) and not isinstance(optimizer_schedule, str):
            optimizer_schedule = OptimizerSchedule(tuple(optimizer_schedule))
        if optimizer_schedule is not None and not isinstance(optimizer_schedule, OptimizerSchedule):
            raise TypeError("optimizer_schedule must be a schedule or sequence of stages.")
        if type(refit_interval) is not int or refit_interval < 1:
            raise ValueError("refit_interval must be a positive integer.")
        self.refit_interval = refit_interval
        self._refit_cache = None
        self.last_generation: dict[str, str] = {}
        self._fit_mode = "full"
        self._acquisition_source = "default"
        self.model_schedule = model_schedule
        self.optimizer_schedule = optimizer_schedule
        self.acquisition_kwargs = dict(acquisition_kwargs or {})
        self.optimizer_kwargs = dict(optimizer_kwargs or {})
        if isinstance(optimizer, str) and optimizer in list_search_strategies():
            optimizer = create_search_strategy(optimizer, self._bounds(), **self.optimizer_kwargs)
            self.optimizer_kwargs = {}
        if isinstance(optimizer, str):
            if optimizer.lower() not in OPTIMIZER_CAPABILITIES:
                raise ValueError("Study requires a scalar dispatcher optimizer or SearchStrategy.")
            create_optimizer(optimizer, **self.optimizer_kwargs)
        self.optimizer = optimizer
        self.n_initial_trials = n_initial_trials
        self._sobol = SobolEngine(len(space.bounds), scramble=True, seed=seed)
        self._random = torch.Generator()
        if seed is not None:
            self._random.manual_seed(seed)

    def _resolve_model_categories(self, expected: set[int]) -> None:
        supplied = self.model_kwargs.get("cat_dims", sorted(expected))
        d = len(self.space.bounds)
        message = "cat_dims must match variable_space categorical dimensions."
        try:
            normalized = normalize_feature_dims(supplied, d, name="cat_dims")
        except (TypeError, ValueError) as error:
            raise ValueError(message) from error
        if set(normalized) != expected:
            raise ValueError(message)
        self.model_kwargs["cat_dims"] = list(normalized)

    def _resolve_model_category_values(self) -> None:
        domain = dict(self.variable_space.categorical_values)
        supplied = self.model_kwargs.get("categorical_values")
        if supplied is not None:
            if not isinstance(supplied, Mapping):
                raise ValueError("categorical_values must match the Study domain.")
            dims = normalize_feature_dims(
                tuple(supplied), len(self.space.bounds), name="categorical_values"
            )
            values = dict(zip(dims, supplied.values(), strict=True))
            if set(values) != set(domain) or any(
                len(values[dim]) != len(codes) or set(values[dim]) != set(codes)
                for dim, codes in domain.items()
            ):
                raise ValueError("categorical_values must match the Study domain.")
        self.model_kwargs["categorical_values"] = domain

    def _bounds(self) -> Tensor:
        return torch.tensor(list(self.space.bounds.values()), dtype=torch.double).T

    def propose(self, completed: list[Trial]) -> dict[str, float]:
        """Generate one candidate using the existing q-batch implementation."""
        return self.propose_batch(completed, q=1)[0]

    def propose_batch(
        self,
        completed: list[Trial],
        *,
        q: int,
        fixed_features: Mapping[int, float] | None = None,
        decision_time: float | None = None,
        time_dim: int | None = None,
        pending: list[Trial] | None = None,
    ) -> list[dict[str, float]]:
        """Generate q joint candidates from completed observations."""
        if isinstance(q, bool) or not isinstance(q, int) or q < 1:
            raise ValueError("q must be a positive integer.")
        self.last_generation = {}
        bounds = self._bounds()
        fixed = dict(fixed_features or {})
        if any(type(dim) is not int or dim < 0 or dim >= bounds.shape[1] for dim in fixed):
            raise ValueError("Fixed feature indices must refer to Study dimensions.")
        for dim, value in fixed.items():
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not torch.isfinite(torch.tensor(value, dtype=bounds.dtype))
            ):
                raise ValueError("Fixed feature values must be finite numbers.")
            if not bounds[0, dim] <= value <= bounds[1, dim]:
                raise ValueError("Fixed feature value is outside Study bounds.")
        if self.variable_space is not None:
            self.variable_space.validate_fixed_features(fixed)
        if len(completed) < self.n_initial_trials:
            metadata = {
                "optimizer": (
                    "random"
                    if self.constraints is not None and self.constraints.has_constraints
                    else "sobol"
                ),
                "fit": "initial",
            }
            candidate = None
            for _ in range(2048):
                points = (
                    torch.rand(
                        q, len(self.space.bounds), generator=self._random, dtype=bounds.dtype
                    )
                    if self.constraints is not None and self.constraints.has_constraints
                    else self._sobol.draw(q).to(dtype=bounds.dtype)
                )
                proposal = bounds[0] + (bounds[1] - bounds[0]) * points
                if self.variable_space is not None:
                    for dim in self.variable_space.integer_dims:
                        lower = ceil(float(bounds[0, dim]))
                        upper = floor(float(bounds[1, dim]))
                        index = (points[:, dim] * (upper - lower + 1)).floor()
                        proposal[:, dim] = lower + index.clamp(max=upper - lower)
                    for dim, values in self.variable_space.categorical_values.items():
                        index = torch.clamp(
                            (points[:, dim] * len(values)).long(), max=len(values) - 1
                        )
                        proposal[:, dim] = torch.tensor(values, dtype=bounds.dtype)[index]
                for dim, value in fixed.items():
                    proposal[:, dim] = value
                if is_feasible(proposal, self.constraints, variable_space=self.variable_space):
                    candidate = proposal
                    break
            if candidate is None:
                raise RuntimeError(
                    "Unable to generate a feasible initial q-batch after 2048 attempts."
                )
        else:
            model, train_x, train_y = self.fit_model(completed, decision_time, time_dim)
            acq = self.build_acquisition(
                model,
                train_x,
                train_y,
                q=q,
                fixed=fixed,
                decision_time=decision_time,
                pending=pending,
            )
            optimizer, optimizer_kwargs = self.resolve_optimizer(len(completed))
            metadata = {
                "model": type(model).__name__,
                "acquisition": type(acq).__name__,
                "optimizer": optimizer if isinstance(optimizer, str) else type(optimizer).__name__,
                "fit": self._fit_mode,
                "acquisition_source": self._acquisition_source,
            }
            if isinstance(optimizer, SearchStrategy):
                if fixed:
                    raise ValueError("Context-fixed proposals require a named optimizer backend.")
                if self.constraints is not None and self.constraints.has_constraints:
                    raise ValueError("CandidateConstraints requires a named optimizer backend.")
                if self.variable_space is not None:
                    raise ValueError("Mixed variable_space requires a named optimizer backend.")
                if not torch.equal(optimizer.bounds.to(dtype=bounds.dtype), bounds):
                    raise ValueError("SearchStrategy bounds must match Study bounds.")
                if optimizer_kwargs:
                    raise ValueError("optimizer_kwargs cannot accompany SearchStrategy.")
                candidate = optimizer.optimize(acq, q=q).candidates
            else:
                options = dict(optimizer_kwargs)
                options.setdefault("num_restarts", 5)
                options.setdefault("raw_samples", 64)
                if fixed and "fixed_features" in options:
                    raise ValueError("optimizer_kwargs must not override context fixed features.")
                optimize = create_optimizer(optimizer)
                candidate, _ = optimize(
                    acq,
                    bounds,
                    q=q,
                    variable_space=self.variable_space,
                    constraints=self.constraints,
                    fixed_features=fixed or None,
                    **options,
                )
        if candidate.shape != (q, len(self.space.bounds)):
            raise ValueError("Optimizer must return candidates with shape [q, d].")
        for dim, value in fixed.items():
            if not torch.allclose(
                candidate[:, dim], torch.full_like(candidate[:, dim], value), atol=1e-8, rtol=0
            ):
                raise ValueError("Optimizer did not preserve the supplied context.")
        if not is_feasible(candidate, self.constraints, variable_space=self.variable_space):
            raise ValueError("Optimizer returned candidates violating CandidateConstraints.")
        results = []
        for point in candidate.detach().tolist():
            params = dict(zip(self.space.bounds, point, strict=True))
            self.space.validate(params)
            if self.variable_space is not None:
                for dim in self.variable_space.integer_dims:
                    if not float(point[dim]).is_integer():
                        raise ValueError("Optimizer returned a non-integer candidate.")
                for dim, values in self.variable_space.categorical_values.items():
                    if point[dim] not in values:
                        raise ValueError("Optimizer returned an invalid categorical candidate.")
            results.append(params)
        self.last_generation = metadata
        return results

    def resolve_optimizer(self, n_completed: int) -> tuple[Any, dict[str, Any]]:
        """Resolve a scheduled named backend or the default optimizer."""
        stage = self.optimizer_schedule.resolve(n_completed) if self.optimizer_schedule else None
        if stage is None:
            return self.optimizer, dict(self.optimizer_kwargs)
        return stage.optimizer, dict(stage.kwargs)

    def resolve_model(self, n_completed: int) -> tuple[Any, dict[str, Any]]:
        """Resolve a scheduled model with the same categorical-domain contract."""
        stage = self.model_schedule.resolve(n_completed) if self.model_schedule else None
        if stage is None:
            return self.model, dict(self.model_kwargs)
        constructor = stage.model
        options = dict(stage.kwargs)
        if self.variable_space is not None:
            expected = set(self.variable_space.categorical_dims)
            parameters = signature(constructor).parameters
            if constructor is MixedSingleTaskGP and not expected:
                raise ValueError("MixedSingleTaskGP requires categorical dimensions.")
            if expected and "cat_dims" in parameters:
                supplied = options.get("cat_dims", sorted(expected))
                dims = normalize_feature_dims(supplied, len(self.space.bounds), name="cat_dims")
                if set(dims) != expected:
                    raise ValueError("cat_dims must match variable_space categorical dimensions.")
                options["cat_dims"] = list(dims)
                if "categorical_values" in parameters:
                    domain = dict(self.variable_space.categorical_values)
                    if options.get("categorical_values", domain) != domain:
                        raise ValueError("categorical_values must match the Study domain.")
                    options["categorical_values"] = domain
        return constructor, options

    def fit_model(
        self,
        completed: list[Trial],
        decision_time: float | None = None,
        time_dim: int | None = None,
        *,
        force_refit: bool = False,
    ) -> tuple[Any, Tensor, Tensor]:
        """Fit in maximization coordinates without proposing a candidate."""
        if not completed:
            raise ValueError("Study.fit() requires at least one completed trial.")
        names = tuple(self.space.bounds)
        train_x = torch.tensor(
            [[trial.params[name] for name in names] for trial in completed],
            dtype=torch.double,
        )
        values = torch.tensor([[trial.value] for trial in completed], dtype=torch.double)
        train_y = values if self.direction == "maximize" else -values
        constructor, model_options = self.resolve_model(len(completed))
        if decision_time is not None:
            parameters = signature(constructor).parameters
            if "decision_time" in parameters:
                model_options["decision_time"] = decision_time
            if "time_dim" in parameters:
                model_options["time_dim"] = time_dim
            if "available_times" in parameters:
                model_options["available_times"] = train_x.new_tensor(
                    [trial.available_time for trial in completed]
                )
        stage = self.model_schedule.resolve(len(completed)) if self.model_schedule else None
        cache = self._refit_cache
        # Restrict conditioning to known exact GP wrappers and static observations.
        reusable = (
            self.refit_interval > 1
            and decision_time is None
            and constructor in (SingleTaskGP, MixedSingleTaskGP)
            and not model_options.get("input_transform")
            and model_options.get("train_Yvar") is None
        )
        if reusable and not force_refit and cache is not None:
            previous, old_x, old_y, old_stage, old_constructor = cache
            n = len(old_y)
            if (
                old_stage is stage
                and old_constructor is constructor
                and n <= len(train_y) < n + self.refit_interval
                and torch.equal(old_x, train_x[:n])
                and torch.equal(old_y, train_y[:n])
            ):
                model = deepcopy(previous)
                if len(train_y) > n:
                    model.eval()
                    with torch.no_grad():
                        model.posterior(train_x[n:])
                        model = model.condition_on_observations(train_x[n:], train_y[n:])
                    model.eval()
                self._fit_mode = "condition" if len(train_y) > n else "reuse"
                return model, train_x, train_y
        model = constructor(train_x, train_y, **model_options)
        fit = getattr(model, "fit", None)
        if not callable(fit):
            raise TypeError("Study model must expose fit().")
        fit()
        self._fit_mode = "full"
        self._refit_cache = (
            (deepcopy(model), train_x.clone(), train_y.clone(), stage, constructor)
            if reusable
            else None
        )
        return model, train_x, train_y

    def build_acquisition(
        self,
        model: Any,
        train_x: Tensor,
        train_y: Tensor,
        *,
        q: int = 1,
        fixed: Mapping[int, float] | None = None,
        decision_time: float | None = None,
        pending: list[Trial] | None = None,
    ) -> Any:
        """Build the configured acquisition from the matching fitted data."""
        names = tuple(self.space.bounds)
        self._acquisition_source = "default"
        acquisition = self.acquisition
        kwargs = dict(self.acquisition_kwargs)
        if self.acquisition_schedule is not None:
            stage = self.acquisition_schedule.resolve(len(train_y))
            if stage is not None:
                self._acquisition_source = "fixed"
                acquisition = stage.acquisition
                kwargs = dict(stage.kwargs)
        if self.adaptive_schedule is not None:
            stage = self.adaptive_schedule.resolve(model, train_x, train_y, q=q)
            if stage is not None:
                self._acquisition_source = "adaptive"
                acquisition = stage.acquisition
                kwargs = dict(stage.kwargs)
        parameters = signature(acquisition).parameters
        if "model" in parameters:
            kwargs.setdefault("model", model)
        needs_threshold = "best_f" in parameters and "best_f" not in kwargs
        if acquisition is make_dynamic_acquisition:
            if kwargs.setdefault("q", q) != q:
                raise ValueError("Dynamic acquisition q must match Study batch size.")
            needs_threshold = (
                needs_threshold
                and kwargs.get("method", "ucb") == "ei"
                and kwargs.get("reference_X") is None
            )
        if needs_threshold:
            if decision_time is None:
                kwargs["best_f"] = train_y.max().item()
            else:
                reference = train_x.clone()
                for dim, value in (fixed or {}).items():
                    reference[:, dim] = value
                with torch.no_grad():
                    kwargs["best_f"] = model.posterior(reference).mean.max().item()
        if pending:
            if "X_pending" not in parameters:
                raise ValueError("Pending trials require X_pending acquisition support.")
            if "X_pending" in kwargs:
                raise ValueError("Study manages pending inputs from its trial history.")
            kwargs["X_pending"] = train_x.new_tensor(
                [[trial.params[name] for name in names] for trial in pending]
            )
        if "X_baseline" in parameters:
            kwargs.setdefault("X_baseline", train_x)
        return acquisition(**kwargs)
