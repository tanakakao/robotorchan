"""In-memory Study core, independent of model training and optimizers."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace
from math import isfinite
from time import monotonic
from typing import Any

import torch
from botorch.acquisition.logei import qLogExpectedImprovement

from robotorchan.optim.base import SearchStrategy
from robotorchan.optim.constraints.contracts import CandidateConstraints
from robotorchan.optim.domains.variable_space import MixedVariableSpace
from robotorchan.study.adaptive import AdaptiveAcquisitionRule, AdaptiveAcquisitionSchedule
from robotorchan.study.feasibility import is_feasible
from robotorchan.study.generation import CandidateGenerator
from robotorchan.study.schedule import (
    AcquisitionSchedule,
    AcquisitionStage,
    ModelSchedule,
    ModelStage,
    OptimizerSchedule,
    OptimizerStage,
)
from robotorchan.study.search_space import ParameterDefinition, SearchSpace
from robotorchan.study.trial import Trial, TrialState
from robotorchan.workflow.components import SelectionStatus
from robotorchan.workflow.problem import ProblemSpec
from robotorchan.workflow.recommendation import WorkflowRecommendation, check_compatibility


class Study:
    """Manage experiment trials with stable, monotonically increasing IDs."""

    def __init__(
        self,
        search_space: SearchSpace,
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
        context_names: tuple[str, ...] = (),
        output_names: tuple[str, ...] = (),
        decoupled_proposer: Callable[..., Any] | None = None,
    ) -> None:
        self.search_space = search_space
        names = tuple(search_space.bounds)
        if (
            len(set(context_names)) != len(context_names)
            or any(name not in names for name in context_names)
            or len(context_names) == len(names)
        ):
            raise ValueError("context_names must be unique known dimensions with decisions left.")
        self.context_names = tuple(context_names)
        if len(set(output_names)) != len(output_names) or any(
            not isinstance(name, str) or not name for name in output_names
        ):
            raise ValueError("output_names must contain unique nonempty names.")
        if bool(output_names) != (decoupled_proposer is not None):
            raise ValueError("Decoupled Study requires output_names and a proposer.")
        if decoupled_proposer is not None and not callable(decoupled_proposer):
            raise TypeError("decoupled_proposer must be callable.")
        if output_names and any(
            s is not None
            for s in (acquisition_schedule, model_schedule, optimizer_schedule, adaptive_schedule)
        ):
            raise ValueError("Acquisition schedules require scalar Study.")
        self.output_names = tuple(output_names)
        self.decoupled_proposer = decoupled_proposer
        self._generator = CandidateGenerator(
            search_space,
            direction=direction,
            model=model,
            model_kwargs=model_kwargs,
            acquisition=acquisition,
            acquisition_kwargs=acquisition_kwargs,
            acquisition_schedule=acquisition_schedule,
            adaptive_schedule=adaptive_schedule,
            model_schedule=model_schedule,
            refit_interval=refit_interval,
            optimizer_schedule=optimizer_schedule,
            optimizer=optimizer,
            optimizer_kwargs=optimizer_kwargs,
            n_initial_trials=n_initial_trials,
            seed=seed,
            variable_space=variable_space,
            constraints=constraints,
        )
        self._trials: dict[int, Trial] = {}
        self._next_number = 0
        self._next_batch_id = 0
        self._fitted: tuple[Any, torch.Tensor, torch.Tensor] | None = None
        self._acquisition: Any = None
        self._is_running = False
        self._stop_requested = False
        self._stop_reason: str | None = None

    @property
    def direction(self) -> str:
        """Return the original objective direction."""
        return self._generator.direction

    @property
    def candidate_constraints(self) -> CandidateConstraints | None:
        """Configured deterministic candidate constraints."""
        return self._generator.constraints

    @property
    def variable_space(self) -> MixedVariableSpace | None:
        """Configured mixed-variable domain."""
        return self._generator.variable_space

    def trust_region_bounds(self) -> torch.Tensor:
        """Return a detached snapshot of the current single TuRBO region."""
        from robotorchan.optim.trust_region.turbo import TuRBOStrategy

        optimizer = self._generator.optimizer
        if not isinstance(optimizer, TuRBOStrategy):
            raise NotImplementedError("Study trust-region inspection requires TuRBOStrategy.")
        return optimizer.trust_region_bounds().detach().clone()

    @property
    def is_fitted(self) -> bool:
        """Whether a current inspection model is cached."""
        return self._fitted is not None

    def fit(self, *, force: bool = False) -> Study:
        """Fit completed scalar trials for inspection, independently of ask().

        Reuse the snapshot until another observation completes or force=True.
        The model uses the same maximization convention as candidate generation.
        """
        if self.output_names:
            raise NotImplementedError("Study.fit() requires scalar observations.")
        if any(t.decision_time is not None for t in self.trials):
            raise NotImplementedError("Timed observations require an explicit decision clock.")
        if force or self._fitted is None:
            completed = [t for t in self.trials if t.state is TrialState.COMPLETE]
            with torch.random.fork_rng(devices=[]):
                self._fitted = self._generator.fit_model(completed, force_refit=True)
            self._acquisition = None
        return self

    @property
    def model(self) -> Any:
        """Fit on demand. For minimization the model predicts negative objective values."""
        self.fit()
        assert self._fitted is not None
        return self._fitted[0]

    @property
    def acquisition(self) -> Any:
        """Return the current q=1 inspection acquisition, built on demand."""
        self.fit()
        assert self._fitted is not None
        if self._acquisition is None:
            with torch.random.fork_rng(devices=[]):
                self._acquisition = self._generator.build_acquisition(*self._fitted)
        return self._acquisition

    def available_trials(self, decision_time: float) -> tuple[Trial, ...]:
        """Return completed observations available at a declared decision clock."""
        if (
            isinstance(decision_time, bool)
            or not isinstance(decision_time, (int, float))
            or not isfinite(decision_time)
        ):
            raise ValueError("Decision time must be finite.")
        return tuple(
            trial
            for trial in self.trials
            if trial.state is TrialState.COMPLETE
            and trial.available_time is not None
            and trial.available_time <= decision_time
        )

    def available_observations(self, decision_time: float, output: str) -> tuple[Trial, ...]:
        """Return snapshots with only the requested arrived output exposed."""
        if (
            isinstance(decision_time, bool)
            or not isinstance(decision_time, (int, float))
            or not isfinite(decision_time)
        ):
            raise ValueError("Decision time must be finite.")
        if output not in self.output_names:
            raise ValueError("Unknown Study output.")
        return tuple(
            replace(
                trial,
                evaluation_mask=(output,),
                state=TrialState.COMPLETE,
                observations={output: trial.observations[output]},
                output_available_times={output: trial.output_available_times[output]},
                actual_costs=(
                    {output: trial.actual_costs[output]} if output in trial.actual_costs else {}
                ),
            )
            for trial in self.trials
            if output in trial.output_available_times
            and trial.output_available_times[output] <= decision_time
        )

    @property
    def trials(self) -> tuple[Trial, ...]:
        """Return immutable trial snapshots in registration order."""
        return tuple(self._trials.values())

    def trials_dataframe(self, *, states: tuple[TrialState, ...] | None = None) -> Any:
        """Export trial snapshots as a pandas DataFrame.

        Columns are number, state, value, followed by named search-space
        parameters in declaration order. Non-complete values are missing.
        """
        try:
            import pandas as pd
        except ImportError as exc:
            raise ImportError(
                "DataFrame export requires pandas. Install robotorchan[dataframe]."
            ) from exc

        if states is not None and (
            not isinstance(states, tuple)
            or any(not isinstance(state, TrialState) for state in states)
        ):
            raise TypeError("states must be a tuple of TrialState values.")
        names = tuple(self.search_space.bounds)
        columns = ["number", "state", "value", *names]
        if any(t.batch_id is not None for t in self.trials):
            columns += ["batch_id", "batch_index", "batch_size"]
        if self.output_names:
            columns += [
                "evaluation_mask",
                *[f"observation:{n}" for n in self.output_names],
                *[f"actual_cost:{n}" for n in self.output_names],
            ]
        timed = any(trial.decision_time is not None for trial in self.trials)
        if timed:
            columns += ["decision_time", "evaluation_time", "available_time"]
            columns += [f"available_time:{name}" for name in self.output_names]
        rows = [
            {
                "number": trial.number,
                "state": trial.state.value,
                "value": trial.value,
                **trial.params,
                "batch_id": trial.batch_id,
                "batch_index": trial.batch_index,
                "batch_size": trial.batch_size,
                **(
                    {
                        "decision_time": trial.decision_time,
                        "evaluation_time": trial.evaluation_time,
                        "available_time": trial.available_time,
                        **{
                            f"available_time:{n}": t
                            for n, t in trial.output_available_times.items()
                        },
                    }
                    if timed
                    else {}
                ),
                **(
                    {
                        "evaluation_mask": trial.evaluation_mask,
                        **{f"observation:{n}": v for n, v in trial.observations.items()},
                        **{f"actual_cost:{n}": v for n, v in trial.actual_costs.items()},
                    }
                    if self.output_names
                    else {}
                ),
            }
            for trial in self.trials
            if states is None or trial.state in states
        ]
        return pd.DataFrame.from_records(rows, columns=columns)

    def generation_dataframe(self) -> Any:
        """Return proposal provenance separately from parameter columns."""
        import pandas as pd

        return pd.DataFrame.from_records(
            [
                {"number": trial.number, "batch_id": trial.batch_id, **trial.generation}
                for trial in self.trials
                if trial.generation
            ],
            columns=[
                "number",
                "batch_id",
                "model",
                "acquisition",
                "optimizer",
                "fit",
                "acquisition_source",
            ],
        )

    @property
    def best_trial(self) -> Trial:
        """Return the best completed trial, or raise if none exists."""
        if self.output_names:
            raise ValueError("Decoupled Study has no implicit scalar best trial.")
        completed = [trial for trial in self.trials if trial.state is TrialState.COMPLETE]
        if not completed:
            raise ValueError("No completed trials are available.")
        if self._generator.direction == "maximize":
            return max(completed, key=lambda trial: trial.value)
        return min(completed, key=lambda trial: trial.value)

    @property
    def best_value(self) -> float:
        """Return the best completed objective value."""
        return self.best_trial.value

    @property
    def best_params(self) -> Mapping[str, float]:
        """Return the best completed trial parameters."""
        return self.best_trial.params

    @property
    def is_running(self) -> bool:
        """Whether an optimize call is currently active."""
        return self._is_running

    @property
    def stop_reason(self) -> str | None:
        """Reason for the most recent optimize exit, or None before/during a run."""
        return self._stop_reason

    def stop(self) -> None:
        """Request a cooperative stop after the active batch and callbacks."""
        if not self._is_running:
            raise RuntimeError("stop() requires an active optimize call.")
        self._stop_requested = True

    def optimize(
        self,
        objective: Callable[[Trial], float],
        n_trials: int | None = None,
        *,
        max_evaluations: int | None = None,
        callbacks: list[Callable[[Study, Trial], None]] | None = None,
        catch: tuple[type[Exception], ...] = (),
        q: int = 1,
        timeout: float | None = None,
        stopping: Iterable[Callable[[Study, Trial], bool]] = (),
    ) -> None:
        """Run joint candidate batches with sequential objective evaluation.

        Objective receives a Trial and returns one finite scalar. Exceptions
        matching catch mark the trial failed; other exceptions are re-raised
        after marking the trial failed. Callback errors propagate. Timeout is
        measured in seconds using a monotonic clock and checked between batches.
        Neither timeout nor stop() interrupts an active objective or callback.

        n_trials caps BO iterations (q candidates per iteration), excluding
        initialization. Existing completed observations count toward
        n_initial_trials. n_trials=0 runs only the missing initialization.
        max_evaluations caps new evaluation attempts, including initialization
        and failures, for this call only; batches shrink to fit the budget.
        Either n_trials or max_evaluations must be specified.

        Without an evaluation cap, initialization attempts are limited to the
        initial deficit at call entry. If caught failures leave a deficit,
        stop with "initialization_incomplete"; resume or supply a cap to retry.
        With a cap, initial failures may be retried within that cap.
        Stop requests, timeout and predicates take effect at batch boundaries.
        Stopping predicates are checked after each callback; any true result stops
        further batches. An uncaught error fails remaining running batch members.
        """
        if self._is_running:
            raise RuntimeError("Nested optimize calls are not supported.")
        if timeout is not None and (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not isfinite(timeout)
            or timeout < 0
        ):
            raise ValueError("timeout must be a finite nonnegative number of seconds.")
        if self.output_names:
            raise NotImplementedError("Use ask/tell with named observations for decoupled Study.")
        if not callable(objective):
            raise TypeError("objective must be callable.")
        for name, limit in (("n_trials", n_trials), ("max_evaluations", max_evaluations)):
            if limit is not None and (type(limit) is not int or limit < 0):
                raise ValueError(f"{name} must be a non-negative integer or None.")
        if n_trials is None and max_evaluations is None:
            raise ValueError("Specify n_trials or max_evaluations.")
        if type(q) is not int or q < 1:
            raise ValueError("q must be a positive integer.")
        if not isinstance(catch, tuple) or any(
            not isinstance(exc, type) or not issubclass(exc, Exception) for exc in catch
        ):
            raise TypeError("catch must be a tuple of Exception subclasses.")
        callbacks = list(callbacks or [])
        if not all(callable(callback) for callback in callbacks):
            raise TypeError("callbacks must contain callables.")
        criteria = tuple(stopping)
        if not all(callable(criterion) for criterion in criteria):
            raise TypeError("stopping must contain callables.")
        deadline = None if timeout is None else monotonic() + timeout
        self._stop_requested = False
        self._stop_reason = None
        self._is_running = True
        criterion_met = False
        try:
            remaining_iterations = n_trials
            remaining_evaluations = max_evaluations
            initial_attempts = self._initial_deficit()
            while True:
                if self._stop_requested:
                    self._stop_reason = "requested"
                    break
                if deadline is not None and monotonic() >= deadline:
                    self._stop_reason = "timeout"
                    break
                if criterion_met:
                    self._stop_reason = "criterion"
                    break
                if remaining_evaluations == 0:
                    self._stop_reason = "max_evaluations"
                    break

                deficit = self._initial_deficit()
                initializing = deficit > 0
                if initializing:
                    batch_size = min(q, deficit)
                    if max_evaluations is None:
                        if initial_attempts == 0:
                            self._stop_reason = "initialization_incomplete"
                            break
                        batch_size = min(batch_size, initial_attempts)
                else:
                    if remaining_iterations == 0:
                        self._stop_reason = "n_trials"
                        break
                    batch_size = q
                if remaining_evaluations is not None:
                    batch_size = min(batch_size, remaining_evaluations)
                batch = self.ask_batch(batch_size)
                try:
                    for trial in batch:
                        try:
                            value = objective(trial)
                            finished = self.tell(trial, value)
                        except Exception as exc:
                            if self.get_trial(trial.number).state is TrialState.RUNNING:
                                finished = self.tell(trial, state=TrialState.FAIL)
                            if not isinstance(exc, catch):
                                raise
                        for callback in callbacks:
                            callback(self, finished)
                        if not criterion_met:
                            criterion_met = any(criterion(self, finished) for criterion in criteria)
                except BaseException:
                    for trial in batch:
                        if self.get_trial(trial.number).state is TrialState.RUNNING:
                            self.tell(trial, state=TrialState.FAIL)
                    raise
                if remaining_evaluations is not None:
                    remaining_evaluations -= len(batch)
                if initializing:
                    if max_evaluations is None:
                        initial_attempts -= len(batch)
                elif remaining_iterations is not None:
                    remaining_iterations -= 1
        except BaseException:
            self._stop_reason = "error"
            raise
        finally:
            self._is_running = False
            self._stop_requested = False

    def _initial_deficit(self) -> int:
        completed = sum(trial.state is TrialState.COMPLETE for trial in self.trials)
        return max(0, self._generator.n_initial_trials - completed)

    def get_trial(self, number: int) -> Trial:
        """Return a snapshot by ID; raise KeyError for unknown IDs."""
        return self._trials[number]

    def ask(
        self,
        *,
        context: Mapping[str, float] | None = None,
        decision_time: float | None = None,
        evaluation_time: float | None = None,
        time_name: str | None = None,
    ) -> Trial:
        """Propose a trial for the observed or scheduled context."""
        return self.ask_batch(
            1,
            context=context,
            decision_time=decision_time,
            evaluation_time=evaluation_time,
            time_name=time_name,
        )[0]

    def ask_batch(
        self,
        q: int,
        *,
        context: Mapping[str, float] | None = None,
        decision_time: float | None = None,
        evaluation_time: float | None = None,
        time_name: str | None = None,
    ) -> tuple[Trial, ...]:
        """Propose q joint candidates sharing one context and optional evaluation time."""
        timed = any(t is not None for t in (decision_time, evaluation_time, time_name))
        if timed:
            if (
                any(
                    isinstance(t, bool) or not isinstance(t, (int, float)) or not isfinite(t)
                    for t in (decision_time, evaluation_time)
                )
                or evaluation_time < decision_time
            ):
                raise ValueError("Expected finite decision and evaluation times in order.")
            if time_name not in self.context_names:
                raise ValueError("time_name must be a configured context coordinate.")
            context = dict(context or {})
            if time_name in context and context[time_name] != evaluation_time:
                raise ValueError("Time context conflicts with evaluation_time.")
            context[time_name] = evaluation_time
            names = tuple(self.search_space.bounds)
            space = self._generator.variable_space
            if space is not None and names.index(time_name) not in space.continuous_dims:
                raise ValueError("Time coordinate must be continuous.")
            if any(trial.decision_time is None for trial in self.trials):
                raise ValueError("Timed ask requires timestamped trial history.")
            if any(trial.decision_time > decision_time for trial in self.trials):
                raise ValueError("Decision time must not precede existing trial decisions.")
            for trial in self.trials:
                if trial.params[time_name] != trial.evaluation_time:
                    raise ValueError("Historical time coordinate conflicts with evaluation_time.")
        elif any(trial.decision_time is not None for trial in self.trials):
            raise ValueError("Timestamped history requires timed ask.")
        if self.context_names:
            if context is None or set(context) != set(self.context_names):
                raise ValueError("context must specify exactly the configured context_names.")
        elif context is not None:
            raise ValueError("This Study has no configured context_names.")
        names = tuple(self.search_space.bounds)
        fixed = (
            {names.index(name): context[name] for name in self.context_names}
            if context is not None
            else None
        )
        if self.decoupled_proposer is not None:
            return self._ask_decoupled(
                q,
                fixed,
                decision_time=decision_time,
                evaluation_time=evaluation_time,
                time_dim=names.index(time_name) if timed else None,
            )
        completed = (
            list(self.available_trials(decision_time))
            if timed
            else [trial for trial in self.trials if trial.state is TrialState.COMPLETE]
        )
        options = {}
        if timed:
            options = {
                "decision_time": decision_time,
                "time_dim": names.index(time_name),
                "pending": [
                    trial
                    for trial in self.trials
                    if trial.state is TrialState.RUNNING
                    or (
                        trial.state is TrialState.COMPLETE
                        and trial.available_time is not None
                        and trial.available_time > decision_time
                    )
                ],
            }
        candidates = self._generator.propose_batch(completed, q=q, fixed_features=fixed, **options)
        batch_id = self._next_batch_id
        return tuple(
            self.start_trial(
                self._register_trial(
                    params,
                    decision_time=decision_time,
                    evaluation_time=evaluation_time,
                    batch_id=batch_id,
                    batch_index=index,
                    batch_size=len(candidates),
                    generation=self._generator.last_generation,
                ).number
            )
            for index, params in enumerate(candidates)
        )

    def _ask_decoupled(
        self,
        q: int,
        fixed: Mapping[int, float] | None,
        *,
        decision_time: float | None = None,
        evaluation_time: float | None = None,
        time_dim: int | None = None,
    ) -> tuple[Trial, ...]:
        if type(q) is not int or q < 1:
            raise ValueError("q must be a positive integer.")
        bounds = torch.tensor(list(self.search_space.bounds.values()), dtype=torch.double).T
        options = {}
        if decision_time is not None:
            if not getattr(self.decoupled_proposer, "supports_temporal", False):
                raise ValueError("Timed ask requires a temporal decoupled proposer.")
            options = {
                "decision_time": decision_time,
                "evaluation_time": evaluation_time,
                "time_dim": time_dim,
            }
        points, mask, _ = self.decoupled_proposer(
            self.trials, bounds, q=q, fixed_features=fixed, **options
        )
        if points.shape != (q, bounds.shape[-1]) or not torch.isfinite(points).all():
            raise ValueError("Proposer must return finite [q, d] candidates.")
        if (
            mask.shape != (q, len(self.output_names))
            or mask.dtype != torch.bool
            or not mask.any(dim=-1).all()
        ):
            raise ValueError("Proposer must return nonempty boolean [q, m] masks.")
        if not ((points >= bounds[0]) & (points <= bounds[1])).all():
            raise ValueError("Proposer returned out-of-bounds candidates.")
        for dim, value in (fixed or {}).items():
            if not (points[:, dim] == value).all():
                raise ValueError("Proposer violated fixed context.")
        if not is_feasible(
            points, self._generator.constraints, variable_space=self._generator.variable_space
        ):
            raise ValueError("Proposer returned infeasible candidates.")
        names = tuple(self.search_space.bounds)
        variable_space = self._generator.variable_space
        if variable_space is not None:
            for dim in variable_space.integer_dims:
                if not (points[:, dim] == points[:, dim].round()).all():
                    raise ValueError("Trial integer parameter must be integral.")
            for dim, values in variable_space.categorical_values.items():
                if any(value not in values for value in points[:, dim].tolist()):
                    raise ValueError("Trial categorical parameter is not allowed.")
        batch_id = self._next_batch_id
        return tuple(
            self.start_trial(
                self._register_trial(
                    dict(zip(names, row.tolist(), strict=True)),
                    batch_id=batch_id,
                    batch_index=index,
                    batch_size=len(points),
                    decision_time=decision_time,
                    evaluation_time=evaluation_time,
                    evaluation_mask=tuple(
                        name
                        for name, selected in zip(self.output_names, flags, strict=True)
                        if selected
                    ),
                ).number
            )
            for index, (row, flags) in enumerate(zip(points, mask.tolist(), strict=True))
        )

    def retry_failed(
        self,
        number: int,
        *,
        decision_time: float | None = None,
        evaluation_time: float | None = None,
        time_name: str | None = None,
    ) -> Trial:
        """Register a new trial for only the failed trial's unobserved outputs."""
        current = self.get_trial(number)
        if current.state is not TrialState.FAIL or not current.evaluation_mask:
            raise ValueError("Retry requires a failed decoupled trial.")
        params = dict(current.params)
        timed = current.evaluation_time is not None
        if timed:
            if (
                any(
                    isinstance(t, bool) or not isinstance(t, (int, float)) or not isfinite(t)
                    for t in (decision_time, evaluation_time)
                )
                or evaluation_time < decision_time
                or decision_time < current.evaluation_time
                or any(
                    t.decision_time is None or t.decision_time > decision_time for t in self.trials
                )
            ):
                raise ValueError("Timed retries require valid new decision and evaluation times.")
            if time_name not in self.context_names or any(
                t.params[time_name] != t.evaluation_time for t in self.trials
            ):
                raise ValueError("Retry requires the original time context coordinate.")
            if any(t > decision_time for t in current.output_available_times.values()):
                raise ValueError("Retry cannot precede recorded partial observation arrivals.")
            params[time_name] = evaluation_time
        elif any(t is not None for t in (decision_time, evaluation_time, time_name)):
            raise ValueError("Untimed retries cannot specify clocks.")
        remaining = tuple(n for n in current.evaluation_mask if n not in current.observations)
        if not remaining:
            raise ValueError("No unobserved outputs remain.")
        check_budget = getattr(self.decoupled_proposer, "check_retry_budget", None)
        if check_budget is not None:
            if getattr(self.decoupled_proposer, "fidelity_name", None) is not None:
                check_budget(self.trials, remaining, params=params)
            else:
                check_budget(self.trials, remaining)
        return self.start_trial(
            self._register_trial(
                params,
                evaluation_mask=remaining,
                decision_time=decision_time,
                evaluation_time=evaluation_time,
                check_constraints=True,
            ).number
        )

    def ask_contexts(self, contexts: list[Mapping[str, float]]) -> tuple[Trial, ...]:
        """Propose one candidate per observed context using independent q=1 searches.

        This is not joint q-batch acquisition optimization. CandidateConstraints
        must be intra-point because different contexts are optimized separately.
        """
        if any(trial.decision_time is not None for trial in self.trials):
            raise ValueError("Timestamped history requires timed ask.")
        if self.output_names:
            raise NotImplementedError("Use ask_batch with one context for decoupled Study.")
        if not self.context_names:
            raise ValueError("ask_contexts requires configured context_names.")
        if not isinstance(contexts, list) or not contexts:
            raise ValueError("contexts must be a nonempty list of context mappings.")
        for context in contexts:
            if not isinstance(context, Mapping) or set(context) != set(self.context_names):
                raise ValueError("Each context must specify exactly the configured context_names.")
        constraints = self._generator.constraints
        if constraints is not None:
            linear = (*constraints.inequality_constraints, *constraints.equality_constraints)
            if any(indices.ndim == 2 for indices, _, _ in linear) or any(
                not intrapoint for _, intrapoint in constraints.nonlinear_inequality_constraints
            ):
                raise NotImplementedError(
                    "ask_contexts does not support inter-point CandidateConstraints."
                )
        names = tuple(self.search_space.bounds)
        completed = [trial for trial in self.trials if trial.state is TrialState.COMPLETE]
        candidates = []
        for context in contexts:
            params = self._generator.propose_batch(
                completed,
                q=1,
                fixed_features={names.index(name): context[name] for name in self.context_names},
            )[0]
            candidates.append((params, dict(self._generator.last_generation)))
        return tuple(
            self.start_trial(self._register_trial(params, generation=metadata).number)
            for params, metadata in candidates
        )

    def tell(
        self,
        trial: Trial | int,
        value: float | None = None,
        *,
        state: TrialState = TrialState.COMPLETE,
        observations: Mapping[str, float] | None = None,
        actual_costs: Mapping[str, float] | None = None,
        available_time: float | None = None,
        output_available_times: Mapping[str, float] | None = None,
    ) -> Trial:
        """Complete or fail a running trial after external evaluation."""
        number = trial.number if isinstance(trial, Trial) else trial
        current = self.get_trial(number)
        if isinstance(trial, Trial) and trial.params != current.params:
            raise ValueError("Trial parameters do not match the current Study trial.")
        if available_time is not None and (
            current.evaluation_mask or state is not TrialState.COMPLETE
        ):
            raise ValueError("Availability time currently requires scalar completion.")
        if current.evaluation_mask:
            if value is not None:
                raise ValueError("Decoupled trials require named observations.")
            if current.state is not TrialState.RUNNING:
                raise ValueError("Only running trials accept observations.")
            if state not in (TrialState.COMPLETE, TrialState.FAIL):
                raise ValueError("Invalid tell state.")
            updates = dict(observations or {})
            if set(updates) & set(current.observations):
                raise ValueError("An output has already been observed.")
            arrivals = dict(output_available_times or {})
            if current.evaluation_time is not None and set(arrivals) != set(updates):
                raise ValueError("Provide arrival times for exactly the new observations.")
            if current.evaluation_time is None and arrivals:
                raise ValueError("Output arrival times require a timed trial.")
            merged = {**current.observations, **updates}
            if not updates and state is not TrialState.FAIL:
                raise ValueError("Provide at least one observation.")
            target = state
            if state is TrialState.COMPLETE and set(merged) != set(current.evaluation_mask):
                target = TrialState.RUNNING
            costs = dict(actual_costs or {})
            if set(costs) & set(current.actual_costs):
                raise ValueError("An actual cost has already been recorded.")
            updated = replace(
                current,
                observations=merged,
                output_available_times={**current.output_available_times, **arrivals},
                actual_costs={**current.actual_costs, **costs},
                state=target,
            )
            self._trials[number] = updated
            return updated
        if (
            observations is not None
            or actual_costs is not None
            or output_available_times is not None
        ):
            raise ValueError("Scalar trials do not accept named observations.")
        if state is TrialState.COMPLETE:
            if value is None:
                raise ValueError("Completed trials require an observation.")
            return self.complete_trial(number, value, available_time=available_time)
        if state is TrialState.FAIL:
            if value is not None:
                raise ValueError("Failed trials must not contain an observation.")
            return self.fail_trial(number)
        raise ValueError("tell() only accepts COMPLETE or FAIL as terminal states.")

    def add_trial(
        self,
        params: Mapping[str, float],
        *,
        evaluation_mask: tuple[str, ...] = (),
        decision_time: float | None = None,
        evaluation_time: float | None = None,
        batch_id: int | None = None,
        batch_index: int | None = None,
        batch_size: int | None = None,
    ) -> Trial:
        """Register a feasible externally supplied candidate in WAITING state."""
        return self._register_trial(
            params,
            check_constraints=True,
            batch_id=batch_id,
            batch_index=batch_index,
            batch_size=batch_size,
            evaluation_mask=evaluation_mask,
            decision_time=decision_time,
            evaluation_time=evaluation_time,
        )

    def _register_trial(
        self,
        params: Mapping[str, float],
        *,
        check_constraints: bool = False,
        evaluation_mask: tuple[str, ...] = (),
        decision_time: float | None = None,
        evaluation_time: float | None = None,
        batch_id: int | None = None,
        batch_index: int | None = None,
        batch_size: int | None = None,
        generation: Mapping[str, str] | None = None,
    ) -> Trial:
        self.search_space.validate(params)
        if self._generator.variable_space is not None:
            names = tuple(self.search_space.bounds)
            candidate = torch.tensor(
                [params[name] for name in names], dtype=torch.double
            ).unsqueeze(0)
            variable_space = self._generator.variable_space
            for dim in variable_space.integer_dims:
                if candidate[0, dim] != candidate[0, dim].round():
                    raise ValueError("Trial integer parameter must be integral.")
            for dim, values in variable_space.categorical_values.items():
                if candidate[0, dim].item() not in values:
                    raise ValueError("Trial categorical parameter is not allowed.")
        else:
            candidate = torch.tensor(
                [params[name] for name in self.search_space.bounds],
                dtype=torch.double,
            ).unsqueeze(0)
        if check_constraints and not is_feasible(
            candidate,
            self._generator.constraints,
            variable_space=self._generator.variable_space,
        ):
            raise ValueError("Trial parameters violate CandidateConstraints.")
        if bool(evaluation_mask) != bool(self.output_names) or not set(evaluation_mask).issubset(
            self.output_names
        ):
            raise ValueError("Evaluation mask must select configured outputs.")
        trial = Trial(
            number=self._next_number,
            params=params,
            generation=generation or {},
            batch_id=batch_id,
            batch_index=batch_index,
            batch_size=batch_size,
            evaluation_mask=evaluation_mask,
            decision_time=decision_time,
            evaluation_time=evaluation_time,
        )
        if batch_id is not None:
            for existing in self.trials:
                if existing.batch_id == batch_id and (
                    existing.batch_size != batch_size or existing.batch_index == batch_index
                ):
                    raise ValueError("Inconsistent batch size or duplicate batch index.")
            self._next_batch_id = max(self._next_batch_id, batch_id + 1)
        self._trials[trial.number] = trial
        self._next_number += 1
        return trial

    def start_trial(self, number: int) -> Trial:
        """Move a waiting trial to RUNNING."""
        return self._transition(number, TrialState.WAITING, TrialState.RUNNING)

    def complete_trial(
        self, number: int, value: float, *, available_time: float | None = None
    ) -> Trial:
        """Record a single finite objective observation exactly once."""
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
            raise ValueError("Observation must be a finite number.")
        current = self.get_trial(number)
        if current.evaluation_time is not None and available_time is None:
            raise ValueError("Timed trials require an explicit availability time.")
        return self._transition(
            number,
            TrialState.RUNNING,
            TrialState.COMPLETE,
            value=float(value),
            available_time=available_time,
        )

    def fail_trial(self, number: int) -> Trial:
        """Mark a running trial as failed."""
        return self._transition(number, TrialState.RUNNING, TrialState.FAIL)

    def _transition(
        self,
        number: int,
        expected: TrialState,
        target: TrialState,
        *,
        value: float | None = None,
        available_time: float | None = None,
    ) -> Trial:
        current = self.get_trial(number)
        if current.state is not expected:
            raise ValueError(
                f"Trial {number} must be {expected.value} to transition to {target.value}."
            )
        updated = replace(current, state=target, value=value, available_time=available_time)
        self._trials[number] = updated
        if target is TrialState.COMPLETE:
            self._fitted = None
            self._acquisition = None
        return updated


def create_study(
    *,
    search_space: SearchSpace | Mapping[str, ParameterDefinition],
    direction: str = "maximize",
    model: str | Callable[..., Any] | None = None,
    model_kwargs: Mapping[str, Any] | None = None,
    acquisition: str | Callable[..., Any] | None = None,
    acquisition_kwargs: Mapping[str, Any] | None = None,
    acquisition_schedule: AcquisitionSchedule | Sequence[AcquisitionStage] | None = None,
    adaptive_schedule: (
        AdaptiveAcquisitionSchedule | Sequence[AdaptiveAcquisitionRule] | None
    ) = None,
    model_schedule: ModelSchedule | Sequence[ModelStage] | None = None,
    refit_interval: int = 1,
    optimizer_schedule: OptimizerSchedule | Sequence[OptimizerStage] | None = None,
    optimizer: str | SearchStrategy | None = None,
    optimizer_kwargs: Mapping[str, Any] | None = None,
    n_initial_trials: int = 3,
    seed: int | None = None,
    variable_space: MixedVariableSpace | None = None,
    constraints: CandidateConstraints | None = None,
    context_names: tuple[str, ...] = (),
    output_names: tuple[str, ...] = (),
    decoupled_proposer: Callable[..., Any] | None = None,
    recommendation: WorkflowRecommendation | None = None,
    initial_trials: Iterable[Trial] = (),
) -> Study:
    """Create a Study, optionally restoring ordered historical trial snapshots.

    n_initial_trials is the target number of completed initial observations.
    Set it to zero to skip initialization when observations are supplied before
    the first model-based proposal. Per-call iteration and evaluation limits
    belong to Study.optimize(), not to the Study configuration.
    """
    if not isinstance(search_space, SearchSpace):
        search_space = SearchSpace(search_space)
    variable_space = search_space.resolve_variable_space(variable_space)
    if recommendation is not None:
        if any(
            s is not None
            for s in (acquisition_schedule, model_schedule, optimizer_schedule, adaptive_schedule)
        ):
            raise ValueError("recommendation cannot accompany component schedules.")
        if output_names:
            raise ValueError("Scalar recommendations do not configure decoupled Study.")
        if any(value is not None for value in (model, acquisition, optimizer)):
            raise ValueError("recommendation cannot accompany explicit component selections.")
        if recommendation.compatibility.status not in (
            SelectionStatus.COMPATIBLE,
            SelectionStatus.CONDITIONAL,
        ):
            raise ValueError("recommendation must be compatible or conditional.")
        if (
            recommendation.optimizer_name is not None
            and recommendation.search_strategy_name is not None
        ):
            raise ValueError("Study requires one optimizer or search strategy, not both.")
        if recommendation.optimizer_name is None and recommendation.search_strategy_name is None:
            raise ValueError("recommendation must specify an optimizer or search strategy.")
        spec = ProblemSpec.from_variable_space(
            purpose="bayesian_optimization",
            variable_space=variable_space,
            candidate_constrained=constraints is not None and constraints.has_constraints,
        )
        decision = check_compatibility(
            spec,
            model=recommendation.model_name,
            acquisition=recommendation.acquisition_name,
            optimizer=recommendation.optimizer_name,
            search_strategy=recommendation.search_strategy_name,
        )
        if decision.status not in (SelectionStatus.COMPATIBLE, SelectionStatus.CONDITIONAL):
            raise ValueError(
                f"recommendation is incompatible with scalar Study: {decision.reasons}"
            )
        model = recommendation.model_name
        acquisition = recommendation.acquisition_name
        optimizer = recommendation.search_strategy_name or recommendation.optimizer_name
    study = Study(
        search_space,
        direction=direction,
        model=model,
        model_kwargs=model_kwargs,
        acquisition=qLogExpectedImprovement if acquisition is None else acquisition,
        acquisition_kwargs=acquisition_kwargs,
        acquisition_schedule=acquisition_schedule,
        adaptive_schedule=adaptive_schedule,
        model_schedule=model_schedule,
        refit_interval=refit_interval,
        optimizer_schedule=optimizer_schedule,
        optimizer="botorch" if optimizer is None else optimizer,
        optimizer_kwargs=optimizer_kwargs,
        n_initial_trials=n_initial_trials,
        seed=seed,
        variable_space=variable_space,
        constraints=constraints,
        context_names=context_names,
        output_names=output_names,
        decoupled_proposer=decoupled_proposer,
    )
    # Restore observations, not optimizer or random-number-generator state.
    for trial in initial_trials:
        if not isinstance(trial, Trial):
            raise TypeError("initial_trials must contain Trial snapshots.")
        if type(trial.number) is not int or trial.number < study._next_number:
            raise ValueError("initial_trials must have strictly increasing integer numbers.")
        if not isinstance(trial.state, TrialState):
            raise ValueError("initial_trials must have valid TrialState values.")
        if (
            not trial.evaluation_mask
            and trial.state is TrialState.COMPLETE
            and (isinstance(trial.value, bool) or not isinstance(trial.value, (int, float)))
        ):
            raise ValueError("Completed trials require a numeric observation.")
        # Legacy snapshots retain unknown batch membership.
        study._next_number = trial.number
        study._register_trial(
            trial.params,
            batch_id=trial.batch_id,
            batch_index=trial.batch_index,
            batch_size=trial.batch_size,
            evaluation_mask=trial.evaluation_mask,
            decision_time=trial.decision_time,
            evaluation_time=trial.evaluation_time,
        )
        study._trials[trial.number] = trial
    return study
