"""Sequential curve target optimization with native scalar Study trial records."""

import hashlib
import json
import math
from pathlib import Path

import torch
from botorch.sampling.normal import SobolQMCNormalSampler

from robotorchan.acquisition.factory import create_acquisition
from robotorchan.functional.basis import FunctionalBasis
from robotorchan.functional.data import FunctionalData
from robotorchan.models.factory import create_model
from robotorchan.objectives.functional import CurveObjective
from robotorchan.optim.dispatch import optimize_acqf
from robotorchan.reproducibility import environment_provenance, trial_from_record, trial_to_record
from robotorchan.study.search_space import SearchSpace
from robotorchan.study.study import create_study
from robotorchan.study.trial import Trial, TrialState


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class FunctionalStudy:
    """Complete single-channel curves, continuous settings and a fixed output basis.

    Trial.value is negative integrated squared error. Raw curves, measurement
    costs and external references remain separate from scalar trial snapshots.
    """

    def __init__(
        self,
        search_space: SearchSpace,
        target: FunctionalData,
        basis: FunctionalBasis,
        *,
        n_initial_trials: int = 3,
        seed: int = 0,
    ) -> None:
        if search_space.resolve_variable_space() is not None:
            raise ValueError("FunctionalStudy supports continuous bounds.")
        if type(n_initial_trials) is not int or n_initial_trials < 2 or type(seed) is not int:
            raise ValueError("Expected at least two initial trials and an integer seed.")
        if (
            target.values.size(-1) != 1
            or target.grid.device.type != "cpu"
            or target.grid.dtype != torch.double
            or basis.grid.dtype != target.grid.dtype
            or basis.grid.device != target.grid.device
            or not torch.equal(target.grid, basis.grid)
        ):
            raise ValueError("Use a shared CPU float64 grid and one output channel.")
        self.target = FunctionalData.from_state_dict(target.state_dict())
        self.basis = FunctionalBasis.from_state_dict(basis.state_dict())
        self.objective = CurveObjective.from_target(self.target)
        self.study = create_study(search_space=search_space, seed=seed)
        self.seed = seed
        self.n_initial_trials = n_initial_trials
        self.model = None
        self._records = {}

    def _score(self, curve: FunctionalData) -> float:
        if curve.values.size(0) != 1 or curve.noise_variance is not None:
            raise ValueError("Expected one curve without explicit noise variance.")
        return self.objective.score_data(curve).item()

    def measurement(self, number: int) -> FunctionalData:
        """Return a copy of one completed measurement."""
        return FunctionalData.from_state_dict(self._records[number]["curve"])

    def tell(
        self,
        trial: Trial,
        curve: FunctionalData,
        *,
        cost: float = 1.0,
        source_ref: str = "",
        constraint_residuals: dict[str, float] | None = None,
    ) -> Trial:
        if (
            type(cost) not in (float, int)
            or not math.isfinite(cost)
            or cost <= 0
            or not isinstance(source_ref, str)
        ):
            raise ValueError("Expected a positive cost and a string reference.")
        residuals = dict(constraint_residuals or {})
        if any(
            not isinstance(k, str) or not k or type(v) not in (float, int) or not math.isfinite(v)
            for k, v in residuals.items()
        ):
            raise ValueError("Expected named finite constraint residuals.")
        score = self._score(curve)
        snapshot = curve.state_dict()
        completed = self.study.tell(trial, score)
        self._records[completed.number] = dict(
            curve=snapshot, cost=cost, source_ref=source_ref, constraint_residuals=residuals
        )
        self.model = None
        return completed

    def _build_model(self):
        names = self.study.search_space.bounds
        done = [t for t in self.study.trials if t.state == TrialState.COMPLETE]
        if len(done) < 2:
            raise ValueError("Fit requires two complete curves.")
        x = self.target.grid.new_tensor([[t.params[n] for n in names] for t in done])
        y = torch.cat([self.measurement(t.number).values for t in done])
        return create_model(
            "FunctionalOutputGP", x, FunctionalData(self.target.grid, y), basis=self.basis
        )

    def fit(self):
        model = self._build_model()
        model.fit(optimizer_kwargs={"options": {"maxiter": 40}})
        self.model = model.eval()
        return self.model

    def ask(self) -> Trial:
        """Propose in named physical bounds, resuming from the trial count."""
        if any(t.state != TrialState.COMPLETE for t in self.study.trials):
            raise ValueError("Complete the pending experiment first.")
        names = self.study.search_space.bounds
        bounds = self.target.grid.new_tensor(list(names.values())).T
        step = len(self.study.trials)
        if step < self.n_initial_trials:
            engine = torch.quasirandom.SobolEngine(len(names), scramble=True, seed=self.seed)
            unit = engine.draw(step + 1, dtype=bounds.dtype)[-1]
            point = bounds[0] + unit * (bounds[1] - bounds[0])
        else:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(self.seed + step)
                model = self.model if self.model is not None else self.fit()
                acq = create_acquisition(
                    "CurveImprovement",
                    model,
                    self.objective,
                    sampler=SobolQMCNormalSampler(torch.Size([128]), seed=self.seed + step),
                )
                candidates, _ = optimize_acqf(acq, bounds, q=1, num_restarts=4, raw_samples=64)
                point = candidates[0]
        queued = self.study.add_trial(dict(zip(names, point.tolist(), strict=True)))
        return self.study.start_trial(queued.number)

    def descriptor(self) -> dict:
        """JSON metadata for a remote consumer. Tensor keys refer to the sidecar."""
        return dict(
            version=1,
            type="FunctionalStudy",
            seed=self.seed,
            n_initial_trials=self.n_initial_trials,
            bounds=dict(self.study.search_space.bounds),
            target=self.target.descriptor(),
            grid_sha256=hashlib.sha256(
                self.target.grid.detach().cpu().numpy().tobytes()
            ).hexdigest(),
            rank=self.basis.output_dim,
            model="FunctionalOutputGP",
            acquisition="CurveImprovement",
            objective="ise",
            fitted=self.model is not None,
            trials=[trial_to_record(t) for t in self.study.trials],
            measurements=[
                dict(
                    trial=i,
                    cost=r["cost"],
                    source_ref=r["source_ref"],
                    tensor_key=str(i),
                    constraint_residuals=dict(r["constraint_residuals"]),
                )
                for i, r in sorted(self._records.items())
            ],
        )

    def save(self, directory: str | Path) -> None:
        """Write a new snapshot directory without overwriting existing experiments."""
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=False)
        state = root / "curves.pt"
        descriptor = self.descriptor()
        torch.save(
            dict(
                descriptor=json.dumps(descriptor, allow_nan=False),
                target=self.target.state_dict(),
                basis=self.basis.state_dict(),
                curves={str(i): r["curve"] for i, r in self._records.items()},
                model=None if self.model is None else self.model.state_dict(),
            ),
            state,
        )
        manifest = dict(descriptor, sha256=_digest(state), environment=environment_provenance())
        (root / "manifest.json").write_text(json.dumps(manifest, allow_nan=False), encoding="utf-8")

    @classmethod
    def load(cls, directory: str | Path) -> "FunctionalStudy":
        """Restore a trusted local snapshot and verify its data and scalar scores."""
        root = Path(directory)
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        state = root / "curves.pt"
        if manifest.get("version") != 1 or manifest.pop("sha256") != _digest(state):
            raise ValueError("Unsupported version or tensor digest mismatch.")
        manifest.pop("environment")
        payload = torch.load(state, map_location="cpu", weights_only=True)
        if json.dumps(manifest, allow_nan=False) != payload["descriptor"]:
            raise ValueError("Inconsistent functional descriptor.")
        space = SearchSpace({k: tuple(v) for k, v in manifest["bounds"].items()})
        result = cls(
            space,
            FunctionalData.from_state_dict(payload["target"]),
            FunctionalBasis.from_state_dict(payload["basis"]),
            seed=manifest["seed"],
            n_initial_trials=manifest["n_initial_trials"],
        )
        trials = [trial_from_record(t) for t in manifest["trials"]]
        result.study = create_study(search_space=space, seed=result.seed, initial_trials=trials)
        for row in manifest["measurements"]:
            number = row["trial"]
            trial = result.study.get_trial(number)
            curve = FunctionalData.from_state_dict(payload["curves"][str(number)])
            if trial.state != TrialState.COMPLETE or not math.isclose(
                result._score(curve), trial.value
            ):
                raise ValueError("Inconsistent measurement and trial value.")
            result._records[number] = dict(
                curve=curve.state_dict(),
                cost=row["cost"],
                source_ref=row["source_ref"],
                constraint_residuals=row["constraint_residuals"],
            )
        if set(result._records) != {t.number for t in trials if t.state == TrialState.COMPLETE}:
            raise ValueError("Incomplete curve history.")
        if payload["model"] is not None:
            model = result._build_model()
            model.load_state_dict(payload["model"])
            result.model = model.eval()
        if manifest != json.loads(json.dumps(result.descriptor(), allow_nan=False)):
            raise ValueError("Inconsistent functional descriptor.")
        return result
