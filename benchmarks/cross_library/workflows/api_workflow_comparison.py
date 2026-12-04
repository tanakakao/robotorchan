"""Execute and record the API comparison probes for Phase 8."""

import argparse
import ast
import hashlib
import inspect
import json
import platform
import tempfile
import warnings
from functools import partial
from importlib.metadata import metadata
from pathlib import Path
from time import perf_counter

import torch
from ax.exceptions.core import AxError
from botorch.exceptions.errors import BotorchError
from threadpoolctl import threadpool_limits

from robotorchan.optim import create_optimizer

from ..active_learning.active_learning_comparison import design, learner, pick_pool, pick_specialist
from ..advanced_bo.multifidelity_comparison import FIDELITIES
from ..advanced_bo.multifidelity_comparison import PROBLEMS as FIDELITY_PROBLEMS
from ..advanced_bo.multifidelity_comparison import fit as fidelity_fit
from ..advanced_bo.multifidelity_comparison import initial as fidelity_initial
from ..advanced_bo.multifidelity_comparison import propose as fidelity_propose
from ..optimization.run import Cell, git_commit, run_cell, trial_rng
from .api_workflow_examples import (
    BOUNDS,
    SEED,
    TRAIN_X,
    ax_basic,
    ax_from_frame,
    ax_out_of_design,
    baybe_basic,
    baybe_from_frame,
    bofire_basic,
    bofire_from_frame,
    botorch_low_level,
    custom_model_with_acquisition,
    dataframe_study,
    factory,
    initial_frame,
    invalid_ax,
    invalid_fit_botorch,
    invalid_optuna,
    known_constrained,
    low_level,
    objective,
    optuna_basic,
    optuna_from_frame,
    resume_ax,
    resume_baybe,
    resume_optuna,
    resume_robotorchan,
    study_basic,
    study_from_data,
    study_workflow,
)

LIBRARIES = ("robotorchan", "botorch", "ax", "optuna", "baybe", "bofire")
PACKAGES = (
    "botorch",
    "ax-platform",
    "optuna",
    "baybe",
    "bofire",
    "scikit-learn",
    "scikit-activeml",
)
ADAPTER_CASES = {
    "mixed": ("mixed_quadratic", 1),
    "multiobjective": ("branin_currin", 1),
    "outcome_constraint": ("constrained_annulus", 1),
    "batch": ("branin", 2),
}


def candidate_result(candidate):
    if candidate.shape != (1, 1) or not ((candidate >= BOUNDS[0]) & (candidate <= BOUNDS[1])).all():
        raise ValueError("Invalid candidate for the common scalar problem.")
    return {"candidate": candidate.item(), "score": objective(candidate).item()}


def code_profile(*functions):
    """Count only declared probe functions, excluding common fixture and runner code."""
    statements = keyword_arguments = 0
    imports = set()
    for function in functions:
        source = inspect.getsource(function)
        tree = ast.parse(source).body[0]
        statements += sum(
            isinstance(node, ast.stmt)
            and not isinstance(node, ast.FunctionDef)
            and not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant))
            for node in ast.walk(tree)
        )
        keyword_arguments += sum(
            node.arg is not None for node in ast.walk(tree) if isinstance(node, ast.keyword)
        )
        module = ast.parse(inspect.getsource(inspect.getmodule(function)))
        imported = {
            item.asname or item.name.split(".")[0]
            for statement in module.body
            if isinstance(statement, (ast.Import, ast.ImportFrom))
            for item in statement.names
        }
        imports.update(
            node.id for node in ast.walk(tree) if isinstance(node, ast.Name) and node.id in imported
        )
    return {
        "logical_statements": statements,
        "explicit_keyword_arguments": keyword_arguments,
        "imported_symbols_used": sorted(imports),
    }


def dataframe_observation(frame):
    candidate, columns = dataframe_study(frame)
    return {**candidate_result(candidate), "exported_columns": columns}


def custom(x, y, *, use_factory):
    candidate, acq = custom_model_with_acquisition(x, y, use_factory=use_factory)
    return {**candidate_result(candidate), "acquisition_value": acq}


def multifidelity(method):
    problem = FIDELITY_PROBLEMS["quadratic"]()
    x, _ = fidelity_initial(SEED)
    y = problem.evaluate_truth(x)
    model = fidelity_fit(method, x, -y)
    best = y[x[:, 1] == 1.0].min().item()
    candidate = fidelity_propose(problem, method, model, best, list(FIDELITIES), SEED, False)
    if candidate.shape != (1, 2) or candidate[0, 1].item() not in FIDELITIES:
        raise ValueError("Invalid fidelity proposal.")
    return {
        "candidate": candidate.detach()[0].tolist(),
        "score": problem.evaluate_truth(candidate).item(),
        "cost": problem.evaluate_cost(candidate).item(),
    }


def classification(policy):
    x, y, candidates, labels, _, _, _ = design("binary", SEED)
    model, predict = learner("binary", policy, x, y, SEED)
    generator = torch.Generator().manual_seed(SEED)
    with torch.no_grad():
        if policy == "specialist_entropy":
            (index,) = pick_specialist(model, x, y, candidates, generator).tolist()
        else:
            (index,) = pick_pool(policy, model, predict, candidates, 1, generator).tolist()
    assert 0 <= index < len(candidates)
    _, updated_predict = learner(
        "binary",
        policy,
        torch.cat((x, candidates[index : index + 1])),
        torch.cat((y, labels[index : index + 1])),
        SEED,
    )
    with torch.no_grad():
        probabilities = updated_predict(candidates[index : index + 1])
    if probabilities.shape not in ((2,), (1, 2)) or not probabilities.isfinite().all():
        raise ValueError("Invalid probabilities for a single updated candidate.")
    assert torch.allclose(probabilities.sum(), probabilities.new_tensor(1.0))
    return {
        "pool_index": index,
        "candidate": candidates[index].tolist(),
        "label": labels[index].item(),
        "labeled_count_after_update": len(y) + 1,
        "native_prediction_shape": list(probabilities.shape),
    }


def expected_error(call, *, additional=()):
    try:
        call()
    except (
        AxError,
        BotorchError,
        KeyError,
        TypeError,
        ValueError,
        RuntimeError,
        *additional,
    ) as error:
        return {"exception": type(error).__name__, "message": str(error)}
    raise AssertionError("The invalid input was accepted.")


def adapter_case(name, library):
    problem, q = ADAPTER_CASES[name]
    record = run_cell(
        Cell(problem, library, q, 8, 8 + q, "A"), SEED, profile="smoke", commit=git_commit()
    )
    return {
        "status": record["status"],
        "error": record["error"],
        "algorithm": record["algorithm"],
        "batch_method": record["batch_method"],
        "initial_data_id": record["initial_data_id"],
        "candidate_batches": record["observed_batches"],
        "observations": record["evaluation_count"],
        "expected_batch_size": q,
    }


def package(name):
    data = metadata(name)
    return {
        "distribution": name,
        "version": data["Version"],
        "requires_python": data.get("Requires-Python"),
        "license_expression": data.get("License-Expression"),
        "license_classifiers": [
            v for v in data.get_all("Classifier", []) if v.startswith("License")
        ],
        "project_urls": data.get_all("Project-URL", []),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    x, y = TRAIN_X, objective(TRAIN_X)
    frame = initial_frame(x, y)
    results = []

    def run(scenario, path, call):
        with trial_rng(SEED), warnings.catch_warnings(record=True) as issued:
            warnings.simplefilter("always")
            started = perf_counter()
            try:
                row = {"status": "ok", **call()}
            except Exception as error:
                row = {"status": "error", "error": f"{type(error).__name__}: {error}"}
            row.update(
                scenario=scenario,
                path=path,
                elapsed_seconds=round(perf_counter() - started, 6),
                warning_types=sorted({warning.category.__name__ for warning in issued}),
            )
            results.append(row)
            print(scenario, path, row["status"], flush=True)

    basic = (
        ("robotorchan_low_level", (low_level,), (x, y)),
        ("botorch_low_level", (botorch_low_level,), (x, y)),
        ("robotorchan_factory", (factory,), (x, y)),
        ("robotorchan_study", (study_basic, study_from_data), (x, y)),
        ("ax", (ax_basic, ax_from_frame), (frame,)),
        ("optuna", (optuna_basic, optuna_from_frame), (frame,)),
        ("baybe", (baybe_basic, baybe_from_frame), (frame,)),
        ("bofire", (bofire_basic, bofire_from_frame), (frame,)),
    )

    def basic_result(functions, inputs):
        return {**candidate_result(functions[0](*inputs)), **code_profile(*functions)}

    with threadpool_limits(1), tempfile.TemporaryDirectory() as temp:
        run(
            "workflow_recommendation", "robotorchan", lambda: candidate_result(study_workflow(x, y))
        )
        for path, functions, inputs in basic:
            run("single_objective", path, partial(basic_result, functions, inputs))
        run("dataframe", "robotorchan_study", partial(dataframe_observation, frame))
        for path, function in (
            ("baybe", baybe_basic),
            ("bofire", bofire_basic),
            ("optuna", optuna_basic),
        ):
            run("dataframe", path, lambda function=function: candidate_result(function(frame)))
        for path, function in (
            ("robotorchan_study", resume_robotorchan),
            ("optuna", resume_optuna),
            ("ax", resume_ax),
            ("baybe", resume_baybe),
        ):
            root = Path(temp) / path
            root.mkdir()
            run("storage_resume", path, partial(function, root, frame))
        for flag, name in ((True, "robotorchan"), (False, "botorch")):
            run(
                "candidate_constraint",
                name,
                lambda flag=flag: candidate_result(known_constrained(x, y, use_robotorchan=flag)),
            )
        for flag, name in ((True, "robotorchan_factory"), (False, "botorch")):
            run("custom_model_and_acquisition", name, partial(custom, x, y, use_factory=flag))
        for path, method in (("robotorchan", "mfkg_cost"), ("botorch", "botorch_mfkg_cost")):
            run("multi_fidelity", path, partial(multifidelity, method))
        for path, policy in (
            ("robotorchan", "entropy"),
            ("scikit-learn", "sklearn_entropy"),
            ("scikit-activeml", "specialist_entropy"),
        ):
            run("classification_al", path, partial(classification, policy))
        run(
            "invalid_input",
            "robotorchan_factory",
            lambda: expected_error(lambda: create_optimizer("unknown_optimizer")),
        )
        run(
            "invalid_input", "baybe", lambda: expected_error(lambda: baybe_from_frame(frame[["x"]]))
        )
        run(
            "invalid_input",
            "bofire",
            lambda: expected_error(lambda: bofire_from_frame(frame[["x"]])),
        )
        for name, function in (
            ("optuna", invalid_optuna),
            ("botorch", invalid_fit_botorch),
        ):
            run("invalid_input", name, partial(expected_error, function))
        run(
            "invalid_input", "ax", partial(expected_error, invalid_ax, additional=(AssertionError,))
        )
        run("external_out_of_design", "ax", ax_out_of_design)
        for scenario in ADAPTER_CASES:
            for path in LIBRARIES:
                run(scenario, path, partial(adapter_case, scenario, path))

    source = Path(__file__).resolve()
    locks = ("requirements-linux-x86_64-py312.lock", "requirements-active-learning-specialist.lock")
    report = {
        "commit": git_commit(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "device": "cpu",
        "dtype": "float64",
        "seed": SEED,
        "lock_hashes": {
            lock: hashlib.sha256(
                (source.parents[1] / "requirements" / lock).read_bytes()
            ).hexdigest()
            for lock in locks
        },
        "package_metadata": [package(name) for name in PACKAGES],
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if any(row["status"] not in ("ok", "unsupported") for row in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
