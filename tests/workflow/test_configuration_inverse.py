"""Stage 0 inverse configuration, deferred execution and provenance."""

import json
from importlib.util import find_spec

import pytest
import torch
from botorch.models import SingleTaskGP
from torch.distributions import Independent, MultivariateNormal, Normal
from torch.distributions.transforms import ExpTransform

from robotorchan import inverse
from robotorchan.configuration import (
    ConfigurationError,
    build_component,
    check_workflow_config,
    configuration_schema,
    list_configurable_components,
    validate_config,
)
from robotorchan.discovery import (
    configuration_parameter_audit,
    describe_component,
    list_components,
)
from robotorchan.reproducibility import (
    configuration_digest,
    environment_provenance,
    load_configuration,
    reference_names,
    save_configuration,
)


def config(kind, name, **params):
    return dict(version=1, kind=kind, type=name, params=params)


def analysis(name, **params):
    return config("analysis", name, **params)


def problem(**params):
    return config("inverse_problem", "InverseProblem", parameter_dim=1, **params)


def linear():
    return problem(
        observed=[1.0], forward=config("inverse_forward", "LinearObservation", matrix=[[1]])
    )


def prior():
    return config("distribution", "MultivariateNormal", loc=[0.0], covariance_matrix=[[1]])


def target(**params):
    return config("inverse_posterior", "InversePosterior", prior=prior(), **params)


def test_scientific_discovery_and_signature_coverage():
    for kind in ("analysis", "inverse_forward", "inverse_problem", "inverse_posterior"):
        assert list_components(kind) == list_configurable_components(kind)
        for name in list_components(kind):
            info = describe_component(kind, name)
            json.dumps(info, allow_nan=False)
            assert info["resolution_status"] == "resolved"
            assert info["metadata"]["deferred"] == (kind == "analysis")
            if name in inverse.__all__:
                assert info["metadata"]["module"] == getattr(inverse, name).__module__
                report = configuration_parameter_audit(kind, name)
                assert not report["native_only"] and not report["config_only"]
                assert not report["config_required_native_optional"]
    with pytest.raises(KeyError):
        describe_component("analysis", "os.system")


def test_portable_map_and_identifiability(tmp_path):
    descriptor = analysis(
        "fit_inverse_map", posterior=target(problem=linear(), noise=[[0.25]]), starts=[[0]]
    )
    path = tmp_path / "map.json"
    save_configuration(path, descriptor)
    restored = load_configuration(path)
    assert restored == descriptor and reference_names(restored) == ()
    assert configuration_digest(restored) == configuration_digest(descriptor)
    run = build_component(restored)
    assert run.func is inverse.fit_inverse_map
    assert isinstance(run.keywords["posterior"], inverse.InversePosterior)
    fit = run()
    assert isinstance(fit, inverse.InverseFit)
    torch.testing.assert_close(fit.estimate, torch.tensor([0.8], dtype=torch.double))
    diagnose = build_component(
        analysis("inverse_identifiability", problem=linear(), theta=[0], covariance=[[0.25]])
    )
    assert diagnose().singular_values.item() == pytest.approx(2)


def test_runtime_mask_and_callback_are_deferred(tmp_path):
    calls = []

    def simulate(theta):
        calls.append(theta)
        return torch.cat((theta, -theta), -1)

    y = torch.tensor([1, torch.nan], dtype=torch.float32)
    refs = dict(data=y, keep=y.isfinite(), sim=simulate, start=y.new_zeros(1, 1))
    desc = analysis(
        "fit_inverse_least_squares",
        problem=problem(observed={"$ref": "data"}, mask={"$ref": "keep"}, forward={"$ref": "sim"}),
        starts={"$ref": "start"},
    )
    path = tmp_path / "fit.json"
    save_configuration(path, desc)
    assert reference_names(load_configuration(path)) == ("data", "keep", "sim", "start")
    run = build_component(load_configuration(path), references=refs)
    assert not calls and run.keywords["problem"].observed is y
    torch.testing.assert_close(run().estimate, y[:1])
    assert calls


def test_botorch_latent_and_integrated_prediction():
    x = torch.linspace(0, 1, 5, dtype=torch.double)[:, None]
    model = SingleTaskGP(x, x.square(), train_Yvar=torch.full_like(x, 0.01)).eval()
    refs = {"fitted": model}
    p = problem(
        observed=[0.5],
        forward=config("inverse_forward", "BoTorchForward", model={"$ref": "fitted"}),
    )
    evaluate = build_component(
        analysis("evaluate_surrogate", problem=p, theta=[0.3]), references=refs
    )
    evaluation, cov = evaluate()
    native = model.posterior(x.new_tensor([[0.3]]), observation_noise=False)
    torch.testing.assert_close(evaluation.predicted, native.mean.flatten())
    torch.testing.assert_close(cov, native.variance)
    post = build_component(
        target(problem=p, noise=[[0.25]], marginalize_surrogate=True), references=refs
    )
    assert post.problem.forward.model is model
    expected = Normal(native.mean, (native.variance + 0.25).sqrt()).log_prob(x.new_tensor(0.5))
    torch.testing.assert_close(post.log_likelihood(x.new_tensor([0.3])), expected.squeeze())


def test_seeded_smc_replay():
    post = target(problem=linear(), noise=[[0.25]])
    descriptor = analysis("sample_inverse_smc", posterior=post, seed=0, num_particles=128)
    direct = inverse.InversePosterior(
        problem=inverse.InverseProblem(
            parameter_dim=1, observed=torch.ones(1, dtype=torch.double), forward=lambda t: t
        ),
        prior=MultivariateNormal(
            torch.zeros(1, dtype=torch.double), torch.eye(1, dtype=torch.double)
        ),
        noise=torch.tensor([[0.25]], dtype=torch.double),
    )
    before = torch.get_rng_state()
    count = 0
    for seed in range(1000, 1020):
        descriptor["params"]["seed"] = seed
        actual = build_component(json.loads(json.dumps(descriptor)))()
        expected = inverse.sample_inverse_smc(direct, seed=seed, num_particles=128)
        assert actual.seed == seed and actual.evaluations == expected.evaluations
        count += actual.evaluations
        for key in (
            "particles",
            "weights",
            "temperatures",
            "stage_weights",
            "effective_sample_size",
            "resampled",
            "acceptance_rates",
        ):
            torch.testing.assert_close(getattr(actual, key), getattr(expected, key), atol=0, rtol=0)
    print(f"SMC evaluations per route: {count}")
    assert torch.equal(before, torch.get_rng_state())
    digest = configuration_digest(descriptor)
    descriptor["params"]["seed"] += 1
    assert digest != configuration_digest(descriptor)


def test_likelihood_free_dispatch_matches_native():
    def simulate(t):
        return t + torch.randn_like(t)

    refs = {"sim": simulate}
    p = problem(observed=[1.0], forward={"$ref": "sim"})
    abc = build_component(
        analysis(
            "sample_rejection_abc",
            problem=p,
            prior=prior(),
            num_proposals=128,
            tolerance=1.0,
            seed=7,
        ),
        references=refs,
    )
    result = abc()
    direct = inverse.sample_rejection_abc(
        build_component(p, references=refs),
        build_component(prior()),
        num_proposals=128,
        tolerance=1.0,
        seed=7,
    )
    assert result.evaluations == direct.evaluations == 128
    torch.testing.assert_close(result.samples, direct.samples)
    synthetic = build_component(
        analysis(
            "gaussian_synthetic_log_likelihood",
            problem={"$ref": "p"},
            theta=[1.0],
            num_replicates=64,
            seed=7,
        ),
        references={"p": build_component(p, references=refs)},
    )
    torch.testing.assert_close(
        synthetic().log_likelihood,
        inverse.gaussian_synthetic_log_likelihood(**synthetic.keywords).log_likelihood,
    )


@pytest.mark.parametrize(
    "name,extra,package,module",
    [
        ("sample_inverse_pyro", "inverse-sampling", "pyro-ppl", "pyro"),
        ("inverse_chain_diagnostics", "inverse-sampling", "arviz-stats", "arviz_stats"),
        ("fit_inverse_sbi", "inverse-sbi", "sbi", "sbi"),
    ],
)
def test_optional_dispatch_and_environment(name, extra, package, module):
    info = describe_component("analysis", name)
    assert info["metadata"]["optional_extra"] == extra
    assert info["metadata"]["runtime_package"] == package
    version = environment_provenance()["packages"][package]
    assert (version is None) == (find_spec(module) is None)
    refs = {}
    if name == "sample_inverse_pyro":
        params = dict(
            posterior=target(problem=linear(), noise=[[0.25]]),
            initial=[[0]],
            seed=1,
            method="hmc",
            num_samples=8,
            warmup=8,
            trajectory_length=0.5,
        )
    elif name == "inverse_chain_diagnostics":
        params = dict(samples={"$ref": "draws"})
        refs["draws"] = torch.randn((2, 32, 1), generator=torch.Generator().manual_seed(0))
    else:
        y = torch.zeros(1, dtype=torch.float32)
        refs = dict(
            p=inverse.InverseProblem(
                parameter_dim=1, observed=y, forward=lambda t: t + torch.randn_like(t)
            ),
            law=Independent(Normal(y, 1.0), 1),
        )
        params = dict(
            problem={"$ref": "p"},
            prior={"$ref": "law"},
            method="SNPE",
            num_simulations=128,
            seed=1,
            max_num_epochs=1,
        )
    run = build_component(analysis(name, **params), references=refs)
    assert run.func is getattr(inverse, name)
    if find_spec(module) is None:
        with pytest.raises(ImportError, match=extra):
            run()
    elif name == "sample_inverse_pyro":
        assert run().samples.shape == (1, 8, 1)
    elif name == "inverse_chain_diagnostics":
        assert run().rhat.isfinite().all()
    else:
        assert run().evaluations == 128


@pytest.mark.parametrize(
    "name,methods",
    [("fit_inverse_sbi", ["SNPE", "SNLE", "SNRE"]), ("sample_inverse_pyro", ["hmc", "nuts"])],
)
def test_method_schema_and_wire_validation(name, methods):
    schema = configuration_schema("analysis", name)["properties"]["params"]
    assert schema["properties"]["method"]["enum"] == methods
    params = dict(method="unknown", seed=0)
    if name == "fit_inverse_sbi":
        params.update(problem=linear(), prior=prior(), num_simulations=128)
    else:
        params.update(posterior={"$ref": "post"}, initial=[[0]])
    with pytest.raises(ConfigurationError, match="method"):
        validate_config(analysis(name, **params))
    params.update(method=methods[0], seed=True)
    with pytest.raises(ConfigurationError, match="seed"):
        validate_config(analysis(name, **params))


def test_configuration_boundaries():
    with pytest.raises(ConfigurationError, match="unsupported"):
        validate_config(analysis("robotorchan.inverse.fit_inverse_map"))
    with pytest.raises(ConfigurationError, match="expected component kind"):
        validate_config(analysis("fit_inverse_map", posterior=linear(), starts=[[0]]))
    with pytest.raises(ConfigurationError):
        validate_config(problem(observed=[0], forward="os.system"))
    with pytest.raises(ConfigurationError, match="ProblemSpec"):
        check_workflow_config(
            linear(), model="SingleTaskGP", acquisition="qLogExpectedImprovement", optimizer="sobol"
        )
    with pytest.raises(ConfigurationError, match="Study"):
        build_component(linear(), initial_trials=(None,))
    with pytest.raises(ConfigurationError):
        validate_config(
            config(
                "study",
                "Study",
                search_space=config("search_space", "SearchSpace", bounds={"x": [0, 1]}),
                model={"type": "InverseProblem"},
                acquisition={"type": "qLogExpectedImprovement"},
                optimizer={"type": "sobol"},
            )
        )
    desc = analysis("sample_inverse_smc", posterior={"$ref": "post"}, seed=0)
    with pytest.raises(ConfigurationError, match="missing runtime"):
        build_component(desc)
    with pytest.raises(ConfigurationError, match="inverse_posterior"):
        build_component(desc, references={"post": build_component(linear())})
    with pytest.raises(ConfigurationError, match="inverse_noise"):
        build_component(
            target(problem=linear(), noise={"$ref": "R"}), references={"R": "not a law"}
        )
    with pytest.raises(ValueError, match="positive definite"):
        build_component(target(problem=linear(), noise=[[-1]]))


def test_physical_map_rejects_transformed_target_at_execution():
    descriptor = target(problem=linear(), noise=prior(), transform={"$ref": "exp"})
    run = build_component(
        analysis("fit_inverse_map", posterior=descriptor, starts=[[0]]),
        references={"exp": ExpTransform()},
    )
    with pytest.raises(ValueError, match="transform"):
        run()


def test_typed_trajectory_noise_reference():
    from robotorchan.temporal import matern_state_space

    times = torch.zeros(1, dtype=torch.double)
    one = times.new_tensor(1.0)
    noise = inverse.StateSpaceNoise(
        times=times, system=matern_state_space(one, one), noise_variance=one
    )
    post = build_component(
        target(problem=linear(), noise={"$ref": "trajectory"}), references={"trajectory": noise}
    )
    assert post.noise is noise
    torch.testing.assert_close(
        post.log_likelihood(times), Normal(0 * one, (2 * one).sqrt()).log_prob(one)
    )


def test_nested_botorch_forward_and_fidelity_key_roundtrip():
    model = config(
        "model",
        "SingleTaskGP",
        train_X=[[0.0, 0.0], [0.5, 1.0], [1.0, 0.5]],
        train_Y=[[0.0], [1.0], [0.25]],
    )
    forward = config("inverse_forward", "BoTorchForward", model=model, target_fidelities={"1": 1.0})
    built = build_component(json.loads(json.dumps(forward)))
    assert built.target_fidelities == {1: 1.0}
    x = torch.tensor([0.4], dtype=torch.double)
    torch.testing.assert_close(built(x), built.model.posterior(x.new_tensor([[0.4, 1.0]])).mean[0])
