import inspect

import pytest
import torch
from botorch.models import SingleTaskVariationalGP as BoTorchSingleTaskVariationalGP
from botorch.models.transforms.outcome import Standardize
from gpytorch.kernels import AdditiveKernel, RBFKernel, ScaleKernel
from gpytorch.mlls import VariationalELBO

from robotorchan.models import MixedSingleTaskVariationalGP, SingleTaskVariationalGP


def test_variational_gp_matches_upstream_constructor_surface() -> None:
    wrapper = inspect.signature(SingleTaskVariationalGP.__init__)
    upstream = inspect.signature(BoTorchSingleTaskVariationalGP.__init__)

    assert tuple(wrapper.parameters) == tuple(upstream.parameters)
    for name in wrapper.parameters:
        assert wrapper.parameters[name].kind == upstream.parameters[name].kind
        assert wrapper.parameters[name].default == upstream.parameters[name].default


def test_variational_gp_retains_raw_training_data() -> None:
    train_X = torch.rand(12, 3, dtype=torch.double)
    train_Y = 5.0 + 2.0 * train_X[:, :1]
    original_Y = train_Y.clone()

    model = SingleTaskVariationalGP(
        train_X=train_X,
        train_Y=train_Y,
        inducing_points=4,
        outcome_transform=Standardize(m=1),
    )

    assert isinstance(model, BoTorchSingleTaskVariationalGP)
    assert model.supports_mll is True
    assert torch.equal(model.raw_train_X, train_X)
    assert torch.equal(model.raw_train_Y, original_Y)
    assert model.raw_train_Yvar is None
    assert model.raw_train_X.data_ptr() != train_X.data_ptr()
    assert model.raw_train_Y.data_ptr() != train_Y.data_ptr()
    assert set(model.raw_data) == {"train_X", "train_Y", "train_Yvar"}


def test_variational_gp_allows_missing_train_y() -> None:
    train_X = torch.rand(10, 2, dtype=torch.double)

    model = SingleTaskVariationalGP(train_X=train_X, inducing_points=3)

    assert torch.equal(model.raw_train_X, train_X)
    assert model.raw_train_Y is None
    assert model.raw_train_Yvar is None


def test_variational_gp_make_mll_uses_raw_training_size_by_default() -> None:
    train_X = torch.rand(15, 2, dtype=torch.double)
    train_Y = train_X.sin().sum(dim=-1, keepdim=True)
    model = SingleTaskVariationalGP(
        train_X=train_X,
        train_Y=train_Y,
        inducing_points=5,
    )

    mll = model.make_mll()

    assert isinstance(mll, VariationalELBO)
    assert mll.model is model.model
    assert mll.likelihood is model.likelihood
    assert mll.num_data == train_X.shape[-2]


def test_variational_gp_make_mll_accepts_total_data_size_override() -> None:
    minibatch_X = torch.rand(8, 2, dtype=torch.double)
    minibatch_Y = minibatch_X[:, :1]
    model = SingleTaskVariationalGP(
        train_X=minibatch_X,
        train_Y=minibatch_Y,
        inducing_points=4,
    )

    mll = model.make_mll(num_data=128)

    assert mll.num_data == 128


def test_variational_gp_make_mll_rejects_non_positive_num_data() -> None:
    train_X = torch.rand(8, 2, dtype=torch.double)
    model = SingleTaskVariationalGP(train_X=train_X, inducing_points=4)

    with pytest.raises(ValueError, match="num_data must be positive"):
        model.make_mll(num_data=0)


def test_variational_gp_raw_buffers_follow_dtype_and_are_non_persistent() -> None:
    train_X = torch.rand(10, 2, dtype=torch.double)
    train_Y = train_X[:, :1]
    model = SingleTaskVariationalGP(
        train_X=train_X,
        train_Y=train_Y,
        inducing_points=4,
    )

    state_dict = model.state_dict()
    model = model.to(dtype=torch.float32)

    assert "_raw_train_X" not in state_dict
    assert "_raw_train_Y" not in state_dict
    assert "_raw_train_Yvar" not in state_dict
    assert model.raw_train_X.dtype == torch.float32
    assert model.raw_train_Y.dtype == torch.float32


def test_variational_gp_matches_upstream_posterior() -> None:
    train_X = torch.rand(14, 2, dtype=torch.double)
    train_Y = torch.sin(train_X[:, :1] * 2.0)
    inducing_points = train_X[:5].clone()
    test_X = torch.rand(6, 2, dtype=torch.double)

    wrapper = SingleTaskVariationalGP(
        train_X=train_X,
        train_Y=train_Y,
        inducing_points=inducing_points,
    )
    upstream = BoTorchSingleTaskVariationalGP(
        train_X=train_X,
        train_Y=train_Y,
        inducing_points=inducing_points.clone(),
    )

    wrapper.eval()
    wrapper.posterior(test_X)
    upstream.model.load_state_dict(wrapper.model.state_dict())
    upstream.likelihood.load_state_dict(wrapper.likelihood.state_dict())
    upstream.eval()

    wrapper_posterior = wrapper.posterior(test_X)
    upstream_posterior = upstream.posterior(test_X)

    torch.testing.assert_close(wrapper_posterior.mean, upstream_posterior.mean)
    torch.testing.assert_close(wrapper_posterior.variance, upstream_posterior.variance)


def _make_mixed_variational_data() -> tuple[torch.Tensor, torch.Tensor]:
    continuous = torch.rand(16, 2, dtype=torch.double)
    categorical = torch.randint(0, 3, (16, 1)).to(dtype=torch.double)
    train_X = torch.cat([continuous, categorical], dim=-1)
    train_Y = torch.sin(continuous[:, :1] * 2.0) + 0.25 * categorical
    return train_X, train_Y


def test_mixed_variational_gp_uses_common_wrapper_contract() -> None:
    train_X, train_Y = _make_mixed_variational_data()
    model = MixedSingleTaskVariationalGP(
        train_X=train_X,
        train_Y=train_Y,
        cat_dims=[-1],
        inducing_points=train_X[:5].clone(),
    )

    assert isinstance(model, BoTorchSingleTaskVariationalGP)
    assert model.supports_mll is True
    assert model.cat_dims == (2,)
    assert torch.equal(model.raw_train_X, train_X)
    assert torch.equal(model.raw_train_Y, train_Y)
    assert model.raw_train_Yvar is None
    assert isinstance(model.make_mll(), VariationalELBO)
    assert isinstance(model.model.covar_module, AdditiveKernel)


def test_mixed_variational_gp_custom_factory_uses_continuous_dims() -> None:
    train_X, train_Y = _make_mixed_variational_data()
    calls: list[tuple[torch.Size, int, list[int]]] = []

    def factory(batch_shape: torch.Size, ard_num_dims: int, active_dims: list[int]) -> RBFKernel:
        calls.append((batch_shape, ard_num_dims, active_dims))
        return RBFKernel(
            batch_shape=batch_shape,
            ard_num_dims=ard_num_dims,
            active_dims=active_dims,
        )

    MixedSingleTaskVariationalGP(
        train_X=train_X,
        train_Y=train_Y,
        cat_dims=[2],
        cont_kernel_factory=factory,
        inducing_points=train_X[:5].clone(),
    )

    assert calls == [(torch.Size(), 2, [0, 1]), (torch.Size(), 2, [0, 1])]


def test_mixed_variational_gp_posterior_supports_mixed_features() -> None:
    train_X, train_Y = _make_mixed_variational_data()
    model = MixedSingleTaskVariationalGP(
        train_X=train_X,
        train_Y=train_Y,
        cat_dims=[2],
        inducing_points=train_X[:5].clone(),
    )
    test_X = torch.cat(
        [
            torch.rand(4, 2, dtype=torch.double),
            torch.randint(0, 3, (4, 1)).to(dtype=torch.double),
        ],
        dim=-1,
    )

    model.eval()
    posterior = model.posterior(test_X)

    assert posterior.mean.shape == torch.Size([4, 1])
    assert posterior.variance.shape == torch.Size([4, 1])
    assert torch.isfinite(posterior.mean).all()
    assert torch.isfinite(posterior.variance).all()


def test_mixed_variational_gp_supports_categorical_only_inputs() -> None:
    train_X = torch.randint(0, 3, (12, 2)).to(dtype=torch.double)
    train_Y = (train_X[:, :1] + 0.2 * train_X[:, 1:2]).sin()
    model = MixedSingleTaskVariationalGP(
        train_X=train_X,
        train_Y=train_Y,
        cat_dims=[0, 1],
        inducing_points=train_X[:4].clone(),
    )

    assert model.cat_dims == (0, 1)
    assert isinstance(model.model.covar_module, ScaleKernel)


@pytest.mark.parametrize("learn", [None, False, True])
def test_mixed_variational_inducing_location_policy(learn):
    train_X, train_Y = _make_mixed_variational_data()
    kwargs = {} if learn is None else {"learn_inducing_points": learn}
    model = MixedSingleTaskVariationalGP(
        train_X, train_Y, cat_dims=[2], inducing_points=train_X[:5].clone(), **kwargs
    )
    inducing = model.model.variational_strategy.inducing_points
    assert inducing.requires_grad is (learn is True)
    if learn is not True:
        before = inducing.detach().clone()
        model.fit(epochs=2, batch_size=8)
        torch.testing.assert_close(inducing, before)
