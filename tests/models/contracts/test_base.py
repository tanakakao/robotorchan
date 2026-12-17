import pytest
import torch
from torch import nn

from robotorchan.models.base import (
    CategoricalOneHotInputTransform,
    ModelTrainingMixin,
    RawDataMixin,
    UnsupportedModelOperationError,
    continuous_feature_dims,
    normalize_feature_dims,
)


class DummyRawModel(RawDataMixin, nn.Module):
    def __init__(self) -> None:
        super().__init__()


class DummyNonMLLModel(ModelTrainingMixin):
    pass


def test_raw_data_registry_is_empty_before_storage() -> None:
    model = DummyRawModel()

    assert model.raw_data == {}
    assert model.raw_data_names == ()


def test_raw_data_mixin_stores_arbitrary_named_tensors() -> None:
    datapoints = torch.rand(6, 3, dtype=torch.double)
    comparisons = torch.tensor([[0, 1], [2, 3]], dtype=torch.long)
    model = DummyRawModel()

    model._store_raw_tensor("datapoints", datapoints)
    model._store_raw_tensor("comparisons", comparisons)
    model._store_raw_tensor("optional", None)

    assert model.raw_data_names == ("datapoints", "comparisons", "optional")
    assert set(model.raw_data) == {"datapoints", "comparisons", "optional"}
    assert torch.equal(model.raw_data["datapoints"], datapoints)
    assert torch.equal(model.raw_data["comparisons"], comparisons)
    assert model.raw_data["optional"] is None
    assert model.raw_data["datapoints"].data_ptr() != datapoints.data_ptr()


def test_raw_data_mapping_is_a_new_mapping() -> None:
    model = DummyRawModel()
    model._store_raw_tensor("train_X", torch.ones(2, 1))

    raw_data = model.raw_data
    raw_data.clear()

    assert model.raw_data_names == ("train_X",)
    assert torch.equal(model.raw_data["train_X"], torch.ones(2, 1))


def test_raw_data_buffers_follow_dtype_but_are_not_serialized() -> None:
    model = DummyRawModel()
    model._store_raw_tensor("train_X", torch.rand(4, 2, dtype=torch.double))
    model._store_raw_tensor("missing", None)

    model = model.to(dtype=torch.float32)
    state_dict = model.state_dict()

    assert model.raw_data["train_X"].dtype == torch.float32
    assert "_raw_train_X" not in state_dict
    assert "_raw_missing" not in state_dict
    assert "missing" in model.raw_data
    assert model.raw_data["missing"] is None


def test_raw_data_tensor_can_be_replaced_without_duplicate_registration() -> None:
    model = DummyRawModel()
    first = torch.zeros(2, 1)
    second = torch.ones(2, 1)

    model._store_raw_tensor("train_Y", first)
    model._store_raw_tensor("train_Y", second)

    assert model.raw_data_names == ("train_Y",)
    assert tuple(model.raw_data) == ("train_Y",)
    assert torch.equal(model.raw_data["train_Y"], second)


def test_raw_data_name_validation() -> None:
    model = DummyRawModel()

    with pytest.raises(ValueError, match="non-empty"):
        model._store_raw_tensor("", torch.ones(1))

    with pytest.raises(ValueError, match="cannot contain"):
        model._store_raw_tensor("bad.name", torch.ones(1))


def test_default_training_capability_rejects_mll() -> None:
    model = DummyNonMLLModel()

    assert model.supports_mll is False
    with pytest.raises(UnsupportedModelOperationError, match="does not support make_mll"):
        model.make_mll()


def test_normalize_feature_dims_supports_negative_indices() -> None:
    assert normalize_feature_dims([1, -1], 4, name="cat_dims") == (1, 3)


def test_normalize_feature_dims_rejects_alias_duplicates() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        normalize_feature_dims([-1, 3], 4, name="cat_dims")


def test_normalize_feature_dims_rejects_structural_overlap() -> None:
    with pytest.raises(ValueError, match="structural"):
        normalize_feature_dims([1, -1], 4, name="cat_dims", excluded_dims=[3])


def test_continuous_feature_dims_excludes_categories_and_structure() -> None:
    assert continuous_feature_dims(5, cat_dims=[1, -1], excluded_dims=[2]) == (0, 3)


@pytest.mark.parametrize(
    "dim", [True, 1.5, "1", torch.tensor(True), torch.tensor(1.5), torch.tensor(1.0)]
)
def test_feature_indices_are_not_silently_coerced(dim):
    with pytest.raises(ValueError, match="integer feature indices"):
        normalize_feature_dims([dim], 3)


@pytest.mark.parametrize("values", [{0: [0, 1]}, {1: [0]}, {1: [0, 1, 1]}, {1: [0, float("nan")]}])
def test_one_hot_declared_domain_validation(values):
    X = torch.tensor([[0.1, 0.0], [0.5, 1.0]], dtype=torch.double)
    with pytest.raises(ValueError, match=r"category|categorical_values"):
        CategoricalOneHotInputTransform(X, [1], categorical_values=values)


def test_normalize_feature_dims_accepts_integer_tensors():
    assert normalize_feature_dims(torch.tensor([1, -1]), 4) == (1, 3)
    assert normalize_feature_dims([torch.tensor(-1, dtype=torch.int32)], 4) == (3,)
    with pytest.raises(ValueError, match="duplicate"):
        normalize_feature_dims(torch.tensor([-1, 3]), 4)


def test_owned_raw_snapshot_is_registered_without_second_copy():
    model = DummyRawModel()
    source = torch.rand(4, 2, requires_grad=True)
    snapshot = source.detach().clone()
    model._store_raw_tensor("train_X", snapshot, owned_snapshot=True)
    assert model.raw_data["train_X"] is snapshot
    assert not snapshot.requires_grad
    with torch.no_grad():
        source.add_(1)
    assert not torch.equal(source, model.raw_data["train_X"])
    assert "_raw_train_X" not in model.state_dict()
    replacement = source.detach().clone()
    model._store_raw_tensor("train_X", replacement, owned_snapshot=True)
    assert model.raw_data_names == ("train_X",)
    assert model.raw_data["train_X"] is replacement


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("cat_dims", [(5, 1), (0, 3, 6), tuple(range(7))])
def test_one_hot_contiguous_slices_preserve_encoding_and_gradients(dtype, cat_dims):
    generator = torch.Generator().manual_seed(17)
    x = torch.rand(2, 7, 4, generator=generator, dtype=dtype).transpose(-1, -2)
    for dim in cat_dims:
        x[..., dim] = torch.randint(0, 2, x.shape[:-1], generator=generator).to(dtype)
    x.requires_grad_()
    transform = CategoricalOneHotInputTransform(
        x.detach(), cat_dims, categorical_values=dict.fromkeys(cat_dims, [0, 1, 3])
    )
    expected_parts = []
    for dim in range(7):
        column = x[..., dim : dim + 1]
        if dim in cat_dims:
            expected_parts.append((column == x.new_tensor([0, 1, 3])).to(dtype))
        else:
            expected_parts.append(column)
    expected = torch.cat(expected_parts, dim=-1)
    actual = transform.transform(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.shape[-1] == transform.encoded_input_dim
    if len(cat_dims) == 7:
        assert not actual.requires_grad
    else:
        weights = torch.randn(actual.shape, generator=generator, dtype=dtype)
        actual_grad = torch.autograd.grad((actual * weights).sum(), x)[0]
        expected_grad = torch.autograd.grad((expected * weights).sum(), x)[0]
        torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)
    invalid = x.detach().clone()
    invalid[..., cat_dims[0]] = 2
    with pytest.raises(ValueError, match="unseen category"):
        transform.transform(invalid)
