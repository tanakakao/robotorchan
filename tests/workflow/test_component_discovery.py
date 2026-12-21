"""Discovery contracts use existing registries and never instantiate models."""

import json

import pytest

from robotorchan.discovery import describe_component, list_components
from robotorchan.models import list_models
from robotorchan.optim.factory import list_model_proposals, list_optimizers
from robotorchan.optim.search_factory import list_search_strategies


@pytest.mark.parametrize(
    "kind", ["model", "acquisition", "optimizer", "search_strategy", "model_proposal"]
)
def test_discovery_inventory(kind):
    names = list_components(kind)
    assert names == tuple(sorted(set(names)))
    assert names
    for name in names:
        info = describe_component(kind, name)
        assert info["name"] == name
        assert info["configuration_status"] == "unverified"
        json.dumps(info, allow_nan=False)
        if info["resolution_status"] == "resolved":
            assert info["canonical_name"]
            assert info["canonical_name"] in names
            assert set(info["aliases"]) <= set(names)


def test_existing_names_are_preserved():
    assert set(list_models(include_builders=True)) <= set(list_components("model"))
    assert list_components("optimizer") == list_optimizers()
    assert list_components("search_strategy") == list_search_strategies()
    assert list_components("model_proposal") == list_model_proposals()


def test_model_and_builder_metadata():
    info = describe_component("model", "SingleTaskGP")
    assert info["route"] == "class"
    assert info["metadata"]["capabilities"]["observation_type"] == "regression"
    params = {row["name"]: row for row in info["parameters"]}
    assert params["train_X"]["required"]
    assert params["train_Y"]["required"]
    canonical = describe_component("model", "DynamicGP")
    alias = describe_component("model", "make_dynamic_gp")
    assert canonical["canonical_name"] == alias["canonical_name"] == "DynamicGP"
    assert canonical["parameters"] == alias["parameters"]
    assert alias["route"] == "builder"


def test_classifier_alias_and_optimizer():
    info = describe_component("model", "multiclass.standard")
    assert info["canonical_name"] == "MulticlassSingleTaskGPClassifier"
    assert "multiclass.standard" in info["aliases"]
    assert info["metadata"]["model_id"] == "multiclass.standard"
    optimizer = describe_component("optimizer", "sobol")
    assert optimizer["route"] == "dispatcher"
    assert "optimizer" not in {row["name"] for row in optimizer["parameters"]}


def test_unknown_identifiers():
    with pytest.raises(ValueError, match="Unknown component kind"):
        list_components("unknown")
    with pytest.raises(KeyError, match="Unknown model"):
        describe_component("model", "os.system")
