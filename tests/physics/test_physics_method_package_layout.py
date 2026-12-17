"""Ownership and public export checks for the physical method groups."""

from importlib import import_module
from pathlib import Path

import robotorchan.physics as physics


def test_physics_method_groups_have_dedicated_ownership() -> None:
    root = Path(physics.__file__).parent
    modules = {
        "equation_calibration": ("equation_learning.calibration", "equation_calibration"),
        "equation_discovery": ("equation_learning.discovery", "fit_sparse_equations"),
        "equation_dynamics": ("equation_learning.dynamics", "physical_rollout"),
        "equation_import": ("equation_learning.importing", "import_equation_coefficients"),
        "assimilation": ("data_assimilation.extended_kalman", "extended_kalman_filter"),
        "ensemble_assimilation": ("data_assimilation.ensemble", "ensemble_assimilation"),
        "variational_assimilation": ("data_assimilation.variational", "variational_assimilation"),
    }
    for old_name, (owner, export) in modules.items():
        assert not (root / f"{old_name}.py").exists()
        module = import_module(f"robotorchan.physics.{owner}")
        assert getattr(physics, export) is getattr(module, export)
