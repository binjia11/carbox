"""
solve_network must compile once and reuse it.

Sweeping physical conditions or rate modifiers (grids, rate Monte Carlo)
should trace and compile the solver once per network, solver, tolerance
and snapshot count; later calls only run it. The physics model below counts
how often it is traced: Python code inside a jitted function runs only while
JAX traces it, so a cached call leaves the count unchanged.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from carbox import SimulationConfig, StaticCloudPhysics, parse_network  # noqa: E402
from carbox.initial_conditions import initialize_abundances  # noqa: E402
from carbox.solver import solve_network  # noqa: E402

NETWORK = PROJECT_ROOT / "data" / "uclchem_small_chemistry.csv"
INITIAL = PROJECT_ROOT / "benchmarks" / "initial_conditions" / "small_chemistry_initial.yaml"

TRACES = {"count": 0}


class CountingPhysics(StaticCloudPhysics):
    def get_conditions(self, t_sec):
        TRACES["count"] += 1
        return super().get_conditions(t_sec)


def make_config(number_density, temperature, cr_rate, max_steps=4096):
    with open(INITIAL) as f:
        abundances = yaml.safe_load(f)["abundances"]
    return SimulationConfig(
        cr_rate=cr_rate,
        t_end=1e5,
        n_snapshots=10,
        max_steps=max_steps,
        initial_abundances=abundances,
        physics_model=CountingPhysics(number_density=number_density, temperature=temperature),
        save_all=False,
    )


@pytest.fixture(scope="module")
def bundle():
    return parse_network(str(NETWORK), format_type="uclchem")


def final_state(bundle, config, jnetwork=None):
    jnetwork = bundle["jnetwork"] if jnetwork is None else jnetwork
    y0 = initialize_abundances(bundle["network"], config)
    return np.asarray(solve_network(jnetwork, y0, config).ys[-1])


def test_new_conditions_reuse_compiled_solver(bundle):
    y_a = final_state(bundle, make_config(1e4, 50.0, 1.3e-17))
    traced = TRACES["count"]
    assert traced > 0

    # Different density, temperature, CR rate and rate modifiers: no retrace
    config_b = make_config(3e5, 100.0, 1.3e-15)
    scaled = bundle["jnetwork"].with_rate_modifiers(np.full(bundle["jnetwork"].reactions_number, 1.5))
    y_b = final_state(bundle, config_b, scaled)
    assert TRACES["count"] == traced, "solve_network recompiled for new parameter values"

    # The new values must actually be used, not baked in from the first call
    assert not np.allclose(y_a, y_b, rtol=1e-3)

    # A cached run must match a fresh compile. max_steps is only a cap on the
    # step count, so changing it forces a recompile without changing the answer.
    config_fresh = make_config(3e5, 100.0, 1.3e-15, max_steps=4097)
    y_fresh = final_state(bundle, config_fresh, scaled)
    assert TRACES["count"] > traced
    np.testing.assert_allclose(y_b, y_fresh, rtol=1e-10, atol=1e-30)
