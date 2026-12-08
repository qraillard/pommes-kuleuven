"""
``combined_max_capacity_factor`` (a yearly cap) and ``combined_availability`` (an hourly factor) of the combined
technologies, as ``conversion`` has them. The toy ``combined_cf_toy`` has one unit ``smr`` of 10 MW with two modes
(``power`` makes elec, ``steam`` makes steam) on 10 steps of 1 h standing for a year of 8760 h; the demand is that of
each resource, the unit serves all of it that it can (shedding costs more), never more (spillage costs more).
"""

import numpy as np
import pytest

from pommes.model.build_model import build_model
from pommes.tests.time_blocks_helper import combined_cf_toy, combined_t2_dataset, combined_toy, lp_text, with_blocks

K = 10.0
NORM = 8760 / 10
AVAILABILITY = [1.0, 0.0, 0.5, 1.0, 0.0, 1.0, 1.0, 0.5, 1.0, 1.0]
NEW = ["combined_max_capacity_factor", "combined_availability"]


def _solve(p):
    m = build_model(p)
    assert m.solve(solver_name="highs")[:2] == ("ok", "optimal")
    return m


def _output(m, name="operation_combined_power"):
    """The power of the unit summed over its modes, per step (or block)."""
    return m.solution[name].sum("mode").squeeze().values


def test_yearly_cap_lets_hours_reach_full_power():
    """With a factor of 0.8 the year's output is 0.8 x 8760 x K, and the hours of high demand run at K."""
    demand = [K / 2] * 5 + [0.3 * K] * 5
    m = _solve(combined_cf_toy(demand, cf=0.8))
    np.testing.assert_allclose(_output(m), [K] * 5 + [0.6 * K] * 5, atol=1e-6)
    assert NORM * _output(m).sum() == pytest.approx(0.8 * 8760 * K, rel=1e-9)
    assert "operation_combined_capacity_factor_max_constraint" in m.constraints
    # what a project had to write before: 0.8 on combined_max_load caps every hour
    capped = _solve(combined_cf_toy(demand, max_load=0.8))
    np.testing.assert_allclose(_output(capped), [0.8 * K] * 5 + [0.6 * K] * 5, atol=1e-6)


def test_availability_scales_both_bounds():
    """a(t) = 0 stops the unit; the maximum is a(t) x K and the minimum combined_min_load x a(t) x K."""
    m = _solve(combined_cf_toy([K / 2] * 10, availability=AVAILABILITY))
    np.testing.assert_allclose(_output(m), np.array(AVAILABILITY) * K, atol=1e-6)
    demand = [K / 2] * 10
    demand[2] = 0.0  # no demand: the unit runs at its minimum, 0.4 x 0.5 x K
    m = _solve(combined_cf_toy(demand, availability=AVAILABILITY, min_load=0.4))
    expected = np.array(AVAILABILITY) * K
    expected[2] = 0.4 * 0.5 * K
    np.testing.assert_allclose(_output(m), expected, atol=1e-6)


@pytest.mark.parametrize(
    "build",
    [lambda: combined_cf_toy([K / 2] * 10), lambda: combined_toy([1.0] * 6), combined_t2_dataset],
    ids=["cf_toy", "combined_toy", "combined_t2"],
)
def test_without_the_new_inputs_nothing_changes(build):
    """Absent, or at their defaults (NaN): the same LP file, and no capacity-factor row."""
    p = build()
    bare = p.drop_vars(NEW, errors="ignore")
    defaults = bare.assign({name: np.array(np.nan) for name in NEW})
    m = build_model(defaults)
    assert lp_text(m) == lp_text(build_model(bare))
    assert not [c for c in m.constraints if "combined" in c and "capacity_factor" in c]


def test_time_blocks():
    """On blocks of 2 h: the yearly cap gives the hourly optimum, the availability is its minimum over each block."""
    demand = [K / 2] * 4 + [0.3 * K] * 4 + [0.4 * K] * 2
    hourly = _solve(combined_cf_toy(demand, cf=0.8))
    blocks = _solve(with_blocks(combined_cf_toy(demand, cf=0.8), combined={"smr": 2}))
    assert blocks.objective.value == pytest.approx(hourly.objective.value, rel=1e-9)
    assert "operation_combined_block_2h_capacity_factor_max_constraint" in blocks.constraints
    m = _solve(with_blocks(combined_cf_toy([K / 2] * 10, availability=AVAILABILITY), combined={"smr": 2}))
    minimum = np.array(AVAILABILITY).reshape(5, 2).min(axis=1)
    np.testing.assert_allclose(_output(m, "operation_combined_block_2h_power"), minimum * K, atol=1e-6)
