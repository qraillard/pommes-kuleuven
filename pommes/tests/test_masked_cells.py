"""
Cells that are always 0 are not built (0.9.3): the power of a combined unit in a mode it does not have, and the net
generation of a transport technology at an area that none of its links reaches. The model is the same: these tests
compare each case with an equivalent dataset that does not have the cells at all (a mode or an area less).
"""

import numpy as np
import pytest
import xarray as xr

from pommes.model.build_model import build_model
from pommes.post_process import module_hourly
from pommes.tests.time_blocks_helper import (
    as_modal,
    assert_same,
    combined_cf_toy,
    densify_any,
    solve_model,
    transport_three_areas,
    transport_toy,
    with_blocks,
)

DT = [1.0] * 8
NG = "operation_transport_net_generation"


def _built(m, name):
    """Number of cells of the variable ``name`` that are built (engine-agnostic: a sparse variable sits on units)."""
    return int((m.variables[name].labels != -1).sum())


def _at(m, name, area):
    """The solved cells of ``name`` at ``area`` (all NaN or absent when none is built)."""
    da = densify_any(m.solution[name])
    return da.sel(area=area) if area in da.indexes["area"] else xr.DataArray([np.nan])


def _with_third_mode(p):
    """``p`` with a global mode ``spare`` that the unit does not have (every factor 0)."""
    p = p.reindex(mode=[*p.mode.values, "spare"])
    p["combined_factor"] = p.combined_factor.fillna(0.0)
    return p


def test_a_mode_the_unit_does_not_have_is_not_built():
    p = combined_cf_toy([5.0] * 5 + [3.0] * 5, cf=0.8)
    m2 = solve_model(build_model(p))
    m3 = solve_model(build_model(_with_third_mode(p)))
    assert "operation_combined_power_undefined_mode" not in m3.constraints
    assert _built(m3, "operation_combined_power") == _built(m2, "operation_combined_power") == 2 * 10
    assert m3.objective.value == pytest.approx(m2.objective.value, rel=1e-9)
    power = densify_any(m3.solution.operation_combined_power)
    assert power.sel(mode="spare").isnull().all()
    assert_same(power.sel(mode=["power", "steam"]), densify_any(m2.solution.operation_combined_power), "power")


@pytest.mark.parametrize(
    "build",
    [
        pytest.param(lambda p: p, id="hourly"),
        pytest.param(lambda p: with_blocks(p, transport={"S": 2}), id="blocks"),
        pytest.param(lambda p: as_modal(p, ["H"]), id="modal"),
    ],
)
def test_an_area_no_link_reaches_has_no_net_generation(build):
    m3 = solve_model(build_model(build(transport_three_areas(DT))))
    m2 = solve_model(build_model(build(transport_toy(DT))))
    assert m3.objective.value == pytest.approx(m2.objective.value, rel=1e-9)
    names = [n for n in m3.variables if n.startswith("operation_transport") and n.endswith("net_generation")]
    assert names
    for name in names:
        # two ships, each at the two ends a and b of its links, for the cargo only
        assert _built(m3, name) == _built(m2, name)
        assert _at(m3, name, "c").isnull().all(), name
        assert_same(densify_any(m3.solution[name]).sel(area=["a", "b"]), densify_any(m2.solution[name]), name)


def test_fuel_drawn_at_an_area_no_link_reaches_stays_in_its_balance():
    p = transport_three_areas(DT, techs=["S"], fuel={"S": 0.2}, fuel_area={"S": "c"}, bunker_at_c=100.0)
    m = solve_model(build_model(p))
    assert _at(m, NG, "c").isnull().all()
    # the oil the bunker makes at c is the fuel the ship S draws there, hour by hour
    power_in = densify_any(m.solution.operation_transport_power_in).sel(transport_tech="S").sum("link")
    made = densify_any(m.solution.operation_conversion_power).sel(area="c", conversion_tech="bunker")
    assert float(power_in.sum()) > 0
    np.testing.assert_allclose(made.values.ravel(), 0.2 * power_in.values.ravel(), atol=1e-6)


def test_the_tables_read_zero_where_a_zero_was_built():
    # module_hourly (and so get_net_generation, the CSV and the summaries) reads 0 at the cells that are not built
    m = solve_model(build_model(_with_third_mode(combined_cf_toy([5.0] * 10))))
    power = module_hourly(m.solution, "combined", "power", None)
    assert (power.sel(mode="spare") == 0).all()
    p = transport_three_areas(DT)
    m = solve_model(build_model(p))
    ng = module_hourly(m.solution, "transport", "net_generation", p)
    assert (ng.sel(area="c", resource="cargo") == 0).all()
    # a resource no tech carries: NaN (dense), or absent (sparse, densify_any puts back the areas only)
    assert "oil" not in ng.indexes["resource"] or ng.sel(resource="oil").isnull().all()
