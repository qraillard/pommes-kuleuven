"""The pairwise mode ramp rows of combined and process carry no scalar ``mode`` coordinate.

``power.sel(mode=mode_a) - power.sel(mode=mode_b)`` kept ``mode = mode_a`` on the rows of the pair (a, b). With three
modes, the pairs (a, c) and (b, c) disagree on it, and ``model.constraints.dual``, so ``save_solution``, raised a
MergeError ("conflicting values for variable 'mode'"), unless another row had a ``mode`` dimension. The pair rows exist
even when no mode ramp is set (all masked), so a study failed without using the mode ramps.
"""

import numpy as np
import pytest
import xarray as xr

from pommes.model.build_model import build_model


def _three_modes(base, module):
    """One unit of ``module`` (the conftest fixture) with a third, hybrid mode, next to a 10 MW wind farm."""
    p = (
        xr.merge([base, module])
        .sel(
            area=["area_1"],
            conversion_tech=["wind_onshore"],
            resource=["electricity", "heat", "methane"],
            year_dec=[2040],
            year_inv=[2020],
            year_op=[2020],
        )
        .copy(deep=True)
    )
    p["load_shedding_cost"].loc[dict(resource="methane")] = 5
    p["demand"].loc[dict(resource="electricity")] = 0
    p.operation_year_duration[:] = p.time_step_duration.sum().values
    p["conversion_power_capacity_investment_max"] = 10
    p["conversion_power_capacity_investment_min"] = 10
    p["conversion_annuity_cost"] = 0
    p["conversion_fixed_cost"] = 0
    name = "combined" if "combined_factor" in p else "process"
    p = p.reindex(mode=[*p.mode.values, "hybrid"]).copy(deep=True)
    p[f"{name}_factor"].loc[dict(mode="hybrid")] = np.array([-0.5, 1.0, -0.75])
    p[f"{name}_emission_factor"].loc[dict(mode="hybrid")] = 5.0
    return p, name


@pytest.mark.parametrize("ramp", [np.nan, 0.3])
@pytest.mark.parametrize("module", ["combined", "process"])
def test_mode_pair_rows_carry_no_scalar_mode(request, parameters_dispatch_invest, module, ramp):
    p, name = _three_modes(parameters_dispatch_invest, request.getfixturevalue(module))
    p[f"{name}_mode_ramp_up"] = xr.DataArray(ramp)
    p[f"{name}_mode_ramp_down"] = xr.DataArray(ramp)
    model = build_model(p)
    model.solve(solver_name="highs")
    assert model.termination_condition == "optimal"

    pairs = [n for n in model.constraints if n.startswith(f"operation_{name}_mode_ramp_")]
    assert pairs
    for n in pairs:
        assert "mode" not in model.constraints[n].data.coords, n
    dual = model.constraints.dual  # raised the MergeError
    assert "mode" not in dual.coords or dual["mode"].dims == ("mode",)
