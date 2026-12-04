"""
The costs of the links on their two end areas (``fold_link_terms``): the rows of the masked sum, without its memory.

0.9.0+kul built them as ``0.5 * expr.where(area == transport_area_from | area == transport_area_to).sum("link")``,
an (area x link) array that does not fit in memory for thousands of links. The tests build that masked sum here, as
the reference, and compare it row by row and term by term, in order, with what the model writes: the LP file is the
same.
"""

import numpy as np
import pytest
import xarray as xr

from pommes.model.annuity import annuity_full_life, full_life_window
from pommes.model.build_model import build_model
from pommes.tests.time_blocks_helper import (
    transport_links_dataset,
    transport_t2_multi_horizon_dataset,
    transport_t2_retrofit_dataset,
)
from pommes.utils import fold_link_expression


def _rows(expr):
    """The coordinates, then for each row the terms that exist, in order, and the constant (repr: NaN equals NaN)."""
    dims = sorted(d for d in expr.vars.dims if d != "_term")
    vars_ = expr.vars.transpose(*dims, "_term").values.reshape(-1, expr.nterm)
    coeffs = expr.coeffs.transpose(*dims, "_term").values.reshape(vars_.shape)
    const = expr.const.transpose(*dims).values.ravel()
    rows = [(v[v != -1].tolist(), c[v != -1].tolist(), k) for v, c, k in zip(vars_, coeffs, const)]
    return repr([(d, list(expr.indexes[d])) for d in dims]), repr(rows)


def _ends(p):
    return np.logical_or(p.area == p.transport_area_from, p.area == p.transport_area_to)


def _masked_annuity(m, p):
    """``planning_transport_costs_def`` of 0.9.0+kul, the reference."""
    capacity, annuity = m.variables["planning_transport_power_capacity"], p.transport_annuity_cost
    if annuity_full_life(p, "transport_annuity_cost"):
        return 0.5 * (
            (capacity.sum("year_dec") * annuity)
            .where(_ends(p))
            .where(full_life_window(p.year_inv, p.transport_life_span, p.year_op))
            .sum(["link", "year_inv"])
        )
    foresight = (
        (annuity * capacity)
        .where(_ends(p))
        .where((p.year_inv <= p.year_op) * (p.year_op < p.year_dec))
        .sum("year_dec")
    )
    cheapest = (
        (capacity.sum("year_dec") * annuity.min([d for d in ["year_dec"] if d in annuity.dims]))
        .where(_ends(p))
        .where((p.year_inv <= p.year_op) * (p.year_op < p.transport_end_of_life))
    )
    return 0.5 * foresight.where(cond=p.transport_annuity_perfect_foresight, other=cheapest).sum(["link", "year_inv"])


def _annuity(p, full_life, foresight=None):
    """Distinct annuities; ``full_life``: every annuity without ``year_dec``; ``foresight``: the links with it."""
    a = p.transport_annuity_cost
    p = p.assign(transport_annuity_cost=a.copy(data=1.0 + np.arange(a.size).reshape(a.shape) * 0.37))
    p = p.assign(annuity_full_life=np.array(full_life))
    if full_life:
        p = p.assign({v: p[v].isel(year_dec=0, drop=True) for v in p.data_vars if "annuity_cost" in v and "year_dec" in p[v].dims})
    if foresight is not None:
        flag = xr.zeros_like(p.transport_life_span, dtype=bool)
        flag.loc[{"link": foresight}] = True
        p = p.assign(transport_annuity_perfect_foresight=flag)
    return p


def _edges(p):
    """The last end of the last pair is not an area, the first pair carries nothing, the first link goes from an area to itself."""
    to, resource = p.transport_area_to.copy(), p.transport_resource.copy()
    to[-1, -1], resource[0, -1] = "zz", "nan"
    to[0, 0] = p.transport_area_from[0, 0].item()
    return p.assign(transport_area_to=to, transport_resource=resource)


CASES = {
    "full_life": lambda: _annuity(transport_t2_multi_horizon_dataset(), True),
    "cheapest": lambda: _annuity(transport_t2_multi_horizon_dataset(), False),
    "perfect_foresight": lambda: _annuity(transport_t2_multi_horizon_dataset(), False, ["ab", "ba"]),
    "mixed_foresight": lambda: _annuity(transport_t2_multi_horizon_dataset(), False, ["ab"]),
    "full_life_edges": lambda: _edges(_annuity(transport_t2_multi_horizon_dataset(), True)),
    "mixed_foresight_edges": lambda: _edges(_annuity(transport_t2_multi_horizon_dataset(), False, ["ba"])),
    "retrofit": lambda: _edges(_annuity(transport_t2_retrofit_dataset(), False, ["ab"])),
}


@pytest.mark.parametrize("case", CASES)
def test_annuity_rows_are_those_of_the_masked_sum(case):
    p = CASES[case]()
    m = build_model(p)
    constraint = m.constraints["planning_transport_costs_def"]
    assert _rows(constraint.lhs) == _rows(-m.variables["planning_transport_costs"] + _masked_annuity(m, p))
    assert not constraint.rhs.any()


@pytest.mark.parametrize("summed", [["year_dec"], ["year_dec", "transport_tech"]])
def test_fold_link_expression_is_the_masked_sum(summed):
    """With the ends on (link, transport_tech): an expression without transport_tech gets one row per technology."""
    p = CASES["retrofit"]()
    m = build_model(p)
    expr = (p.transport_annuity_cost * m.variables["planning_transport_power_capacity"]).sum(summed)
    assert _rows(fold_link_expression(expr, p)) == _rows(0.5 * expr.where(_ends(p)).sum("link"))


@pytest.mark.parametrize("full_life", [True, False])
def test_many_links_keep_only_the_terms_that_exist(full_life):
    """A row holds the terms of its area and technology, not one slot per link, vintage and decommissioning year."""
    p = transport_links_dataset(n_area=20, n_link=300, n_tech=8, n_year_dec=30, n_hour=2, full_life=full_life)
    m = build_model(p)
    lhs = m.constraints["planning_transport_costs_def"].lhs
    masked = -m.variables["planning_transport_costs"] + _masked_annuity(m, p)
    assert _rows(lhs) == _rows(masked)
    assert lhs.nterm == int((masked.vars != -1).sum("_term").max())
    assert masked.nterm > 1000 * lhs.nterm
