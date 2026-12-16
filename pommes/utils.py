"""Module implementing utility functions."""

import datetime
import logging
import os
import re
import warnings
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import pandas as pd
import xarray as xr
from linopy import Constraint, LinearExpression, Model
from pandas import DataFrame
from xarray import DataArray, Dataset


def sort_coords_and_vars(ds: Dataset) -> Dataset:
    """
    Sort the coordinates of a xarray Dataset.

    Sort the coordinates of a xarray Dataset by their coordinate values (for
    all dimension coords), then sort the Dataset variables and coordinate
    names alphabetically.

    Args:
        ds (xarray.Dataset):
            The input Dataset to be sorted.

    Returns:
        xarray.Dataset:
            A new Dataset with:
             1) Each dimension coordinate sorted in ascending order by value.
             2) Data variable names sorted alphabetically.
             3) Coordinate names sorted alphabetically.
    """
    for dim in ds.dims:
        ds = ds.sortby(dim)

    sorted_data_vars = np.sort(ds.data_vars).tolist()
    sorted_coord_names = np.sort(ds.coords).tolist()

    new_ds = xr.Dataset(
        data_vars={var: ds[var] for var in sorted_data_vars},
        coords={coord: ds[coord] for coord in sorted_coord_names},
    )
    return new_ds


def array_to_datetime(
    hours: DataArray, year: int = 2000, datetime_format: str = "%d/%mH:%M"
) -> DataArray:
    """
    Convert an array of hours into datetime objects.

    Args:
        hours (DataArray): Array of hours to convert.
        year (int, optional): Reference year. Defaults to 2000.
        datetime_format (str, optional): Format for datetime objects.
            Defaults to "%d/%mH:%M".

    Returns:
        DataArray: Array of formatted datetime strings.
    """
    h0 = datetime.datetime(year=year, month=1, day=1)
    return np.vectorize(
        lambda hour: (h0 + datetime.timedelta(hours=int(hour))).strftime(
            datetime_format
        ),
    )(hours)


def model_solve(model_: Model, solver: str) -> Model:
    """
    Solve a Linopy model using the specified solver.

    Args:
        model_ (Model): The Linopy model to solve.
        solver (str): Name of the solver to use (e.g., "gurobi", "highs", "xpress").

    Returns:
        Model: The solved Linopy model.
    """
    if solver == "gurobi":
        model_.solve(
            solver_name=solver, method=2, crossover=0
        )  # crossover=0, numericfocus=3)
    elif solver == "highs":
        model_.solve(
            solver_name=solver,
            presolve="on",
            solver="ipm",
            parallel="on",
            run_crossover="on",
            ipm_optimality_tolerance=1e-8,
        )
    elif solver == "xpress":
        model_.solve(solver_name=solver, DEFAULTALG=4, CROSSOVER=2)
    else:
        model_.solve(solver_name=solver)
    return model_


def crf(r: float, m: int) -> float:
    """
    Calculate the capital recovery factor.

    Args:
        r (float | array-like): Finance rate per period.
        m (int | array-like): Number of periods. Arrays are broadcast
            together and the result is an array.

    Returns:
        float: The capital recovery factor (1 / m if `r` is 0) or NaN if
            `m` <= 0, `r` <= -1 or `r` is NaN. Computed as
            ``r / -expm1(-m * log1p(r))``, accurate to rounding for every
            `r` > -1 (the closed form ``r / (1 - (1 + r) ** -m)`` loses
            digits for rates near 0 and overflows to inf below 1e-16).
    """
    if np.ndim(r) == 0 and np.ndim(m) == 0:
        if not m > 0 or not r > -1:
            return np.nan
        if r == 0:
            return 1 / m
        return r / -np.expm1(-m * np.log1p(r))
    r, m = np.broadcast_arrays(
        np.asarray(r, dtype=np.float64), np.asarray(m, dtype=np.float64)
    )
    out = np.full(r.shape, np.nan)
    valid = (m > 0) & (r > -1)
    zero = valid & (r == 0)
    other = valid & (r != 0)
    out[zero] = 1 / m[zero]
    out[other] = r[other] / -np.expm1(-m[other] * np.log1p(r[other]))
    return out


def discount_factor(r: float, year: int, year_ref: int) -> float:
    """
    Compute the discount factor between a year and a reference year.

    Args:
        r (float): Discount rate.
        year (int): Year of cash flow.
        year_ref (int): Reference year.

    Returns:
        float: Discount factor.
    """
    return (1 + r) ** (-np.array(year - year_ref, dtype=np.float64))


def square_array_by_diagonals(
    shape: int, diags: dict, fill: float = 0, dtype: str | None = None
) -> np.ndarray:
    """
    Build a square array with specified diagonal values.

    Args:
        shape (int): Size of the square array.
        diags (dict): Dictionary mapping diagonal indices to their values.
        fill (float, optional): Fill value for non-diagonal elements. Defaults to 0.
        dtype (type, optional): Data type of the array. Defaults to None.

    Returns:
        np.ndarray: Square array with specified diagonal values.

    Examples:
        >>> dict_diag = {0: 5, 1: [1, 2], -2:[1, 2, 3]}
        >>> square_array_by_diagonals(shape=5, diags=dict_diag, fill=np.nan)
        array([[ 5.,  1., nan, nan, nan],
               [nan,  5.,  2., nan, nan],
               [ 1., nan,  5.,  1., nan],
               [nan,  2., nan,  5.,  2.],
               [nan, nan,  3., nan,  5.]])
    """
    res = np.zeros((shape, shape), dtype=dtype)
    res.fill(fill)
    for k, value in diags.items():
        if k >= 0:
            i = k
        else:
            i = (-k) * shape
        res[: shape - k].flat[i :: shape + 1] = value
    return res


def combine_csv_to_excel(
    repo_path: str, output_excel_path: str, sep: str = ";"
) -> None:
    """
    Combine multiple CSV files from a directory into a single Excel file.

    Args:
        repo_path (str): Path to the directory containing the CSV files.
        output_excel_path (str): Path to save the combined Excel file.
        sep (str, optional): Delimiter for CSV files. Defaults to ";".

    Returns:
        None: Saves the combined Excel file at the specified path.

    Examples:
        >>> repo = "/path/to/your/repository"
        >>> excel_path = "/path/to/output/output.xlsx"
        >>> combine_csv_to_excel(repo, excel_path)
    """
    csv_files = [
        file for file in os.listdir(repo_path) if file.endswith(".csv")
    ]

    with pd.ExcelWriter(output_excel_path) as writer:
        for csv_file in csv_files:
            df = pd.read_csv(os.path.join(repo_path, csv_file), sep=sep)
            df.to_excel(
                writer, sheet_name=os.path.splitext(csv_file)[0], index=False
            )
    return None


def split_excel_to_csv(
    input_excel_path: str, output_folder: str, sep: str = ";"
) -> None:
    """
    Split an Excel file with multiple sheets into separate CSV files.

    Args:
        input_excel_path (str): Path to the input Excel file.
        output_folder (str): Path to save the generated CSV files.
        sep (str, optional): Delimiter for CSV files. Defaults to ";".

    Returns:
        None: Saves separate CSV files in the specified folder.

    Examples:
        >>> excel_path = "/path/to/input/input.xlsx"
        >>> folder = "/path/to/output/csv_files/"
        >>> split_excel_to_csv(excel_path, folder)
    """
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    excel_file = pd.ExcelFile(input_excel_path)

    for sheet_name in excel_file.sheet_names:
        df = pd.read_excel(excel_file, sheet_name=sheet_name)
        output_csv_path = os.path.join(output_folder, f"{sheet_name}.csv")
        df.to_csv(output_csv_path, index=False, sep=sep)
    return None


def get_main_resource(model_parameters: Dataset) -> DataArray:
    """
    Extract the main resource associated with each technology.

    Args:
        model_parameters (Dataset): Model parameters dataset containing resource
            and technology information.

    Returns:
        DataArray: A DataArray containing the main resource for each technology.
    """
    p = model_parameters

    storage = xr.DataArray([], coords=dict(tech=[]))
    transport = xr.DataArray([], coords=dict(tech=[]))

    conversion = p.resource.isel(
        resource=np.equal(p.conversion_factor, 1).argmax(dim="resource")
    )
    conversion = conversion.drop_vars("resource").rename(
        conversion_tech="tech"
    )

    if "storage" in p.keys() and p.storage:
        storage = p.storage_main_resource.rename(storage_tech="tech")
    if "transport" in p.keys() and p.transport:
        is_link = p.transport_is_link.any(
            [dim for dim in p.transport_is_link.dims if "area" not in dim]
        )
        mask = is_link.sel(
            area_from=p.area_from.isel(area_from=0),
            area_to=p.area_to.sel(
                area_to=is_link.isel(area_from=0)
                .where(is_link)
                .sum("area_from")
                > 0
            ).isel(area_to=0),
        )
        transport = (
            p.isel(year_inv=0, drop=True)
            .transport_resource.sel(
                area_from=mask.area_from, area_to=mask.area_to, drop=True
            )
            .rename(transport_tech="tech")
        )

    da = xr.concat([conversion, storage, transport], dim="tech")

    return da


def squeeze_dataset(
    ds: Dataset,
    exclude_dims: list[str] | None = None,
    exclude_data_vars: list[str] | None = None,
    copy: bool = True,
) -> Dataset:
    """
    Squeeze dimensions in the dataset where all values are identical.

    Args:
        ds (Dataset): Input dataset to be squeezed.
        exclude_dims (list[str] | None, optional): Dimensions to exclude from squeezing.
            Defaults to None.
        exclude_data_vars (list[str] | None, optional): Data variables to exclude from squeezing.
            Defaults to None.
        copy (bool, optional): Whether to create a copy of the dataset. Defaults to True.

    Returns:
        Dataset: The dataset with squeezed dimensions.

    Note:
        - The function logs a warning for each squeezed dimension.
        - If `exclude_dims` or `exclude_data_vars` are not provided, the function
            will attempt to squeeze all dimensions and data variables.
    """
    if copy:
        ds = ds.copy(deep=True)
    for var_name in ds.data_vars:
        data_var = ds[var_name]
        if exclude_data_vars is None or data_var not in exclude_data_vars:
            for dim in data_var.dims:
                if exclude_dims is None or dim not in exclude_dims:
                    # Check if all values along the specified dimension are
                    # equal
                    if np.equal(data_var, data_var.isel({dim: 0})).all():
                        logging.warning(
                            msg=f"squeezing dim {dim} in data_var "
                            f"{data_var.name}"
                        )
                        ds[var_name] = data_var.isel({dim: 0})
    return ds


def get_infeasibility_constraint_name(
    constraint_label: Constraint, model: Model, model_parameters: Dataset
) -> str:
    """
    Retrieve the name of an infeasibility constraint.

    Args:
        constraint_label (Constraint): The label or ID of the constraint.
        model (Model): The Linopy model containing the constraints.
        model_parameters (Dataset): The dataset containing model parameters.

    Returns:
        str: The name of the infeasibility constraint.
    """
    if isinstance(constraint_label, str):
        constraint_label = int(constraint_label[1:])
    p = model_parameters
    m = model
    constraint_name = m.constraints.get_name_by_label(constraint_label)
    constraint = m.constraints[constraint_name]
    index = {}
    for dim in list(constraint.coord_dims):
        index[dim] = p[dim].where(
            np.equal(constraint.labels, constraint_label).any(
                dim=[d for d in list(constraint.coord_dims) if d != dim]
            ),
            drop=True,
        )
        index[dim] = index[dim].to_numpy().astype(p[dim].dtype)[0]
    print(
        f"\n{constraint_name}\n"
        + "\n".join([f"{key}: {value}" for key, value in index.items()])
    )
    return constraint.sel(index)


def write_to_excel(
    dataframes: dict[str, DataFrame],
    excel_file: str | None,
) -> None:
    """
    Write multiple DataFrames to an Excel file.

    Each DataFrame is written to a separate sheet in the specified Excel file.

    Args:
        dataframes (dict): A dictionary of pandas DataFrames to be written.
        excel_file (Path): The path to the output Excel file.

    Returns:
        None
    """
    with pd.ExcelWriter(excel_file) as writer:
        for sheet_name, df in dataframes.items():
            df.to_excel(writer, sheet_name=sheet_name, index=False)


def select_dataset_variables_from_dims(
    dataset: Dataset,
    dims: str | list[str] | set[str],
    deep_copy: bool = True,
) -> Dataset:
    """
    Select variables from a xarray Dataset that include all given dimensions.

    If dims is empty, return all variables.

    Args:
        dataset (xarray.Dataset):
            The dataset from which variables will be selected.
        dims (str | list[str] | set[str]):
            The dimensions that each selected variable must include. If a list
            is provided, it is automatically converted to a set.
        deep_copy (bool, optional):
            Whether to create a deep copy of the data array or dataset.
            Defaults to True.

    Returns:
        xarray.Dataset:
            A new dataset containing only the variables that have all the
            specified dimensions.
    """
    if isinstance(dims, list):
        dims = set(dims)
    if isinstance(dims, str):
        dims = {dims}

    vars_with_dims = [
        var_name
        for var_name in dataset.data_vars
        if dims.issubset(dataset[var_name].dims)
    ]
    res = dataset[vars_with_dims]
    if deep_copy:
        res = res.copy(deep=True)
    return res


# --- Operating conditions (weighted weather years) ---

OPERATING_CONDITION = "operating_condition"
OPERATING_CONDITION_WEIGHT = "operating_condition_weight"
NO_CONDITION_COORD_MESSAGE = (
    f"{OPERATING_CONDITION} is a dimension without a coordinate: the "
    f"conditions and their weights would be ignored. Call "
    f"assign_coords({OPERATING_CONDITION}=[...]) first."
)


def has_operating_conditions(p: Dataset) -> bool:
    """
    Whether the dataset carries the operating_condition coordinate.

    Raises:
        ValueError: If operating_condition is a dimension without a
            coordinate (the conditions and their weights would be ignored).
    """
    if OPERATING_CONDITION in p.dims and OPERATING_CONDITION not in p.coords:
        raise ValueError(NO_CONDITION_COORD_MESSAGE)
    return OPERATING_CONDITION in p.coords


def operating_condition_weight(p: Dataset) -> DataArray | None:
    """
    Weight of each operating condition, dims (year_op, operating_condition).

    None without the coordinate. A weight that does not carry the dimension
    and is nan means "no weight given": 1 for a single condition, ValueError
    for several. nan stays nan (pair absent). Labels keep their order.
    """
    if not has_operating_conditions(p):
        return None
    conditions = p[OPERATING_CONDITION]
    w = p.get(OPERATING_CONDITION_WEIGHT)
    if w is None or (OPERATING_CONDITION not in w.dims and w.isnull().all()):
        if conditions.size != 1:
            raise ValueError(
                f"{OPERATING_CONDITION_WEIGHT} is required with several "
                f"{OPERATING_CONDITION} values."
            )
        w = xr.DataArray(1.0)
    w = w.astype(float)
    if "year_op" in p.coords and "year_op" not in w.dims:
        w = w.expand_dims(year_op=p["year_op"].values)
    w, _ = xr.broadcast(w, conditions)
    dims = [d for d in ("year_op", OPERATING_CONDITION) if d in w.dims]
    return w.transpose(*dims, ...)


def condition_coords(p: Dataset) -> list[DataArray]:
    """Coordinates to append after year_op for state-of-the-world variables."""
    return [p[OPERATING_CONDITION]] if has_operating_conditions(p) else []


def condition_mask(p: Dataset, mask: DataArray | None = None):
    """`mask & isfinite(weight)`; `mask` unchanged without the coordinate."""
    if not has_operating_conditions(p):
        return mask
    present = np.isfinite(operating_condition_weight(p))
    return present if mask is None else mask & present


def expected_over_conditions(expr, p: Dataset):
    """
    Weighted sum over operating conditions, nan weights read as 0.

    Works on linopy variables/expressions and DataArrays; returns `expr`
    itself when the dataset has no coordinate or `expr` lacks the dimension.

    On a result DataArray (a solution, a summary) nan is skipped by the sum:
    an absent pair, or a variable masked in one condition, counts as 0, and an
    entry that is nan in every condition gives 0, not nan.
    """
    if not has_operating_conditions(p) or OPERATING_CONDITION not in expr.dims:
        return expr
    w = operating_condition_weight(p).fillna(0)
    return (expr * w).sum(OPERATING_CONDITION)


def annual_quantity(expr, p: Dataset, expected_flag: str):
    """Expectation over conditions when `p[expected_flag]` is true, else expr."""
    if expected_flag in p and bool(p[expected_flag]):
        return expected_over_conditions(expr, p)
    return expr


def annual_mask(p: Dataset, expected_flag: str, mask):
    """Mask of a flagged annual constraint: `mask` on the expectation, else per condition."""
    if expected_flag in p and bool(p[expected_flag]):
        return mask
    return condition_mask(p, mask)


def condition_dual_scale(p: Dataset) -> DataArray:
    """
    Weight per (year_op, condition); 1 without the coordinate.

    Divide the raw dual of an operational constraint by it to get its price
    (the dual of a row is the weight of its condition times the price). Only
    for constraints that carry `operating_condition`: the one-row-per-year
    constraints of the `_expected` flags already give the price of the year. A
    condition of weight 0 has no price: the division gives nan or inf there,
    whatever the dual. A condition absent in a year (weight nan) has no row.
    """
    w = operating_condition_weight(p)
    return xr.DataArray(1.0) if w is None else w


# --- Time blocks (multi-resolution) ---


def block_dim(L: int) -> str:
    """Name of the block dimension of ``L`` hours, e.g. ``time_block_168h``."""
    return f"time_block_{int(L)}h"


def _per_label(p: Dataset, name: str, dim: str):
    """Labels of ``dim`` and values of ``p[name]`` along it (None: absent)."""
    labels = p[dim].values if dim in p.coords else np.array([])
    da = p.get(name)
    if da is None:
        return labels, None
    if set(da.dims) - {dim}:
        raise ValueError(f"{name}: only the {dim} coordinate is allowed")
    if dim in da.dims:
        da = da.reindex({dim: labels})
    else:
        da = da.expand_dims({dim: labels})
    return labels, da.transpose(dim).values


def _length_along(p: Dataset, name: str, dim: str, module: str | None):
    """
    Block length per label of ``dim``, NaN when absent (R1 on present values).

    ``module`` is the flag that switches the lengths off (None: always read).
    """
    labels, values = _per_label(p, name, dim)
    values = (
        np.full(len(labels), np.nan)
        if values is None
        else values.astype(float)
    )
    bad = ~np.isnan(values) & ~(
        np.isfinite(values) & (values > 0) & (values == np.floor(values))
    )
    if bad.any():
        k = np.flatnonzero(bad)[0]
        raise ValueError(
            f"{name}[{labels[k]}] = {values[k]}: a block length is a positive "
            f"whole number of hours (or NaN for hourly)."
        )
    if module is not None and not (module in p and bool(p[module])):
        values = np.full(len(labels), np.nan)
    return xr.DataArray(values, dims=dim, coords={dim: labels})


def conversion_block_rule(p: Dataset) -> DataArray:
    """
    Rule turning hourly availability into a block value, per conversion tech.

    ``"min"`` or ``"mean"``; ``"nan"``, ``""``, float NaN and an absent
    parameter read as ``"min"``. Any other value raises ``ValueError`` (R8).
    """
    labels, values = _per_label(
        p, "conversion_time_block_rule", "conversion_tech"
    )
    if values is None:
        values = np.full(len(labels), "min", dtype=object)
    rule = [
        "min"
        if (isinstance(x, float) and np.isnan(x)) or x in ("", "nan")
        else x
        for x in values.astype(object)
    ]
    for tech, x in zip(labels, rule):
        if x not in ("min", "mean"):
            raise ValueError(
                f"conversion_time_block_rule[{tech}] = {x!r}: "
                "expected 'min' or 'mean'."
            )
    return xr.DataArray(
        np.array(rule, dtype=str),
        dims="conversion_tech",
        coords={"conversion_tech": labels},
    )


@dataclass(frozen=True)
class TimeBlocks:
    """Block lengths and maps of one dataset, see ``time_blocks``."""

    tech_length: dict[str, DataArray]
    resource_length: DataArray
    block_of_hour: dict[int, DataArray]
    duration: dict[int, DataArray]
    first_hour: dict[int, DataArray]
    first_step_duration: dict[int, DataArray]
    start: dict[int, DataArray]
    step: DataArray | None = None  # time_step_duration (hour), for block_mean

    @property
    def active(self) -> bool:
        """Whether any length in use is finite (else the model is hourly)."""
        arrays = [*self.tech_length.values(), self.resource_length]
        return any(bool(np.isfinite(a.values).any()) for a in arrays)

    def resources(self, L: int | None) -> list[str]:
        """Resources whose balance has length ``L`` (None: hourly)."""
        r = self.resource_length
        hit = r.isnull().values if L is None else (r == L).values
        return [str(x) for x in r["resource"].values[hit]]

    @property
    def balance_lengths(self) -> list[int]:
        """Distinct finite balance lengths, ascending."""
        v = self.resource_length.values
        return sorted({int(x) for x in v[np.isfinite(v)]})

    def techs(self, module: str, L: int | None) -> list[str]:
        """Technologies of ``module`` with length ``L`` (None: hourly)."""
        a = self.tech_length[module]
        hit = a.isnull().values if L is None else (a == L).values
        return [str(x) for x in a[f"{module}_tech"].values[hit]]


def _on(p: Dataset, flag: str) -> bool:
    return flag in p and bool(p[flag])


def _hits(hit: DataArray, dim: str, labels, other_dim=None):
    """(label of ``dim``, label of ``other_dim``) bool matrix, True where ``hit`` holds for some other index."""
    reduce = [d for d in hit.dims if d not in (dim, other_dim)]
    if reduce:
        hit = hit.any(reduce)
    for d, lab in ((dim, labels[0]), (other_dim, labels[1])):
        if d is None:
            continue
        hit = (
            hit.reindex({d: lab}, fill_value=False)
            if d in hit.dims
            else hit.expand_dims({d: lab})
        )
    return hit.transpose(*[d for d in (dim, other_dim) if d]).values


def _contributors(p: Dataset, tech_length: dict) -> dict:
    """
    Counted contributors per resource, in the order of section 4.3.

    Returns ``{resource: [(kind, name, length)]}``, ``length`` NaN for hourly.
    Factors are read on the full grid (a unit pinned to zero still counts).
    """
    res = p["resource"].values if "resource" in p.coords else np.array([])
    out = {str(r): [] for r in res}

    def add(kind, dim, hit, lengths=None):
        names = p[dim].values
        for i, j in zip(*np.nonzero(hit)):
            L = np.nan if lengths is None else lengths[i]
            out[str(res[j])].append((kind, str(names[i]), float(L)))

    def factor(*names):
        hit = None
        for n in names:
            if n in p:
                x = p[n]
                h = np.isfinite(x) & (x != 0)
                hit = h if hit is None else hit | h
        return hit

    for module, kind in (
        ("conversion", "conversion tech"),
        ("combined", "combined tech"),
    ):
        if _on(p, module) and f"{module}_factor" in p:
            dim = f"{module}_tech"
            hit = _hits(
                factor(f"{module}_factor"),
                dim,
                (p[dim].values, res),
                "resource",
            )
            add(kind, dim, hit, tech_length[module].values)
    if _on(p, "storage"):
        hit = factor(
            "storage_factor_in", "storage_factor_keep", "storage_factor_out"
        )
        if hit is not None:
            add(
                "storage tech",
                "storage_tech",
                _hits(
                    hit,
                    "storage_tech",
                    (p.storage_tech.values, res),
                    "resource",
                ),
            )
    if _on(p, "transport") and "transport_resource" in p:
        techs = p.transport_tech.values
        hit = np.zeros((len(techs), len(res)), dtype=bool)
        for j, r in enumerate(res):
            by_res = p.transport_resource == r
            if "transport_fuel_resource" in p:
                fuel = p.transport_fuel_resource == r
                if "transport_fuel_consumption" in p:
                    fuel = fuel & np.isfinite(p.transport_fuel_consumption)
                else:
                    fuel = fuel & False
                by_res = by_res | fuel
            hit[:, j] = _hits(by_res, "transport_tech", (techs, None))
        modal = transport_modal(p)
        if modal is not None:
            carried = modal.carried.transpose("transport_tech", "resource").values
            # hourly technologies only: a modal block technology (R15) keeps its 0.8.0 contributions
            hit |= carried & np.isnan(tech_length["transport"].values)[:, None]
        add(
            "transport tech",
            "transport_tech",
            hit,
            tech_length["transport"].values,
        )
    if _on(p, "process") and "process_factor" in p:
        add(
            "process tech",
            "process_tech",
            _hits(
                factor("process_factor"),
                "process_tech",
                (p.process_tech.values, res),
                "resource",
            ),
        )
    return out


def time_blocks(p: Dataset, warn: bool = True) -> TimeBlocks:
    """
    Block lengths and hour-to-block maps of the dataset ``p`` (pure function).

    Blocks are anchored at the first step: ``start = cumsum(dt) - dt`` and
    ``block = floor((start + 1e-9) / L)``; the last block may be shorter.
    Raises ``ValueError`` for R1 (length not a positive whole number), R2
    (a step crossing a block boundary), R3 (a non-positive or non-finite step),
    R4 (a technology block length that does not divide a forced balance
    length, or derived lengths that do not nest), R5 (a coarse electricity
    balance with TURPE), R8 (unknown availability rule) and R10 (every
    balance coarse). Warns (``UserWarning``) why a balance stays hourly when
    some length is in use, unless ``warn`` is False (the solution readers:
    a plot or a summary never re-emits it; refusals still raise). The result carries ``step``, the
    ``time_step_duration`` that ``block_mean`` weights by. Call it on the
    full input dataset, before ``to_sparse_units``.
    """
    conversion_block_rule(p)  # R8
    tech_length = {
        module: _length_along(
            p, f"{module}_time_block_hrs", f"{module}_tech", module
        )
        for module in ("conversion", "combined", "transport")
    }
    resource_length = _length_along(
        p, "resource_time_block_hrs", "resource", None
    )
    resource_length, why_hourly = _derive_balance_lengths(
        p, tech_length, resource_length
    )
    lengths = sorted(
        {
            int(x)
            for a in (*tech_length.values(), resource_length)
            for x in a.values[np.isfinite(a.values)]
        }
    )
    keys = (
        "block_of_hour",
        "duration",
        "first_hour",
        "first_step_duration",
        "start",
    )
    maps = {key: {} for key in keys}
    if lengths:
        if "time_step_duration" not in p:
            raise ValueError(
                "time_step_duration is required when a block length is used."
            )
        dt = p["time_step_duration"]
        hours = dt["hour"].values
        d = dt.values.astype(float)
        if not (np.isfinite(d) & (d > 0)).all():
            k = np.flatnonzero(~(np.isfinite(d) & (d > 0)))[0]
            raise ValueError(
                f"time_step_duration[hour={hours[k]}] = {d[k]}: block "
                f"lengths need positive finite time steps."
            )
        t0 = np.cumsum(d) - d
        for L in lengths:
            # R5: the R2 tolerance also anchors steps that land an ulp low
            b = np.floor((t0 + 1e-9) / L).astype("int64")
            cross = t0 + d > (b + 1) * L + 1e-9
            if cross.any():
                k = np.flatnonzero(cross)[0]
                raise ValueError(
                    f"time_step_duration: the step at hour {hours[k]} (start "
                    f"{t0[k]}, duration {d[k]}) crosses a block boundary of "
                    f"length {L} h."
                )
            dim = block_dim(L)
            nb = int(b.max()) + 1
            coord = np.arange(nb, dtype="int64")
            first = np.searchsorted(b, coord)  # b is non-decreasing
            as_block = lambda v: xr.DataArray(  # noqa: E731
                v, dims=dim, coords={dim: coord}
            )
            maps["block_of_hour"][L] = xr.DataArray(
                b, dims="hour", coords={"hour": hours}, name=dim
            )
            maps["duration"][L] = as_block(
                np.bincount(b, weights=d, minlength=nb)
            )
            maps["first_hour"][L] = as_block(hours[first])
            maps["first_step_duration"][L] = as_block(d[first])
            maps["start"][L] = as_block(t0[first])
    tb = TimeBlocks(
        tech_length,
        resource_length,
        **maps,
        step=p["time_step_duration"] if lengths else None,
    )
    if warn and tb.active and why_hourly:
        warnings.warn(
            "Time blocks give no gain on these balances: "
            + "; ".join(why_hourly)
            + ". Force a length with resource_time_block_hrs.",
            UserWarning,
            stacklevel=2,
        )
    return tb


def _derive_balance_lengths(p: Dataset, tech_length: dict, forced: DataArray):
    """
    Balance length per resource (section 4.3) with the nesting refusals.

    Returns the length array (forced lengths override the derived ones) and
    the why-hourly messages. Raises R4, R5 and R10.
    """
    if not any(
        np.isfinite(a.values).any() for a in (*tech_length.values(), forced)
    ):
        return forced, []  # T0: nothing to derive, nothing to read
    res = [str(r) for r in forced["resource"].values]
    found = _contributors(p, tech_length)
    values = forced.values.copy()
    why = []
    for i, r in enumerate(res):
        hourly = [c for c in found[r] if np.isnan(c[2])]
        block = [c for c in found[r] if not np.isnan(c[2])]
        if np.isfinite(values[i]):
            Lr = int(values[i])
            for kind, name, L in block:
                if int(L) % Lr and Lr % int(L):
                    raise ValueError(
                        f"{r}: {kind} {name} ({int(L)} h) and the forced "
                        f"balance length ({Lr} h) do not nest (neither "
                        f"divides the other)."
                    )
        elif block and hourly:
            why.append(f"{r}: hourly because of {hourly[0][0]} {hourly[0][1]}")
        elif block:
            Lr = min(int(c[2]) for c in block)
            for kind, name, L in block:
                if int(L) % Lr:
                    raise ValueError(
                        f"{r}: {kind} {name} ({int(L)} h) is not a multiple "
                        f"of the smallest block length of the balance "
                        f"({Lr} h)."
                    )
            values[i] = Lr
    out = xr.DataArray(values, dims="resource", coords={"resource": res})
    if _on(p, "turpe") and "electricity" in res:
        if np.isfinite(out.sel(resource="electricity").item()):
            raise ValueError(
                "electricity: a coarse balance (forced or derived) cannot be "
                "priced by turpe, which needs the hourly profile of imports."
            )
    if len(res) and np.isfinite(values).all():
        raise ValueError(
            "Every resource balance is coarse: keep at least one hourly "
            "resource (an idle one is enough)."
        )
    return out, why


def check_block_daily_cap(p: Dataset, tb: TimeBlocks) -> None:
    """R6: a block length must nest with the day when a daily cap is set."""
    if not tb.active or "conversion_max_daily_production" not in p:
        return
    d = (
        int(p["operation_day_duration"])
        if "operation_day_duration" in p
        else 24
    )
    cap = np.isfinite(p["conversion_max_daily_production"])
    cap = cap.any([x for x in cap.dims if x != "conversion_tech"])
    for tech in (
        tb.tech_length["conversion"]
        .dropna("conversion_tech")["conversion_tech"]
        .values
    ):
        L = int(tb.tech_length["conversion"].sel(conversion_tech=tech))
        capped = (
            bool(cap.sel(conversion_tech=tech))
            if "conversion_tech" in cap.dims
            else bool(cap)
        )
        if capped and L % d and d % L:
            raise ValueError(
                f"{tech}: block length {L} h neither divides nor is a "
                f"multiple of operation_day_duration ({d} h), with a "
                f"conversion_max_daily_production."
            )


def transport_pair_exists(p: Dataset) -> DataArray:
    """Bool ``(link, transport_tech)``: the pair carries a resource of the model."""
    grid = xr.DataArray(
        np.zeros((p.sizes["link"], p.sizes["transport_tech"])),
        coords=[p.link, p.transport_tech],
    )
    return xr.DataArray(
        np.isin(
            p.transport_resource.broadcast_like(grid)
            .transpose("link", "transport_tech")
            .values.astype(str),
            p.resource.values.astype(str),
        ),
        coords=[p.link, p.transport_tech],
    )


def transport_end_mask(p: Dataset) -> DataArray:
    """
    Bool ``(area, transport_tech)``: the area is the ``from`` or the ``to`` end of a link of the technology (the pair
    exists, ``transport_pair_exists``).

    The net generation of a transport technology is the flow at the ends of its links, so it can be non-zero only
    there: elsewhere it is not built. Computed from the positions of the ends, without an (area x link) array.
    """
    pair = transport_pair_exists(p)
    areas = p.indexes["area"]
    out = np.zeros((areas.size, p.sizes["transport_tech"]), dtype=bool)
    tech = np.broadcast_to(np.arange(p.sizes["transport_tech"]), pair.shape)
    for end in (p.transport_area_from, p.transport_area_to):
        at = areas.get_indexer(end.broadcast_like(pair).transpose("link", "transport_tech").values.ravel())
        at = at.reshape(pair.shape)
        ok = pair.values & (at >= 0)
        out[at[ok], tech[ok]] = True
    return xr.DataArray(out, coords=[p.area, p.transport_tech])


def restore_masked_zeros(da: DataArray, name: str | None = None) -> DataArray:
    """
    The cells that 0.9.2 built and fixed to 0, and that 0.9.3 does not build, read 0 again, so that the tables of a
    solution keep their rows (a solution reads NaN where no variable is built):

    - ``operation_combined[_block_{L}h]_power`` in a mode the unit does not have, where it has a power in another mode;
    - ``operation_transport[_block_{L}h]_net_generation`` at an area that no link of the technology reaches, where
      the technology has a net generation of that resource at another area.

    ``da`` is dense (densified first in the sparse engine), ``name`` its variable name (default ``da.name``). Any other
    array is returned unchanged.
    """
    name = str(da.name if name is None else name)
    if re.fullmatch(r"operation_combined(_block_\d+h)?_power", name) and "mode" in da.dims:
        return da.fillna(0.0).where(da.notnull().any("mode"))
    if re.fullmatch(r"operation_transport(_block_\d+h)?_net_generation", name) and "area" in da.dims:
        return da.fillna(0.0).where(da.notnull().any("area"))
    return da


def fold_link_terms(
    model: Model,
    p: Dataset,
    link: np.ndarray,
    rows: dict[str, np.ndarray],
    coords: xr.Coordinates,
    var: np.ndarray,
    coeff: np.ndarray,
    order: np.ndarray,
) -> LinearExpression:
    """
    Half of each term of a link on each of the two areas at the ends of the link, from the positions of the ends.

    The expression of ``0.5 * expr.where((p.area == p.transport_area_from) | (p.area == p.transport_area_to))
    .sum("link")`` without its (area x link) array, which does not fit in memory for thousands of links (5 426 links,
    146 areas and 101 decommissioning years need about 100 GB), and without its masked terms. A link whose two ends
    are one area counts once; an end that is not an area of the model takes nothing.

    Args:
        model: the model of the variables.
        p: the model parameters (``area``, ``transport_area_from``, ``transport_area_to``).
        link: the position of the link of each term (one term per variable of the sum that exists).
        rows: for each dimension of the result but ``area``, in this order, the position of each term.
        coords: the coordinates of the dimensions of ``rows``.
        var, coeff: the variable label and the coefficient of each term.
        order: within a row the terms come in increasing ``order``: the order of the masked sum it replaces, so that
            the LP file is the same.

    Returns:
        The expression on ``("area", *rows)``, with a constant of 0.
    """
    ends = xr.broadcast(p.transport_area_from, p.transport_area_to)
    dims = [d for d in ("link", "transport_tech") if d in ends[0].dims]
    if len(dims) != ends[0].ndim or (len(dims) == 2 and "transport_tech" not in rows):
        raise ValueError(f"link ends on {ends[0].dims}: the terms must give each end its transport_tech")
    areas = p.indexes["area"]
    at = tuple(link if d == "link" else rows[d] for d in dims)
    start, end = (
        areas.get_indexer(e.transpose(*dims).values.ravel()).reshape([e.sizes[d] for d in dims])[at] for e in ends
    )
    to_end = (end >= 0) & (end != start)  # a link from an area to itself counts once
    term = np.concatenate([np.flatnonzero(start >= 0), np.flatnonzero(to_end)])
    shape = (len(areas), *(coords[d].size for d in rows))
    row = np.ravel_multi_index((np.concatenate([start[start >= 0], end[to_end]]), *(rows[d][term] for d in rows)), shape)
    sort = np.lexsort((order[term], row))
    row, term = row[sort], term[sort]
    count = np.bincount(row, minlength=int(np.prod(shape)))
    slot = np.arange(row.size) - (np.cumsum(count) - count)[row]
    vars_ = np.full((int(np.prod(shape)), max(int(count.max(initial=0)), 1)), -1, dtype=np.int64)
    coeffs = np.full(vars_.shape, np.nan)
    vars_[row, slot] = var[term]
    coeffs[row, slot] = 0.5 * coeff[term]
    names = ["area", *rows]
    data = xr.Dataset(
        {
            "vars": ([*names, "_term"], vars_.reshape(*shape, -1)),
            "coeffs": ([*names, "_term"], coeffs.reshape(*shape, -1)),
            "const": (names, np.zeros(shape)),
        }
    )
    return LinearExpression(data.assign_coords(coords).assign_coords(area=areas), model)


def fold_link_expression(expr: LinearExpression, p: Dataset) -> LinearExpression:
    """
    ``0.5 * expr.where((p.area == p.transport_area_from) | (p.area == p.transport_area_to)).sum("link")``, by
    ``fold_link_terms``. When the ends depend on ``transport_tech`` and ``expr`` does not, the result has one row per
    ``transport_tech``, as the masked sum gives.
    """
    if np.nan_to_num(expr.const.values).any():
        raise ValueError("fold_link_expression: the expression has a constant")
    rows = [d for d in expr.vars.dims if d not in ("link", "_term")]
    vars_ = expr.vars.transpose("link", *rows, "_term").values
    found = np.nonzero(vars_ != -1)
    link, term = found[0], found[-1]
    var, coeff = vars_[found], expr.coeffs.transpose("link", *rows, "_term").values[found]
    order = term * vars_.shape[0] + link  # the order of .sum("link"): the term of expr first, then the link
    positions = dict(zip(rows, found[1:-1]))
    coords = expr.data.drop_dims(["link", "_term"]).coords
    if "transport_tech" in xr.broadcast(p.transport_area_from, p.transport_area_to)[0].dims and not (
        "transport_tech" in positions
    ):
        n = p.sizes["transport_tech"]
        tech = np.tile(np.arange(n), var.size)
        link, var, coeff, order = (np.repeat(a, n) for a in (link, var, coeff, order))
        positions = {d: np.repeat(i, n) for d, i in positions.items()} | {"transport_tech": tech}
        coords = coords.assign(transport_tech=p.indexes["transport_tech"])
    return fold_link_terms(expr.model, p, link, positions, coords, var, coeff, order)


def link_annuity_terms(model: Model, p: Dataset, capacity, paid_and_annuity) -> LinearExpression:
    """
    The annuities of ``planning_transport_power_capacity`` on the two areas at the ends of each link.

    ``paid_and_annuity(at)`` returns, for each term of the capacity that exists (link, transport_tech, year_dec,
    year_inv), whether it is paid in each ``year_op`` and its annuity, as arrays (term, year_op); ``at(da)`` gives
    ``da`` (on any of these dimensions and ``year_op``) at each term. Half of each annuity goes to each end of the link
    (``fold_link_terms``), with the terms in the order of ``.sum("year_dec")`` then ``.sum(["link", "year_inv"])``.
    The rows are ``(area, transport_tech, year_op)``.
    """
    dims = ("link", "transport_tech", "year_dec", "year_inv")
    labels = capacity.labels.transpose(*dims).values
    point = dict(zip(dims, np.nonzero(labels >= 0)))
    shape = (point["link"].size, p.sizes["year_op"])

    def at(da: DataArray) -> np.ndarray:
        da = da.isel({d: xr.DataArray(i, dims="_t") for d, i in point.items() if d in da.dims})
        da = da.expand_dims([d for d in ("_t", "year_op") if d not in da.dims])
        return np.broadcast_to(da.transpose("_t", "year_op").values, shape)

    paid, annuity = paid_and_annuity(at)
    t, op = np.nonzero(paid)
    link, tech, dec, inv = (point[d][t] for d in dims)
    return fold_link_terms(
        model,
        p,
        link,
        {"transport_tech": tech, "year_op": op},
        xr.Dataset(coords={"transport_tech": p.transport_tech, "year_op": p.year_op}).coords,
        labels[link, tech, dec, inv],
        annuity[t, op],
        np.ravel_multi_index((dec, link, inv), (labels.shape[2], labels.shape[0], labels.shape[3])),
    )


def check_block_transport(p: Dataset, tb: TimeBlocks) -> None:
    """R11, R12: a block transport technology takes no delay and no linepack."""
    if not tb.active or "transport_resource" not in p:
        return
    length = tb.tech_length["transport"]
    if not length.notnull().any():
        return
    exists = transport_pair_exists(p)
    grid = xr.zeros_like(exists, dtype="float64")

    def on_grid(da):
        return da.broadcast_like(grid).transpose("link", "transport_tech")

    delay = (
        on_grid(p.transport_delay.fillna(0)) if "transport_delay" in p else grid
    )
    linepack = grid.astype(bool)
    if "transport_linepack_capacity" in p:
        lp = np.isfinite(p.transport_linepack_capacity)
        lp = lp.any([d for d in lp.dims if d not in ("link", "transport_tech")])
        linepack = on_grid(lp)
    techs = list(p.transport_tech.values)
    links = p.link.values
    for refused in ("delay", "linepack"):
        bad = exists & ((delay != 0) if refused == "delay" else linepack)
        for i, tech in enumerate(techs):
            L = length.values[i]
            if np.isnan(L) or not bad.values[:, i].any():
                continue
            j = int(np.flatnonzero(bad.values[:, i])[0])
            what = (
                f"transport_delay = {float(delay.values[j, i])} h"
                if refused == "delay"
                else "transport_linepack_capacity is finite"
            )
            raise ValueError(
                f"{tech}: {what} on link {links[j]}: a block transport "
                f"technology ({int(L)} h) takes no {refused}."
            )


# --- Transport technologies with modes ---

TRANSPORT_MODE = "transport_mode"
NO_MODE_COORD_MESSAGE = "transport_mode is a dimension without a coordinate: call assign_coords(transport_mode=[...]) first."
_MODE_DIMS = ("transport_tech", TRANSPORT_MODE, "resource")


def has_transport_modes(p: Dataset) -> bool:
    """
    Whether the dataset carries the transport_mode coordinate.

    Raises:
        ValueError: If transport_mode is a dimension without a coordinate
            (R18: the modes would be read as 0, 1, 2).
    """
    if TRANSPORT_MODE in p.dims and TRANSPORT_MODE not in p.coords:
        raise ValueError(NO_MODE_COORD_MESSAGE)
    return TRANSPORT_MODE in p.coords


class TransportModes(NamedTuple):
    """The modes of the transport technologies, see ``transport_modal``."""

    factor: DataArray  # float64 (transport_tech, transport_mode, resource), dataset order, NaN as 0
    defined: DataArray  # bool (transport_tech, transport_mode): some factor > 0
    carried: DataArray  # bool (transport_tech, resource): some mode has a factor > 0
    modal: DataArray  # bool (transport_tech): some mode is defined
    techs: pd.Index  # the modal technologies, model order
    modes: pd.Index  # the whole coordinate, in the order of the dataset


def _mode_factor(p: Dataset) -> DataArray:
    """``transport_mode_factor`` on ``_MODE_DIMS`` by label (a missing dimension is broadcast), NaN kept."""
    da = p["transport_mode_factor"]
    if set(da.dims) - set(_MODE_DIMS):
        raise ValueError(
            "transport_mode_factor: only the transport_tech, transport_mode and resource coordinates are allowed"
        )
    for dim in _MODE_DIMS:
        da = da.reindex({dim: p[dim].values}) if dim in da.dims else da.expand_dims({dim: p[dim].values})
    return da.transpose(*_MODE_DIMS).astype("float64")


def transport_modal(p: Dataset) -> TransportModes | None:
    """
    The modes of the transport technologies of ``p`` (pure function), or None when no technology is modal.

    None unless ``transport`` is on, the coordinate ``transport_mode`` is present, ``transport_mode_factor`` is in
    ``p`` and some technology is modal. A mode is defined for a technology when one of its factors is > 0 (NaN reads
    as 0); a technology is modal when it has a defined mode. ``p`` may be a group (a subset of technologies): the
    factor is read by label.

    Raises:
        ValueError: R18 (see ``has_transport_modes``), or a factor with another dimension than transport_tech,
            transport_mode and resource.
    """
    if not (_on(p, "transport") and has_transport_modes(p) and "transport_mode_factor" in p):
        return None
    factor = _mode_factor(p).fillna(0.0)
    positive = factor > 0
    defined, carried = positive.any("resource"), positive.any(TRANSPORT_MODE)
    modal = defined.any(TRANSPORT_MODE)
    if not modal.any():
        return None
    return TransportModes(
        factor,
        defined,
        carried,
        modal,
        pd.Index(p.transport_tech.values[modal.values], name="transport_tech"),
        pd.Index(p[TRANSPORT_MODE].values, name=TRANSPORT_MODE),
    )


def check_transport_single_resource(p: Dataset) -> None:
    """A transport technology carries a single resource on all its links (the same test in both engines)."""
    if not _on(p, "transport") or "transport_resource" not in p:
        return
    link_tech = xr.DataArray(
        np.zeros((p.sizes["link"], p.sizes["transport_tech"])),
        coords=[p.link, p.transport_tech],
    )
    resource_match = np.equal(p.transport_resource.broadcast_like(link_tech), p.resource)
    carries = resource_match.any([d for d in resource_match.dims if d not in ("transport_tech", "resource")])
    if (carries.sum("resource") > 1).any():
        raise ValueError("a transport tech must carry a single resource on all its links")


def _first_bad(bad) -> tuple[int, int] | None:
    """(technology, link) of the first True of ``bad`` (link, technology): first technology, then its first link."""
    techs = np.flatnonzero(bad.any(axis=0))
    return (int(techs[0]), int(np.flatnonzero(bad[:, techs[0]])[0])) if techs.size else None


def check_transport_modes(p: Dataset, tb: TimeBlocks) -> None:
    """
    R18, R16, R17, R15, R13, R14 (refusals) and W1 (a warning) of the transport technologies with modes.

    Nothing without ``transport``, ``transport_resource`` or the coordinate ``transport_mode``. A technology is
    modal after R16 (NaN reads as 0); R17, R13 and R14 look at the existing pairs only.
    """
    if not _on(p, "transport") or "transport_resource" not in p:
        return
    if not has_transport_modes(p) or "transport_mode_factor" not in p:  # R18 raised by has_transport_modes
        return
    f = _mode_factor(p)
    negative_or_infinite = (f < 0) | np.isinf(f)
    if negative_or_infinite.any():
        i, j, k = np.argwhere(negative_or_infinite.values)[0]
        raise ValueError(
            f"{p.transport_tech.values[i]}: transport_mode_factor[{p[TRANSPORT_MODE].values[j]}, "
            f"{p.resource.values[k]}] = {float(f.values[i, j, k])}: a factor is finite and >= 0 (NaN reads as 0)."
        )
    modal = transport_modal(p)
    if modal is None:
        return
    techs, links = p.transport_tech.values, p.link.values
    is_modal = modal.modal.values
    exists = transport_pair_exists(p)
    grid = xr.zeros_like(exists, dtype="float64")
    # R17: the resource of an existing pair has a positive factor in some mode
    resource = p.transport_resource.broadcast_like(grid).transpose("link", "transport_tech").values.astype(str)
    position = pd.Index(p.resource.values.astype(str)).get_indexer(resource.ravel()).reshape(resource.shape)
    has_factor = modal.carried.values[np.arange(len(techs))[None, :], position.clip(0)]
    bad = exists.values & is_modal[None, :] & ~has_factor
    if (first := _first_bad(bad)) is not None:
        i, j = first
        raise ValueError(
            f"{techs[i]}: transport_resource {resource[j, i]} on link {links[j]} has no positive "
            f"transport_mode_factor in any mode."
        )
    # R15: a block length
    length = tb.tech_length["transport"].values
    if (is_modal & np.isfinite(length)).any():
        i = int(np.flatnonzero(is_modal & np.isfinite(length))[0])
        raise ValueError(
            f"{techs[i]}: transport_time_block_hrs = {int(length[i])} h: a transport technology with modes "
            f"cannot be a block technology."
        )
    # R13, R14: no delay and no linepack on an existing pair
    delay = (
        p.transport_delay.fillna(0).broadcast_like(grid).transpose("link", "transport_tech").values
        if "transport_delay" in p
        else np.zeros(exists.shape)
    )
    bad = exists.values & is_modal[None, :] & (delay != 0)
    if (first := _first_bad(bad)) is not None:
        i, j = first
        raise ValueError(
            f"{techs[i]}: transport_delay = {float(delay[j, i])} h on link {links[j]}: a transport technology "
            f"with modes takes no delay."
        )
    finite = np.zeros(exists.shape, dtype=bool)
    if "transport_linepack_capacity" in p:
        finite = np.isfinite(p.transport_linepack_capacity)
        finite = finite.any([d for d in finite.dims if d not in ("link", "transport_tech")])
        finite = finite.broadcast_like(grid).transpose("link", "transport_tech").values
    bad = exists.values & is_modal[None, :] & finite
    if (first := _first_bad(bad)) is not None:
        i, j = first
        raise ValueError(
            f"{techs[i]}: transport_linepack_capacity is finite on link {links[j]}: a transport technology "
            f"with modes takes no linepack."
        )
    # W1: a defined mode whose factors do not sum to 1
    total = modal.factor.sum("resource").values
    off = modal.defined.values & (np.abs(total - 1) > 1e-9)
    if off.any():
        listed = "; ".join(
            f"{techs[i]} {modal.modes[j]}: {total[i, j]:g}" for i, j in np.argwhere(off)
        )
        warnings.warn(
            f"Transport modes whose factors do not sum to 1: {listed}. A flow of 1 MWh in such a mode carries "
            f"that many MWh of resources.",
            UserWarning,
        )


def check_block_flexdem(p: Dataset, tb: TimeBlocks) -> None:
    """R9: flexdem windows and offset must be unions of the balance blocks."""
    if not (tb.active and _on(p, "flexdem") and "flexdem_demand" in p):
        return
    fd = p["flexdem_demand"] != 0
    hrs = (
        p["flexdem_conservation_hrs"]
        if "flexdem_conservation_hrs" in p
        else None
    )
    offset = (
        float(p["flexdem_window_offset_hrs"])
        if "flexdem_window_offset_hrs" in p
        else 0.0
    )
    offset = 0.0 if np.isnan(offset) else offset  # NaN reads as 0 (flexdem.py)
    for r in tb.resource_length["resource"].values:
        L = tb.resource_length.sel(resource=r).item()
        if not np.isfinite(L):
            continue
        L = int(L)
        sel = lambda x: x.sel(resource=r) if "resource" in x.dims else x  # noqa: E731
        if not bool(sel(fd).any()):
            continue
        if hrs is not None:
            for w in np.unique(sel(hrs).values):
                if w > 0 and np.isfinite(w) and w % L:
                    raise ValueError(
                        f"{r}: flexdem_conservation_hrs = {w} is not a "
                        f"multiple of the balance block length {L} h."
                    )
        if offset % L:
            raise ValueError(
                f"{r}: flexdem_window_offset_hrs = {offset} is not a "
                f"multiple of the balance block length {L} h."
            )


def block_mean(x: DataArray, tb: TimeBlocks, L: int) -> DataArray:
    """Duration-weighted mean of ``x`` over the blocks of ``L`` hours (section 4.2)."""
    if "hour" not in x.dims:
        return x
    group = tb.block_of_hour[L]
    check_group(group, None)
    check_axis(x, "hour", group.indexes["hour"])
    total = (tb.step * x).groupby(group).sum(skipna=False)
    return total / tb.duration[L]


def conversion_block_availability(
    p: Dataset, tb: TimeBlocks, L: int, techs: list[str]
) -> DataArray:
    """
    Block availability of the conversion ``techs`` of length ``L`` (section 6.1).

    ``Ã`` (NaN read as 1, before any aggregation) then, per technology, its
    rule: ``min`` over each block or the Δ-weighted mean (``block_mean``).
    Computed on the input grid with a 1-D group, on ``[(area,)
    conversion_tech(techs), time_block_{L}h, year_op, *cond]``. Without
    ``hour`` the availability is constant in time and comes back as ``Ã``
    itself; an absent parameter reads as 1. Call it on the full ``p``.
    """
    if "conversion_availability" not in p:
        return xr.DataArray(1.0)
    a = p["conversion_availability"]
    if "conversion_tech" in a.dims:
        a = a.sel(conversion_tech=techs)
    a = xr.where(np.isfinite(a), a, 1.0)
    if "hour" not in a.dims:
        return a
    group = tb.block_of_hour[L]
    check_group(group, None)
    check_axis(a, "hour", group.indexes["hour"])
    rule = conversion_block_rule(p).sel(conversion_tech=techs)
    kinds = set(rule.values.tolist())
    smallest = a.groupby(group).min() if "min" in kinds else None
    mean = block_mean(a, tb, L) if "mean" in kinds else None
    if len(kinds) == 1:
        return smallest if smallest is not None else mean
    return xr.where(rule == "mean", mean, smallest)


def transport_block_availability(
    p: Dataset, tb: TimeBlocks, L: int, techs: list[str]
) -> DataArray:
    """
    Block availability of the transport ``techs`` of length ``L`` (section 5).

    ``Ã`` (NaN read as 1, before the aggregation) then the ``min`` over each
    block, each operating condition aggregated alone: on ``[link,
    transport_tech(techs), time_block_{L}h, operating_condition, year_op]``.
    Without ``hour`` the availability is constant in time and comes back as
    ``Ã`` itself; an absent parameter reads as 1. Call it on the full ``p``.
    """
    return _block_min_availability(p, "transport", tb, L, techs)


def combined_block_availability(
    p: Dataset, tb: TimeBlocks, L: int, techs: list[str]
) -> DataArray:
    """
    Block availability of the combined ``techs`` of length ``L``, as for transport.

    ``Ã`` (NaN read as 1, before the aggregation) then the ``min`` over each block (a combined technology has no rule
    parameter): on ``[area, combined_tech(techs), time_block_{L}h, operating_condition, year_op]``. Without ``hour``
    the availability is constant in time and comes back as ``Ã`` itself; an absent parameter reads as 1. Call it on
    the full ``p``.
    """
    return _block_min_availability(p, "combined", tb, L, techs)


def _block_min_availability(p: Dataset, module: str, tb: TimeBlocks, L: int, techs: list[str]) -> DataArray:
    """``{module}_availability`` of ``techs``, NaN read as 1, at its minimum over each block of ``L`` hours."""
    if f"{module}_availability" not in p:
        return xr.DataArray(1.0)
    a = p[f"{module}_availability"]
    if f"{module}_tech" in a.dims:
        a = a.sel({f"{module}_tech": techs})
    a = xr.where(np.isfinite(a), a, 1.0)
    if "hour" not in a.dims:
        return a
    group = tb.block_of_hour[L]
    check_group(group, None)
    check_axis(a, "hour", group.indexes["hour"])
    return a.groupby(group).min()


def day_of_blocks(tb: TimeBlocks, L: int, d: int) -> DataArray:
    """
    Day of each block of ``L`` hours when it lies inside a day (section 8.5).

    ``floor(start / d)`` of the block's first step, named ``day``, 1-D over
    ``time_block_{L}h`` in block order (a groupby array, C4).
    """
    start = tb.start[L]
    return np.floor((start + 1e-9) / d).astype("int64").rename("day")


def longest_day_in_blocks(tb: TimeBlocks, L: int, d: int) -> DataArray:
    """
    Duration of the longest day inside each block of ``L`` hours (section 8.5).

    A day is the steps whose start lies in it, as in the hourly daily cap. Each
    block holds whole days; the last day of the horizon may be shorter.
    """
    step = tb.step.values.astype(float)
    day = np.floor((np.cumsum(step) - step + 1e-9) / d).astype("int64")
    per_day = pd.Series(step).groupby(
        [tb.block_of_hour[L].values, day]
    ).sum()
    longest = per_day.groupby(level=0).max()
    dim = block_dim(L)
    if not longest.index.equals(tb.duration[L].indexes[dim]):
        raise AssertionError(f"the days of the blocks do not follow {dim}")
    return xr.DataArray(longest.values, dims=dim, coords={dim: longest.index.values})


def check_group(group: DataArray, T_L: str | None) -> None:
    """H3: a groupby array is 1-D over ``hour`` or the block dimension."""
    if not (group.ndim == 1 and group.dims in {("hour",), (T_L,)}):
        raise AssertionError(group.dims)


def check_axis(expr, dim: str, ref: pd.Index) -> None:
    """M1: linopy's groupby and ``isel`` act by position, so the axis must be the map's."""
    if not expr.indexes[dim].equals(ref):
        raise AssertionError(f"{dim} of the expression is not the time map's axis")


def change_resolution(expr, tb: TimeBlocks, src: int | None, dst: int | None):
    """
    Energy-per-step expression from resolution ``src`` to ``dst`` (section 7.1).

    ``None`` is hourly, ``L`` the blocks of ``L`` hours. Same resolution:
    ``expr`` itself. Hourly to blocks and finer to coarser blocks sum; blocks
    to hourly and coarser to finer blocks broadcast the duration share.
    """
    if src == dst:
        out = expr
    elif src is None:
        group = tb.block_of_hour[dst]
        check_group(group, None)
        check_axis(expr, "hour", group.indexes["hour"])
        out = expr.groupby(group).sum()
    elif dst is not None and dst > src:  # coarser row: sum its blocks
        group = (
            tb.block_of_hour[dst]
            .sel(hour=tb.first_hour[src])
            .drop_vars("hour")
        )
        check_group(group, block_dim(src))
        check_axis(expr, block_dim(src), tb.duration[src].indexes[block_dim(src)])
        out = expr.groupby(group).sum()
    else:  # hourly or finer row: broadcast the share of the source block
        t_src = block_dim(src)
        if dst is None:
            idx, row_duration = tb.block_of_hour[src], tb.step
        else:
            idx = (
                tb.block_of_hour[src]
                .sel(hour=tb.first_hour[dst])
                .drop_vars("hour")
            )
            row_duration = tb.duration[dst]
        check_group(idx, "hour" if dst is None else block_dim(dst))
        check_axis(expr, t_src, tb.duration[src].indexes[t_src])
        w = (
            row_duration
            / tb.duration[src].isel({t_src: idx}).drop_vars(t_src)
        )
        out = expr.isel({t_src: idx}).drop_vars(t_src) * w
    levels = {
        n
        for i in out.indexes.values()
        if isinstance(i, pd.MultiIndex)
        for n in i.names
    }
    if not set(out.coords) <= set(out.dims) | levels:
        raise AssertionError(set(out.coords))
    return out


def add_to_balances(adequacy, expr, tb: TimeBlocks, src: int | None = None) -> None:
    """
    Add ``expr`` to the adequacy constraint of every resource it holds.

    Each resource goes to the balance of its length (hourly: ``adequacy``),
    converted from ``src`` by ``change_resolution`` and joined by label.
    Without blocks it is today's ``adequacy.lhs += expr``.
    """
    if not tb.active:
        adequacy.lhs += expr
        return
    routed = []
    for dst in [None, *tb.balance_lengths]:
        res = [r for r in tb.resources(dst) if r in expr.indexes["resource"]]
        if not res:
            continue
        routed += res
        sub = expr.sel(resource=res)
        if src != dst:
            # I1: a slice with no live term and no constant adds nothing but dead terms
            # (a bare variable has labels and no constant)
            labels = sub.vars if hasattr(sub, "vars") else sub.labels
            live = (labels != -1).any([d for d in labels.dims if d != "resource"])
            if hasattr(sub, "const"):
                live = live | (sub.const != 0).any(
                    [d for d in sub.const.dims if d != "resource"]
                )
            if not live.any():
                continue
            sub = sub.sel(resource=live.indexes["resource"][live.values])
        part = change_resolution(sub, tb, src, dst)
        con = (
            adequacy
            if dst is None
            else adequacy.model.constraints[
                f"operation_adequacy_block_{dst}h_constraint"
            ]
        )
        for d in set(part.dims) & set(con.lhs.dims) - {"_term"}:
            # a left join would drop extra labels silently
            if not part.indexes[d].isin(con.lhs.indexes[d]).all():
                raise AssertionError((con.name, d))
        con.lhs = con.lhs.add(part, join="left")  # by label, never position
    if sorted(routed) != sorted(expr.indexes["resource"]):
        raise AssertionError("resource not routed exactly once")


# The modules that have block objects: ``block_prefix`` and the H5 name rule read this one tuple
BLOCK_MODULES = (
    "adequacy",
    "load_shedding",
    "spillage",
    "conversion",
    "combined",
    "transport",
    "flexdem",
    "net_import",
    "carbon",
)
# ``operation_<module>_block_{L}h_`` at the start of a name: a mode label inside an hourly name cannot match
_BLOCK_NAME = re.compile(
    rf"operation_(?:{'|'.join(BLOCK_MODULES)})_block_\d+h_"
)


def expand_to_hours(da: DataArray, tb: TimeBlocks, kind: str) -> DataArray:
    """
    A solved array on ``time_block_{L}h`` on the hours (section 11.3).

    ``kind`` ``"energy"`` (net generation, shed or spilled energy): each block's value is shared among its steps
    in proportion to their duration, so that the energy of a block is kept; ``"intensive"`` (power, dual): the
    block's value is repeated. The single ``time_block_*`` dimension of ``da`` gives the length.
    """
    if kind not in ("energy", "intensive"):
        raise ValueError(f"kind must be 'energy' or 'intensive', not {kind!r}")
    (dim,) = [d for d in da.dims if str(d).startswith("time_block_")]
    L = int(dim.removeprefix("time_block_").removesuffix("h"))
    if L not in tb.block_of_hour:
        raise ValueError(f"{dim}: no block of {L} h in these time blocks")
    if not da.indexes[dim].equals(tb.duration[L].indexes[dim]):
        raise ValueError(f"{dim}: the blocks of the array are not those of the time blocks")
    b = tb.block_of_hour[L]
    out = da.isel({dim: b.values}).rename({dim: "hour"}).assign_coords(hour=b["hour"].values)
    if kind == "energy":
        share = xr.DataArray(
            tb.step.values / tb.duration[L].values[b.values], dims="hour", coords={"hour": b["hour"].values}
        )
        out = out * share
    return out


def check_block_dims(m) -> None:
    """
    H5: no term carries a dimension its row lacks, no object mixes resolutions.

    Raises ``RuntimeError`` naming the object when a constraint's ``vars``
    dims are not within its labels' dims plus ``_term``, or when a variable
    or a constraint (labels or vars) carries ``hour`` together with a
    ``time_block_*`` dimension, or two different ``time_block_*`` dimensions,
    or when an object named ``..._block_{L}h_...`` carries ``hour``.
    Reads dimension names only.
    """
    for kind, items in (("variable", m.variables), ("constraint", m.constraints)):
        for name in items:
            obj = items[name]
            dims = [set(obj.labels.dims)]
            if kind == "constraint":
                extra = set(obj.vars.dims) - set(obj.labels.dims) - {"_term"}
                if extra:
                    raise RuntimeError(
                        f"{kind} {name}: terms carry {sorted(extra)}, "
                        f"which its rows lack (H5)."
                    )
                dims.append(set(obj.vars.dims))
            for d in dims:
                blocks = {x for x in d if x.startswith("time_block_")}
                if blocks and ("hour" in d or len(blocks) > 1):
                    raise RuntimeError(
                        f"{kind} {name}: dimensions {sorted(d)} mix "
                        f"resolutions (H5)."
                    )
                if "hour" in d and _BLOCK_NAME.match(name):
                    # a block row built with a per-step parameter keeps the hour
                    # dimension of that parameter (and no block one)
                    raise RuntimeError(
                        f"{kind} {name}: a block object carries the hour "
                        f"dimension (H5)."
                    )


def check_group_coord(
    obj, ref: pd.Index, dim: str, subset: bool = False, ordered: bool = True
) -> None:
    """
    H1/H2 guard: ``obj`` (a variable or a constraint) carries the group's own
    coordinate along ``dim``, order included.

    Raises ``RuntimeError`` otherwise: a partner restricted in another order
    or a forgotten restriction would be paired by position, or grow the group.
    ``subset=True`` tests inclusion in ``ref`` (any order); ``ordered=False``
    tests the same set of labels (any order). Both default to today's test.
    """
    got = obj.indexes[dim]
    if subset:
        ok = bool(got.isin(ref).all())
    elif ordered:
        ok = got.equals(ref)
    else:
        ok = len(got) == len(ref) and bool(got.isin(ref).all()) and bool(ref.isin(got).all())
    if not ok:
        raise RuntimeError(
            f"{getattr(obj, 'name', obj)}: {dim} is not the group's "
            f"coordinate (H1/H2): {list(got)} != {list(ref)}."
        )


def select_resources(p: Dataset, names, resources) -> Dataset:
    """
    ``p`` restricted to ``resources``, on the ``names`` read only (C5).

    A dataset-level ``sel``: the masks and parameters of a group share the
    subset coordinate and no other resource-indexed parameter is copied
    (section 8.2). Only for a dataset with a coarse resource: without one the
    group is ``p`` itself.
    """
    q = p[[n for n in names if n in p]]
    dims = ("area", "hour", "resource", "year_op", OPERATING_CONDITION)
    q = q.assign_coords({d: p[d] for d in dims if d in p.coords})
    return q.sel(resource=resources)


def block_prefix(module: str, L: int | None) -> str:
    """Row and variable name prefix of a group: today's for hourly, else the block one."""
    if module not in BLOCK_MODULES:
        raise ValueError(f"{module}: not in BLOCK_MODULES (the H5 name rule would miss it)")
    return f"operation_{module}_" if L is None else f"operation_{module}_block_{L}h_"


def check_partition(
    parts: dict[int | None, pd.Index], full: pd.Index
) -> dict[int | None, pd.Index]:
    """
    The groups partition the full index (C11): disjoint, union equal to it.

    Raises ``AssertionError`` otherwise (H10). Returns the non-empty parts,
    in order, so that an empty group is never built.
    """
    live = {key: part for key, part in parts.items() if len(part)}
    members = [x for part in live.values() for x in part]
    if len(members) != len(set(members)):
        raise AssertionError("groups overlap")
    if set(members) != set(full):
        raise AssertionError("groups do not cover the full index")
    return live
