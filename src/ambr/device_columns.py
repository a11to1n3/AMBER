"""Device-resident column views and GPU scatter kernels."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from .execution import (
    active_execution,
    is_gpu_active,
    reconcile_host_frame,
    sync_all_device_columns,
    sync_device_column_to_frame,
)
from .gpu import scatter_add, scatter_max, to_host

if TYPE_CHECKING:
    from .model import Model


def _unwrap_operand(arr: Any, other: Any) -> Any:
    """Unwrap ``DeviceColumn`` / Polars / NumPy operands to match ``arr``'s backend."""
    if isinstance(other, DeviceColumn):
        return other._array()
    mod = getattr(type(arr), "__module__", "").split(".")[0]
    if hasattr(other, "to_numpy") and not hasattr(other, "__cuda_array_interface__"):
        other = other.to_numpy()
    if mod == "cupy" and isinstance(other, np.ndarray):
        import cupy as cp

        return cp.asarray(other)
    return other


class DeviceColumn:
    """Stand-in for a Polars column backed by a device-resident array."""

    def __init__(self, model: "Model", name: str):
        self._model = model
        self._name = name

    def _array(self):
        ex = active_execution(self._model)
        if ex is not None and ex.exposed_frame is not None:
            reconcile_host_frame(self._model, ex)
        if ex is None or self._name not in ex.device_columns:
            raise KeyError(self._name)
        self._model._contract_record_borrow(self._name)
        return ex.device_columns[self._name]

    @property
    def array(self):
        """Zero-copy access to the backing NumPy or CuPy column."""
        array = self._array()
        # ``agents.array(...)`` is a mutable zero-copy borrow.  Marking the
        # column dirty on borrow is conservative but preserves correctness for
        # callers that mutate the returned CuPy array in place, which cannot be
        # observed by the assignment/scatter hooks below.
        ex = active_execution(self._model)
        if ex is not None and ex.config.device == "gpu":
            if self._name in ex.agent_writes:
                sync_device_column_to_frame(self._model, self._name)
            ex.borrowed_columns.add(self._name)
            ex.dirty_columns.add(self._name)
        self._model._contract_record_mutable_borrow(self._name)
        return array

    def to_numpy(self) -> np.ndarray:
        """Explicit host export (PCIe round-trip on GPU)."""
        return to_host(self._array())

    def to_list(self) -> list:
        """Export column values to a Python list (host round-trip on GPU)."""
        return self.to_numpy().tolist()

    def sum(self) -> Any:
        arr = self._array()
        if arr.size == 0:
            return 0
        return to_host(arr.sum()).item()

    def mean(self) -> Any:
        arr = self._array()
        if arr.size == 0:
            return None
        return to_host(arr.mean()).item()

    def min(self) -> Any:
        arr = self._array()
        if arr.size == 0:
            return None
        return to_host(arr.min()).item()

    def max(self) -> Any:
        arr = self._array()
        if arr.size == 0:
            return None
        return to_host(arr.max()).item()

    def std(self, ddof: int = 1) -> Any:
        arr = self._array()
        if arr.size <= ddof:
            return None
        return float(to_host(arr.std(ddof=ddof)).item())

    def __len__(self) -> int:
        return int(self._array().size)

    def _binop(self, op, other, *, reverse: bool = False):
        arr = self._array()
        rhs = _unwrap_operand(arr, other)
        return op(rhs, arr) if reverse else op(arr, rhs)

    def _compare(self, op, other):
        return self._binop(op, other)

    def __gt__(self, other):
        return self._compare(lambda a, b: a > b, other)

    def __ge__(self, other):
        return self._compare(lambda a, b: a >= b, other)

    def __lt__(self, other):
        return self._compare(lambda a, b: a < b, other)

    def __le__(self, other):
        return self._compare(lambda a, b: a <= b, other)

    def __eq__(self, other):
        return self._compare(lambda a, b: a == b, other)

    def __ne__(self, other):
        return self._compare(lambda a, b: a != b, other)

    def __add__(self, other):
        return self._binop(lambda a, b: a + b, other)

    def __radd__(self, other):
        return self._binop(lambda a, b: a + b, other, reverse=True)

    def __sub__(self, other):
        return self._binop(lambda a, b: a - b, other)

    def __rsub__(self, other):
        return self._binop(lambda a, b: a - b, other, reverse=True)

    def __mul__(self, other):
        return self._binop(lambda a, b: a * b, other)

    def __rmul__(self, other):
        return self._binop(lambda a, b: a * b, other, reverse=True)

    def __truediv__(self, other):
        return self._binop(lambda a, b: a / b, other)

    def __rtruediv__(self, other):
        return self._binop(lambda a, b: a / b, other, reverse=True)

    def __floordiv__(self, other):
        return self._binop(lambda a, b: a // b, other)

    def __rfloordiv__(self, other):
        return self._binop(lambda a, b: a // b, other, reverse=True)

    def __mod__(self, other):
        return self._binop(lambda a, b: a % b, other)

    def __rmod__(self, other):
        return self._binop(lambda a, b: a % b, other, reverse=True)

    def __pow__(self, other):
        return self._binop(lambda a, b: a**b, other)

    def __rpow__(self, other):
        return self._binop(lambda a, b: a**b, other, reverse=True)

    def __neg__(self):
        return -self._array()

    def __pos__(self):
        return +self._array()

    def __abs__(self):
        return abs(self._array())

    def __and__(self, other):
        return self._binop(lambda a, b: a & b, other)

    def __rand__(self, other):
        return self._binop(lambda a, b: a & b, other, reverse=True)

    def __or__(self, other):
        return self._binop(lambda a, b: a | b, other)

    def __ror__(self, other):
        return self._binop(lambda a, b: a | b, other, reverse=True)

    def __invert__(self):
        return ~self._array()


def model_uses_device_columns(model: "Model") -> bool:
    return is_gpu_active(model)


def device_resolve_positions(model: "Model", ids_on_device: Any) -> Any:
    """Map agent ids to row positions without leaving the device when ids are 0..N-1 or sorted."""
    ex = active_execution(model)
    if ex is None:
        raise RuntimeError("device_resolve_positions requires an active GPU run")
    xp = ex.xp
    ids_on_device = xp.asarray(ids_on_device, dtype=xp.int64).ravel()
    if int(ids_on_device.size) == 0:
        return xp.empty(0, dtype=xp.int64)
    if ex.ids_are_arange:
        n = int(ex.device_columns["id"].size) if "id" in ex.device_columns else model.population.data.height
        if xp.any((ids_on_device < 0) | (ids_on_device >= n)).item():
            raise KeyError("scatter target is outside the population")
        return ids_on_device
    if ex.ids_are_sorted and "id" in ex.device_columns:
        dev_ids = ex.device_columns["id"]
        n = int(dev_ids.size)
        if n == 0:
            raise KeyError("scatter target is outside the population")
        pos = xp.searchsorted(dev_ids, ids_on_device)
        clipped = xp.minimum(pos, n - 1)
        if not bool(xp.all((pos < n) & (dev_ids[clipped] == ids_on_device)).item()):
            raise KeyError("scatter target is outside the population")
        return pos.astype(xp.int64, copy=False)
    if ex.device_rows_dirty:
        sync_all_device_columns(model, dirty_only=True)
    from ._id_index import resolve_positions

    ids_host = np.asarray(to_host(ids_on_device), dtype=np.int64)
    positions = resolve_positions(model, model.population.data, ids_host)
    return xp.asarray(positions, dtype=xp.int64)


def device_scatter_write(
    model: "Model",
    col_name: str,
    positions: Any,
    values: Any,
    *,
    positions_on_device: bool = False,
    target_ids=None,
) -> None:
    """Scatter-write into a device-resident column (last write wins per index)."""
    ex = active_execution(model)
    if ex is None:
        raise RuntimeError("device_scatter_write requires an active GPU run")
    xp = ex.xp
    base = ex.device_columns[col_name]
    pos = (
        positions
        if positions_on_device
        else xp.asarray(positions, dtype=xp.int64)
    )
    vals = (
        values
        if getattr(type(values), "__module__", "").split(".")[0] == xp.__name__
        else xp.asarray(values)
    )
    if col_name in ex.agent_writes:
        sync_device_column_to_frame(model, col_name)
    base[pos] = vals
    ex.device_columns[col_name] = base
    ex.dirty_columns.add(col_name)
    model._contract.record_commit([col_name], target_ids)


def device_scatter_add(
    model: "Model",
    col_name: str,
    positions: Any,
    delta: Any,
    *,
    positions_on_device: bool = False,
) -> None:
    """Scatter-add into a device-resident column."""
    device_scatter_reduce(
        model, col_name, positions, delta, "+", positions_on_device=positions_on_device
    )


def device_scatter_reduce(
    model: "Model",
    col_name: str,
    positions: Any,
    values: Any,
    operator: str,
    *,
    positions_on_device: bool = False,
) -> None:
    """Apply a scatter reduction to a device-resident column."""
    ex = active_execution(model)
    if ex is None:
        raise RuntimeError("device_scatter_reduce requires an active GPU run")
    xp = ex.xp
    base = ex.device_columns[col_name]
    pos = (
        positions
        if positions_on_device
        else xp.asarray(positions, dtype=xp.int64)
    )
    d = (
        values
        if getattr(type(values), "__module__", "").split(".")[0] == xp.__name__
        else xp.asarray(values)
    )
    if col_name in ex.agent_writes:
        sync_device_column_to_frame(model, col_name)
    # As on CPU: widen to a dtype that holds both, but only when it holds the
    # existing values exactly, and narrow back when every result fits.
    original_dtype = base.dtype
    result_dtype = xp.result_type(base.dtype, d.dtype)
    if base.dtype != result_dtype:
        from ._dtypes import array_exact

        if not array_exact(xp, base, result_dtype):
            raise TypeError(
                f"Cannot reduce {d.dtype} values into the {original_dtype} column "
                f"{col_name!r}: {result_dtype} cannot hold its existing values exactly."
            )
        base = base.astype(result_dtype)
    if operator == "+":
        scatter_add(base, pos, d)
    else:
        scatter_max(base, pos, d.astype(base.dtype, copy=False))
    if base.dtype != original_dtype:
        from ._dtypes import array_exact

        if array_exact(xp, base, original_dtype):
            base = base.astype(original_dtype)
    ex.device_columns[col_name] = base
    ex.dirty_columns.add(col_name)
    domain = str(getattr(base, "dtype", getattr(d, "dtype", "")))
    model._contract_record_reduction([col_name], domains={col_name: domain}, operator=operator)


# Re-export for contract snapshots / model hooks.
__all__ = [
    "DeviceColumn",
    "device_resolve_positions",
    "device_scatter_add",
    "device_scatter_write",
    "model_uses_device_columns",
    "sync_all_device_columns",
]
