"""AMBER columns for Mesa models.

``ambr.mesa`` is the installed Mesa package with one addition,
:func:`~ambr.mesa.columns`, which runs one part of a Mesa model on AMBER
columns. Every other name is Mesa's own: ``ambr.mesa.Model`` is
``mesa.Model``, and ``ambr.mesa.discrete_space`` is ``mesa.discrete_space``.
A model therefore gives the same results under ``import mesa`` and
``import ambr.mesa as mesa``, and it takes the same time.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
from importlib.abc import Loader, MetaPathFinder
from importlib.machinery import ModuleSpec
from types import ModuleType
from typing import Any, Sequence

try:
    import mesa as _mesa
except ModuleNotFoundError as error:
    if error.name != "mesa":
        raise
    raise ModuleNotFoundError(
        "ambr.mesa works on models written with Mesa, which is not installed. "
        "Install it with: pip install 'ambr[mesa]'",
        name="mesa",
    ) from error

from ._columns import columns

__all__ = ["columns", *getattr(_mesa, "__all__", ())]


def __getattr__(name: str) -> Any:
    try:
        return getattr(_mesa, name)
    except AttributeError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None


def __dir__() -> list[str]:
    return sorted({*globals(), *dir(_mesa)})


class _MesaModules(MetaPathFinder, Loader):
    """Imports ``ambr.mesa.<name>`` as the module ``mesa.<name>`` itself."""

    def find_spec(
        self, fullname: str, path: Sequence[str] | None = None, target: ModuleType | None = None
    ) -> ModuleSpec | None:
        if not fullname.startswith(f"{__name__}."):
            return None
        found = importlib.util.find_spec("mesa" + fullname[len(__name__):])
        if found is None:
            return None
        return ModuleSpec(fullname, self, is_package=found.submodule_search_locations is not None)

    def create_module(self, spec: ModuleSpec) -> ModuleType:
        module = importlib.import_module("mesa" + spec.name[len(__name__):])
        spec.loader_state = module.__spec__
        return module

    def exec_module(self, module: ModuleType) -> None:
        # The import system has put the spec of the second name on Mesa's module.
        module.__spec__ = module.__spec__.loader_state  # type: ignore[union-attr]


if not any(type(finder).__qualname__ == _MesaModules.__qualname__ for finder in sys.meta_path):
    # First, because the path of ``mesa.discrete_space`` would otherwise lead the
    # standard finder to load a second copy of the modules in it.
    sys.meta_path.insert(0, _MesaModules())
