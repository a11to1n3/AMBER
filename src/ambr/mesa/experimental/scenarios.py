"""Scenario defaults for a Mesa model class."""

from __future__ import annotations

from typing import Any


_UNSET = object()


class Scenario:
    """Defaults from the subclass annotations, plus ``rng`` and keyword fields."""

    def __init__(self, *, rng: Any = _UNSET, **kwargs: Any) -> None:
        defaults: dict[str, Any] = {}
        for base in reversed(type(self).__mro__):
            if base is Scenario or base is object:
                continue
            for key in getattr(base, "__annotations__", {}):
                if not key.startswith("_") and hasattr(base, key):
                    defaults[key] = getattr(base, key)
        self.__dict__.update(defaults)
        self.__dict__.update(kwargs)
        if rng is not _UNSET:
            self.rng = rng
        elif "rng" not in self.__dict__:
            self.rng = None
        self.model = None
