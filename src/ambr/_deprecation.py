"""Warnings for older names of the API.

An older name keeps working and emits a ``DeprecationWarning`` that names its
replacement. The environment variable ``AMBER_SUPPRESS_DEPRECATIONS`` turns the
warnings off.

Use :func:`warn_deprecated` inside a deprecated method/property body, or the
:func:`deprecated` decorator on a deprecated function.
"""

import functools
import os
import warnings


def _suppressed() -> bool:
    return os.environ.get("AMBER_SUPPRESS_DEPRECATIONS", "") not in ("", "0", "false", "False")


def warn_deprecated(
    what: str,
    replacement: str,
    *,
    since: str = "0.4",
    stacklevel: int = 3,
) -> None:
    """Emit a one-line DeprecationWarning unless suppressed via env var."""
    if _suppressed():
        return
    warnings.warn(
        f"{what} is deprecated since AMBER {since}; use {replacement} instead.",
        DeprecationWarning,
        stacklevel=stacklevel,
    )


def deprecated(replacement: str, *, since: str = "0.4"):
    """Decorator marking a function/method as deprecated in favour of ``replacement``."""
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            warn_deprecated(func.__qualname__ + "()", replacement, since=since, stacklevel=3)
            return func(*args, **kwargs)
        return wrapper
    return decorator
