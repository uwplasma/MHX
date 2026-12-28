"""Input checks that also work inside JAX transformations."""

from __future__ import annotations

import math
from collections.abc import Iterable
from numbers import Integral, Real
from typing import Any

import jax
import numpy as np


def is_known(value: Any) -> bool:
    """Return whether ``value`` can be compared now.

    A traced value, as in ``jax.jit`` or ``jax.grad``, cannot. Checks skip it, so
    results can be differentiated with respect to it.
    """
    return not isinstance(value, jax.core.Tracer)


def require_positive(message: str, *values: Any) -> None:
    """Raise ``ValueError(message)`` if a known value is not positive."""
    if any(is_known(value) and value <= 0.0 for value in values):
        raise ValueError(message)


def require_int(value: Any, *, name: str) -> int:
    """Return ``value`` as an ``int``, rejecting booleans, nonfinite and fractional values."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real) and math.isfinite(float(value)) and float(value).is_integer():
        return int(value)
    raise ValueError(f"{name} must be an integer, got {value!r}")


def require_nonnegative(values: Iterable[tuple[str, Any]]) -> None:
    """Raise ``ValueError`` if a known value is negative, NaN or infinite.

    ``values`` holds pairs of a name and a value. Traced values are skipped.
    """
    for name, value in values:
        if is_known(value):
            array = np.asarray(value)
            if not np.all(np.isfinite(array)):
                raise ValueError(f"{name} must be finite, got {value}")
            if np.any(array < 0.0):
                raise ValueError(f"{name} must be non-negative, got {value}")
