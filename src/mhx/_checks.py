"""Input checks that also work inside JAX transformations."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import fields, is_dataclass
from numbers import Integral, Real
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np


def is_known(value: Any) -> bool:
    """Return whether ``value`` can be compared now.

    A traced value, as in ``jax.jit`` or ``jax.grad``, cannot. Checks skip it, so
    results can be differentiated with respect to it.
    """
    return not isinstance(value, jax.core.Tracer)


def is_traced(value: Any) -> bool:
    """Return whether a pytree or dataclass holds a traced value at any depth."""
    return any(
        any(is_traced(getattr(leaf, item.name)) for item in fields(leaf))
        if is_dataclass(leaf) and not isinstance(leaf, type)
        else not is_known(leaf)
        for leaf in jax.tree.leaves(value)
    )


def to_host(value: Any, kind: Callable[[Any], Any] = float) -> Any:
    """Return ``kind(value)``, or a traced ``value`` unchanged."""
    return kind(value) if is_known(value) else value


def nan_unless(valid: Any, tree: Any) -> Any:
    """Return ``tree`` where ``valid`` is true, and NaN elsewhere.

    Valid values keep their bits, except subnormal ones on the CPU. Derivatives of an
    invalid result are NaN, or zero with respect to an input that reaches it only
    through ``valid``. Discard them. ``jnp.where`` on the leaves would make all zero.
    """
    factor = jnp.where(valid, 1.0, jnp.nan)

    def scale(leaf: Any) -> Any:
        real_factor = factor.astype(leaf.real.dtype)
        if jnp.iscomplexobj(leaf):
            return jax.lax.complex(leaf.real * real_factor, leaf.imag * real_factor)
        return leaf * real_factor

    return jax.tree.map(scale, tree)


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
