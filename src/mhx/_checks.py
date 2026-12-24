"""Input checks that also work inside JAX transformations."""

from __future__ import annotations

from typing import Any

import jax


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
