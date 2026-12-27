"""Linear tearing growth rate of a Harris sheet, differentiable in every input."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jaxtyping import Array


def _chebyshev_derivative(intervals: int) -> tuple[Array, Array]:
    """Return ``intervals + 1`` Chebyshev points on ``[0, 1]`` and the derivative matrix."""
    index = jnp.arange(intervals + 1)
    points = -jnp.cos(jnp.pi * index / intervals)
    weights = jnp.where((index == 0) | (index == intervals), 2.0, 1.0) * (-1.0) ** index
    separation = points[:, None] - points[None, :] + jnp.eye(intervals + 1)
    matrix = weights[:, None] / weights[None, :] / separation
    matrix = matrix - jnp.diag(jnp.sum(matrix, axis=1))
    return 0.5 * (points + 1.0), 2.0 * matrix


def harris_tearing_growth_rate(
    lundquist: Array | float,
    wavenumber: Array | float,
    *,
    width: Array | float = 1.0,
    half_width: Array | float = 10.0,
    points: int = 64,
) -> Array:
    r"""Return the largest growth rate of ``B_y = tanh(x / width)``.

    The perturbations ``u(x), b(x) ∝ exp(i k y + γ t)`` satisfy the inviscid
    reduced-MHD equations, with ``D = d²/dx² - k²``,

    ``γ D u = i k (B D b - B'' b)`` and ``γ b = i k B u + D b / S``,

    and vanish at ``x = ±half_width``. The unstable mode has odd ``u`` and even
    ``b``, so only ``x > 0`` is solved, on Chebyshev points mapped by a ``sinh``
    that puts them in the resistive layer. The layer width comes from the
    constant-psi estimate and only sets the point positions.

    With 64 intervals the relative error is below 1e-5 for the unstable cases in
    ``tests/test_tearing_growth_rate.py``, which have ``half_width`` from 10 to
    100. It grows with ``half_width / width``: 9e-5 at ``S=1e8``, ``k=0.9`` and
    ``half_width=1e4``. Raise ``points`` to check other cases.

    Inputs of any real type are converted to float64 first. The function works
    under ``jax.jit``, ``jax.grad`` and ``jax.vmap``. The derivative holds the
    point mapping fixed. It has no meaning for a stable sheet or where two modes
    have the same rate. JAX computes the dense eigenvalues on the CPU only in some
    versions.

    Args:
        lundquist: Lundquist number ``S`` for unit length and Alfvén speed.
        wavenumber: Wavenumber ``k`` along the sheet, in units of 1 / length.
        width: Half-thickness of the sheet.
        half_width: Distance of the walls from the sheet.
        points: Chebyshev intervals in the half domain, at least 16.

    Returns:
        The growth rate for unit Alfvén speed. A stable sheet (``k width >= 1``)
        gives a value of rounding size, because the flow at the null of ``B`` is
        marginal without viscosity. Traced inputs that are not positive give NaN.

    Raises:
        ValueError: If JAX has float64 turned off or an input is out of range.
    """
    inputs = jnp.stack([jnp.asarray(v, float) for v in (lundquist, wavenumber, width, half_width)])
    valid = jnp.all(inputs > 0.0)
    if inputs.dtype != jnp.float64:
        raise ValueError('float64 is needed: jax.config.update("jax_enable_x64", True)')
    if points < 16 or (not isinstance(valid, jax.core.Tracer) and not valid):
        raise ValueError("all inputs must be positive, and points at least 16")
    lundquist, wavenumber, width, half_width = inputs
    ka = wavenumber * width
    drive = jnp.maximum(2.0 * (1.0 / ka - ka), 0.1)
    estimate = 0.55 * ka**0.4 * drive**0.8 * (lundquist * width) ** -0.6 / width
    layer = (estimate * width**2 / (wavenumber**2 * lundquist)) ** 0.25
    stretch = jax.lax.stop_gradient(jnp.arcsinh(0.3 * half_width / layer))

    mapped, derivative = _chebyshev_derivative(points)
    x = half_width * jnp.sinh(stretch * mapped) / jnp.sinh(stretch)
    slope = half_width * stretch * jnp.cosh(stretch * mapped) / jnp.sinh(stretch)
    derivative = derivative / slope[:, None]
    second = derivative @ derivative

    inner = slice(1, points)
    size = points - 1
    identity = jnp.eye(size)
    # b is even: its value at x = 0 follows from b'(0) = 0. b vanishes at the wall.
    extend = jnp.concatenate(
        (-derivative[:1, inner] / derivative[0, 0], identity, jnp.zeros((1, size)))
    )
    flow_operator = second[inner, inner] - wavenumber**2 * identity
    flux_operator = (second @ extend)[inner] - wavenumber**2 * identity
    field = jnp.tanh(x[inner] / width)
    field_curvature = -2.0 * field * (1.0 - field**2) / width**2
    # u = i v makes the eigenproblem real.
    coupling = wavenumber * (field[:, None] * flux_operator - jnp.diag(field_curvature))
    matrix = jnp.block(
        [
            [jnp.zeros((size, size)), jnp.linalg.solve(flow_operator, coupling)],
            [-wavenumber * jnp.diag(field), flux_operator / lundquist],
        ]
    )
    rates = jnp.linalg.eigvals(matrix)
    return jnp.where(valid, rates[jnp.argmax(rates.real)].real, jnp.nan)


__all__ = ["harris_tearing_growth_rate"]
