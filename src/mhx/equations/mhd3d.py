"""Incompressible visco-resistive 3D MHD in a periodic box.

The model, in Alfvén units with $\\nabla\\cdot\\mathbf{v} =
\\nabla\\cdot\\mathbf{B} = 0$:

.. math::

    \\partial_t \\mathbf{v} = \\mathcal{P}\\left[
        \\mathbf{v}\\times\\boldsymbol{\\omega}
        + \\mathbf{j}\\times\\mathbf{B}\\right] + \\nu\\nabla^2\\mathbf{v},
    \\qquad
    \\partial_t \\mathbf{B} = \\nabla\\times(\\mathbf{v}\\times\\mathbf{B})
        + \\eta\\nabla^2\\mathbf{B},

where :math:`\\mathcal{P}` is the spectral Leray projector. The dissipative
terms are not part of :func:`mhd3d_nonlinear`: the low-storage integrator
applies them exactly through integrating factors.
"""

from __future__ import annotations

import jax.numpy as jnp
from jax.sharding import Mesh
from jaxtyping import Array

from mhx.numerics.spectral import parseval_weight
from mhx.numerics.spectral.pfft import pfft3, pifft3, spectral_shape
from mhx.state.mhd3d import MHD3DParams, MHD3DState


def wavevectors(
    shape: tuple[int, int, int],
    lengths: tuple[float, float, float],
) -> Array:
    """Return the wavevector array ``k`` of shape ``(3, nx, ny, nzr)``."""
    kx = 2.0 * jnp.pi * jnp.fft.fftfreq(shape[0], d=1.0 / shape[0]) / lengths[0]
    ky = 2.0 * jnp.pi * jnp.fft.fftfreq(shape[1], d=1.0 / shape[1]) / lengths[1]
    kz = 2.0 * jnp.pi * jnp.fft.rfftfreq(shape[2], d=1.0 / shape[2]) / lengths[2]
    return jnp.stack(
        jnp.meshgrid(kx, ky, kz, indexing="ij"),
        axis=0,
    )


def two_thirds_mask_rfft(shape: tuple[int, int, int]) -> Array:
    """Two-thirds dealiasing mask on the half-spectrum grid."""
    keep = []
    for axis, points in enumerate(shape):
        limit = (points - 1) // 3  # 3 * limit must be strictly below points.
        if axis < 2:
            modes = jnp.abs(jnp.fft.fftfreq(points, d=1.0 / points))
        else:
            modes = jnp.fft.rfftfreq(points, d=1.0 / points)
        keep.append(modes <= limit)
    return (
        keep[0][:, None, None] & keep[1][None, :, None] & keep[2][None, None, :]
    )


def curl_hat(field_hat: Array, k: Array) -> Array:
    """Spectral curl ``i k x f`` for component-first fields."""
    return 1j * jnp.cross(
        jnp.broadcast_to(k, field_hat.shape),
        field_hat,
        axis=0,
    )


def project(field_hat: Array, k: Array) -> Array:
    """Leray projection: remove the compressive part of a vector field."""
    k_squared = jnp.sum(k * k, axis=0)
    safe = jnp.where(k_squared == 0.0, 1.0, k_squared)
    divergence = jnp.sum(k * field_hat, axis=0)
    return field_hat - k * (divergence / safe)[None]


def divergence_linf(field_hat: Array, k: Array, *, shape: tuple[int, int, int]) -> Array:
    """Return the largest Fourier amplitude ``max_k |k . f_k|`` of the divergence.

    ``f_k = field_hat / (nx ny nz)`` are the coefficients of the field in physical
    units, so the value does not depend on the grid size. The maximum is over
    wavevectors, not over grid points.
    """
    points = shape[0] * shape[1] * shape[2]
    return jnp.max(jnp.abs(jnp.sum(k * field_hat, axis=0))) / points


def mhd3d_nonlinear(
    state: MHD3DState,
    params: MHD3DParams,
    *,
    shape: tuple[int, int, int],
    k: Array,
    mask: Array,
    mesh: Mesh | None = None,
) -> MHD3DState:
    r"""Return the projected, dealiased nonlinear right-hand side.

    The momentum equation uses the divergence of the stress
    ``T_ij = v_i v_j - B_i B_j`` instead of ``v x ω + j x B``. The two differ by
    a gradient, which the projection removes. This takes 6 inverse and 8 forward
    transforms instead of 12 and 6: a trace of ``T`` is also a gradient, so only
    five of its entries are needed.

    ``v`` and ``B`` must be divergence-free: apply :func:`project` to the initial
    fields and to any force added to the result. Otherwise the two forms differ by
    terms with the divergence, which the projection does not remove. Modes outside
    ``mask`` are ignored here, so filter the fields as well.

    Both forms agree to rounding when ``mask`` removes every alias, as
    :func:`two_thirds_mask_rfft` does. With aliased products this form does not
    conserve energy, so ``mask`` must keep only modes ``|m| < n/3``.

    The guide field enters by addition to the real-space magnetic field, which
    reproduces both the ``j x B0`` force and the ``B0``-advection term in the
    induction equation without separate terms.
    """
    fields_hat = jnp.stack((state.v_hat, state.b_hat)) * mask
    v, b = pifft3(fields_hat, shape=shape, mesh=mesh)
    b = b + jnp.asarray(params.guide_field, dtype=b.dtype)[:, None, None, None]
    # Unpacked once: each new slice of a field would be kept again for the reverse pass.
    (vx, vy, vz), (bx, by, bz) = v, b
    t_zz = vz * vz - bz * bz
    products = jnp.stack(
        (
            vx * vx - bx * bx - t_zz,
            vy * vy - by * by - t_zz,
            vx * vy - bx * by,
            vx * vz - bx * bz,
            vy * vz - by * bz,
            vy * bz - vz * by,
            vz * bx - vx * bz,
            vx * by - vy * bx,
        )
    )
    products_hat = pfft3(products, mesh=mesh) * mask
    t_xx, t_yy, t_xy, t_xz, t_yz = products_hat[:5]
    kx, ky, kz = k
    divergence = jnp.stack(
        (
            kx * t_xx + ky * t_xy + kz * t_xz,
            kx * t_xy + ky * t_yy + kz * t_yz,
            kx * t_xz + ky * t_yz,
        )
    )
    return MHD3DState(
        v_hat=project(-1j * divergence, k),
        b_hat=curl_hat(products_hat[5:], k),
    )


def decay_rates(
    params: MHD3DParams,
    k: Array,
) -> MHD3DState:
    """Return the diagonal dissipation rates for the integrating factor."""
    k_squared = jnp.sum(k * k, axis=0)
    dissipation = k_squared ** params.dissipation_order
    return MHD3DState(
        v_hat=params.viscosity * dissipation[None],
        b_hat=params.resistivity * dissipation[None],
    )


def to_spectral(fields: Array, *, mesh: Mesh | None = None) -> Array:
    """Transform component-first real fields to the half spectrum."""
    return pfft3(fields, mesh=mesh)


def to_physical(
    fields_hat: Array,
    *,
    shape: tuple[int, int, int],
    mesh: Mesh | None = None,
) -> Array:
    """Transform component-first half-spectrum fields to real space."""
    return pifft3(fields_hat, shape=shape, mesh=mesh)


def energies(
    state: MHD3DState,
    *,
    shape: tuple[int, int, int],
) -> dict[str, Array]:
    """Mean kinetic and magnetic energy densities and helicities.

    Uses Parseval's identity on the half spectrum with conjugate weights.
    Magnetic helicity uses the Coulomb-gauge vector potential
    ``a_hat = i k x b_hat / k^2``.
    """
    weight = parseval_weight(shape)
    volume_sq = float(shape[0] * shape[1] * shape[2]) ** 2

    def mean_product(left: Array, right: Array) -> Array:
        return (
            jnp.sum(weight * jnp.real(left * jnp.conj(right))) / volume_sq
        )

    kinetic = 0.5 * mean_product(state.v_hat, state.v_hat)
    magnetic = 0.5 * mean_product(state.b_hat, state.b_hat)
    cross = mean_product(state.v_hat, state.b_hat)
    return {
        "kinetic": kinetic,
        "magnetic": magnetic,
        "total": kinetic + magnetic,
        "cross_helicity": 0.5 * cross,
    }


def magnetic_helicity(
    state: MHD3DState,
    *,
    shape: tuple[int, int, int],
    k: Array,
) -> Array:
    """Mean magnetic helicity ``<a . b>`` in the Coulomb gauge."""
    k_squared = jnp.sum(k * k, axis=0)
    safe = jnp.where(k_squared == 0.0, 1.0, k_squared)
    a_hat = curl_hat(state.b_hat, k) / safe[None]
    weight = parseval_weight(shape)
    volume_sq = float(shape[0] * shape[1] * shape[2]) ** 2
    return jnp.sum(weight * jnp.real(a_hat * jnp.conj(state.b_hat))) / volume_sq


__all__ = [
    "MHD3DParams",
    "MHD3DState",
    "curl_hat",
    "decay_rates",
    "divergence_linf",
    "energies",
    "magnetic_helicity",
    "mhd3d_nonlinear",
    "parseval_weight",
    "project",
    "spectral_shape",
    "to_physical",
    "to_spectral",
    "two_thirds_mask_rfft",
    "wavevectors",
]
