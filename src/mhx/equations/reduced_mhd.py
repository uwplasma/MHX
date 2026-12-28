"""Periodic pseudo-spectral reduced-MHD equations."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jaxtyping import Array

from mhx.numerics import MatrixFreeOperator
from mhx.numerics.spectral import (
    dealiased_product,
    gradient,
    inverse_laplacian,
    laplacian,
    spectral_wavenumbers,
    two_thirds_mask,
)
from mhx.physics import PhysicsTerm, apply_physics_terms
from mhx.state import (
    ReducedMHDParams,
    ReducedMHDState,
    ReducedMHDTrajectory,
    flatten_reduced_mhd_state,
    reduced_mhd_state_size,
    unflatten_reduced_mhd_state,
)


def poisson_bracket(
    a: Array,
    b: Array,
    *,
    lengths: tuple[float, float],
    dealiasing: str = "none",
) -> Array:
    r"""Return the 2D Poisson bracket ``[a,b] = a_x b_y - a_y b_x``."""
    da_dx, da_dy = gradient(a, lengths=lengths)
    db_dx, db_dy = gradient(b, lengths=lengths)
    return dealiased_product(
        da_dx,
        db_dy,
        dealiasing=dealiasing,
    ) - dealiased_product(
        da_dy,
        db_dx,
        dealiasing=dealiasing,
    )


def stream_function(omega: Array, *, lengths: tuple[float, float]) -> Array:
    r"""Solve ``∇² φ = ω`` with zero mean."""
    return inverse_laplacian(omega, lengths=lengths)


def current_density(psi: Array, *, lengths: tuple[float, float]) -> Array:
    r"""Return ``j_z = -∇² ψ``."""
    return -laplacian(psi, lengths=lengths)


def to_spectral_state(state: ReducedMHDState) -> ReducedMHDState:
    """Transform a physical reduced-MHD state to half-spectrum Fourier coefficients.

    The fields are real, so MHX keeps only the non-negative last-axis modes
    (``rfft2``). Both fields are transformed as one batch, which gives one
    collective instead of two on a device mesh.
    """
    fields = jnp.stack((state.psi, state.omega))
    transformed = jnp.fft.rfft2(fields)
    return ReducedMHDState(psi=transformed[0], omega=transformed[1])


def _physical_shape(spectral_shape: tuple[int, ...], ny: int) -> tuple[int, int]:
    if spectral_shape[-1] != ny // 2 + 1:
        raise ValueError(
            f"a half spectrum for ny={ny} has {ny // 2 + 1} last-axis modes, "
            f"got {spectral_shape[-1]}; use to_spectral_state"
        )
    return spectral_shape[-2], ny


def to_physical_state(state_hat: ReducedMHDState, *, ny: int) -> ReducedMHDState:
    """Transform half-spectrum coefficients to real fields.

    ``ny`` is the physical size of the last axis.
    """
    fields_hat = jnp.stack((state_hat.psi, state_hat.omega))
    fields = jnp.fft.irfft2(fields_hat, s=_physical_shape(fields_hat.shape, ny))
    return ReducedMHDState(psi=fields[0], omega=fields[1])


def to_physical_trajectory(
    trajectory: ReducedMHDTrajectory, *, ny: int
) -> ReducedMHDTrajectory:
    """Transform a saved half-spectrum trajectory to physical fields.

    The field and saved-time dimensions are batch dimensions, so the conversion
    needs one distributed inverse transform rather than one per saved state.
    """
    fields_hat = jnp.stack((trajectory.states.psi, trajectory.states.omega))
    fields = jnp.fft.irfft2(fields_hat, s=_physical_shape(fields_hat.shape, ny))
    return ReducedMHDTrajectory(
        times=trajectory.times,
        states=ReducedMHDState(psi=fields[0], omega=fields[1]),
    )


def _flux_form(
    state_hat: ReducedMHDState,
    kx: Array,
    ky: Array,
    inverse_k_squared: Array,
    mask: Array,
    shape: tuple[int, int],
) -> tuple[Array, Array]:
    r"""Return the dealiased nonlinear terms from products of first derivatives.

    With ``ω = ∇²φ``, the brackets of the vorticity equation are second
    derivatives of the Reynolds and Maxwell stresses,

    ``[φ, ω] - [ψ, ∇²ψ] = ∂x∂y q - (∂x² - ∂y²) p``,

    ``p = φ_x φ_y - ψ_x ψ_y``, ``q = φ_x² - φ_y² - ψ_x² + ψ_y²``.

    The mask keeps the modes ``|m| < n/3``. A product of two filtered fields has
    ``|m| < 2n/3``, so its aliases fall on ``|m| > n/3``, outside the mask. Every
    kept mode of a product is then exact, and the identity holds to rounding.
    """
    psi_hat = state_hat.psi * mask
    phi_hat = -state_hat.omega * inverse_k_squared
    gradients = jnp.stack((kx * phi_hat, ky * phi_hat, kx * psi_hat, ky * psi_hat))
    phi_x, phi_y, psi_x, psi_y = jnp.fft.irfft2(1j * gradients, s=shape)
    advection_hat, p_hat, q_hat = jnp.fft.rfft2(
        jnp.stack(
            (
                phi_x * psi_y - phi_y * psi_x,
                phi_x * phi_y - psi_x * psi_y,
                phi_x**2 - phi_y**2 - psi_x**2 + psi_y**2,
            )
        )
    )
    return -(mask * advection_hat), mask * (kx * ky * q_hat - (kx**2 - ky**2) * p_hat)


def _bracket_form(
    state_hat: ReducedMHDState,
    kx: Array,
    ky: Array,
    k_squared: Array,
    safe_k_squared: Array,
    shape: tuple[int, int],
) -> tuple[Array, Array]:
    """Return the nonlinear terms from Poisson brackets, without a filter."""
    phi_hat = jnp.where(k_squared == 0.0, 0.0, -state_hat.omega / safe_k_squared)
    fields = jnp.stack((phi_hat, state_hat.psi, state_hat.omega, -k_squared * state_hat.psi))
    phi_x, psi_x, omega_x, lap_psi_x, phi_y, psi_y, omega_y, lap_psi_y = jnp.fft.irfft2(
        1j * jnp.concatenate((kx * fields, ky * fields)), s=shape
    )
    phi_psi_hat, phi_omega_hat, psi_lap_psi_hat = jnp.fft.rfft2(
        jnp.stack(
            (
                phi_x * psi_y - phi_y * psi_x,
                phi_x * omega_y - phi_y * omega_x,
                psi_x * lap_psi_y - psi_y * lap_psi_x,
            )
        )
    )
    return -phi_psi_hat, psi_lap_psi_hat - phi_omega_hat


def reduced_mhd_rhs_spectral(
    state_hat: ReducedMHDState,
    params: ReducedMHDParams,
    *,
    lengths: tuple[float, float],
    terms: tuple[PhysicsTerm, ...] = (),
    dealiasing: str = "none",
    ny: int,
) -> ReducedMHDState:
    r"""Return the reduced-MHD right-hand side in half-spectrum Fourier space.

    With ``dealiasing="two_thirds"`` the nonlinear terms are computed in flux
    form, with 4 inverse and 3 forward transforms. Without a filter they are
    computed as Poisson brackets, with 8 inverse and 3 forward transforms. Both
    forms give the same result when products are free of aliasing, which the
    filter guarantees. With aliasing they differ, and the flux form is unstable.
    ``ny`` is the physical last-axis size.
    """
    if state_hat.psi.ndim != 2 or state_hat.omega.shape != state_hat.psi.shape:
        raise ValueError("spectral reduced-MHD fields must have the same 2D shape")
    if len(lengths) != 2:
        raise ValueError(f"expected 2 lengths, got {len(lengths)}")
    if dealiasing not in ("none", "two_thirds"):
        raise ValueError("dealiasing must be 'none' or 'two_thirds'")

    shape = _physical_shape(state_hat.psi.shape, ny)
    half = state_hat.psi.shape[-1]
    # The grid factors depend only on the shape and the box, so they are computed
    # once when the program is traced and not in every step.
    with jax.ensure_compile_time_eval():
        kx = spectral_wavenumbers(shape[0], lengths[0])[:, None]
        ky = jnp.abs(spectral_wavenumbers(shape[1], lengths[1])[:half])[None, :]
        k_squared = kx**2 + ky**2
        safe_k_squared = jnp.where(k_squared == 0.0, 1.0, k_squared)
        # A first derivative of the Nyquist mode of a real field is not real, so
        # it is set to zero, as a one-axis real transform does.
        if shape[0] % 2 == 0:
            kx = kx.at[shape[0] // 2].set(0.0)
        if shape[1] % 2 == 0:
            ky = ky.at[:, -1].set(0.0)
        mask = two_thirds_mask(shape)[:, :half]
        inverse_k_squared = mask / safe_k_squared

    if dealiasing == "two_thirds":
        dpsi_hat, domega_hat = _flux_form(state_hat, kx, ky, inverse_k_squared, mask, shape)
    else:
        dpsi_hat, domega_hat = _bracket_form(state_hat, kx, ky, k_squared, safe_k_squared, shape)
    dpsi_hat = dpsi_hat - params.resistivity * k_squared * state_hat.psi
    domega_hat = domega_hat - params.viscosity * k_squared * state_hat.omega
    base_rhs_hat = ReducedMHDState(psi=dpsi_hat, omega=domega_hat)

    if not terms:
        return base_rhs_hat

    state = to_physical_state(state_hat, ny=shape[1])
    base_rhs = to_physical_state(base_rhs_hat, ny=shape[1])
    complete_rhs = apply_physics_terms(
        base_rhs,
        terms,
        state,
        params,
        lengths=lengths,
    )
    return to_spectral_state(complete_rhs)


def reduced_mhd_rhs(
    state: ReducedMHDState,
    params: ReducedMHDParams,
    *,
    lengths: tuple[float, float],
    terms: tuple[PhysicsTerm, ...] = (),
    dealiasing: str = "none",
) -> ReducedMHDState:
    r"""Return the resistive-viscous reduced-MHD right-hand side.

    The convention is

    ``ψ_t + [φ, ψ] = η ∇²ψ``

    ``ω_t + [φ, ω] = [ψ, ∇²ψ] + ν ∇²ω``

    with ``∇²φ = ω`` on a periodic domain.
    """
    rhs_hat = reduced_mhd_rhs_spectral(
        to_spectral_state(state),
        params,
        lengths=lengths,
        terms=terms,
        dealiasing=dealiasing,
        ny=state.psi.shape[1],
    )
    return to_physical_state(rhs_hat, ny=state.psi.shape[1])


def linearized_reduced_mhd_rhs(
    state: ReducedMHDState,
    perturbation: ReducedMHDState,
    params: ReducedMHDParams,
    *,
    lengths: tuple[float, float],
    terms: tuple[PhysicsTerm, ...] = (),
    dealiasing: str = "none",
) -> ReducedMHDState:
    """Return the matrix-free Jacobian-vector product of the reduced-MHD RHS.

    This computes ``dF(state)[perturbation]`` with JAX forward-mode automatic
    differentiation, where ``F`` is :func:`reduced_mhd_rhs`. It is the first
    building block for eigenvalue and adjoint tearing-mode benchmarks.
    """

    def rhs_for_jvp(active_state: ReducedMHDState) -> ReducedMHDState:
        return reduced_mhd_rhs(
            active_state,
            params,
            lengths=lengths,
            terms=terms,
            dealiasing=dealiasing,
        )

    _, tangent = jax.jvp(rhs_for_jvp, (state,), (perturbation,))
    return tangent


def finite_difference_linearized_reduced_mhd_rhs(
    state: ReducedMHDState,
    perturbation: ReducedMHDState,
    params: ReducedMHDParams,
    *,
    lengths: tuple[float, float],
    epsilon: float = 1.0e-4,
    terms: tuple[PhysicsTerm, ...] = (),
    dealiasing: str = "none",
) -> ReducedMHDState:
    """Return a centered finite-difference approximation to the linearized RHS."""
    if epsilon <= 0.0:
        raise ValueError("epsilon must be positive")
    plus = ReducedMHDState(
        psi=state.psi + epsilon * perturbation.psi,
        omega=state.omega + epsilon * perturbation.omega,
    )
    minus = ReducedMHDState(
        psi=state.psi - epsilon * perturbation.psi,
        omega=state.omega - epsilon * perturbation.omega,
    )
    rhs_plus = reduced_mhd_rhs(
        plus,
        params,
        lengths=lengths,
        terms=terms,
        dealiasing=dealiasing,
    )
    rhs_minus = reduced_mhd_rhs(
        minus,
        params,
        lengths=lengths,
        terms=terms,
        dealiasing=dealiasing,
    )
    scale = 0.5 / epsilon
    return ReducedMHDState(
        psi=scale * (rhs_plus.psi - rhs_minus.psi),
        omega=scale * (rhs_plus.omega - rhs_minus.omega),
    )


def linearized_reduced_mhd_operator(
    state: ReducedMHDState,
    params: ReducedMHDParams,
    *,
    lengths: tuple[float, float],
    terms: tuple[PhysicsTerm, ...] = (),
    dealiasing: str = "none",
) -> MatrixFreeOperator:
    """Return a flattened matrix-free linearized reduced-MHD operator."""
    shape = tuple(int(item) for item in state.psi.shape)
    operator_shape = (reduced_mhd_state_size(shape),)

    def matvec(vector: Array) -> Array:
        perturbation = unflatten_reduced_mhd_state(vector, shape)
        tangent = linearized_reduced_mhd_rhs(
            state,
            perturbation,
            params,
            lengths=lengths,
            terms=terms,
            dealiasing=dealiasing,
        )
        return flatten_reduced_mhd_state(tangent)

    return MatrixFreeOperator(
        shape=operator_shape,
        matvec=matvec,
        name="linearized_reduced_mhd",
    )


def reduced_mhd_residual_norm(state: ReducedMHDState) -> Array:
    """Return a scalar finite-state sanity norm for debugging."""
    return jnp.sqrt(jnp.mean(state.psi**2) + jnp.mean(state.omega**2))
