"""Low-storage RK3 with exact integrating factors for diagonal dissipation.

The scheme is Williamson's two-register RK3 applied to the transformed
variable :math:`w(t) = e^{-L(t - t_n)} u(t)`, where ``L`` is the diagonal
dissipation operator. The transform integrates the stiff linear part
exactly, so only the advective time scale limits the step, and a run with
zero nonlinearity reproduces the analytic decay to round-off.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeVar

import jax
import jax.numpy as jnp

from mhx._checks import require_positive
from mhx.state.mhd3d import MHD3DState, MHD3DTrajectory
from mhx.time_integrators.fixed_step import checkpointed_steps

StateT = TypeVar("StateT")

# Williamson (1980) two-register coefficients, Wray's RK3 variant.
_A = (0.0, -5.0 / 9.0, -153.0 / 128.0)
_B = (1.0 / 3.0, 15.0 / 16.0, 8.0 / 15.0)
_C = (0.0, 1.0 / 3.0, 3.0 / 4.0)


def _scale(state: MHD3DState, factor: MHD3DState) -> MHD3DState:
    return jax.tree.map(lambda leaf, f: leaf * f, state, factor)


def _exp_factor(decay: MHD3DState, time: float | jax.Array) -> MHD3DState:
    return jax.tree.map(lambda rate: jnp.exp(-rate * time), decay)


def _if_rk3_factors(
    decay: StateT,
    dt: float,
) -> tuple[tuple[tuple[StateT | None, StateT | None], ...], StateT]:
    """Precompute stage and full-step integrating factors for fixed ``dt``."""
    # Clip decay rates so the backward exponentials stay finite.
    # Modes with ``rate * dt > 30`` are killed in one step
    # (``exp(-30) ≈ 1e-13``); the exact integrating-factor
    # treatment is numerically unnecessary there and the raw
    # ``exp(+rate * dt)`` would overflow for hyper-dissipation.
    safe_decay = jax.tree.map(
        lambda r: jnp.where(r * dt > 30.0, 30.0 / dt, r), decay
    )
    stage_factors = tuple(
        (None, None)
        if c_i == 0.0
        else (
            _exp_factor(safe_decay, c_i * dt),
            jax.tree.map(
                lambda rate, c=c_i: jnp.exp(rate * c * dt), safe_decay
            ),
        )
        for c_i in _C
    )
    final_factor = _exp_factor(safe_decay, dt)
    return stage_factors, final_factor


def _if_rk3_step_with_factors(
    state: StateT,
    nonlinear: Callable[[StateT], StateT],
    dt: float,
    stage_factors: tuple[tuple[StateT | None, StateT | None], ...],
    final_factor: StateT,
) -> StateT:
    """Advance one Williamson IF-RK3 step using precomputed factors."""
    w = state
    q: StateT | None = None
    for a_i, b_i, (forward, backward) in zip(
        _A, _B, stage_factors, strict=True
    ):
        rhs = (
            nonlinear(w)
            if forward is None
            else _scale(nonlinear(_scale(w, forward)), backward)
        )
        q = (
            jax.tree.map(lambda rr: dt * rr, rhs)
            if q is None or a_i == 0.0
            else jax.tree.map(lambda qq, rr, a=a_i: a * qq + dt * rr, q, rhs)
        )
        w = jax.tree.map(lambda ww, qq, b=b_i: ww + b * qq, w, q)
    return _scale(w, final_factor)


def if_rk3_step(
    state: MHD3DState,
    nonlinear: Callable[[MHD3DState], MHD3DState],
    decay: MHD3DState,
    dt: float,
) -> MHD3DState:
    """Advance one step of integrating-factor Williamson RK3.

    Args:
        state: Spectral state at the step start.
        nonlinear: Nonadvective-stiffness-free right-hand side.
        decay: State-shaped nonnegative decay rates, ``nu k^2`` and
            ``eta k^2`` leaves.
        dt: Positive time step.

    Returns:
        The state one step later. Pure dissipation is integrated exactly.
    """
    stage_factors, final_factor = _if_rk3_factors(decay, dt)
    return _if_rk3_step_with_factors(
        state, nonlinear, dt, stage_factors, final_factor
    )


def evolve_if_rk3(
    state0: MHD3DState,
    nonlinear: Callable[[MHD3DState], MHD3DState],
    decay: MHD3DState,
    *,
    dt: float,
    steps: int,
    save_every: int = 1,
    t0: float = 0.0,
    checkpoint: bool = False,
) -> MHD3DTrajectory:
    """Evolve with :func:`if_rk3_step` and retain every ``save_every`` step.

    The final state is always included, matching :func:`mhx.time_integrators
    .evolve_rk4`. Returned times are absolute. ``checkpoint`` is passed to
    :func:`mhx.time_integrators.fixed_step.checkpointed_steps`.
    """
    if steps < 1:
        raise ValueError("steps must be >= 1")
    require_positive("dt must be positive", dt)
    if save_every < 1:
        raise ValueError("save_every must be at least 1")

    chunks, remainder = divmod(steps, save_every)
    # ``dt`` and ``decay`` are fixed across the scan, so precompute the
    # exponential integrating factors once outside the step loop.
    stage_factors, final_factor = _if_rk3_factors(decay, dt)

    def advance(state: MHD3DState, count: int) -> MHD3DState:
        return checkpointed_steps(
            lambda carry: _if_rk3_step_with_factors(
                carry, nonlinear, dt, stage_factors, final_factor
            ),
            state,
            count,
            checkpoint,
        )

    def chunk_body(carry: MHD3DState, _: None) -> tuple[MHD3DState, MHD3DState]:
        advanced = advance(carry, save_every)
        return advanced, advanced

    state_final, saved = jax.lax.scan(chunk_body, state0, None, length=chunks)
    times = t0 + dt * save_every * jnp.arange(1, chunks + 1)
    if remainder:
        state_final = advance(state_final, remainder)
        saved = jax.tree.map(
            lambda tail, last: jnp.concatenate([tail, last[None]], axis=0),
            saved,
            state_final,
        )
        times = jnp.concatenate([times, jnp.asarray([t0 + dt * steps])])
    return MHD3DTrajectory(times=times, states=saved)
