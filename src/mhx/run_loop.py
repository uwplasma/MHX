"""The chunked time loop shared by the ``Simulation`` run paths."""

from __future__ import annotations

import math
import time
import warnings
from collections.abc import Callable
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array
from rich.console import Console

from mhx._checks import is_known


class ChunkedRun(NamedTuple):
    """Saved times, stacked states and joined extra outputs of :func:`run_chunks`.

    ``finite`` tells whether every saved state is finite, and ``unstable_dt`` whether
    ``dt`` was above the stability estimate. ``dt_warning`` is the text of the
    time-step warning, or None. A traced run has no such text.
    """

    times: Array
    states: Any
    extras: Any
    compile_seconds: float
    run_seconds: float
    dt_warning: str | None
    finite: bool | Array
    unstable_dt: bool | Array


def _all_finite(state: Any) -> Array:
    return jnp.all(jnp.stack([jnp.isfinite(leaf).all() for leaf in jax.tree.leaves(state)]))


def run_chunks(
    advance: Callable[[Any, int], tuple[Any, Any, Any]],
    carry: Any,
    initial_state: Any,
    *,
    dt: float,
    steps: int,
    save_every: int,
    stable_dt: Callable[[Any], Array] | None = None,
    stop: bool = True,
    verbose: bool = False,
    traced: bool = False,
    axis: int = 0,
) -> ChunkedRun:
    """Run one compiled chunk per saved state and check each on the host.

    Args:
        advance: Maps ``(carry, count)`` to the carry after ``count`` steps, the
            state to save, and any extra output.
        carry: Initial value of the carry.
        initial_state: State at the start, in the form that ``advance`` saves.
        dt: Time step.
        steps: Number of steps.
        save_every: Steps per chunk. The last chunk may be shorter.
        stable_dt: Estimated largest stable step for a saved state. A larger
            ``dt`` gives one warning, and the run continues.
        stop: Raise when a saved state is not finite.
        verbose: Print about 20 progress lines from process 0.
        traced: Set when ``advance`` or ``carry`` holds traced values, as inside
            ``jax.grad``. The run then raises, warns and prints nothing, and has no
            timings. ``finite`` and ``unstable_dt`` are traced.
        axis: Position of the time axis in the saved states of an untraced run.

    Raises:
        FloatingPointError: A saved state is not finite and ``stop`` is set.
    """

    def chunk(carry: Any, count: int):
        carry, state, extra = advance(carry, count)
        limit = stable_dt(state) if stable_dt else jnp.inf
        return carry, state, extra, _all_finite(state), limit

    stride = min(save_every, steps)
    counts = [stride] * (steps // stride) + [steps % stride] * bool(steps % stride)
    if traced:
        return _run_traced(chunk, carry, initial_state, dt, counts, stable_dt)
    # A chunk returns its carry with the sharding it received, because the next
    # compiled chunk accepts no other.
    carry = jax.tree.map(jnp.asarray, carry)
    shardings = jax.tree.map(lambda leaf: leaf.sharding, carry)
    program = jax.jit(
        chunk, static_argnums=1, out_shardings=(shardings, None, None, None, None)
    )
    start = time.perf_counter()
    executables = {
        count: program.lower(carry, count).compile()
        for count in sorted(set(counts))
    }
    limit = float(jax.jit(stable_dt)(initial_state)) if stable_dt else math.inf
    compile_seconds = time.perf_counter() - start

    report_every = max(1, len(counts) // 20)
    verbose = verbose and jax.process_index() == 0
    states, extras, step, dt_warning, all_finite = [], [], 0, None, True
    start = time.perf_counter()
    for index, count in enumerate(counts):
        if dt > limit and dt_warning is None:
            dt_warning = (
                f"UNSTABLE TIME STEP: dt = {dt:g} is above the estimated stability limit "
                f"{limit:.3g} at t = {step * dt:.6g}. The run can blow up, and finite results "
                f"can be wrong. Set dt to {0.99 * limit:.3g} or less."
            )
            warnings.warn(dt_warning, RuntimeWarning, stacklevel=3)
            if verbose:
                Console().print(dt_warning, style="bold red", soft_wrap=True)
        carry, state, extra, finite, limit = executables[count](carry)
        step, limit = step + count, float(limit)
        all_finite = all_finite and bool(finite)
        if stop and not all_finite:
            raise FloatingPointError(
                f"non-finite fields at step {step} (t = {step * dt:.6g}); the last finite "
                f"state is at t = {(step - count) * dt:.6g}. {dt_warning or 'Reduce dt.'}"
            )
        states.append(state)
        extras.append(extra)
        if verbose and (index % report_every == 0 or step == steps):
            Console().print(
                f"step {step}/{steps}  t = {step * dt:.6g}  "
                f"{time.perf_counter() - start:.2f} s"
            )
    if verbose and dt_warning:
        Console().print(dt_warning, style="bold red", soft_wrap=True)
    run_seconds = time.perf_counter() - start
    return ChunkedRun(
        times=dt * jnp.asarray(np.cumsum(counts)),
        states=jax.tree.map(lambda *leaves: jnp.stack(leaves, axis=axis), *states),
        extras=jax.tree.map(lambda *leaves: jnp.concatenate(leaves), *extras),
        compile_seconds=compile_seconds,
        run_seconds=run_seconds,
        dt_warning=dt_warning,
        finite=all_finite,
        unstable_dt=dt_warning is not None,
    )


def _run_traced(
    chunk: Callable,
    carry: Any,
    initial_state: Any,
    dt: float,
    counts: list[int],
    stable_dt: Callable[[Any], Array] | None,
) -> ChunkedRun:
    """Scan over the equal chunks, then append a shorter last one.

    Ahead-of-time compiled programs do not accept traced values.
    """
    stride, tail = counts[0], counts[-1]
    full = len(counts) - (tail != stride)

    def body(carry: Any, _: None):
        carry, *saved = chunk(carry, stride)
        return carry, saved

    carry, (states, extras, finite, limits) = jax.lax.scan(body, carry, length=full)
    extras = jax.tree.map(lambda leaf: leaf.reshape(-1, *leaf.shape[2:]), extras)
    first_limit = stable_dt(initial_state) if stable_dt else jnp.inf
    if tail != stride:
        _, state, extra, tail_finite, _ = chunk(carry, tail)
        states = jax.tree.map(lambda a, b: jnp.concatenate((a, b[None])), states, state)
        extras = jax.tree.map(lambda a, b: jnp.concatenate((a, b)), extras, extra)
        finite = jnp.append(finite, tail_finite)
    else:
        limits = limits[:-1]  # No step starts from the last state.
    return ChunkedRun(
        # Known even inside jax.jit, so diagnostics can select times.
        times=np.asarray(dt * np.cumsum(counts), dtype=jnp.result_type(float)),
        states=states,
        extras=extras,
        compile_seconds=math.nan,
        run_seconds=math.nan,
        dt_warning=None,
        finite=finite.all(),
        unstable_dt=(dt > first_limit) | jnp.any(dt > limits),
    )


def require_finite_energy(energy: Any, dt_warning: str | None) -> None:
    """Raise when finite fields have grown so large that their energy overflows."""
    if is_known(energy) and not math.isfinite(float(energy)):
        advice = dt_warning or "Reduce dt."
        raise FloatingPointError(f"the final energy is {float(energy)}. {advice}")
