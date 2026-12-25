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


class ChunkedRun(NamedTuple):
    """Saved times and per-chunk outputs of :func:`run_chunks`.

    ``dt_warning`` is the text of the time-step warning, or None.
    """

    times: Array
    states: list[Any]
    extras: list[Any]
    compile_seconds: float
    run_seconds: float
    dt_warning: str | None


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

    Raises:
        FloatingPointError: A saved state is not finite and ``stop`` is set.
    """

    def chunk(carry: Any, count: int):
        carry, state, extra = advance(carry, count)
        finite = jnp.all(jnp.stack([jnp.isfinite(leaf).all() for leaf in jax.tree.leaves(state)]))
        return carry, state, extra, finite, stable_dt(state) if stable_dt else jnp.inf

    stride = min(save_every, steps)
    counts = [stride] * (steps // stride) + [steps % stride] * bool(steps % stride)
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
    states, extras, step, dt_warning = [], [], 0, None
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
        if stop and not bool(finite):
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
    return ChunkedRun(
        times=dt * jnp.asarray(np.cumsum(counts)),
        states=states,
        extras=extras,
        compile_seconds=compile_seconds,
        run_seconds=time.perf_counter() - start,
        dt_warning=dt_warning,
    )


def stack_states(states: list[Any], axis: int = 0) -> Any:
    """Stack saved states along a new time axis."""
    return jax.tree.map(lambda *leaves: jnp.stack(leaves, axis=axis), *states)


def require_finite_energy(energy: Any, dt_warning: str | None) -> None:
    """Raise when finite fields have grown so large that their energy overflows."""
    if not math.isfinite(float(energy)):
        advice = dt_warning or "Reduce dt."
        raise FloatingPointError(f"the final energy is {float(energy)}. {advice}")
