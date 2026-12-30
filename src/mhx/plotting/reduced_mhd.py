"""Plotting helpers for reduced-MHD outputs."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from mhx.diagnostics import trajectory_energies, trajectory_mode_amplitude
from mhx.state import ReducedMHDState, ReducedMHDTrajectory


def plot_energy_history(
    trajectory: ReducedMHDTrajectory,
    *,
    lengths: tuple[float, float],
    path: str | Path,
) -> Path:
    """Plot magnetic, kinetic, and total energy time histories."""
    import matplotlib.pyplot as plt

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    energies = trajectory_energies(trajectory, lengths=lengths)
    fig, ax = plt.subplots(figsize=(6.0, 4.0), constrained_layout=True)
    ax.plot(energies["time"], energies["magnetic"], label=r"$E_B$")
    ax.plot(energies["time"], energies["kinetic"], label=r"$E_K$")
    ax.plot(energies["time"], energies["total"], label=r"$E$")
    ax.set_xlabel("time")
    ax.set_ylabel("mean energy")
    ax.set_title("Reduced-MHD energy history")
    ax.legend(frameon=False)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path


def plot_flux_contours(
    state: ReducedMHDState,
    *,
    path: str | Path,
    x: np.ndarray | None = None,
    y: np.ndarray | None = None,
) -> Path:
    """Plot final magnetic flux contours."""
    import matplotlib.pyplot as plt

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.0, 4.5), constrained_layout=True)
    psi = np.asarray(state.psi)
    if x is None or y is None:
        contours = ax.contour(psi, levels=20, linewidths=0.8)
        ax.set_xlabel("grid x-index")
        ax.set_ylabel("grid y-index")
    else:
        x_mesh, y_mesh = np.meshgrid(np.asarray(x), np.asarray(y), indexing="ij")
        contours = ax.contour(x_mesh, y_mesh, psi, levels=20, linewidths=0.8)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
    ax.clabel(contours, inline=True, fontsize=6)
    ax.set_title("Final magnetic flux")
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path


def plot_mode_amplitude(
    trajectory: ReducedMHDTrajectory,
    *,
    mode: tuple[int, int],
    path: str | Path,
) -> Path:
    """Plot a Fourier mode-amplitude time history."""
    import matplotlib.pyplot as plt

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    amplitudes = trajectory_mode_amplitude(trajectory, mode=mode)
    fig, ax = plt.subplots(figsize=(6.0, 4.0), constrained_layout=True)
    ax.semilogy(trajectory.times, amplitudes)
    ax.set_xlabel("time")
    ax.set_ylabel(r"$|\hat\psi_{k_x,k_y}|$")
    ax.set_title(f"Mode amplitude k={mode}")
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path


def plot_flux_gif(
    trajectory: ReducedMHDTrajectory,
    *,
    path: str | Path,
    extent: tuple[float, float, float, float] | None = None,
    duration: float = 0.15,
) -> Path:
    """Write an animated GIF of saved magnetic-flux frames."""
    import imageio.v2 as imageio
    import matplotlib.pyplot as plt

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frames = []
    psi_values = np.asarray(trajectory.states.psi)
    vmin = float(np.min(psi_values))
    vmax = float(np.max(psi_values))
    for index, psi in enumerate(psi_values):
        fig, ax = plt.subplots(figsize=(4.5, 4.0), constrained_layout=True)
        image = ax.imshow(
            psi.T,
            origin="lower",
            cmap="viridis",
            vmin=vmin,
            vmax=vmax,
            extent=extent,
        )
        ax.set_title(f"Magnetic flux frame {index}")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        fig.colorbar(image, ax=ax, shrink=0.8)
        fig.canvas.draw()
        frame = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
        frames.append(frame)
        plt.close(fig)
    imageio.mimsave(output_path, frames, duration=duration)
    return output_path


def plot_current_density_gif(
    trajectory: ReducedMHDTrajectory,
    *,
    path: str | Path,
    extent: tuple[float, float, float, float] | None = None,
    lengths: tuple[float, float] = (2.0 * np.pi, 2.0 * np.pi),
    duration: float = 0.15,
) -> Path:
    """Write an animated GIF of saved out-of-plane current-density frames."""
    import imageio.v2 as imageio
    import matplotlib.pyplot as plt

    from mhx.equations.reduced_mhd import current_density

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    current_values = np.asarray(
        [np.asarray(current_density(psi, lengths=lengths)) for psi in trajectory.states.psi]
    )
    vmax = float(np.max(np.abs(current_values)))
    vmax = max(vmax, np.finfo(np.float64).eps)
    frames = []
    for index, current in enumerate(current_values):
        fig, ax = plt.subplots(figsize=(4.5, 4.0), constrained_layout=True)
        image = ax.imshow(
            current.T,
            origin="lower",
            cmap="RdBu_r",
            vmin=-vmax,
            vmax=vmax,
            extent=extent,
        )
        ax.set_title(f"Current density frame {index}")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        fig.colorbar(image, ax=ax, shrink=0.8)
        fig.canvas.draw()
        frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        plt.close(fig)
    imageio.mimsave(output_path, frames, duration=duration)
    return output_path


def plot_decay_amplitude(times, numerical, exact, *, path: str | Path) -> Path:
    """Plot exact and numerical resistive-decay mode amplitudes."""
    import matplotlib.pyplot as plt

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.2, 4.0), constrained_layout=True)
    ax.semilogy(np.asarray(times), np.asarray(numerical), "o", label="MHX RK4")
    ax.semilogy(np.asarray(times), np.asarray(exact), "-", label=r"exact $A_0 e^{-\eta k^2 t}$")
    ax.set_xlabel("time")
    ax.set_ylabel(r"$|\hat\psi_k|$")
    ax.set_title("Exact resistive decay gate")
    ax.legend(frameon=False)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def plot_decay_relative_error(
    times,
    amplitude_error,
    energy_error,
    *,
    path: str | Path,
) -> Path:
    """Plot relative errors for exact resistive-decay validation."""
    import matplotlib.pyplot as plt

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.2, 4.0), constrained_layout=True)
    ax.semilogy(np.asarray(times), np.asarray(amplitude_error), "o-", label="amplitude")
    ax.semilogy(np.asarray(times), np.asarray(energy_error), "s-", label="energy")
    ax.set_xlabel("time")
    ax.set_ylabel("relative error")
    ax.set_title("Resistive decay numerical error")
    ax.legend(frameon=False)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def plot_decay_energy(times, numerical, exact, *, path: str | Path) -> Path:
    """Plot exact and numerical magnetic-energy decay."""
    import matplotlib.pyplot as plt

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.2, 4.0), constrained_layout=True)
    ax.semilogy(np.asarray(times), np.asarray(numerical), "o", label="MHX RK4")
    ax.semilogy(np.asarray(times), np.asarray(exact), "-", label=r"exact $E_0 e^{-2\eta k^2 t}$")
    ax.set_xlabel("time")
    ax.set_ylabel(r"$E_B$")
    ax.set_title("Magnetic-energy decay")
    ax.legend(frameon=False)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def plot_fkr_scaling(lundquist, gamma, inner_width, *, path: str | Path) -> Path:
    """Plot FKR constant-psi tearing scalings."""
    import matplotlib.pyplot as plt

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    s_values = np.asarray(lundquist)
    fig, ax = plt.subplots(figsize=(6.4, 4.3), constrained_layout=True)
    ax.loglog(s_values, np.asarray(gamma), "o-", label=r"$\gamma\tau_a \sim S_a^{-3/5}$")
    ax.loglog(s_values, np.asarray(inner_width), "s-", label=r"$\delta/a \sim S_a^{-2/5}$")
    ax.set_xlabel(r"local Lundquist number $S_a$")
    ax.set_ylabel("dimensionless scaling")
    ax.set_title(r"FKR constant-$\psi$ scaling gate")
    ax.legend(frameon=False)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def plot_fkr_validity_window(
    ka,
    gamma,
    constant_psi_product,
    *,
    max_constant_psi_product: float,
    path: str | Path,
) -> Path:
    """Plot a constant-psi FKR regime-window diagnostic."""
    import matplotlib.pyplot as plt

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ka_values = np.asarray(ka)
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8), constrained_layout=True)
    axes[0].plot(ka_values, np.asarray(gamma), "o-", color="#3266a8")
    axes[0].set_xlabel(r"$ka$")
    axes[0].set_ylabel(r"$\gamma\tau_a$")
    axes[0].set_title(r"FKR growth estimate")
    axes[1].semilogy(
        ka_values,
        np.asarray(constant_psi_product),
        "s-",
        color="#8c4fb4",
        label=r"$\Delta'\delta$",
    )
    axes[1].axhline(
        max_constant_psi_product,
        color="black",
        linestyle="--",
        linewidth=1.0,
        label="gate",
    )
    axes[1].set_xlabel(r"$ka$")
    axes[1].set_ylabel(r"constant-$\psi$ product")
    axes[1].set_title(r"FKR validity gate")
    axes[1].legend(frameon=False)
    fig.suptitle(r"Constant-$\psi$ tearing regime window")
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def plot_fkr_growth_rate_validation(
    lundquist,
    gamma_vs_lundquist,
    ka,
    delta_prime,
    gamma_vs_delta_prime,
    gamma_relative_error,
    *,
    max_gamma_relative_error: float,
    path: str | Path,
) -> Path:
    """Plot the FKR growth-rate scaling validation."""
    import matplotlib.pyplot as plt

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    s_values = np.asarray(lundquist)
    gamma_s = np.asarray(gamma_vs_lundquist)
    ka_values = np.asarray(ka)
    delta_prime_values = np.asarray(delta_prime)
    gamma_delta = np.asarray(gamma_vs_delta_prime)
    relative_error = np.asarray(gamma_relative_error)
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.8), constrained_layout=True)
    axes[0].loglog(s_values, gamma_s, "o-", color="#3266a8", label="assembled FKR")
    reference = gamma_s[0] * (s_values / s_values[0]) ** (-3.0 / 5.0)
    axes[0].loglog(s_values, reference, "--", color="black", label=r"$S_a^{-3/5}$")
    axes[0].set_xlabel(r"$S_a$")
    axes[0].set_ylabel(r"$\gamma\tau_a$")
    axes[0].set_title("Lundquist scaling")
    axes[0].legend(frameon=False)

    normalized = gamma_delta / (ka_values ** (2.0 / 5.0))
    axes[1].loglog(delta_prime_values, normalized, "s-", color="#4b8f5a")
    reference_delta = normalized[0] * (delta_prime_values / delta_prime_values[0]) ** (
        4.0 / 5.0
    )
    axes[1].loglog(
        delta_prime_values,
        reference_delta,
        "--",
        color="black",
        label=r"$(\Delta'a)^{4/5}$",
    )
    axes[1].set_xlabel(r"numerical $\Delta'a$")
    axes[1].set_ylabel(r"$\gamma\tau_a/(ka)^{2/5}$")
    axes[1].set_title(r"$\Delta'$ response")
    axes[1].legend(frameon=False)

    axes[2].semilogy(ka_values, relative_error, "o-", color="#8c4fb4")
    axes[2].axhline(
        max_gamma_relative_error,
        color="black",
        linestyle="--",
        linewidth=1.0,
        label="gate",
    )
    axes[2].set_xlabel(r"$ka$")
    axes[2].set_ylabel("relative growth error")
    axes[2].set_title("Numerical Δ′ propagation")
    axes[2].legend(frameon=False)
    fig.suptitle(r"FKR constant-$\psi$ growth-rate gate")
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def plot_harris_delta_prime(
    ka,
    numerical_delta_prime,
    analytic_delta_prime,
    relative_error,
    *,
    max_relative_error: float,
    path: str | Path,
) -> Path:
    """Plot numerical Harris-sheet outer-region Delta-prime validation."""
    import matplotlib.pyplot as plt

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ka_values = np.asarray(ka)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), constrained_layout=True)
    axes[0].plot(
        ka_values,
        np.asarray(analytic_delta_prime),
        "-",
        color="black",
        label=r"analytic $2[(ka)^{-1}-ka]$",
    )
    axes[0].plot(
        ka_values,
        np.asarray(numerical_delta_prime),
        "o",
        color="#3266a8",
        label="numerical outer solve",
    )
    axes[0].set_xlabel(r"$ka$")
    axes[0].set_ylabel(r"$\Delta' a$")
    axes[0].set_title("Harris-sheet outer matching")
    axes[0].legend(frameon=False)
    axes[1].semilogy(ka_values, np.asarray(relative_error), "o-", color="#8c4fb4")
    axes[1].axhline(
        max_relative_error,
        color="black",
        linestyle="--",
        linewidth=1.0,
        label="gate",
    )
    axes[1].set_xlabel(r"$ka$")
    axes[1].set_ylabel("relative error")
    axes[1].set_title(r"Numerical $\Delta'$ error")
    axes[1].legend(frameon=False)
    fig.suptitle(r"FKR Harris-sheet $\Delta'$ gate")
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def plot_linear_tearing_eigenvalue_validation(
    dx,
    growth_rates,
    fitted_growth_rates,
    *,
    reference_growth_rate: float,
    extrapolated_growth_rate: float,
    spectrum,
    selected_eigenvalue: complex,
    coordinate,
    flux_eigenfunction,
    streamfunction_imag,
    path: str | Path,
) -> Path:
    """Plot the direct Harris-sheet tearing eigenvalue validation."""
    import matplotlib.pyplot as plt

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dx_values = np.asarray(dx)
    growth = np.asarray(growth_rates)
    fitted = np.asarray(fitted_growth_rates)
    spectrum_values = np.asarray(spectrum)
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 3.9), constrained_layout=True)

    axes[0].plot(dx_values**2, growth, "o", color="#3266a8", label="dense FD eigenvalue")
    order = np.argsort(dx_values**2)
    axes[0].plot(dx_values[order] ** 2, fitted[order], "-", color="#4b8f5a", label="linear in Δx²")
    axes[0].axhline(
        reference_growth_rate,
        color="black",
        linestyle="--",
        linewidth=1.0,
        label="literature",
    )
    axes[0].axhline(
        extrapolated_growth_rate,
        color="#8c4fb4",
        linestyle=":",
        linewidth=1.4,
        label="Δx→0",
    )
    axes[0].set_xlabel(r"$\Delta x^2$")
    axes[0].set_ylabel(r"growth rate $\gamma$")
    axes[0].set_title("Grid extrapolation")
    axes[0].legend(frameon=False, fontsize=8)

    axes[1].scatter(spectrum_values.real, spectrum_values.imag, s=8, alpha=0.55, color="#3266a8")
    axes[1].scatter(
        [selected_eigenvalue.real],
        [selected_eigenvalue.imag],
        marker="x",
        s=58,
        color="#b54a4a",
        label="tearing mode",
    )
    axes[1].axhline(0.0, color="0.85", linewidth=0.8)
    axes[1].axvline(0.0, color="0.85", linewidth=0.8)
    axes[1].set_xlabel(r"$\operatorname{Re}\lambda$")
    axes[1].set_ylabel(r"$\operatorname{Im}\lambda$")
    axes[1].set_title("Selected spectrum")
    axes[1].legend(frameon=False, fontsize=8)

    axes[2].plot(coordinate, flux_eigenfunction, color="#3266a8", label=r"$b(x)$")
    axes[2].plot(coordinate, streamfunction_imag, color="#8c4fb4", label=r"$\operatorname{Im}u(x)$")
    axes[2].axhline(0.0, color="0.85", linewidth=0.8)
    axes[2].axvline(0.0, color="0.85", linewidth=0.8)
    axes[2].set_xlabel(r"$x/a$")
    axes[2].set_ylabel("normalized eigenfunction")
    axes[2].set_title("Tearing parity")
    axes[2].legend(frameon=False, fontsize=8)

    fig.suptitle("Direct Harris-sheet tearing eigenvalue gate")
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def plot_linear_tearing_dispersion_validation(
    wavenumber,
    growth_rate,
    residual_norm,
    *,
    reference_wavenumber: float,
    reference_growth_rate: float,
    max_residual_norm: float,
    path: str | Path,
) -> Path:
    """Plot the finite-domain Harris-sheet tearing dispersion validation."""
    import matplotlib.pyplot as plt

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    k_values = np.asarray(wavenumber)
    growth_values = np.asarray(growth_rate)
    residual_values = np.asarray(residual_norm)
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.9), constrained_layout=True)

    axes[0].plot(k_values, growth_values, "o-", color="#3266a8", label="selected branch")
    axes[0].scatter(
        [reference_wavenumber],
        [reference_growth_rate],
        marker="x",
        s=64,
        color="#b54a4a",
        label="literature anchor",
    )
    axes[0].axhline(0.0, color="0.7", linewidth=0.8)
    axes[0].axvline(1.0, color="black", linestyle="--", linewidth=1.0, label=r"$ka=1$")
    axes[0].set_xlabel(r"$ka$")
    axes[0].set_ylabel(r"$\operatorname{Re}\lambda$")
    axes[0].set_title("Growth branch")
    axes[0].legend(frameon=False, fontsize=8)

    axes[1].semilogy(k_values, residual_values, "s-", color="#8c4fb4", label="residual")
    axes[1].axhline(max_residual_norm, color="black", linestyle="--", linewidth=1.0, label="gate")
    axes[1].set_xlabel(r"$ka$")
    axes[1].set_ylabel(r"$\|Lv-\lambda v\|_2/\|v\|_2$")
    axes[1].set_title("Dense eigenpair residual")
    axes[1].legend(frameon=False, fontsize=8)

    fig.suptitle("Finite-domain Harris-sheet tearing dispersion gate")
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def plot_linear_tearing_layer_validation(
    lundquist,
    growth_rate,
    stream_half_width,
    current_half_width,
    flux_half_width,
    residual_norm,
    *,
    selected_coordinate,
    selected_flux_eigenfunction,
    selected_streamfunction_imag,
    selected_current_density,
    stream_width_slope: float,
    growth_rate_slope: float,
    max_residual_norm: float,
    path: str | Path,
) -> Path:
    """Plot the Harris-sheet tearing eigenfunction localization gate."""
    import matplotlib.pyplot as plt

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    s_values = np.asarray(lundquist)
    growth_values = np.asarray(growth_rate)
    stream_width_values = np.asarray(stream_half_width)
    current_width_values = np.asarray(current_half_width)
    flux_width_values = np.asarray(flux_half_width)
    residual_values = np.asarray(residual_norm)
    coordinate = np.asarray(selected_coordinate)

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.0), constrained_layout=True)
    axes[0, 0].loglog(s_values, growth_values, "o-", color="#3266a8")
    axes[0, 0].set_xlabel(r"$S$")
    axes[0, 0].set_ylabel(r"$\operatorname{Re}\lambda$")
    axes[0, 0].set_title(rf"Growth trend, slope {growth_rate_slope:.2f}")

    axes[0, 1].loglog(
        s_values,
        stream_width_values,
        "o-",
        color="#8c4fb4",
        label=r"flow half width",
    )
    axes[0, 1].loglog(
        s_values,
        current_width_values,
        "s-",
        color="#4b8f5a",
        label=r"current half width",
    )
    axes[0, 1].loglog(
        s_values,
        flux_width_values,
        "^-",
        color="#b58b3b",
        label=r"flux half width",
    )
    axes[0, 1].set_xlabel(r"$S$")
    axes[0, 1].set_ylabel(r"half-maximum width")
    axes[0, 1].set_title(rf"Layer narrowing, flow slope {stream_width_slope:.2f}")
    axes[0, 1].legend(frameon=False, fontsize=8, loc="center right", bbox_to_anchor=(1.0, 0.74))

    axes[1, 0].plot(
        coordinate,
        np.asarray(selected_flux_eigenfunction),
        color="#3266a8",
        label=r"$b(x)$",
    )
    axes[1, 0].plot(
        coordinate,
        np.asarray(selected_streamfunction_imag),
        color="#8c4fb4",
        label=r"$\operatorname{Im}u(x)$",
    )
    axes[1, 0].plot(
        coordinate,
        np.asarray(selected_current_density),
        color="#4b8f5a",
        label=r"$-\left(d_x^2-k^2\right)b$",
    )
    axes[1, 0].axhline(0.0, color="0.85", linewidth=0.8)
    axes[1, 0].axvline(0.0, color="0.85", linewidth=0.8)
    axes[1, 0].set_xlabel(r"$x/a$")
    axes[1, 0].set_ylabel("normalized profile")
    axes[1, 0].set_title("Reference eigenfunction localization")
    axes[1, 0].legend(frameon=False, fontsize=8)

    axes[1, 1].semilogy(s_values, residual_values, "s-", color="#8c4fb4", label="residual")
    axes[1, 1].axhline(
        max_residual_norm,
        color="black",
        linestyle="--",
        linewidth=1.0,
        label="gate",
    )
    axes[1, 1].set_xlabel(r"$S$")
    axes[1, 1].set_ylabel(r"$\|Lv-\lambda v\|_2/\|v\|_2$")
    axes[1, 1].set_title("Dense eigenpair residual")
    axes[1, 1].legend(frameon=False, fontsize=8)

    fig.suptitle("Harris-sheet tearing eigenfunction layer gate")
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def plot_linear_tearing_timedomain_validation(
    times,
    amplitude,
    exact_amplitude,
    relative_amplitude_error,
    *,
    expected_growth_rate: float,
    fitted_growth_rate: float,
    max_relative_amplitude_error: float,
    path: str | Path,
) -> Path:
    """Plot the Harris-sheet tearing time-domain eigenmode replay gate."""
    import matplotlib.pyplot as plt

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    time_values = np.asarray(times)
    amplitude_values = np.asarray(amplitude)
    exact_values = np.asarray(exact_amplitude)
    error_values = np.asarray(relative_amplitude_error)
    fitted_values = amplitude_values[0] * np.exp(fitted_growth_rate * time_values)

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 3.9), constrained_layout=True)
    axes[0].semilogy(time_values, amplitude_values, "o", markersize=3.0, label="RK4 replay")
    axes[0].semilogy(time_values, exact_values, "-", label=r"$\exp(\gamma t)$")
    axes[0].set_xlabel("time")
    axes[0].set_ylabel(r"$\|q(t)\|_2/\|q(0)\|_2$")
    axes[0].set_title("Eigenmode amplitude")
    axes[0].legend(frameon=False, fontsize=8)

    axes[1].plot(time_values, np.log(amplitude_values), "o", markersize=3.0, label="measured")
    axes[1].plot(time_values, np.log(fitted_values), "-", label="fit")
    axes[1].set_xlabel("time")
    axes[1].set_ylabel(r"$\log \|q(t)\|_2$")
    axes[1].set_title(
        rf"$\gamma_\mathrm{{eig}}={expected_growth_rate:.5f}$, "
        rf"$\gamma_\mathrm{{fit}}={fitted_growth_rate:.5f}$"
    )
    axes[1].legend(frameon=False, fontsize=8)

    axes[2].semilogy(time_values, error_values, "s-", markersize=3.0, color="#8c4fb4")
    axes[2].axhline(
        max_relative_amplitude_error,
        color="black",
        linestyle="--",
        linewidth=1.0,
        label="gate",
    )
    axes[2].set_xlabel("time")
    axes[2].set_ylabel("relative amplitude error")
    axes[2].set_title("RK4 versus exact eigen-growth")
    axes[2].legend(frameon=False, fontsize=8)

    fig.suptitle("Time-domain Harris-sheet tearing eigenmode replay")
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def plot_linearized_rhs_errors(
    component_names,
    relative_errors,
    *,
    max_relative_error: float,
    path: str | Path,
) -> Path:
    """Plot JVP versus finite-difference linearized-RHS relative errors."""
    import matplotlib.pyplot as plt

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    names = list(component_names)
    errors = np.asarray(relative_errors)
    fig, ax = plt.subplots(figsize=(6.2, 4.0), constrained_layout=True)
    ax.semilogy(names, errors, "o", color="#3266a8")
    ax.axhline(
        max_relative_error,
        color="black",
        linestyle="--",
        linewidth=1.0,
        label="gate",
    )
    ax.set_ylabel("relative L2 error")
    ax.set_title("Linearized RHS JVP consistency")
    ax.legend(frameon=False)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def plot_diffusion_eigenvalue_error(
    quantities,
    values,
    thresholds,
    *,
    path: str | Path,
) -> Path:
    """Plot diffusion eigenvalue benchmark errors and gates."""
    import matplotlib.pyplot as plt

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    names = list(quantities)
    positions = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(6.2, 4.0), constrained_layout=True)
    ax.semilogy(positions, np.asarray(values), "o", color="#3266a8", label="measured")
    ax.semilogy(positions, np.asarray(thresholds), "x", color="#8c4fb4", label="gate")
    ax.set_xticks(positions, labels=names)
    ax.set_ylabel("absolute / relative error")
    ax.set_title("Matrix-free diffusion eigenvalue gate")
    ax.legend(frameon=False)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def plot_power_iteration_history(
    iterations,
    rayleigh_history,
    residual_history,
    *,
    expected_eigenvalue: float,
    path: str | Path,
) -> Path:
    """Plot power-iteration Rayleigh quotient and eigen-residual histories."""
    import matplotlib.pyplot as plt

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    steps = np.asarray(iterations)
    rayleigh_values = np.asarray(rayleigh_history)
    residual_values = np.asarray(residual_history)
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8), constrained_layout=True)
    axes[0].plot(steps, rayleigh_values, "o-", color="#3266a8")
    axes[0].axhline(expected_eigenvalue, color="black", linestyle="--", linewidth=1.0)
    axes[0].set_xlabel("iteration")
    axes[0].set_ylabel("Rayleigh quotient")
    axes[0].set_title("Dominant eigenvalue estimate")
    axes[1].semilogy(steps, residual_values, "s-", color="#8c4fb4")
    axes[1].set_xlabel("iteration")
    axes[1].set_ylabel("relative residual")
    axes[1].set_title("Eigen-residual")
    fig.suptitle("Power-iteration smoke benchmark")
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def plot_arnoldi_ritz_values(
    expected_eigenvalues,
    ritz_values,
    residual_estimates,
    *,
    path: str | Path,
) -> Path:
    """Plot Arnoldi Ritz values and residual estimates for validation."""
    import matplotlib.pyplot as plt

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    expected = np.asarray(expected_eigenvalues)
    measured = np.asarray(ritz_values)
    residuals = np.asarray(residual_estimates)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), constrained_layout=True)
    axes[0].scatter(expected.real, expected.imag, marker="x", color="black", label="expected")
    axes[0].scatter(measured.real, measured.imag, marker="o", color="#3266a8", label="Ritz")
    axes[0].axhline(0.0, color="0.8", linewidth=0.8)
    axes[0].axvline(0.0, color="0.8", linewidth=0.8)
    axes[0].set_xlabel(r"$\operatorname{Re}\lambda$")
    axes[0].set_ylabel(r"$\operatorname{Im}\lambda$")
    axes[0].set_title("Fixture spectrum")
    axes[0].legend(frameon=False)
    axes[1].semilogy(np.arange(1, residuals.size + 1), residuals, "o-", color="#8c4fb4")
    axes[1].set_xlabel("Ritz value index")
    axes[1].set_ylabel("Arnoldi residual estimate")
    axes[1].set_title("Ritz residual estimates")
    fig.suptitle("Arnoldi matrix-free eigensolver gate")
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def plot_reduced_mhd_eigenmode_errors(
    quantities,
    values,
    thresholds,
    *,
    path: str | Path,
) -> Path:
    """Plot reduced-MHD linear eigenmode validation errors and gates."""
    import matplotlib.pyplot as plt

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    names = list(quantities)
    positions = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(6.8, 4.0), constrained_layout=True)
    ax.semilogy(positions, np.asarray(values), "o", color="#3266a8", label="measured")
    ax.semilogy(positions, np.asarray(thresholds), "x", color="#8c4fb4", label="gate")
    ax.set_xticks(positions, labels=names, rotation=15, ha="right")
    ax.set_ylabel("absolute / relative error")
    ax.set_title("Reduced-MHD linear eigenmode gate")
    ax.legend(frameon=False)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def plot_cosine_equilibrium_linearization_errors(
    quantities,
    values,
    thresholds,
    *,
    path: str | Path,
) -> Path:
    """Plot nonzero-equilibrium reduced-MHD linearization errors and gates."""
    import matplotlib.pyplot as plt

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    names = list(quantities)
    positions = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(7.6, 4.1), constrained_layout=True)
    ax.semilogy(positions, np.asarray(values), "o", color="#3266a8", label="measured")
    ax.semilogy(positions, np.asarray(thresholds), "x", color="#8c4fb4", label="gate")
    ax.set_xticks(positions, labels=names, rotation=18, ha="right")
    ax.set_ylabel("relative L2 error")
    ax.set_title(r"Nonzero-equilibrium JVP gate for $\psi_0=A\cos y$")
    ax.legend(frameon=False)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def plot_periodic_current_sheet_spectrum(
    eigenvalues,
    *,
    selected_eigenvalue: complex,
    max_allowed_real_part: float,
    residual_norm: float,
    max_residual_norm: float,
    path: str | Path,
) -> Path:
    """Plot the tiny dense spectrum for the periodic current-sheet gate."""
    import matplotlib.pyplot as plt

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    values = np.asarray(eigenvalues)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.9), constrained_layout=True)
    axes[0].scatter(values.real, values.imag, s=14, alpha=0.72, color="#3266a8")
    axes[0].scatter(
        [selected_eigenvalue.real],
        [selected_eigenvalue.imag],
        s=52,
        marker="x",
        color="#b54a4a",
        label="selected mode",
    )
    axes[0].axvline(
        max_allowed_real_part,
        color="black",
        linestyle="--",
        linewidth=1.0,
        label="non-gauge gate",
    )
    axes[0].axhline(0.0, color="0.85", linewidth=0.8)
    axes[0].axvline(0.0, color="0.85", linewidth=0.8)
    axes[0].set_xlabel(r"$\operatorname{Re}\lambda$")
    axes[0].set_ylabel(r"$\operatorname{Im}\lambda$")
    axes[0].set_title(r"Linear spectrum around $\psi_0=\cos y$")
    axes[0].legend(frameon=False)
    axes[1].semilogy(
        ["selected residual"],
        [residual_norm],
        "o",
        color="#3266a8",
        label="measured",
    )
    axes[1].semilogy(
        ["selected residual"],
        [max_residual_norm],
        "x",
        color="#8c4fb4",
        label="gate",
    )
    axes[1].set_ylabel(r"$\|Lv-\lambda v\|_2/\|v\|_2$")
    axes[1].set_title("Dense eigenpair residual")
    axes[1].legend(frameon=False)
    fig.suptitle("Periodic current-sheet eigenvalue gate")
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def plot_periodic_current_sheet_timedomain(
    times,
    amplitudes,
    exact_amplitudes,
    relative_state_error,
    *,
    selected_eigenvalue: float,
    fitted_decay_rate: float,
    max_relative_state_error: float,
    path: str | Path,
) -> Path:
    """Plot periodic-current-sheet linear eigenmode time-domain replay diagnostics."""
    import matplotlib.pyplot as plt

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    time_values = np.asarray(times)
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.9), constrained_layout=True)
    axes[0].semilogy(
        time_values,
        np.asarray(amplitudes),
        "o",
        color="#3266a8",
        label="RK4 replay",
    )
    axes[0].semilogy(
        time_values,
        np.asarray(exact_amplitudes),
        "-",
        color="#b54a4a",
        label=r"$\exp(\lambda t)$",
    )
    axes[0].set_xlabel("time")
    axes[0].set_ylabel(r"$\|q(t)\|_2$")
    axes[0].set_title(
        rf"Decaying mode: $\lambda={selected_eigenvalue:.4g}$, "
        rf"fit={fitted_decay_rate:.4g}"
    )
    axes[0].legend(frameon=False)
    axes[1].semilogy(
        time_values,
        np.asarray(relative_state_error),
        "o-",
        color="#3266a8",
        label="state error",
    )
    axes[1].axhline(
        max_relative_state_error,
        color="black",
        linestyle="--",
        linewidth=1.0,
        label="gate",
    )
    axes[1].set_xlabel("time")
    axes[1].set_ylabel(r"$\|q_{\rm RK4}-q_{\rm exact}\|_2/\|q_{\rm exact}\|_2$")
    axes[1].set_title("Replay error")
    axes[1].legend(frameon=False)
    fig.suptitle("Periodic current-sheet time-domain eigenmode replay")
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def plot_nonlinear_current_sheet_bridge(
    epsilons,
    relative_errors,
    *,
    convergence_order: float,
    min_convergence_order: float,
    max_finest_relative_error: float,
    path: str | Path,
) -> Path:
    """Plot nonlinear current-sheet trajectory-map JVP convergence."""
    import matplotlib.pyplot as plt

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    epsilon_values = np.asarray(epsilons)
    error_values = np.asarray(relative_errors)
    reference = error_values[-1] * (epsilon_values / epsilon_values[-1]) ** 2
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.9), constrained_layout=True)
    axes[0].loglog(
        epsilon_values,
        error_values,
        "o-",
        color="#3266a8",
        label="centered FD vs JVP",
    )
    axes[0].loglog(
        epsilon_values,
        reference,
        "--",
        color="#b54a4a",
        label=r"$O(\epsilon^2)$",
    )
    axes[0].invert_xaxis()
    axes[0].set_xlabel(r"finite-difference amplitude $\epsilon$")
    axes[0].set_ylabel("relative tangent error")
    axes[0].set_title("Nonlinear RK4 map derivative")
    axes[0].legend(frameon=False)
    axes[1].bar(
        ["measured order", "gate"],
        [convergence_order, min_convergence_order],
        color=["#3266a8", "#8c4fb4"],
    )
    axes[1].axhline(2.0, color="0.4", linestyle=":", linewidth=1.0)
    axes[1].set_ylim(0.0, max(2.3, 1.15 * convergence_order))
    axes[1].set_ylabel("log-log slope")
    axes[1].set_title(
        f"finest error={error_values[-1]:.2e}, gate={max_finest_relative_error:.1e}"
    )
    fig.suptitle("Nonlinear current-sheet differentiability bridge")
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def plot_double_harris_nonlinear_growth(
    times,
    perturbation_norm,
    expected_perturbation_norm,
    *,
    selected_eigenvalue: float,
    fitted_growth_rate: float,
    relative_growth_error: float,
    base_initial_psi,
    base_final_psi,
    perturbed_final_psi,
    x,
    y,
    path: str | Path,
) -> Path:
    """Plot unstable double-Harris nonlinear growth validation diagnostics."""
    import matplotlib.pyplot as plt

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    time_values = np.asarray(times)
    norm_values = np.asarray(perturbation_norm)
    expected_values = np.asarray(expected_perturbation_norm)
    fit_values = norm_values[0] * np.exp(fitted_growth_rate * time_values)
    x_mesh, y_mesh = np.meshgrid(np.asarray(x), np.asarray(y), indexing="ij")
    flux_difference = np.asarray(perturbed_final_psi) - np.asarray(base_final_psi)

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.0), constrained_layout=True)
    axes[0, 0].semilogy(time_values, norm_values, "o", markersize=3.5, label="nonlinear pair")
    axes[0, 0].semilogy(
        time_values,
        expected_values,
        "-",
        linewidth=1.4,
        label=rf"frozen linear $\gamma={selected_eigenvalue:.3f}$",
    )
    axes[0, 0].semilogy(
        time_values,
        fit_values,
        "--",
        linewidth=1.2,
        label=rf"fit $\gamma={fitted_growth_rate:.3f}$",
    )
    axes[0, 0].set_xlabel("time")
    axes[0, 0].set_ylabel(r"$\|\delta q(t)\|_2/\epsilon$")
    axes[0, 0].set_title(rf"growth-rate error {relative_growth_error:.2%}")
    axes[0, 0].legend(frameon=False, fontsize=8)

    contours = axes[0, 1].contour(
        x_mesh,
        y_mesh,
        np.asarray(base_initial_psi),
        levels=18,
        linewidths=0.8,
    )
    axes[0, 1].clabel(contours, inline=True, fontsize=6)
    axes[0, 1].set_title("Initial double-Harris flux")
    axes[0, 1].set_xlabel("x")
    axes[0, 1].set_ylabel("y")

    final_contours = axes[1, 0].contour(
        x_mesh,
        y_mesh,
        np.asarray(perturbed_final_psi),
        levels=18,
        linewidths=0.8,
    )
    axes[1, 0].clabel(final_contours, inline=True, fontsize=6)
    axes[1, 0].set_title("Final perturbed flux")
    axes[1, 0].set_xlabel("x")
    axes[1, 0].set_ylabel("y")

    vmax = max(float(np.max(np.abs(flux_difference))), np.finfo(float).eps)
    image = axes[1, 1].imshow(
        flux_difference.T,
        origin="lower",
        extent=(float(np.min(x)), float(np.max(x)), float(np.min(y)), float(np.max(y))),
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
        aspect="auto",
    )
    axes[1, 1].set_title(r"Final $\delta\psi$ relative to base run")
    axes[1, 1].set_xlabel("x")
    axes[1, 1].set_ylabel("y")
    fig.colorbar(image, ax=axes[1, 1], shrink=0.82)

    fig.suptitle("Periodic double-Harris nonlinear growth gate")
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def plot_double_harris_seeded_long_run(
    times,
    perturbation_norm,
    magnetic_energy,
    kinetic_energy,
    total_energy_values,
    current_density_linf,
    initial_psi,
    final_psi,
    base_final_psi,
    *,
    fitted_early_growth_rate: float,
    fit_window: tuple[float, float],
    reconnected_flux=None,
    rutherford_island_width=None,
    path: str | Path,
) -> Path:
    """Plot seeded double-Harris long-run histories and flux morphology."""
    import matplotlib.pyplot as plt

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    time_values = np.asarray(times)
    norm_values = np.asarray(perturbation_norm)
    magnetic = np.asarray(magnetic_energy)
    kinetic = np.asarray(kinetic_energy)
    total = np.asarray(total_energy_values)
    current_linf = np.asarray(current_density_linf)
    flux_values = None if reconnected_flux is None else np.asarray(reconnected_flux)
    island_values = (
        None if rutherford_island_width is None else np.asarray(rutherford_island_width)
    )
    fit_mask = (time_values >= fit_window[0]) & (time_values <= fit_window[1])
    reference = (
        norm_values[fit_mask][0]
        * np.exp(fitted_early_growth_rate * (time_values - time_values[fit_mask][0]))
    )
    flux_delta = np.asarray(final_psi) - np.asarray(base_final_psi)

    fig, axes = plt.subplots(2, 3, figsize=(14.0, 7.8), constrained_layout=True)
    axes[0, 0].semilogy(time_values, norm_values, "o-", markersize=3.0, label="saved run")
    axes[0, 0].semilogy(
        time_values[fit_mask],
        reference[fit_mask],
        "--",
        linewidth=1.2,
        label=rf"early fit $\gamma={fitted_early_growth_rate:.3f}$",
    )
    axes[0, 0].axvspan(fit_window[0], fit_window[1], color="0.85", zorder=-1, label="fit window")
    axes[0, 0].set_xlabel("time")
    axes[0, 0].set_ylabel(r"$\|\delta q(t)\|_2/\epsilon$")
    axes[0, 0].set_title("Perturbed-minus-base norm")
    axes[0, 0].legend(frameon=False, fontsize=8)

    axes[0, 1].plot(time_values, magnetic, color="#3266a8", label=r"$E_B$")
    axes[0, 1].plot(time_values, total, color="black", label=r"$E$")
    axes[0, 1].set_xlabel("time")
    axes[0, 1].set_ylabel("mean energy")
    axes[0, 1].set_title("Dissipative energy history")
    axes[0, 1].legend(frameon=False, fontsize=8)
    kinetic_axis = axes[0, 1].twinx()
    kinetic_axis.semilogy(time_values, kinetic, color="#b54a4a", label=r"$E_K$")
    kinetic_axis.set_ylabel("kinetic energy")
    kinetic_axis.legend(frameon=False, fontsize=8, loc="lower right")

    axes[0, 2].plot(time_values, current_linf, color="#8c4fb4", label=r"$\|j_z\|_\infty$")
    axes[0, 2].set_xlabel("time")
    axes[0, 2].set_ylabel(r"$\|j_z\|_\infty$")
    axes[0, 2].set_title("Current and reconnection proxies")
    axes[0, 2].legend(frameon=False, fontsize=8, loc="upper left")
    if flux_values is not None:
        proxy_axis = axes[0, 2].twinx()
        tiny = np.finfo(float).tiny
        proxy_axis.semilogy(
            time_values,
            np.maximum(np.abs(flux_values), tiny),
            color="#d96c2c",
            linewidth=1.2,
            label=r"$\psi_{\mathrm{rec}}$",
        )
        if island_values is not None:
            proxy_axis.semilogy(
                time_values,
                np.maximum(np.abs(island_values), tiny),
                color="#2a9d8f",
                linewidth=1.2,
                label=r"$W_m$",
            )
        proxy_axis.set_ylabel("mode proxy")
        proxy_axis.legend(frameon=False, fontsize=8, loc="lower right")

    axes[1, 0].imshow(np.asarray(initial_psi).T, origin="lower", cmap="viridis")
    axes[1, 0].set_title("Initial seeded flux")
    axes[1, 0].set_xlabel("x-index")
    axes[1, 0].set_ylabel("y-index")

    axes[1, 1].imshow(np.asarray(final_psi).T, origin="lower", cmap="viridis")
    axes[1, 1].set_title("Final seeded flux")
    axes[1, 1].set_xlabel("x-index")
    axes[1, 1].set_ylabel("y-index")

    vmax = max(float(np.max(np.abs(flux_delta))), np.finfo(float).eps)
    image = axes[1, 2].imshow(
        flux_delta.T,
        origin="lower",
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
    )
    axes[1, 2].set_title(r"Final perturbed minus base $\psi$")
    axes[1, 2].set_xlabel("x-index")
    axes[1, 2].set_ylabel("y-index")
    fig.colorbar(image, ax=axes[1, 2], shrink=0.8)

    fig.suptitle("Seeded periodic double-Harris nonlinear long run")
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def plot_double_harris_convergence(
    case_kind,
    resolution,
    dt,
    fitted_early_growth_rate,
    max_growth_factor,
    relative_energy_increase,
    max_current_density_linf,
    *,
    max_relative_growth_rate_spread: float,
    max_relative_max_growth_spread: float,
    path: str | Path,
) -> Path:
    """Plot seeded double-Harris resolution/time-step convergence diagnostics."""
    import matplotlib.pyplot as plt

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    kinds = np.asarray(case_kind).astype(str)
    resolutions = np.asarray(resolution, dtype=float)
    time_steps = np.asarray(dt, dtype=float)
    growth_rate = np.asarray(fitted_early_growth_rate, dtype=float)
    max_growth = np.asarray(max_growth_factor, dtype=float)
    energy_increase = np.asarray(relative_energy_increase, dtype=float)
    current_linf = np.asarray(max_current_density_linf, dtype=float)
    resolution_mask = kinds == "resolution"
    timestep_mask = kinds == "timestep"

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.6), constrained_layout=True)
    _plot_convergence_panel(
        axes[0, 0],
        resolutions[resolution_mask],
        growth_rate[resolution_mask],
        xlabel="grid points per direction",
        ylabel=r"early $\gamma$",
        title=(
            "Resolution sweep "
            f"(spread gate {max_relative_growth_rate_spread:.2g})"
        ),
        xscale="linear",
    )
    _plot_convergence_panel(
        axes[0, 1],
        time_steps[timestep_mask],
        growth_rate[timestep_mask],
        xlabel=r"$\Delta t$",
        ylabel=r"early $\gamma$",
        title="Time-step sweep",
        xscale="log",
        invert_x=True,
    )
    case_positions = np.arange(1, kinds.size + 1)
    case_labels = [
        f"N={int(resolution_value)}"
        if kind == "resolution"
        else rf"$\Delta t$={dt_value:g}"
        for kind, resolution_value, dt_value in zip(
            kinds,
            resolutions,
            time_steps,
            strict=True,
        )
    ]
    axes[1, 0].scatter(
        case_positions[resolution_mask],
        max_growth[resolution_mask],
        color="#3266a8",
        label="resolution",
    )
    axes[1, 0].scatter(
        case_positions[timestep_mask],
        max_growth[timestep_mask],
        marker="x",
        color="#b54a4a",
        label=r"$\Delta t$",
    )
    axes[1, 0].set_xticks(case_positions, labels=case_labels, rotation=20, ha="right")
    axes[1, 0].set_xlabel("case")
    axes[1, 0].set_ylabel("maximum amplification")
    axes[1, 0].set_title(
        f"Nonlinear amplification (spread gate {max_relative_max_growth_spread:.2g})"
    )
    axes[1, 0].legend(frameon=False, fontsize=8)

    axes[1, 1].semilogy(
        np.arange(1, growth_rate.size + 1),
        np.maximum(energy_increase, np.finfo(float).eps),
        "o-",
        color="#3266a8",
        label="relative energy increase",
    )
    current_axis = axes[1, 1].twinx()
    current_axis.plot(
        np.arange(1, current_linf.size + 1),
        current_linf,
        "s--",
        color="#8c4fb4",
        label=r"$\max\|j_z\|_\infty$",
    )
    axes[1, 1].set_xlabel("case index")
    axes[1, 1].set_ylabel("energy-increase floor")
    current_axis.set_ylabel(r"$\max\|j_z\|_\infty$")
    axes[1, 1].set_title("Dissipation and resolved-current checks")
    axes[1, 1].legend(frameon=False, fontsize=8, loc="upper left")
    current_axis.legend(frameon=False, fontsize=8, loc="upper right")

    fig.suptitle("Seeded periodic double-Harris convergence scaffold")
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def plot_nonlinear_energy_budget(
    times,
    total_energy_values,
    current_dissipation,
    viscous_dissipation,
    relative_budget_residual,
    *,
    initial_psi,
    final_psi,
    x,
    y,
    max_budget_residual: float,
    path: str | Path,
) -> Path:
    """Plot nonlinear reduced-MHD energy-budget validation diagnostics."""
    import matplotlib.pyplot as plt

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    time_values = np.asarray(times)
    total = np.asarray(total_energy_values)
    current = np.asarray(current_dissipation)
    viscous = np.asarray(viscous_dissipation)
    residual = np.asarray(relative_budget_residual)
    x_mesh, y_mesh = np.meshgrid(np.asarray(x), np.asarray(y), indexing="ij")
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 7.2), constrained_layout=True)
    axes[0, 0].plot(time_values, total, "o-", color="#3266a8", label=r"$E$")
    axes[0, 0].plot(
        time_values,
        total[0] - _cumulative_trapezoid_for_plot(time_values, current + viscous),
        "--",
        color="#b54a4a",
        label=r"$E(0)-\int D\,dt$",
    )
    axes[0, 0].set_xlabel("time")
    axes[0, 0].set_ylabel("mean energy")
    axes[0, 0].set_title("Energy and integrated dissipation")
    axes[0, 0].legend(frameon=False)
    residual_floor = max(max_budget_residual * 1.0e-7, np.finfo(float).eps)
    residual_for_plot = np.maximum(residual, residual_floor)
    axes[0, 1].semilogy(
        time_values,
        residual_for_plot,
        "o-",
        color="#3266a8",
        label="relative residual",
    )
    axes[0, 1].axhline(
        max_budget_residual,
        color="black",
        linestyle="--",
        linewidth=1.0,
        label="gate",
    )
    axes[0, 1].set_xlabel("time")
    axes[0, 1].set_ylabel(r"$|E-E_0+\int Ddt|/E_0$")
    axes[0, 1].set_title("Budget residual")
    axes[0, 1].set_ylim(residual_floor * 0.5, max_budget_residual * 5.0)
    axes[0, 1].legend(frameon=False)
    axes[1, 0].plot(time_values, current, color="#3266a8", label=r"$\eta\langle j^2\rangle$")
    axes[1, 0].plot(time_values, viscous, color="#b54a4a", label=r"$\nu\langle\omega^2\rangle$")
    axes[1, 0].plot(time_values, current + viscous, color="black", label="total")
    axes[1, 0].set_xlabel("time")
    axes[1, 0].set_ylabel("dissipation rate")
    axes[1, 0].set_title("Dissipation channels")
    axes[1, 0].legend(frameon=False)
    axes[1, 1].contour(
        x_mesh,
        y_mesh,
        np.asarray(initial_psi),
        levels=16,
        colors="#3266a8",
        linewidths=0.7,
    )
    axes[1, 1].contour(
        x_mesh,
        y_mesh,
        np.asarray(final_psi),
        levels=16,
        colors="#b54a4a",
        linewidths=0.7,
    )
    axes[1, 1].set_xlabel("x")
    axes[1, 1].set_ylabel("y")
    axes[1, 1].set_title("Flux contours: initial blue, final red")
    fig.suptitle("Nonlinear reduced-MHD energy-budget gate")
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def plot_nonlinear_duration_audit(
    current_case_names,
    current_end_times,
    target_names,
    target_end_times,
    plasmoid_lundquist,
    plasmoid_efold_times,
    *,
    path: str | Path,
) -> Path:
    """Plot current nonlinear FAST durations against literature-scale targets."""
    import matplotlib.pyplot as plt

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    current_times = np.asarray(current_end_times, dtype=float)
    target_times = np.asarray(target_end_times, dtype=float)
    plasmoid_s = np.asarray(plasmoid_lundquist, dtype=float)
    plasmoid_times = np.asarray(plasmoid_efold_times, dtype=float)
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4), constrained_layout=True)
    labels = [*current_case_names, *target_names]
    times = np.concatenate([current_times, target_times])
    colors = ["#3266a8"] * current_times.size + ["#b54a4a"] * target_times.size
    positions = np.arange(times.size)
    axes[0].barh(positions, times, color=colors)
    axes[0].set_xscale("log")
    axes[0].set_yticks(positions, labels)
    axes[0].invert_yaxis()
    axes[0].set_xlabel(r"simulation time $t/\tau_A$")
    axes[0].set_title("Current FAST runs vs nonlinear-target windows")
    axes[0].grid(True, axis="x", which="both", alpha=0.25)
    required_linear_window = float(target_times[0])
    axes[0].axvline(
        required_linear_window,
        color="black",
        linestyle="--",
        linewidth=1.0,
        label="10 e-fold target",
    )
    axes[0].legend(frameon=False, loc="upper right")
    axes[1].loglog(
        plasmoid_s,
        plasmoid_times,
        "o-",
        color="#8c4fb4",
        label=r"$1/\gamma_{\max}\sim S^{-1/4}$",
    )
    axes[1].set_xlabel("global Lundquist number S")
    axes[1].set_ylabel(r"one e-fold time $1/\gamma_{\max}$")
    axes[1].set_title("Sweet-Parker plasmoid linear timescale")
    axes[1].grid(True, which="both", alpha=0.25)
    axes[1].legend(frameon=False)
    fig.suptitle("Nonlinear duration audit: short CI gates are not plasmoid claims")
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def _cumulative_trapezoid_for_plot(times, values) -> np.ndarray:
    time_values = np.asarray(times)
    value_array = np.asarray(values)
    integral = np.zeros_like(time_values, dtype=float)
    for index in range(1, time_values.size):
        integral[index] = integral[index - 1] + 0.5 * (
            value_array[index - 1] + value_array[index]
        ) * (time_values[index] - time_values[index - 1])
    return integral


def _plot_convergence_panel(
    ax,
    x_values,
    y_values,
    *,
    xlabel: str,
    ylabel: str,
    title: str,
    xscale: str,
    invert_x: bool = False,
) -> None:
    x_array = np.asarray(x_values, dtype=float)
    y_array = np.asarray(y_values, dtype=float)
    order = np.argsort(x_array)
    ax.plot(x_array[order], y_array[order], "o-", color="#3266a8")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_xscale(xscale)
    ax.ticklabel_format(axis="y", style="plain", useOffset=False)
    y_span = float(np.max(y_array) - np.min(y_array))
    y_center = float(np.mean(y_array))
    if y_span <= max(abs(y_center) * 1.0e-6, np.finfo(float).eps):
        pad = max(abs(y_center) * 1.0e-2, 1.0e-6)
        ax.set_ylim(y_center - pad, y_center + pad)
    if invert_x:
        ax.invert_xaxis()
    for x_value, y_value in zip(x_array[order], y_array[order], strict=False):
        ax.annotate(
            f"{y_value:.3f}",
            (x_value, y_value),
            textcoords="offset points",
            xytext=(0, 6),
            ha="center",
            fontsize=8,
        )


def plot_plasmoid_scaling(lundquist, gamma, fastest_mode, *, path: str | Path) -> Path:
    """Plot Loureiro Sweet-Parker plasmoid scalings."""
    import matplotlib.pyplot as plt

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    s_values = np.asarray(lundquist)
    fig, ax = plt.subplots(figsize=(6.4, 4.3), constrained_layout=True)
    ax.loglog(s_values, np.asarray(gamma), "o-", label=r"$\gamma_{\max}\tau_A \sim S^{1/4}$")
    ax.loglog(s_values, np.asarray(fastest_mode), "s-", label=r"$k_{\max}L \sim S^{3/8}$")
    ax.set_xlabel(r"global Lundquist number $S$")
    ax.set_ylabel("dimensionless scaling")
    ax.set_title("Sweet-Parker plasmoid scaling gate")
    ax.legend(frameon=False)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def plot_ideal_tearing_scaling(lundquist, aspect_ratio, *, path: str | Path) -> Path:
    """Plot Pucci-Velli ideal-tearing aspect-ratio scaling."""
    import matplotlib.pyplot as plt

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    s_values = np.asarray(lundquist)
    fig, ax = plt.subplots(figsize=(6.4, 4.3), constrained_layout=True)
    ax.loglog(s_values, np.asarray(aspect_ratio), "o-", label=r"$a/L \sim S^{-1/3}$")
    ax.set_xlabel(r"global Lundquist number $S$")
    ax.set_ylabel(r"sheet aspect ratio $a/L$")
    ax.set_title("Ideal-tearing aspect-ratio scaling gate")
    ax.legend(frameon=False)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def plot_timing_summary(
    case_names,
    durations_seconds,
    peak_memory_mib,
    *,
    path: str | Path,
) -> Path:
    """Plot FAST timing wall-clock and Python memory summaries."""
    import matplotlib.pyplot as plt

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    names = list(case_names)
    positions = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8), constrained_layout=True)
    axes[0].barh(positions, np.asarray(durations_seconds), color="#3266a8")
    axes[0].set_yticks(positions, labels=names)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("median wall time [s]")
    axes[0].set_title("FAST runtime")
    axes[1].barh(positions, np.asarray(peak_memory_mib), color="#8c4fb4")
    axes[1].set_yticks(positions, labels=[])
    axes[1].invert_yaxis()
    axes[1].set_xlabel("peak tracemalloc [MiB]")
    axes[1].set_title("Python allocation peak")
    fig.suptitle("MHX FAST benchmark timing")
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def plot_kelvin_helmholtz_entropy(
    primary_history: dict[str, np.ndarray],
    comparison_history: dict[str, np.ndarray],
    path: str | Path,
) -> Path:
    """Plot primary vs resolution-comparison Kelvin-Helmholtz passive-dye entropy."""
    import matplotlib.pyplot as plt

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.4, 4.0), constrained_layout=True)
    ax.plot(primary_history["time"], primary_history["entropy"], "o-", label="primary")
    ax.plot(
        comparison_history["time"],
        comparison_history["entropy"],
        "s--",
        label="resolution comparison",
    )
    ax.set_xlabel("time")
    ax.set_ylabel(r"$\int -c\log c\,dA$")
    ax.set_title("Kelvin--Helmholtz passive-dye entropy")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def plot_kelvin_helmholtz_snapshots(
    history: dict[str, np.ndarray],
    path: str | Path,
) -> Path:
    """Plot initial, midpoint, and final Kelvin-Helmholtz dye and vorticity snapshots."""
    import matplotlib.pyplot as plt

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame_indices = [0, history["dye"].shape[0] // 2, history["dye"].shape[0] - 1]
    fig, axes = plt.subplots(2, 3, figsize=(12.0, 7.0), constrained_layout=True)
    nx, ny = history["dye"].shape[1], history["dye"].shape[2]
    aspect = ny / nx
    extent = (0.0, 1.0, 0.0, 1.0)
    omega_max = max(float(np.max(np.abs(history["omega"]))), np.finfo(np.float64).eps)
    for column, frame_index in enumerate(frame_indices):
        dye_image = axes[0, column].imshow(
            history["dye"][frame_index].T,
            origin="lower",
            cmap="RdBu_r",
            vmin=0.0,
            vmax=1.0,
            extent=extent,
            aspect=aspect,
        )
        axes[0, column].set_title(f"Dye Concentration (t={history['time'][frame_index]:.2f})")
        axes[0, column].set_xlabel("x / Lx")
        axes[0, column].set_ylabel("z / Lz")
        fig.colorbar(dye_image, ax=axes[0, column], shrink=0.72, label="Concentration (c)")
        omega_image = axes[1, column].imshow(
            history["omega"][frame_index].T,
            origin="lower",
            cmap="RdBu_r",
            vmin=-omega_max,
            vmax=omega_max,
            extent=extent,
            aspect=aspect,
        )
        axes[1, column].set_title(f"Vorticity (t={history['time'][frame_index]:.2f})")
        axes[1, column].set_xlabel("x / Lx")
        axes[1, column].set_ylabel("z / Lz")
        fig.colorbar(omega_image, ax=axes[1, column], shrink=0.72, label="Vorticity")
    fig.suptitle("Smooth periodic Kelvin--Helmholtz validation snapshots")
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def plot_kelvin_helmholtz_compressible_minima(
    history: dict[str, np.ndarray], path: str | Path
) -> Path:
    """Plot compressible Kelvin-Helmholtz dye entropy and density/pressure minima."""
    import matplotlib.pyplot as plt

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), constrained_layout=True)
    axes[0].plot(history["time"], history["dye_entropy"], "o-")
    axes[0].set_title("Compressible dye entropy")
    axes[0].set_xlabel("time")
    axes[0].set_ylabel(r"$\int -c\log c\,dA$")
    axes[0].grid(True, alpha=0.25)
    axes[1].plot(history["time"], history["density_min"], "o-", label=r"$\min \rho$")
    axes[1].plot(history["time"], history["pressure_min"], "s--", label=r"$\min p$")
    axes[1].set_title("Low-Mach positivity checks")
    axes[1].set_xlabel("time")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(frameon=False)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def write_kelvin_helmholtz_dye_gif(
    history: dict[str, np.ndarray],
    path: str | Path,
    *,
    max_frames: int = 36,
) -> Path:
    """Write a passive-dye evolution GIF for Kelvin-Helmholtz history."""
    import imageio.v2 as imageio
    from matplotlib import colormaps

    from mhx.plotting.frames import sample_indices

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    indices = sample_indices(history["dye"].shape[0], max_frames)
    colormap = colormaps["RdBu_r"]
    frames = [
        (255.0 * colormap(np.clip(field.T, 0.0, 1.0))[..., :3]).astype(np.uint8)
        for field in history["dye"][indices]
    ]
    imageio.mimsave(output_path, frames, duration=90, loop=0, palettesize=48)
    return output_path


def plot_sweet_parker_histories(
    t: np.ndarray, h: dict[str, np.ndarray], summary: dict, path: str | Path
) -> Path:
    """Plot the six-panel Sweet-Parker collapse diagnostics time series."""
    import matplotlib.pyplot as plt

    from mhx.diagnostics.sweet_parker import SWEET_PARKER_VERDICT_KEYS

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), constrained_layout=True)
    panels = [
        ("|j_X|", [(np.abs(h["current_x"]), "|j_X|")], "linear"),
        (
            "sheet half-width / half-length / island width",
            [
                (h["delta"], "delta"),
                (h["length_current"], "L_j"),
                (h["length"], "L (outflow)"),
                (h["island_width"], "W (island)"),
            ],
            "log",
        ),
        ("normalized rate E* = eta|j_X|/B_up^2", [(h["normalized_rate"], "E*")], "log"),
        (
            "flows",
            [(h["v_inflow"], "v_in"), (h["v_outflow"], "v_out"), (h["b_upstream"], "B_up")],
            "linear",
        ),
        (
            "X-point opening angle [deg]",
            [(h["opening_angle_deg"], "angle"), (h["tilt_deg"], "tilt")],
            "linear",
        ),
        (
            "X-points on sheet / delta/dx",
            [(h["sheet_x_point_count"], "n_X"), (h["delta_over_dx"], "delta/dx")],
            "log",
        ),
    ]
    metrics = summary["metrics"]
    window = metrics.get("window")
    for axis, (title, series, scale) in zip(axes.flat, panels, strict=True):
        for values, label in series:
            axis.plot(t, values, label=label)
        axis.set_title(title)
        axis.set_yscale(scale)
        axis.set_xlabel("t")
        if "t_collapse_onset" in metrics:
            axis.axvspan(
                metrics["t_collapse_onset"], metrics["t_phase_end"], color="tab:orange", alpha=0.1
            )
        if window:
            axis.axvspan(*window, color="tab:green", alpha=0.2)
        if len(series) > 1:
            axis.legend(fontsize=8)
    checks = summary["checks"]
    fig.suptitle(
        "  ".join(f"{key}={checks.get(key)}" for key in SWEET_PARKER_VERDICT_KEYS)
        + f"\nphase end: {metrics.get('phase_end_reason', 'n/a')};"
        " orange = collapse phase, green = steady window"
    )
    fig.savefig(output_path, dpi=130)
    plt.close(fig)
    return output_path


def plot_sweet_parker_snapshots(
    times: list[float],
    snapshots: list[np.ndarray],
    lengths: tuple[float, float],
    sheet_x: float,
    path: str | Path,
    *,
    centred: bool,
) -> Path:
    """Plot stacked ``j_z`` current-sheet snapshots near ``x = sheet_x``."""
    import matplotlib.pyplot as plt

    output_path = Path(path)
    if not snapshots:
        return output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nx = snapshots[0].shape[0]
    dx = lengths[0] / nx
    half = max(1, int(0.125 * lengths[0] / dx))
    centre = int(sheet_x / dx)
    rows = slice(max(0, centre - half), centre + half)
    extent = (0.0, lengths[1], max(0, centre - half) * dx, (centre + half) * dx)
    fig, axes = plt.subplots(len(snapshots), 1, figsize=(10, 1.8 * len(snapshots)), sharex=True)
    for axis, t, field in zip(np.atleast_1d(axes), times, snapshots, strict=True):
        crop = field[rows]
        limit = max(float(np.max(np.abs(crop))), 1.0e-12)
        axis.imshow(
            crop,
            origin="lower",
            aspect="auto",
            cmap="RdBu_r",
            vmin=-limit,
            vmax=limit,
            extent=extent,
        )
        axis.set_ylabel(f"t={t:.1f}\nx", fontsize=8)
    np.atleast_1d(axes)[-1].set_xlabel("y - y_X + Ly/2" if centred else "y")
    fig.suptitle("j_z near the left sheet (x ~ Lx/4)")
    fig.tight_layout()
    fig.savefig(output_path, dpi=130)
    plt.close(fig)
    return output_path


def write_sweet_parker_domain_gif(
    frames: list[tuple[float, np.ndarray, np.ndarray]],
    lengths: tuple[float, float],
    path: str | Path,
) -> Path:
    """Write full-domain ``j_z`` frames with magnetic flux contours to a GIF."""
    output_path = Path(path)
    if not frames:
        return output_path
    import imageio.v2 as imageio
    import matplotlib.pyplot as plt

    from mhx.plotting.frames import capture_figure_rgba

    output_path.parent.mkdir(parents=True, exist_ok=True)
    nx, ny = frames[0][1].shape
    x = (np.arange(nx) + 0.5) * lengths[0] / nx
    y = (np.arange(ny) + 0.5) * lengths[1] / ny
    height = float(np.clip(8.0 * lengths[0] / lengths[1] * 0.6, 4.0, 12.0))
    images = []
    for t, current, psi in frames:
        current_f32 = current.astype(np.float32)
        fig, axis = plt.subplots(figsize=(8.0, height), constrained_layout=True)
        limit = max(float(np.max(np.abs(current_f32))), 1.0e-12)
        image = axis.imshow(
            current_f32,
            origin="lower",
            aspect="auto",
            cmap="RdBu_r",
            vmin=-limit,
            vmax=limit,
            extent=(0.0, lengths[1], 0.0, lengths[0]),
        )
        axis.contour(y, x, psi.astype(np.float32), levels=32, colors="k", linewidths=0.4)
        axis.set_xlabel("y - y_X + Ly/2")
        axis.set_ylabel("x")
        axis.set_title(f"j_z with flux contours, t = {t:.1f}  (max |j_z| = {limit:.2f})")
        fig.colorbar(image, ax=axis, shrink=0.85)
        images.append(capture_figure_rgba(fig, rgb_only=True))
        plt.close(fig)
    imageio.mimsave(output_path, images, duration=0.08)
    return output_path


def plot_optimization_loss_curve(
    loss_curves: list[tuple[np.ndarray, str, str]],
    path: str | Path,
    *,
    xlabel: str = "Optimization Step",
    ylabel: str = "loss",
    title: str = "Optimization loss history",
    reference_level: float | None = None,
    reference_label: str = "noise level",
) -> Path:
    """Plot one or more semilogy optimization loss curves."""
    import matplotlib.pyplot as plt

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    has_labels = False
    for values, style, label in loss_curves:
        kwargs: dict[str, object] = {"linewidth": 2} if style == "-" else {"ms": 4}
        if label:
            kwargs["label"] = label
            has_labels = True
        ax.semilogy(values, style, **kwargs)
    if reference_level is not None:
        ax.axhline(reference_level, color="0.5", lw=1, label=reference_label)
        has_labels = True
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, which="both", ls="--", alpha=0.5)
    if has_labels:
        ax.legend(frameon=False)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_parameter_scan(
    name: str, values: np.ndarray, losses: np.ndarray, outdir: str | Path
) -> Path:
    """Plot 1D parameter scan loss curve and save ``scan_<name>_vs_loss.png``."""
    import matplotlib.pyplot as plt

    output_dir = Path(outdir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(values, losses, "o-", linewidth=2)
    ax.set_xlabel(name)
    ax.set_ylabel("MSE Loss")
    ax.set_title(f"Parameter Scan: {name} vs Loss")
    ax.grid(True, ls="--", alpha=0.7)
    if float(np.min(losses)) > 0.0:
        ax.set_yscale("log")
    path = output_dir / f"scan_{name}_vs_loss.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


_PROBE_CHANNEL_LABELS: dict[int, tuple[str, str]] = {
    0: ("psi", "Magnetic-flux probe time series"),
    1: ("j_z", "Current-density probe time series"),
    2: ("eta * j", "Resistive-field probe time series"),
}


def plot_probe_time_series(
    times: np.ndarray,
    probes_obs: np.ndarray,
    probes_uniform: np.ndarray,
    probes_opt: np.ndarray,
    probe_indices: list[int],
    path: str | Path,
    *,
    channel: int = 1,
    channel_label: str | None = None,
    title: str | None = None,
) -> Path:
    """Plot 2x2 probe time-series comparison (target, uniform, optimized)."""
    import matplotlib.pyplot as plt

    default_label, default_title = _PROBE_CHANNEL_LABELS.get(
        channel, (f"channel {channel}", f"Probe channel {channel} time series")
    )
    label = default_label if channel_label is None else channel_label
    suptitle = default_title if title is None else title

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    for axis, probe in zip(axes.flat, probe_indices, strict=False):
        axis.plot(times, probes_obs[:, probe, channel], "ko", ms=4, label="target (obs)")
        axis.plot(times, probes_uniform[:, probe, channel], "b--", label="uniform eta")
        axis.plot(times, probes_opt[:, probe, channel], "r-", label="optimized eta")
        axis.set_title(f"{label} at probe {probe}")
        axis.set_xlabel("t")
        axis.set_ylabel(label)
        axis.legend(frameon=False, fontsize="small")
    fig.suptitle(suptitle)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_field_pair(
    left: np.ndarray,
    right: np.ndarray,
    *,
    left_title: str,
    right_title: str,
    extent: tuple[float, float, float, float],
    path: str | Path,
    vmin: float | None = None,
    vmax: float | None = None,
    cmap: str = "viridis",
    colorbar_label: str = "",
) -> Path:
    """Plot two 2D fields side by side with a shared colour bar and common limits."""
    import matplotlib.pyplot as plt

    left_arr = np.asarray(left, dtype=float)
    right_arr = np.asarray(right, dtype=float)
    if vmin is None or vmax is None:
        finite = np.concatenate(
            [left_arr[np.isfinite(left_arr)], right_arr[np.isfinite(right_arr)]]
        )
        if finite.size == 0:
            raise ValueError("left and right contain no finite values")
        if vmin is None:
            vmin = float(np.min(finite))
        if vmax is None:
            vmax = float(np.max(finite))

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    axes[0].imshow(left_arr.T, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax, extent=extent)
    axes[0].set_title(left_title)
    im = axes[1].imshow(
        right_arr.T, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax, extent=extent
    )
    axes[1].set_title(right_title)
    fig.colorbar(im, ax=axes, shrink=0.85, label=colorbar_label)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def render_field_comparison_gif(
    stacks: list[tuple[str, np.ndarray]],
    times: np.ndarray,
    lengths: tuple[float, float],
    path: str | Path,
    *,
    max_frames: int = 16,
    colorbar_label: str = r"$j_z$",
    duration: int = 140,
) -> Path:
    """Render a multi-panel synchronized field evolution GIF."""
    import imageio.v2 as imageio
    import matplotlib.pyplot as plt

    from mhx.plotting.frames import capture_figure_rgba, sample_indices

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    indices = sample_indices(stacks[0][1].shape[0], max_frames)
    vmax = max(
        max(float(np.max(np.abs(stack))) for _, stack in stacks),
        np.finfo(np.float64).tiny,
    )
    fig, axes = plt.subplots(
        1, len(stacks), figsize=(4.5 * len(stacks), 4.2), constrained_layout=True
    )
    extent = (0.0, lengths[0], 0.0, lengths[1])
    images = []
    for axis, (label, stack) in zip(np.atleast_1d(axes).flat, stacks, strict=True):
        im = axis.imshow(
            stack[0].T, origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax, extent=extent
        )
        axis.set_title(label)
        images.append(im)
    fig.colorbar(images[0], ax=axes, shrink=0.85, label=colorbar_label)
    frames = []
    for index in indices:
        for im, (_, stack) in zip(images, stacks, strict=True):
            im.set_data(stack[index].T)
        fig.suptitle(f"t = {times[index]:.2f}")
        frames.append(capture_figure_rgba(fig))
    plt.close(fig)
    imageio.mimsave(output_path, frames, duration=duration, loop=0)
    return output_path


def render_side_by_side_vorticity_gif(
    left_frames: np.ndarray | list[np.ndarray],
    right_frames: list[np.ndarray],
    domain_size: float,
    path: str | Path,
    *,
    left_title: str,
    right_title_fn,
    left_title_fn=None,
    fps: int = 10,
) -> Path:
    """Render a two-panel vorticity GIF (static or time-varying left panel vs animated right)."""
    import imageio.v2 as imageio
    import matplotlib.pyplot as plt

    from mhx.plotting.frames import capture_figure_rgba

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    static_left = isinstance(left_frames, np.ndarray) and left_frames.ndim == 2
    ref_field = left_frames if static_left else left_frames[-1]
    vmax = max(float(np.max(np.abs(ref_field))), np.finfo(float).eps)
    extent = (0.0, domain_size, 0.0, domain_size)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), constrained_layout=True)
    im_left = axes[0].imshow(
        (left_frames if static_left else left_frames[0]).T,
        origin="lower",
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
        extent=extent,
    )
    im_right = axes[1].imshow(
        right_frames[0].T,
        origin="lower",
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
        extent=extent,
    )
    axes[0].set_title(left_title)
    for axis in axes:
        axis.set_xlabel("x")
        axis.set_ylabel("y")
    fig.colorbar(im_left, ax=axes, shrink=0.75, label=r"Vorticity ($\omega$)")
    frames = []
    total = len(right_frames)
    for i, right_field in enumerate(right_frames):
        if not static_left:
            im_left.set_data(left_frames[i].T)
        if left_title_fn is not None:
            axes[0].set_title(left_title_fn(i, total))
        im_right.set_data(right_field.T)
        axes[1].set_title(right_title_fn(i, total))
        frames.append(capture_figure_rgba(fig))
    plt.close(fig)
    imageio.mimsave(output_path, frames, duration=1000.0 / fps, loop=0)
    return output_path
