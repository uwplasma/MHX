# Physics validation

MHX validation runs are physics gates, not smoke tests. Every gate states the
quantity it checks, the analytic or literature reference it checks against,
a numeric tolerance, and the command that reproduces it. A gate that cannot
name its reference and tolerance does not ship.

## How to read a gate

Each gate page section gives:

1. **The claim.** The physical statement under test, for example, a single
   Fourier mode must decay at the exact rate $\eta |\mathbf{k}|^2$.
2. **The reference.** An exact solution, an eigenvalue computation, or a
   published scaling such as the tearing growth rate of {cite}`furth1963`.
3. **The tolerance.** The largest accepted deviation, stated with the grid,
   time step, and precision it was measured at.
4. **The command.** One `mhx benchmark` invocation that regenerates the
   figures and the `validation.json` verdict.

## Claim levels

Every artifact carries a claim level in its manifest, and the level bounds
what the artifact can support:

| Level | Meaning |
| --- | --- |
| `smoke` | the code path runs and writes valid artifacts |
| `validation` | a physics gate passed at documented settings |
| `production_template` | the workflow for a production run, not its result |
| `production` | a converged, seed-checked result meeting the promotion gate |

Most committed evidence sits at `validation`.

## The gate families

This page covers exact limits, linear tearing and scaling. [Nonlinear gates and
reconnection campaigns](nonlinear.md) are on their own page.

| Section | Gates | Anchor |
| --- | --- | --- |
| Exact limits and scaffolds | resistive decay, diffusion eigenvalues, linearization consistency | exact solutions |
| Linear tearing | FKR window, growth rates, $\Delta'$, eigenvalues, layer structure | {cite}`furth1963` |
| Scaling theory | FKR, ideal-tearing, and plasmoid scaling gates | {cite}`pucci2014,loureiro2007` |
| [Nonlinear gates](nonlinear.md) | Orszag--Tang, turbulence, energy budget | {cite}`orszag1979,biskamp2003` |
| [Reconnection campaigns](nonlinear.md) | double-Harris long runs, convergence, parameter sweeps | {cite}`harris1962,rutherford1973` |

## The first gate: exact resistive decay

The entry point of the suite is exact. With the nonlinearity removed by a
single-mode initial condition, the flux equation reduces to
$\partial_t\hat\psi_{\mathbf{k}} = -\eta|\mathbf{k}|^2\hat\psi_{\mathbf{k}}$,
so the amplitude must follow $A_0\exp(-\eta|\mathbf{k}|^2 t)$ and the
magnetic energy $E_B(0)\exp(-2\eta|\mathbf{k}|^2 t)$.

![Exact resistive-decay relative errors](../_static/validation/exact_decay/decay_relative_error.webp)

The unit test fails if amplitude, energy, fitted rate, monotonicity, or
final-field L2 deviations exceed the documented tolerances. Run it yourself:

```bash
mhx benchmark decay --outdir outputs/validation/resistive_decay
```

- [Implementation](https://github.com/uwplasma/MHX/blob/main/src/mhx/benchmarks/decay.py)
- [Tests](https://github.com/uwplasma/MHX/blob/main/tests/test_resistive_decay_validation.py)
- [Plotting helpers](https://github.com/uwplasma/MHX/blob/main/src/mhx/plotting/reduced_mhd.py)

## Exact limits and numerical scaffolds

### Exact resistive decay

With zero flow and one flux mode,

$$
\psi(x,y,0)=\cos(k_x x + k_y y), \qquad \omega(x,y,0)=0,
$$

the reduced-MHD flux equation collapses to

$$
\partial_t\psi = \eta\nabla^2\psi.
$$

The exact solution is

$$
\psi(x,y,t)=\psi(x,y,0)\exp(-\eta |k|^2 t),
\qquad |k|^2=k_x^2+k_y^2,
$$

and magnetic energy must decay as

$$
E_B(t)=E_B(0)\exp(-2\eta |k|^2t).
$$

These gates test the spectral Laplacian sign convention, RK4 time stepping,
mode diagnostics, energy diagnostics, output files, and plotting path.

Run the validation:

```bash
mhx benchmark decay --outdir outputs/benchmarks/resistive_decay
```

Expected files:

- `outputs/benchmarks/resistive_decay/diagnostics.json`
- `outputs/benchmarks/resistive_decay/validation.json`
- `outputs/benchmarks/resistive_decay/decay_history.npz`
- `outputs/benchmarks/resistive_decay/figures/decay_amplitude.png`
- `outputs/benchmarks/resistive_decay/figures/decay_energy.png`
- `outputs/benchmarks/resistive_decay/figures/decay_relative_error.png`

Regenerate the documentation figures:

```bash
python examples/make_validation_media.py
```

Run every active FAST validation gate and write a single reviewer-facing
summary:

### Matrix-free linearized RHS

Tearing eigenmode calculations require a linearized operator
$\mathcal{L}=\partial F/\partial q$ for the reduced-MHD state
$q=(\psi,\omega)$. MHX exposes this as a matrix-free Jacobian-vector product:

$$
\mathcal{L}(q)\,\delta q
=
\left.\frac{d}{d\epsilon}F(q+\epsilon\delta q)\right|_{\epsilon=0},
$$

computed by JAX forward-mode automatic differentiation. The validation gate
compares that JVP against the centered finite-difference approximation

$$
\frac{F(q+\epsilon\delta q)-F(q-\epsilon\delta q)}{2\epsilon}.
$$

```bash
mhx benchmark linearized-rhs --outdir outputs/benchmarks/linearized_rhs
```

Expected files:

- `outputs/benchmarks/linearized_rhs/diagnostics.json`
- `outputs/benchmarks/linearized_rhs/validation.json`
- `outputs/benchmarks/linearized_rhs/linearized_rhs.npz`
- `outputs/benchmarks/linearized_rhs/figures/linearized_rhs_errors.png`

![Linearized RHS consistency](../_static/validation/linearized_rhs/linearized_rhs_errors.webp)

### Reduced-MHD linear eigenmode gate

At zero flux and zero flow, the reduced-MHD JVP operator decouples into two
Fourier diffusion blocks:

$$
\partial_t\delta\psi = \eta\nabla^2\delta\psi,\qquad
\partial_t\delta\omega = \nu\nabla^2\delta\omega.
$$

For a periodic Fourier mode $\sin(k_xx+k_yy)$, the expected eigenvalues are

$$
\lambda_\psi = -\eta(k_x^2+k_y^2),\qquad
\lambda_\omega = -\nu(k_x^2+k_y^2).
$$

This gate applies `linearized_reduced_mhd_operator` to flattened
$(\delta\psi,\delta\omega)$ vectors and checks Rayleigh quotients and
eigen-residuals for both blocks. It is the first physics-facing use of the full
flattened reduced-MHD linear operator; nonzero-equilibrium tearing eigenmodes
will build on this path.

```bash
mhx benchmark reduced-mhd-eigenmode --outdir outputs/benchmarks/reduced_mhd_eigenmode
```

Expected files:

- `outputs/benchmarks/reduced_mhd_eigenmode/diagnostics.json`
- `outputs/benchmarks/reduced_mhd_eigenmode/validation.json`
- `outputs/benchmarks/reduced_mhd_eigenmode/reduced_mhd_linear_eigenmode.npz`
- `outputs/benchmarks/reduced_mhd_eigenmode/figures/reduced_mhd_linear_eigenmode_errors.png`

![Reduced-MHD linear eigenmode gate](../_static/validation/reduced_mhd_eigenmode/reduced_mhd_linear_eigenmode_errors.webp)

### Nonzero cosine-equilibrium linearization gate

This gate validates the linearized operator on a nonzero current-sheet
equilibrium before the tearing eigenmode checks below. MHX uses the periodic
equilibrium

$$
\psi_0=A\cos(k_y y),\qquad \omega_0=0,
$$

and checks exact Poisson-bracket couplings for two perturbations.

First, a pure vorticity perturbation $\delta\omega=\cos(k_xx)$ gives
$\delta\phi=-\cos(k_xx)/k_x^2$. The flux equation contains flow advection of
the equilibrium field:

$$
\partial_t\delta\psi
=-[\delta\phi,\psi_0]
=A\frac{k_y}{k_x}\sin(k_xx)\sin(k_yy),
\qquad
\partial_t\delta\omega=-\nu k_x^2\cos(k_xx).
$$

Second, a pure flux perturbation
$\delta\psi=\cos(k_xx)\cos(2k_yy)$ checks magnetic tension:

$$
\partial_t\delta\omega
=[\delta\psi,\nabla^2\psi_0]+[\psi_0,\nabla^2\delta\psi]
=A k_x k_y (k_x^2+4k_y^2-k_y^2)
  \sin(k_xx)\sin(k_yy)\cos(2k_yy),
$$

while the flux block diffuses as

$$
\partial_t\delta\psi=-\eta(k_x^2+4k_y^2)\delta\psi.
$$

This gate does not claim an FKR growth rate. It validates the exact nonzero
equilibrium coupling terms that the FKR/plasmoid eigenmode benchmarks will
depend on.

```bash
mhx benchmark cosine-equilibrium-linearization \
  --outdir outputs/benchmarks/cosine_equilibrium_linearization
```

Expected files:

- `outputs/benchmarks/cosine_equilibrium_linearization/diagnostics.json`
- `outputs/benchmarks/cosine_equilibrium_linearization/validation.json`
- `outputs/benchmarks/cosine_equilibrium_linearization/cosine_equilibrium_linearization.npz`
- `outputs/benchmarks/cosine_equilibrium_linearization/figures/cosine_equilibrium_linearization_errors.png`

![Cosine-equilibrium linearization gate](../_static/validation/cosine_equilibrium_linearization/cosine_equilibrium_linearization_errors.webp)

### Diffusion eigenvalue scaffold

Before applying eigenvalue machinery to tearing equilibria, MHX validates the
matrix-free operator path on a single Fourier eigenfunction of the periodic
diffusion operator:

$$
\mathcal{D}\psi = \eta\nabla^2\psi,\qquad
\psi_k=\sin(k_x x+k_y y),\qquad
\lambda_k = -\eta(k_x^2+k_y^2).
$$

The benchmark computes the Rayleigh quotient

$$
\lambda_{\mathrm{RQ}} = \frac{\langle \psi_k,\mathcal{D}\psi_k\rangle}
{\langle \psi_k,\psi_k\rangle},
$$

and the relative eigen-residual

$$
\frac{\|\mathcal{D}\psi_k-\lambda_k\psi_k\|_2}{\|\psi_k\|_2}.
$$

```bash
mhx benchmark diffusion-eigenvalue --outdir outputs/benchmarks/diffusion_eigenvalue
```

Expected files:

- `outputs/benchmarks/diffusion_eigenvalue/diagnostics.json`
- `outputs/benchmarks/diffusion_eigenvalue/validation.json`
- `outputs/benchmarks/diffusion_eigenvalue/diffusion_eigenvalue.npz`
- `outputs/benchmarks/diffusion_eigenvalue/figures/diffusion_eigenvalue_errors.png`

![Diffusion eigenvalue gate](../_static/validation/diffusion_eigenvalue/diffusion_eigenvalue_errors.webp)

### Power-iteration scaffold

The next eigenvalue-control-path gate validates the dominant-eigenpair iteration
on a diagonal matrix-free operator

$$
\mathcal{A}u = \operatorname{diag}(3,-1.5,0.5,0.1)u,
$$

whose dominant eigenvalue is known exactly:

$$
\lambda_\star = 3.
$$

Power iteration repeatedly applies

$$
u_{n+1}=\frac{\mathcal{A}u_n}{\|\mathcal{A}u_n\|_2},
$$

and records the Rayleigh quotient

$$
\lambda_n = \frac{\langle u_n,\mathcal{A}u_n\rangle}{\langle u_n,u_n\rangle}
$$

plus residual $\|\mathcal{A}u_n-\lambda_nu_n\|_2$. This is intentionally a
known finite-dimensional operator, not a tearing benchmark. It makes the
dominant-eigenpair loop, convergence history, plotting, schemas, CLI, and CI
artifact checks deterministic before coupling the same machinery to the
reduced-MHD JVP operator.

```bash
mhx benchmark power-iteration --outdir outputs/benchmarks/power_iteration
```

Expected files:

- `outputs/benchmarks/power_iteration/diagnostics.json`
- `outputs/benchmarks/power_iteration/validation.json`
- `outputs/benchmarks/power_iteration/power_iteration_history.npz`
- `outputs/benchmarks/power_iteration/figures/power_iteration_history.png`

![Power-iteration convergence gate](../_static/validation/power_iteration/power_iteration_history.webp)

### Arnoldi Ritz-spectrum scaffold

Tearing eigenmode validation needs more than a dominant-mode iteration: the
linearized reduced-MHD operator can be non-normal, and nearby Ritz values must
be handled explicitly. MHX therefore includes a deterministic Arnoldi gate on a
small non-normal upper-triangular fixture,

$$
\mathcal{A} =
\begin{bmatrix}
2 & 0.4 & 0 & 0 \\
0 & 1 & 0.1 & 0 \\
0 & 0 & -0.5 & 0.2 \\
0 & 0 & 0 & 0.1
\end{bmatrix},
$$

whose exact spectrum is the diagonal:

$$
\sigma(\mathcal{A}) = \{2, 1, -0.5, 0.1\}.
$$

The Arnoldi process constructs an orthonormal Krylov basis $Q_m$ and projected
Hessenberg matrix $H_m$,

$$
\mathcal{A}Q_m = Q_mH_m + h_{m+1,m}q_{m+1}e_m^\top.
$$

The eigenvalues of $H_m$ are Ritz values approximating the spectrum of
$\mathcal{A}$. The validation gate checks the recovered fixture spectrum,
negligible imaginary parts for this real fixture, and residual estimates
$|h_{m+1,m}e_m^\top y_i|$.

```bash
mhx benchmark arnoldi --outdir outputs/benchmarks/arnoldi
```

Expected files:

- `outputs/benchmarks/arnoldi/diagnostics.json`
- `outputs/benchmarks/arnoldi/validation.json`
- `outputs/benchmarks/arnoldi/arnoldi_spectrum.npz`
- `outputs/benchmarks/arnoldi/figures/arnoldi_ritz_values.png`

![Arnoldi Ritz-spectrum gate](../_static/validation/arnoldi/arnoldi_ritz_values.webp)

Additional source links:

- [Scaling validation implementation](https://github.com/uwplasma/MHX/blob/main/src/mhx/benchmarks/scaling.py)
- [Scaling validation tests](https://github.com/uwplasma/MHX/blob/main/tests/test_reconnection_scaling_validation.py)
- [FKR window implementation](https://github.com/uwplasma/MHX/blob/main/src/mhx/benchmarks/fkr.py)
- [FKR window tests](https://github.com/uwplasma/MHX/blob/main/tests/test_fkr_window_validation.py)
- [Direct tearing eigenvalue implementation](https://github.com/uwplasma/MHX/blob/main/src/mhx/benchmarks/tearing_eigen.py)
- [Direct tearing eigenvalue tests](https://github.com/uwplasma/MHX/blob/main/tests/test_linear_tearing_eigenvalue_validation.py)
- [Linearized RHS implementation](https://github.com/uwplasma/MHX/blob/main/src/mhx/benchmarks/linearized.py)
- [Linearized RHS tests](https://github.com/uwplasma/MHX/blob/main/tests/test_linearized_rhs_validation.py)
- [Reduced-MHD linear eigenmode implementation](https://github.com/uwplasma/MHX/blob/main/src/mhx/benchmarks/linearized.py)
- [Nonlinear energy-budget implementation](https://github.com/uwplasma/MHX/blob/main/src/mhx/benchmarks/nonlinear.py)
- [Nonlinear energy-budget tests](https://github.com/uwplasma/MHX/blob/main/tests/test_nonlinear_energy_budget_validation.py)
- [Orszag--Tang implementation](https://github.com/uwplasma/MHX/blob/main/src/mhx/benchmarks/orszag_tang.py)
- [Orszag--Tang tests](https://github.com/uwplasma/MHX/blob/main/tests/test_orszag_tang_validation.py)
- [Diffusion eigenvalue implementation](https://github.com/uwplasma/MHX/blob/main/src/mhx/benchmarks/eigenvalue.py)
- [Diffusion eigenvalue tests](https://github.com/uwplasma/MHX/blob/main/tests/test_diffusion_eigenvalue_validation.py)
- [Power-iteration utilities](https://github.com/uwplasma/MHX/blob/main/src/mhx/numerics/linear_operator.py)
- [Arnoldi benchmark implementation](https://github.com/uwplasma/MHX/blob/main/src/mhx/benchmarks/eigenvalue.py)

## Linear tearing gates

### FKR constant-psi regime window

The FKR estimate is only appropriate in a restricted asymptotic window. MHX now
ships a separate analytic gate that samples wavenumbers at fixed local
Lundquist number and checks:

$$
\Delta'a > 0,\qquad \delta/a \le \delta_{\max},\qquad
\Delta'\delta \le \epsilon_{\max}.
$$

The last condition is the constant-$\psi$ gate; large values move toward the
Coppi large-$\Delta'$ regime and should not be judged against the FKR
constant-$\psi$ scaling.

```bash
mhx benchmark fkr-window --outdir outputs/benchmarks/fkr_window
```

Expected files:

- `outputs/benchmarks/fkr_window/diagnostics.json`
- `outputs/benchmarks/fkr_window/validation.json`
- `outputs/benchmarks/fkr_window/fkr_window.npz`
- `outputs/benchmarks/fkr_window/figures/fkr_constant_psi_window.png`

![FKR constant-psi regime window](../_static/validation/fkr_window/fkr_constant_psi_window.webp)

### FKR growth-rate gate

The next layer converts the numerically recovered Harris outer-region
$\Delta'a$ into the FKR constant-$\psi$ growth-rate estimate. MHX gates

$$
\gamma\tau_a \propto S_a^{-3/5}
$$

at fixed $ka$ and

$$
\frac{\gamma\tau_a}{(ka)^{2/5}} \propto (\Delta'a)^{4/5}
$$

at fixed $S_a$. The $\Delta'a$ values used in the second scan come from the
same backward-integration outer solve used by the Harris Delta-prime gate, so
the benchmark now checks propagation from numerical outer matching into the
growth-rate assembly.

```bash
mhx benchmark fkr-growth --outdir outputs/benchmarks/fkr_growth_rate
```

Expected files:

- `outputs/benchmarks/fkr_growth_rate/diagnostics.json`
- `outputs/benchmarks/fkr_growth_rate/validation.json`
- `outputs/benchmarks/fkr_growth_rate/fkr_growth_rate.npz`
- `outputs/benchmarks/fkr_growth_rate/figures/fkr_growth_rate.png`

![FKR growth-rate gate](../_static/validation/fkr_growth_rate/fkr_growth_rate.webp)

This is still an asymptotic growth-rate assembly gate, not a full resistive
inner-layer or global eigenvalue solve. The direct eigenvalue gate below closes
one targeted part of that gap for a published Harris-sheet test case; broader
FKR/Coppi scans still require a documented asymptotic-resolution study.

### Harris-sheet Delta-prime gate

The first numerical tearing-specific validation is the Harris-sheet ideal outer
equation. With

$$
B_y/B_0=\tanh(x/a),\qquad \xi=x/a,
$$

the zero-inertia outer equation for the tearing-parity flux eigenfunction is

$$
\frac{d^2\psi}{d\xi^2}
-
\left[(ka)^2 - 2\,\operatorname{sech}^2\xi\right]\psi=0.
$$

The decaying solution on each side of the sheet gives the FKR matching
parameter

$$
\Delta'a =
2\frac{\psi'(0^+)}{\psi(0)}
=2\left[(ka)^{-1}-ka\right].
$$

MHX now integrates this outer ODE numerically from large positive $\xi$ back to
the resonant surface and gates the recovered $\Delta'a$ against the analytic
formula. This is more substantial than plotting the formula, but it still is
not the full resistive inner-layer eigenvalue solve.

```bash
mhx benchmark harris-delta-prime --outdir outputs/benchmarks/harris_delta_prime
```

Expected files:

- `outputs/benchmarks/harris_delta_prime/diagnostics.json`
- `outputs/benchmarks/harris_delta_prime/validation.json`
- `outputs/benchmarks/harris_delta_prime/harris_delta_prime.npz`
- `outputs/benchmarks/harris_delta_prime/figures/harris_delta_prime.png`

![Harris-sheet Delta-prime gate](../_static/validation/harris_delta_prime/harris_delta_prime.webp)

### Direct Harris-sheet tearing eigenvalue gate

MHX now includes a direct 1D linear tearing eigenproblem benchmark anchored to
published reduced-MHD calculations. For a Harris sheet,

$$
B_y/B_0=\tanh(x/a),
$$

normal-mode perturbations proportional to $\exp(iky+\sigma t)$ satisfy the
inviscid linear reduced-MHD system

$$
\sigma\left(\frac{d^2}{dx^2}-k^2\right)u
=
ikB\left(\frac{d^2}{dx^2}-k^2\right)b
-ikB''b,
$$

$$
\sigma b
=
ikBu
+S^{-1}\left(\frac{d^2}{dx^2}-k^2\right)b.
$$

The benchmark uses conducting/no-slip perturbation boundaries,

$$
u=b=0\qquad \text{at}\qquad x=\pm d,
$$

with $S=1000$, $ka=0.5$, and $d/a=10$. It solves the dense finite-difference
operator on three grids, extrapolates the growth rate linearly in $\Delta x^2$,
and gates against the published tearing eigenvalue $\gamma\simeq0.0131$.
Additional gates check that the selected eigenvalue is real and positive, the
dense eigenpair residual is small, grid refinement decreases the finite-grid
growth rate, and the selected mode has tearing parity: $b(x)=b(-x)$ with odd
stream-function perturbation. A stable-control solve at $ka=1.2$ checks the
same operator has no positive-growth eigenvalue outside the tearing-unstable
$0<ka<1$ interval.

Every tearing solve on this page also checks that the grid resolves the
resistive layer, whose width in units of $a$ is

$$
\delta=\left(\frac{\gamma}{k^2 S}\right)^{1/4}.
$$

Each solve repeats the growth rate on a grid twice as coarse. If the rate changes
by more than 50 %, MHX warns and the gate fails. For a second-order scheme the
error tends to a third of this change as the grid is refined. This holds only
asymptotically: on grids that miss the layer the change says nothing about the
error. With 192 points at $ka=0.5$ the rate is 1.9 times too large at $S=10^4$ and 26
times too large at $S=10^6$. The eigenpair residual does not show this error.

The gate also fails if the grid step is larger than $1.5\,\delta$, because two
grids that both miss the layer can give similar wrong rates. With 64 points at
$S=10^3$, $ka=0.05$ and $d/a=48$ the rate is 8.5 times too large and changes by
only 26 %. In a scan of 795 solves with $S$ from 100 to $10^6$, $ka$ from 0.05 to
0.9 and $d/a$ from 5 to 100, the largest error that passed both checks was 8 %,
relative to a converged Chebyshev solution. This is an observation, not a bound.
Neither check is enough alone: at $S=250$, $ka=0.9$ a step of $1.16\,\delta$ gives a
rate 7 % too large, and the comparison rejects it.

Run the gate:

```bash
mhx benchmark linear-tearing-eigenvalue \
  --outdir outputs/benchmarks/linear_tearing_eigenvalue
```

Expected files:

- `outputs/benchmarks/linear_tearing_eigenvalue/diagnostics.json`
- `outputs/benchmarks/linear_tearing_eigenvalue/validation.json`
- `outputs/benchmarks/linear_tearing_eigenvalue/linear_tearing_eigenvalue.npz`
- `outputs/benchmarks/linear_tearing_eigenvalue/figures/linear_tearing_eigenvalue.png`

![Direct Harris-sheet tearing eigenvalue gate](../_static/validation/linear_tearing_eigenvalue/linear_tearing_eigenvalue.webp)

This is a materially stronger tearing validation than the analytic scaling and
outer-region gates, but it is still a single reference eigenproblem. It does not
yet establish production nonlinear reconnection fidelity, Coppi-regime
dispersion curves, or plasmoid dynamics.

### Growth rate from $S=10^3$ to $10^8$

`mhx.physics.harris_tearing_growth_rate` solves the same equations on 64
Chebyshev points placed in the resistive layer. It uses the parity of the mode
to solve half of the domain, and `jax.grad` differentiates it in $S$, $k$, the
sheet width and the wall distance, with the point mapping held fixed. It needs
float64.

```python
import jax
from mhx.physics import harris_tearing_growth_rate

jax.config.update("jax_enable_x64", True)

rate = harris_tearing_growth_rate(1.0e6, 0.5)
slope = jax.grad(harris_tearing_growth_rate)(1.0e6, 0.5)
```

The table compares it at $ka=0.5$, $d/a=10$ with the constant-$\psi$ rate
{cite}`furth1963`

$$
\gamma_{\psi}=\left[\frac{\Gamma(1/4)}{2\pi\,\Gamma(3/4)}\right]^{4/5}
(ka)^{2/5}(\Delta' a)^{4/5}S^{-3/5}.
$$

| $S$ | $\gamma$ | $\gamma_\psi/\gamma$ |
| --- | --- | --- |
| $10^3$ | $1.312\times10^{-2}$ | 1.207 |
| $10^4$ | $3.697\times10^{-3}$ | 1.076 |
| $10^6$ | $2.481\times10^{-4}$ | 1.012 |
| $10^8$ | $1.580\times10^{-5}$ | 1.002 |

In ten tested unstable cases with $S$ from 250 to $10^8$, $ka$ from 0.05 to 0.9
and $d/a$ from 10 to 100, the rates agree to $10^{-5}$ with second-order
differences on fine uniform grids, extrapolated to zero step. Walls much further
away need more points: at $S=10^8$, $ka=0.9$, $d/a=10^4$ the error with 64
intervals is $9\times10^{-5}$.

### Finite-domain tearing dispersion gate

The next validation layer repeats the same finite-difference eigenproblem over
a small $ka$ scan. This is deliberately a FAST finite-domain gate, not a
production asymptotic scan. It checks:

$$
\operatorname{Re}\lambda(ka)>0 \quad\text{for sampled}\quad 0<ka<1,
$$

$$
\operatorname{Re}\lambda(ka)\le 0 \quad\text{for sampled}\quad ka>1,
$$

plus dense eigenpair residuals and the same $ka=0.5$ literature anchor used by
the direct eigenvalue gate. The default samples are
$ka=(0.3,0.5,0.7,0.9,1.1,1.2)$ at $S=1000$ and $d/a=10$.

Run the scan:

```bash
mhx benchmark linear-tearing-dispersion \
  --outdir outputs/benchmarks/linear_tearing_dispersion
```

Expected files:

- `outputs/benchmarks/linear_tearing_dispersion/diagnostics.json`
- `outputs/benchmarks/linear_tearing_dispersion/validation.json`
- `outputs/benchmarks/linear_tearing_dispersion/linear_tearing_dispersion.npz`
- `outputs/benchmarks/linear_tearing_dispersion/figures/linear_tearing_dispersion.png`

![Finite-domain Harris-sheet tearing dispersion gate](../_static/validation/linear_tearing_dispersion/linear_tearing_dispersion.webp)

The damping rates of the two stable samples, $ka=1.1$ and $1.2$, are not converged
in size: at $ka=1.1$ the rate is $-1.1\times10^{-4}$ on the default 576 points and
$-0.4\times10^{-4}$ on 768. The gate checks only their sign.

The scan is useful because it catches sign mistakes that a single unstable
eigenvalue cannot: the code must recover an unstable tearing band below
$ka=1$ and stable controls above $ka=1$. The remaining
research-grade target is a higher-resolution Lundquist-number sweep that
separates constant-$\psi$ FKR and large-$\Delta'$ Coppi branches.

### Harris eigenfunction layer gate

The direct eigenvalue and dispersion gates verify growth rates and residuals.
They do not by themselves verify that the selected eigenfunction has the
expected resonant-surface localization. MHX therefore adds a conservative FAST
shape gate over a Lundquist-number scan. For each sampled $S$, it solves the
same Harris eigenproblem and measures half-maximum widths for:

$$
b(x),\qquad \operatorname{Im}u(x),\qquad
j_1(x)=-\left(\frac{d^2}{dx^2}-k^2\right)b(x).
$$

The validation gates are deliberately qualitative:

$$
\Delta_u(S_1)>\Delta_u(S_2)>\cdots,\qquad
\operatorname{spread}(\Delta_b)/\langle\Delta_b\rangle \ll 1,
$$

where $\Delta_u$ is the flow-layer half-width and $\Delta_b$ is the outer flux
half-width. The fitted slopes are recorded and checked only against broad FAST
ranges. They should not be interpreted as production FKR/Coppi exponents.

```bash
mhx benchmark linear-tearing-layer \
  --outdir outputs/benchmarks/linear_tearing_layer
```

Expected files:

- `outputs/benchmarks/linear_tearing_layer/diagnostics.json`
- `outputs/benchmarks/linear_tearing_layer/validation.json`
- `outputs/benchmarks/linear_tearing_layer/linear_tearing_layer.npz`
- `outputs/benchmarks/linear_tearing_layer/figures/linear_tearing_layer.png`

![Harris-sheet tearing eigenfunction layer gate](../_static/validation/linear_tearing_layer/linear_tearing_layer.webp)

This gate is useful because it catches a different class of failure than a
growth-rate check: an implementation can select a plausible eigenvalue while
returning a poorly localized or mis-phased eigenfunction. The current gate
confirms monotonic narrowing of the flow layer and stability of the outer flux
envelope in the FAST scan.

### Time-domain Harris eigenmode replay

A growth-rate diagnostic is only useful if it recovers the known rate from a
time signal. MHX therefore reuses the same direct Harris-sheet operator
$L$ and selected eigenvector $q_0$ from the eigenvalue gate, then integrates

$$
\frac{dq}{dt}=Lq,\qquad q(0)=q_0,\qquad Lq_0=\lambda q_0 .
$$

For a pure eigenmode,

$$
\|q(t)\|_2 = \|q_0\|_2\exp(\operatorname{Re}\lambda\,t).
$$

The benchmark advances the finite-dimensional system with RK4, fits
$\log\|q(t)\|_2$ over the configured window, and gates:

$$
\frac{|\gamma_\mathrm{fit}-\operatorname{Re}\lambda|}
     {|\operatorname{Re}\lambda|}\le \epsilon_\gamma,
\qquad
\max_t\frac{|\|q(t)\|_2-\exp(\operatorname{Re}\lambda t)|}
          {\exp(\operatorname{Re}\lambda t)}
\le \epsilon_A .
$$

It also verifies that the final state remains aligned with the initial
eigenvector. This closes the loop between eigenvalue calculation, time
integration, and growth fitting. It is still a linear finite-domain replay; it
does not claim nonlinear island growth or saturation.

```bash
mhx benchmark linear-tearing-timedomain \
  --outdir outputs/benchmarks/linear_tearing_timedomain
```

Expected files:

- `outputs/benchmarks/linear_tearing_timedomain/diagnostics.json`
- `outputs/benchmarks/linear_tearing_timedomain/validation.json`
- `outputs/benchmarks/linear_tearing_timedomain/linear_tearing_timedomain.npz`
- `outputs/benchmarks/linear_tearing_timedomain/figures/linear_tearing_timedomain.png`

![Time-domain Harris-sheet tearing eigenmode replay](../_static/validation/linear_tearing_timedomain/linear_tearing_timedomain.webp)

### Periodic current-sheet eigenvalue gate

The first nonzero-equilibrium spectrum gate now assembles the full flattened
JVP matrix on a deliberately tiny grid for

$$
\psi_0=A\cos(2\pi y/L_y),\qquad \omega_0=0.
$$

This is still not an FKR/Coppi growth-rate claim. It is a conservative
operator-stability gate between exact bracket tests and future asymptotic
tearing benchmarks. The benchmark checks:

$$
\|L\,\mathbf{1}_\psi\|_2 \approx 0,\qquad
\|L\,\mathbf{1}_\omega\|_2 \approx 0,
$$

for the two mean/gauge modes, solves the complete dense spectrum, and requires
the non-gauge spectrum to be damped:

$$
\max_{\lambda\notin\mathrm{gauge}}\operatorname{Re}\lambda
\le
-c\,\min(\eta,\nu)\,k_{\min}^2,
$$

with $c=0.25$ in the FAST gate. It also stores the selected dense eigenpair and
checks the residual

$$
\frac{\|Lv-\lambda v\|_2}{\|v\|_2}
$$

against a tight x64 tolerance.

```bash
mhx benchmark current-sheet-eigenvalue \
  --outdir outputs/benchmarks/periodic_current_sheet_eigenvalue
```

Expected files:

- `outputs/benchmarks/periodic_current_sheet_eigenvalue/diagnostics.json`
- `outputs/benchmarks/periodic_current_sheet_eigenvalue/validation.json`
- `outputs/benchmarks/periodic_current_sheet_eigenvalue/periodic_current_sheet_eigenvalue.npz`
- `outputs/benchmarks/periodic_current_sheet_eigenvalue/figures/periodic_current_sheet_spectrum.png`

![Periodic current-sheet eigenvalue gate](../_static/validation/periodic_current_sheet_eigenvalue/periodic_current_sheet_spectrum.webp)

### Periodic current-sheet time-domain replay

The dense spectrum gate proves that the assembled periodic current-sheet JVP has
the expected gauge modes and a damped non-gauge spectrum on the FAST grid. The
time-domain replay adds the next solver-level check: select a real decaying
eigenmode of the same operator and integrate

$$
\frac{d q}{dt}=Lq,\qquad q(0)=v,\qquad Lv=\lambda v.
$$

For this linear initial value problem the exact solution is

$$
q(t)=e^{\lambda t}v .
$$

The benchmark advances $q$ with the RK4 path used by MHX validation workflows,
then gates both the full state-vector error and the decay-rate fit from
$\log\|q(t)\|_2$:

$$
\epsilon_q(t)=\frac{\|q_{\mathrm{RK4}}(t)-e^{\lambda t}v\|_2}
{\|e^{\lambda t}v\|_2},\qquad
\gamma_{\mathrm{fit}}\approx \lambda .
$$

This is deliberately a linear operator/time-step bridge, not a nonlinear
magnetic-island or FKR/Coppi tearing-growth claim.

```bash
mhx benchmark current-sheet-timedomain \
  --outdir outputs/benchmarks/periodic_current_sheet_timedomain
```

Expected files:

- `outputs/benchmarks/periodic_current_sheet_timedomain/diagnostics.json`
- `outputs/benchmarks/periodic_current_sheet_timedomain/validation.json`
- `outputs/benchmarks/periodic_current_sheet_timedomain/periodic_current_sheet_timedomain.npz`
- `outputs/benchmarks/periodic_current_sheet_timedomain/figures/periodic_current_sheet_timedomain.png`

![Periodic current-sheet time-domain replay](../_static/validation/periodic_current_sheet_timedomain/periodic_current_sheet_timedomain.webp)

## Reconnection scaling theory gates

### Reconnection scaling gates

The next validation layer checks that MHX's analytic benchmark scaffolds encode
the literature exponents that future numerical benchmarks must recover.

For constant-$\psi$ FKR tearing, using the Harris-sheet proxy

$$
\Delta'a = 2\left[(ka)^{-1}-ka\right],
$$

MHX gates the order-unity-coefficient-free scalings

$$
\gamma\tau_a \sim S_a^{-3/5}(ka)^{2/5}(\Delta'a)^{4/5},
\qquad
\delta/a \sim S_a^{-2/5}(ka)^{-2/5}(\Delta'a)^{1/5}.
$$

![FKR constant-psi scaling](../_static/validation/reconnection_scaling/fkr_scaling.webp)

For a Sweet-Parker current sheet, the Loureiro--Schekochihin--Cowley plasmoid
theory predicts

$$
\gamma_{\max}\tau_A \sim S^{1/4}, \qquad k_{\max}L \sim S^{3/8}.
$$

![Sweet-Parker plasmoid scaling](../_static/validation/reconnection_scaling/plasmoid_scaling.webp)

For ideal tearing, MHX checks the Pucci--Velli aspect-ratio scaling

$$
a/L \sim S^{-1/3}.
$$

![Ideal-tearing scaling](../_static/validation/reconnection_scaling/ideal_tearing_scaling.webp)

Run the scaling gates:

```bash
mhx benchmark scaling --outdir outputs/benchmarks/reconnection_scaling
```

Expected files:

- `outputs/benchmarks/reconnection_scaling/diagnostics.json`
- `outputs/benchmarks/reconnection_scaling/validation.json`
- `outputs/benchmarks/reconnection_scaling/scaling_history.npz`
- `outputs/benchmarks/reconnection_scaling/figures/fkr_scaling.png`
- `outputs/benchmarks/reconnection_scaling/figures/plasmoid_scaling.png`
- `outputs/benchmarks/reconnection_scaling/figures/ideal_tearing_scaling.png`

These gates do not prove the PDE solver has recovered FKR or plasmoid growth.
They make the expected exponents explicit, tested, plotted, and reviewable so
that future eigenmode and nonlinear-current-sheet benchmarks have fixed targets.
