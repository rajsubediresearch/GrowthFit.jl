# GrowthFit.jl

[![CI](https://github.com/rajsubediresearch/GrowthFit.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/rajsubediresearch/GrowthFit.jl/actions/workflows/CI.yml)
[![DOI](https://zenodo.org/badge/1313363249.svg)](https://doi.org/10.5281/zenodo.21696876)

Phenomenological growth-model fitting, uncertainty quantification, and
short-term forecasting for epidemic incidence data in Julia.

A Julia port of the R and MATLAB toolboxes of the same design, with the
numerical fixes from those ports carried across: SLSQP rather than plain
gradient descent, data-scaled bounds on the carrying capacity `K`, and a
sanity guard on implausibly-scaled trajectories under negative-binomial
error.

## What's new in 0.4.1

**The saturation level `K` is bounded by the initial value, not by 20.** For
GLM, GRM, LM and Richards, every point the optimizer tries now has `K > I0`,
and nothing else holds `K` up. Through 0.4.0, `K` could fall below the
initial value, where the curve declines from the start and the incidence is
negative (the likelihood then floored those values instead of rejecting
them), while LM's `K` could not go below 20. Noisy counts can add up to more
than the mean final size, so the fitted `K` may now be below the observed
total. On GrowthPredict's 12-week Poisson test series (total 15), LM's `K`
moves from the old floor of 20 to 14.5. The same change in GrowthPredict
v1.2.2 improved interval coverage for logistic growth under Poisson noise.
With an estimated initial value the optimizer searches `K` through the gap
`K - I0`, and every bootstrap replicate shares the observed series' limits
on `K` and `I0`. `kbound = :legacy` (in `fit_growth_model`, `run_bootstrap`
and `rolling_windows`) reproduces 0.4.0. Fits far from the bounds, such as
Jalisco's, are unaffected.

## What's new in 0.4.0

**Much faster.** The optimizer now searches in rescaled coordinates (every
estimated parameter mapped onto [0, 1], `r`, `K` and `alpha` on the log
scale), the ODE solver gives up on pathological trial points after 10,000
steps instead of 100,000, and bootstrap replicates start from the point
estimate. On the bundled Jalisco series a 300-replicate GRM bootstrap takes
seconds, and the test suite runs in under a minute. Point fits are unchanged:
the Jalisco GRM/NB1 fit reaches the same optimum to every printed digit.

**Two more error structures.** `:nb2` (variance `μ + α·μ²`) and `:nbpow`
(variance `μ + α·μ^d`, with `d` estimated in [0.6, 5]), as in GrowthPredict.
On Jalisco, `:nbpow` puts `d` at 1.05 and does not improve AICc on `:nb1`,
while `:nb2` is clearly worse (ΔAICc 15) and also shifts the growth
parameters (`p` 0.83 → 0.60). The variance assumption is not just about
interval width.

**Estimating the initial value.** `fix_I0 = false` estimates the curve's
starting value instead of fixing it at the first observation, which then
counts as data. On Jalisco, whose first week has 1 case followed by 18 and
26, pinning the curve to that week inflates `r` (0.82 against 0.45 when the
start is estimated).

**A baseline to beat.** Every forecast is now scored against a flat
"nothing changes" baseline with uncertainty from its own past errors
(`baseline_forecast`, from GrowthPredict and the COVID-19 Forecast Hub).
`skill_vs_baseline(rw)` reports, per horizon, the model's WIS relative to
the baseline both as a ratio of means and as a typical per-window ratio.
Report both: on Jalisco, GLM's ratio of means is 1.1–1.5 (worse than the
baseline, driven by a few weeks around the peak), while its typical ratio
is 0.65–0.99 (better in most weeks, by 35% at four weeks ahead).

**Bound flags.** `FitResult.at_lower` / `at_upper` list estimated parameters
that ended on their search bound, `bound_shares(boot)` gives the share of
bootstrap replicates that did, and rolling windows report them per window.
An estimate on a bound was not located by the data; see Known limitations.

## Installation

Make a folder for your analysis, open a terminal **in that folder**, and start
Julia with the current directory as its project:

```
cd path/to/my_analysis
julia --project=.
```

Any terminal works — Terminal on macOS, bash or zsh on Linux, Command Prompt
or PowerShell on Windows. Two Windows notes: use backslashes in paths
(`cd E:\Julia\my_analysis`), and in Command Prompt you must switch drive
first by typing the drive letter on its own line (`E:`) before `cd`.

If `julia` is not recognised, it is not on your PATH. The
[juliaup installer](https://julialang.org/install/) sets this up; restart the
terminal after installing.

Then, at the `julia>` prompt:

```julia
using Pkg
Pkg.add("GrowthFit")
```

That is all. The `--project=.` flag tells Julia to use the folder you are in,
so it writes a `Project.toml` and `Manifest.toml` there recording exactly
which package versions your analysis used.

Start Julia the same way every time you return to that folder, and everything
is already installed:

```bash
cd path/to/my_analysis
julia --project=.
```

To run a script in that folder:

```bash
julia --project=. my_analysis.jl
```

<details>
<summary>Why <code>--project=.</code> rather than just installing?</summary>

Running `Pkg.add("GrowthFit")` without a project puts it in Julia's default
environment, which is shared by everything you have ever installed. The
resolver then has to satisfy all of it at once, and it may pin a dependency
to an older version to keep something unrelated happy — leaving you with a
version combination nobody tested.

A per-analysis project gives the resolver a clean problem, and the
`Manifest.toml` it writes is what makes the analysis reproducible months
later: `Pkg.instantiate()` in that folder restores the exact versions.

If you ever do hit a resolution failure, a throwaway environment isolates
whether your other packages are the cause:

```julia
using Pkg
Pkg.activate(mktempdir())
Pkg.add("GrowthFit")
```

</details>

## Models

Seven nested phenomenological growth models, fitted to cumulative incidence
and reported as weekly incidence. `x` is cumulative cases, `r` the growth
rate, `p` the deceleration-of-growth parameter, `a` a shape parameter, and
`K` the final epidemic size.

| `flag`  | Model                             | ODE                        | Free parameters |
| ------- | --------------------------------- | -------------------------- | --------------- |
| `:exp`  | Exponential Growth Model (EXP)    | `dx = r·x`                 | `r`             |
| `:ggm`  | Generalized Growth Model (GGM)    | `dx = r·x^p`               | `r, p`          |
| `:lm`   | Logistic Model (LM)               | `dx = r·x·(1 − x/K)`       | `r, K`          |
| `:glm`  | Generalized Logistic Model (GLM)  | `dx = r·x^p·(1 − x/K)`     | `r, p, K`       |
| `:rich` | Richards Model (RICH)             | `dx = r·x·(1 − (x/K)^a)`   | `r, a, K`       |
| `:grm`  | Generalized Richards Model (GRM)  | `dx = r·x^p·(1 − (x/K)^a)` | `r, p, a, K`    |
| `:gom`  | Gompertz Model (GOM)              | `dx = r·x·exp(−a·(t−t₀))`  | `r, a`          |

In the Gompertz model `t₀` is the first time point of the series being
fitted, so `r` is the growth rate at its start (since v0.3.1; before, the raw
time label was used, which mattered for windows starting after week 0).

Note that GLM here is the Generalized *Logistic* Model, not the generalized
linear model of `GLM.jl`.

Error structures: `:normal` (least squares), `:poisson`, and three negative
binomials: `:nb1` (`Var = μ + α·μ`), `:nb2` (`Var = μ + α·μ²`) and `:nbpow`
(`Var = μ + α·μ^d`, `d` estimated). For epidemic case counts `:nb1` is
the appropriate default — counts are almost always overdispersed relative to
Poisson.

**How fits and scores are defined (since v0.3.2).** The first observation is
the initial condition, so it is left out of the likelihood and out of the
AICc count. Under `:normal`, the bootstrap's Gaussian noise uses the fit's
residual standard deviation, `sqrt(SSE / (n − 1 − k))`, stored as
`FitResult.alpha`; through v0.3.1 it was fixed at 1, which made least-squares
intervals far too narrow. MAE and MSE score the issued predictive median (the
median of the forecasts with observation noise), as GrowthPredict v1.2.0
does; the noise-free model median is kept as `y_model_median`. WIS and
coverage are unchanged.

## Usage

```julia
using GrowthFit

timevect = collect(1.0:40.0)
ydata    = weekly_incidence          # your data

# Optional pre-screen: is this model even identifiable on this window?
screen_all_models(timevect, ydata)

# Point estimate
res = fit_growth_model(:grm, timevect, ydata; dist = :nb1)

# Parametric-bootstrap uncertainty + 3-step-ahead forecast
boot = run_bootstrap(:grm, timevect, ydata, res;
                     dist = :nb1, M = 300, forecast_horizon = 3, seed = 20260726)

# Fit/forecast panel with parameter histograms
plt = plot_fit_and_forecast(boot, timevect, ydata, ydata_all, timevect_all;
                            forecast_horizon = 3)
savefig(plt, "fit_forecast.png")
```

The bootstrap is multithreaded. Start Julia with `-t 8` (or however many
cores you have) to use it — `julia --project=. -t 8`. Results are identical
however many threads you use; see Reproducibility below.

### Running the worked example

[`examples/run_example.jl`](examples/run_example.jl) fits, bootstraps,
forecasts and scores a real measles series, writing plots and CSVs to
`output/`. It is the fastest way to see what the package does end to end.

**1. Get the repository.** Either clone it:

```
git clone https://github.com/rajsubediresearch/GrowthFit.jl.git
cd GrowthFit.jl
```

or download the ZIP from the green **Code** button on GitHub, extract it, and
`cd` into the extracted folder.

**2. Start Julia from inside that folder**, using the examples environment.
The `-t 8` gives the bootstrap eight threads; use a number no higher than
your core count, or leave it off entirely.

```
julia --project=examples -t 8
```

**3. At the `julia>` prompt**, install the dependencies and run it:

```julia
using Pkg
Pkg.develop(path = ".")     # use the GrowthFit source in this clone
Pkg.instantiate()           # install what the example needs

include("examples/run_example.jl")
```

The first `instantiate` downloads and compiles the dependencies, which takes
a few minutes. After that, starting up takes seconds.

Everything from step 3 onward happens at the Julia prompt, so it is identical
on every operating system and shell.

**4. Look at `output/`** for the fit and forecast plot, parameter estimates
with confidence intervals, performance metrics, and the saved fit object.

To change the model, error structure, dataset or forecast horizon, edit the
variables at the top of `examples/run_example.jl` and re-run step 3's
`include` line — no need to restart Julia.

## Rolling-window analysis

A single fit to the whole series tells you how well a model describes an
epidemic after the fact. A rolling-window run tells you how it would have
performed had you run it week after week as the data arrived: each window is
fitted independently, with its own initial condition and bootstrap, and its
forecast is scored against the weeks that followed.

```julia
rw = rolling_windows(:rich, timevect, ydata;
                     windowsize = 20, forecast_horizon = 4,
                     dist = :nb1, M = 300, seed = 2026)

rw                           # summary
rw[5].fit.r                  # one window's fit; rw iterates over windows
parameter_trajectory(rw)     # r, p, a, K, alpha with 95% intervals, per window
skill_trajectory(rw)         # AICc, calibration and forecast metrics, per window
forecast_skill_by_step(rw)   # one row per window × forecast step
```

Window `i` covers observations `i : i+windowsize-1`. By default every window
that fits is run; pass `windows = 1:3` (or any vector of indices) for a
subset. Late windows score only the forecast steps that were actually
observed, and a window ending at the last observation is left unscored.

The three accessors return column tables, so they go straight into
`DataFrame(...)` or `CSV.write(...)` if you use those packages. The package
writes no files itself.

**Cost.** A run is one full fit plus bootstrap per window. On the bundled
Jalisco series (41 weeks, `windowsize = 20`, so 22 windows) that is about
8 seconds per window at `M = 50` on 8 threads. Start with `M = 50` and
`windows = 1:3` to estimate the cost before a full run.

**Comparing models.** Run `rolling_windows` once per model with the same
`seed` and compare window by window. Two cautions, both visible on Jalisco:

- AICc compares models fitted to the *same* window, never one window with
  another, since each window is different data. Before the peak it also
  cannot separate the saturating models: with no turnover in the data, `K`
  is unidentified and GLM and GRM collapse onto GGM, so AICc favours GGM
  until a post-peak week enters the window.
- Fitting a window well says little about forecasting from it. On Jalisco
  GGM covered 92% of each window's own observations but 6% of the following
  weeks, because it has no saturation term and cannot turn at the peak.
  Compare models on forecast skill (`WIS_fc`, `Coverage95PI_fc`).

Under `:poisson` and `:nb1`, `compute_aicc` values are large and negative.
That is expected: the likelihood omits a data-only `log(y!)` term, as the
R/MATLAB toolboxes do, which shifts every model on the same data equally and
leaves rankings unchanged.

## Reproducibility

`run_bootstrap` derives one random stream per replicate index from a single
master `seed`, so results depend only on that seed and **not** on
`Threads.nthreads()`. Pass an explicit `seed` when reporting intervals. With
`seed = nothing` (the default) a master seed is drawn from the global RNG, so
an upstream `Random.seed!` still pins the whole run.

`fit_growth_model` does not take a `seed`; its random restarts draw from the
global RNG, so call `Random.seed!` before it if you need the point estimate
pinned to the last digit. The run-to-run variation is at optimizer
convergence tolerance (~1e-8), not at any scientifically meaningful scale.

`rolling_windows` derives each window's streams, for both the restarts and
the bootstrap, from the master `seed` and the window index. A window is
therefore identical whether it was run alone or as part of a larger set, so
one suspicious window can be re-run and reproduced exactly. The master seed
actually used is stored in `rw.seed`.

## API

**Fitting** — `fit_growth_model`, `solve_incidence`, `negloglik`, `FitResult`,
`ERROR_STRUCTURES`

**Uncertainty** — `run_bootstrap`, `simulate_noisy_curve`, `BootstrapResult`,
`compute_calibration_performance`, `compute_forecast_performance`,
`bound_shares`

**Baseline** — `baseline_forecast`, `skill_vs_baseline`

**Rolling windows** — `rolling_windows`, `RollingWindowResult`, `WindowFit`,
`parameter_trajectory`, `skill_trajectory`, `forecast_skill_by_step`

**Model comparison** — `compute_aicc`

**Identifiability** — `screen_identifiability`, `screen_all_models`,
`print_identifiability_summary`

**Plotting** — `plot_fit_and_forecast`

## Known limitations

**The identifiability screen is local.** `screen_identifiability` evaluates
parameter sensitivity around a single parameter point, not as a global
property of the model. A collinearity index below ~20 (Omlin & Reichert,
2001) suggests the free trajectory parameters can be distinguished from the
shape of the data. Above that, treat individual parameter estimates with
caution even when the fit looks good — and remember the diagnostic describes
the surface near your fit, not everywhere.

**`fit_growth_model` has no `seed` argument.** Pass `rng = Xoshiro(n)` to pin
its random restarts; see Reproducibility above.

**The bound on an estimated initial value can bind.** With `fix_I0 = false`
the start is searched in `[max(1, 0.2·y₁), 5·max(1, y₁)]`, as in
GrowthPredict. When the first observation is unusually small this caps the
estimate: on Jalisco (`y₁ = 1`) it lands at exactly 5 and is flagged in
`at_upper`. The parameters of such a fit are not the unconstrained optimum.

**Bounds on the growth rate.** For GGM, GLM and GRM, `r` is searched up to
`10 × max(cases)` per time step (at least 20), because with `p < 1` it scales
with the counts; the other models keep `r ≤ 20`. Pass `rbounds = (lo, hi)`
to `fit_growth_model`, `run_bootstrap` or `rolling_windows` to set it. With
GRM, `r` can still end on its bound when `a` is near zero, since the two
trade off — read them together. With `r` free, `p` falls towards its floor
of 0.01 on windows that cover only the declining tail: a large `r` with a
small `p` describes a flattening curve. On the bundled Jalisco series this
improved the in-window fit of GGM, GLM and GRM on the tail (AICc lower by up
to 25) but made GLM's and GRM's tail forecasts worse; the old cap of 20 had
been acting as an accidental constraint. Mean forecast skill across all
windows was essentially unchanged. If that matters for your data, compare
with `rbounds = (1e-4, 20.0)`.

**These are single-wave models.** Multi-wave epidemics, mid-outbreak
interventions, and reporting artifacts all break the assumption that one
growth curve describes the series.

## Least-squares convergence (fixed in v0.2.0)

Kept here because the diagnosis is worth not repeating.

Through v0.1.1, `dist = :normal` fits were unreliable. SLSQP would return its
starting point unchanged while reporting `Success`, and extra restarts did
not help. On the bundled Jalisco measles example it reached SSE 783,855; the
MATLAB implementation this toolbox is ported from reaches 135,363 on the same
problem with a 25-point MultiStart search.

The cause is SLSQP's line search failing when the gradient is large relative
to the feasible region. At the stall point the scaled gradient components are
of order 1e6 against an objective of order 1e5 — nowhere near stationary. The
optimizer simply cannot take a step.

Ruled out by testing, each of which made matters *worse* rather than better:
log-space reparameterization of `r` and `K`; narrowing `Kmax_mult`; adding
restarts. Automatic differentiation was never implicated — ForwardDiff
gradients agree with central differences to ~8 significant digits.

v0.2.0 polishes the search result with a derivative-free COBYLA pass, from
both the best SLSQP point and the warm start, keeping the lowest objective.
Polishing from the SLSQP point alone is not sufficient: COBYLA is a local
method and cannot cross basins, which gets SSE only to 125,037. With both
starts it reaches 83,440 — better than either previous implementation. Pass
`polish = false` to recover the earlier behaviour.

Poisson and negative-binomial fits were never affected and are unchanged:
their log-scale objectives are far better conditioned across `r` and `K`.
This is asserted in the test suite rather than assumed — a fit with and
without polish must agree.

One substantive point falls out of this. Under least squares the residuals
near the peak dominate, so the fit drives `p` to 1 (no sub-exponential
deceleration). Under NB1 the relative errors matter, so the early low-count
weeks pull `p` down to ~0.84. The error structure decides which part of the
curve the fit prioritizes, and `p` is the parameter most sensitive to that
choice — another reason `:nb1` is the appropriate default for count data.

## Citation

If you use this package, please cite it via its DOI:

> Subedi, R. GrowthFit.jl: Phenomenological growth-model fitting,
> uncertainty quantification, and short-term forecasting for epidemic
> incidence data. https://doi.org/10.5281/zenodo.21696876

The DOI above always resolves to the most recent release. See
[`CITATION.cff`](CITATION.cff), or use GitHub's "Cite this repository"
button, for a formatted entry.

## License

MIT
