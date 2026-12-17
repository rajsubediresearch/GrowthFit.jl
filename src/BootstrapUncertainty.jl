"""
BootstrapUncertainty.jl -- parametric bootstrap for parameter/forecast
uncertainty. Each replicate resamples data around the point-estimate fit
(matching the chosen error structure) and refits via `fit_growth_model`,
warm-started from the original point estimate. This is the approach that
was validated against MATLAB's toolbox for the hardest case tested
(GRM under NB1 error) -- unlike MCMC with a plain random-walk sampler, each
replicate gets its own independent gradient-aware search, so there's no
random-walk-into-a-flat-region failure mode.
"""
module BootstrapUncertainty

using Random, Distributions, Statistics

using ..FitGrowthModel: solve_incidence, fit_growth_model, FitResult, default_rbounds,
                        K_BOUND_MODES, _search_box

export BootstrapResult, simulate_noisy_curve, run_bootstrap,
       compute_calibration_performance, compute_forecast_performance,
       baseline_forecast, bound_shares

"""
    simulate_noisy_curve(mean_curve, dist, alpha, rng; d = 1.0, draw_first = false)

Simulate one noisy observation realization around `mean_curve` (a vector of
weekly incidence means) under the chosen error structure. Used both to build
bootstrap resampled datasets and (with more replicates) to build forecast
prediction-interval bands. Negative binomial noise has variance
`mu + alpha*mu^d`, with `d = 1` (`:nb1`), 2 (`:nb2`) or the given `d`
(`:nbpow`). The first value is copied from `mean_curve` (it is the fixed
initial condition) unless `draw_first = true`, used when the initial value
was estimated.
"""
function simulate_noisy_curve(mean_curve::AbstractVector, dist::Symbol, alpha::Float64,
                              rng=Random.default_rng(); d::Real = 1.0,
                              draw_first::Bool = false)
    n = length(mean_curve)
    out = similar(mean_curve)
    out[1] = mean_curve[1]
    for t in (draw_first ? 1 : 2):n
        mu = max(mean_curve[t], 1e-6)
        if dist == :normal
            out[t] = max(rand(rng, Normal(mu, alpha)), 0.0)
        elseif dist == :poisson
            out[t] = rand(rng, Poisson(mu))
        elseif dist == :nb1
            # Var = mu + alpha*mu  =>  standard NB(r, p) reparameterization
            var_ = mu + alpha * mu
            p_ = mu / var_
            r_ = mu * p_ / (1 - p_)
            out[t] = rand(rng, NegativeBinomial(r_, p_))
        elseif dist == :nb2 || dist == :nbpow
            dd = dist == :nb2 ? 2.0 : d
            extra = alpha * mu^dd              # variance above Poisson
            if extra <= 1e-10 * mu
                # Overdispersion too small to represent: NB(size, p) with p
                # rounding to 1 would fail, and the draw is Poisson anyway.
                out[t] = rand(rng, Poisson(mu))
            else
                sz = mu^2 / extra
                out[t] = rand(rng, NegativeBinomial(sz, sz / (sz + mu)))
            end
        else
            error("Unknown error structure: $dist")
        end
    end
    return out
end

struct BootstrapResult
    flag::Symbol
    dist::Symbol
    params::Matrix{Float64}          # M x 7: r, p_exp, a, K, alpha, d, I0
    fit_curves::Matrix{Float64}      # length(timevect) x M, calibration period, clean
    forecast_curves::Matrix{Float64} # length(timevect_forecast) x M, clean (no obs noise)
    forecast_noisy::Matrix{Float64}  # length(timevect_forecast) x (M*20), WITH obs noise (for PI bands)
    n_success::Int
    bound_flags::Matrix{Int8}        # M x 7, same columns as params: -1 on lower bound, +1 on upper, 0 inside
end

"""
    run_bootstrap(flag, timevect, ydata, point_fit; dist=:nb1, M=300,
                  forecast_horizon=0, n_restarts_boot=1, noise_reps=20,
                  seed=nothing, rbounds=nothing, polish_boot=false,
                  kbound=:latent, Kmax_mult=1000.0, rng=Random.default_rng())

Run `M` bootstrap replicates. `point_fit` is a `FitResult` from
`fit_growth_model` on the original data -- each replicate is warm-started
from it. `n_restarts_boot` extra random restarts per replicate (kept small;
SLSQP reliably finds the right basin from a good warm start, so heavy
multistart per replicate is usually unnecessary overhead -- see project
history where this was identified as a real speedup opportunity that wasn't
tested in the R version).

## Search in replicates

Since v0.4.0 each replicate starts from three points: the point estimate,
the heuristic guess used for the original fit, and one random restart
(`n_restarts_boot = 1`), with no derivative-free polish (`polish_boot =
false`).

How these defaults were chosen. On the full Jalisco GRM/NB1 fit, which is
well determined, starting from the point estimate alone
(M = 100) all three settings below gave identical 95% intervals for every
parameter, to four significant figures, at very different cost (timed
before the ODE step cap, which brought the first setting down to 26 s):

    polish on,  1 random restart per replicate   411 s
    polish off, 1 random restart per replicate   400 s
    polish off, no random restart                2.2 s

Starting from the point estimate alone was not enough in a poorly
determined rolling window (Richards, window ending just before the peak),
where replicates stayed on a flat ridge in K; the heuristic start fixes
most of that. Around the peak, GRM's forecast scores still depend on how
hard each replicate searches along that ridge: over 12 rolling windows its
mean forecast WIS was 106.7 with no random restart and 98.0 with three
restarts plus polish (all other windows identical). Scored on each
replicate's own data, one random restart missed the best fit in 1 of 100
replicates, against 4 of 100 with none, at about three times the cost of
none and far below v0.3.2's. Set `n_restarts_boot = 3, polish_boot = true`
for the most thorough search.

Raise either for a series where you suspect replicates land in a different
basin from the point fit.

`polish_boot` is passed to each replicate's `fit_growth_model` as `polish`.
Replicates start from the point fit, so the derivative-free polish rarely
changes them, and skipping it makes the bootstrap markedly faster.

## Bounds on `r`

Every replicate is fitted with the same interval for `r`: `rbounds` if given,
otherwise `default_rbounds` computed once from the observed `ydata`. A
data-scaled interval recomputed for each resampled series would move with
the noise and could exclude the fitted value (GrowthPredict fixes the
bootstrap box to the observed-data fit for the same reason).

## Bounds on `K` and the initial value

`kbound` is passed to every replicate's `fit_growth_model` (see
`K_BOUND_MODES`); use the value the point fit used. Under the default
`:latent`, every replicate also gets the same upper limit on `K` and the same
interval for an estimated initial value, computed once from the observed
`ydata` with `Kmax_mult`, for the reason given for `r` above. Under
`:legacy` each replicate recomputes them from its own counts, as in v0.4.0.

## Reproducibility

Replicate `j` draws from its own `Xoshiro` stream, derived deterministically
from a single master seed. This makes results depend only on that seed --
NOT on `Threads.nthreads()`.

That independence is the point of the change. Previously each replicate used
the per-task RNG that `Threads.@threads` hands out, which is thread-SAFE and
reproducible at a fixed thread count, but `@threads` chunks the loop by
`nthreads()`, so the streams land on different replicate indices when the
thread count changes. Measured on the Jalisco GRM/NB1 fit (M=50, same seed):
the 95% interval for `r` was [0.583, 1.145] on 4 threads and [0.586, 1.084]
on 8. Reproducible within a run configuration, not across one.

`seed` controls the master seed:
  * `seed = <Int>` -- fully explicit; the same value always gives the same
    replicates, on any machine and any thread count. Prefer this when
    reporting intervals.
  * `seed = nothing` (default) -- one master seed is drawn from `rng`
    serially before the loop, so an upstream `Random.seed!(...)` still makes
    the whole run reproducible, and successive calls in one session differ
    as you would expect.

`rng` is only ever touched on the main task, before any replicate starts, so
passing an explicit RNG object is now safe. (It previously was not: an
`Xoshiro` passed here would have been shared mutable state across threads.
The default `Random.default_rng()` was safe because it resolves to the
per-task RNG.)
"""
function run_bootstrap(flag::Symbol, timevect::AbstractVector, ydata::AbstractVector,
                       point_fit::FitResult; dist::Symbol=:nb1, M::Int=300,
                       forecast_horizon::Int=0, n_restarts_boot::Int=1, noise_reps::Int=20,
                       seed::Union{Nothing,Integer}=nothing,
                       rbounds=nothing,
                       polish_boot::Bool=false,
                       kbound::Symbol=:latent,
                       Kmax_mult::Float64=1000.0,
                       rng=Random.default_rng())
    kbound in K_BOUND_MODES ||
        error("Unknown kbound: $kbound. One of $(join(K_BOUND_MODES, ", ")).")
    if dist == :normal && !(isfinite(point_fit.alpha) && point_fit.alpha >= 0)
        error("run_bootstrap: under dist=:normal the noise level is the fit's " *
              "residual SD, which is $(point_fit.alpha). That happens when the " *
              "series has no residual degrees of freedom (too few points for " *
              "the model) or the fit failed.")
    end
    n_cal = length(timevect)
    timevect_forecast = forecast_horizon > 0 ?
        vcat(timevect, timevect[end] .+ (1:forecast_horizon)) : timevect
    n_fc = length(timevect_forecast)

    params = zeros(M, 7)
    bound_flags = zeros(Int8, M, 7)
    fit_curves = zeros(n_cal, M)
    forecast_curves = zeros(n_fc, M)
    forecast_noisy_list = Vector{Matrix{Float64}}(undef, M)
    # Per-replicate success flags rather than a shared counter: `n_success += 1`
    # inside Threads.@threads is a read-modify-write on one Int from several
    # threads, so increments can be lost. Count after the loop instead.
    success = falses(M)

    # One master seed, drawn serially on the main task, then one independent
    # stream per replicate index. Replicate j always gets stream j, however
    # @threads happens to chunk the loop.
    master = seed === nothing ? rand(rng, UInt64) : UInt64(seed)
    rb = rbounds === nothing ? default_rbounds(flag, timevect, ydata) : rbounds
    # Every replicate starts from both the point estimate (where a
    # well-determined replicate's optimum lies) and the heuristic guess
    # (which reaches the other basin when the fit is poorly determined).
    # Through v0.3.2 replicates used only the heuristic guess plus a random
    # restart, despite the docstring.
    start0 = [point_fit.r, point_fit.p_exp, point_fit.a, point_fit.K, point_fit.alpha,
              point_fit.d, point_fit.I0]
    # An estimated initial value is resampled and re-estimated like any other
    # parameter; a fixed one stays the first observation.
    est_I0 = !point_fit.I0_fixed
    box = kbound == :legacy ? nothing : _search_box(flag, ydata, Kmax_mult, !est_I0, kbound)
    rngs = [Random.Xoshiro(hash((master, j))) for j in 1:M]

    Threads.@threads for j in 1:M
        rng_j = rngs[j]
        boot_data = simulate_noisy_curve(point_fit.fitcurve, dist, point_fit.alpha, rng_j;
                                         d = point_fit.d, draw_first = est_I0)

        best = fit_growth_model(flag, timevect, boot_data;
                                dist=dist, alpha0=point_fit.alpha,
                                n_restarts=n_restarts_boot, rbounds=rb,
                                start=start0, fix_I0=!est_I0,
                                kbound=kbound, box=box,
                                polish=polish_boot, rng=rng_j)

        # Fallback to the point estimate if this replicate failed to converge,
        # so one bad replicate doesn't propagate NaNs through the whole matrix
        # (mirrors the R version's fallback-to-point-estimate behavior).
        use = best.converged && isfinite(best.objective) ? best : point_fit

        params[j, :] = [use.r, use.p_exp, use.a, use.K, use.alpha, use.d, use.I0]
        for (c, nm) in enumerate((:r, :p, :a, :K, :alpha, :d, :I0))
            nm in use.at_lower && (bound_flags[j, c] = -1)
            nm in use.at_upper && (bound_flags[j, c] = 1)
        end

        curve_full = solve_incidence(flag, use.r, use.p_exp, use.a, use.K, use.I0,
                                     timevect_forecast)
        if curve_full === nothing || any(!isfinite, curve_full)
            curve_full = fill(NaN, n_fc)
        end
        forecast_curves[:, j] = curve_full
        fit_curves[:, j] = curve_full[1:n_cal]

        noisy = zeros(n_fc, noise_reps)
        for k in 1:noise_reps
            noisy[:, k] = any(!isfinite, curve_full) ? fill(NaN, n_fc) :
                          simulate_noisy_curve(curve_full, dist, use.alpha, rng_j; d = use.d,
                                               draw_first = est_I0)
        end
        forecast_noisy_list[j] = noisy

        success[j] = use.converged
    end

    n_success = count(success)
    forecast_noisy = hcat(forecast_noisy_list...)

    return BootstrapResult(flag, dist, params, fit_curves, forecast_curves,
                           forecast_noisy, n_success, bound_flags)
end

"""
    compute_calibration_performance(result, ydata)

Calibration-period performance metrics: MAE, MSE, 95% PI coverage, and WIS
(weighted interval score), computed purely from the calibration window --
independent of whether a forecast horizon was used. Matches the R/MATLAB
toolboxes' calibration metrics (the `*CS`/`WISC` outputs in
computeforecastperformance.m / computeWIS.m), so this is available even for
fit-only runs with no forecasting step.

MAE and MSE score the issued predictive median: the median of
`result.forecast_noisy` (trajectories with observation noise), floored at
zero. Through v0.3.1 they scored the median of the noise-free model
curves; GrowthPredict v1.2.0 switched so its scores match QuantDiffForecast,
and this follows. With skewed count noise at low counts the two medians
differ. WIS and coverage use the same noisy draws as before and are
unchanged.
"""
function compute_calibration_performance(result::BootstrapResult, ydata::AbstractVector)
    n_cal = length(ydata)
    fit_cal = result.fit_curves[1:n_cal, :]
    noisy_cal = result.forecast_noisy[1:n_cal, :]

    y_median = [max(median(filter(isfinite, noisy_cal[t, :])), 0.0) for t in 1:n_cal]
    mae = mean(abs.(ydata .- y_median))
    mse = mean((ydata .- y_median) .^ 2)

    lb = [max(quantile(filter(isfinite, noisy_cal[t, :]), 0.025), 0.0) for t in 1:n_cal]
    ub = [max(quantile(filter(isfinite, noisy_cal[t, :]), 0.975), 0.0) for t in 1:n_cal]
    coverage = 100 * mean((ydata .>= lb) .& (ydata .<= ub))

    # Weighted Interval Score (WIS), same alpha levels as the R/MATLAB
    # toolboxes' computeWIS.m (0.02, 0.05, 0.1:0.1:0.9)
    alphas = vcat(0.02, 0.05, collect(0.1:0.1:0.9))
    K = length(alphas)
    w0 = 0.5
    wis_per_t = zeros(n_cal)
    for t in 1:n_cal
        y = ydata[t]
        col = filter(isfinite, noisy_cal[t, :])
        s = 0.0
        for alpha in alphas
            w_k = alpha / 2
            l = max(quantile(col, alpha / 2), 0.0)
            u = max(quantile(col, 1 - alpha / 2), 0.0)
            is_score = (u - l) + (2 / alpha) * (l - y) * (y < l) + (2 / alpha) * (y - u) * (y > u)
            s += w_k * is_score
        end
        m = quantile(col, 0.5)
        wis_per_t[t] = (1 / (K + 0.5)) * (w0 * abs(y - m) + s)
    end
    wis = mean(wis_per_t)

    return (MAE=mae, MSE=mse, Coverage95PI=coverage, WIS=wis)
end

"""
    bound_shares(boot)

For each parameter, the share of bootstrap replicates whose estimate ended on
the lower and on the upper end of its search interval (GrowthPredict reports
the same for its refits). A large share means the interval for that
parameter is set by the search bounds, not by the data.

Returns a column table: `param`, `lower`, `upper`.
"""
function bound_shares(boot::BootstrapResult)
    M = size(boot.bound_flags, 1)
    names = [:r, :p, :a, :K, :alpha, :d, :I0]
    lower = [count(==(-1), view(boot.bound_flags, :, c)) / M for c in 1:7]
    upper = [count(==(1), view(boot.bound_flags, :, c)) / M for c in 1:7]
    return (param = names, lower = lower, upper = upper)
end

# Weighted interval score of observation `y` against a predictive sample, with
# the eleven alpha levels of computeWIS.m (as everywhere in this package).
const _WIS_ALPHAS = vcat(0.02, 0.05, collect(0.1:0.1:0.9))
function _wis(y::Real, draws::AbstractVector)
    s = 0.0
    for a in _WIS_ALPHAS
        l = max(quantile(draws, a / 2), 0.0)
        u = max(quantile(draws, 1 - a / 2), 0.0)
        s += (a / 2) * ((u - l) + (2 / a) * (l - y) * (y < l) + (2 / a) * (y - u) * (y > u))
    end
    return (0.5 * abs(y - quantile(draws, 0.5)) + s) / (length(_WIS_ALPHAS) + 0.5)
end

# Quantiles of a sorted vector by MATLAB's rule (k-th value at probability
# (k - 0.5)/n, linear in between), so baseline samples match GrowthPredict.
function _matlab_quantile(x::AbstractVector, p::AbstractVector)
    n = length(x)
    pos = clamp.(p .* n .+ 0.5, 1, n)
    lo = floor.(Int, pos)
    hi = min.(lo .+ 1, n)
    w = pos .- lo
    return x[lo] .* (1 .- w) .+ x[hi] .* w
end

"""
    baseline_forecast(ydata, horizon; window = 1, n_samples = 200)

Flat baseline forecast with empirical uncertainty: the reference a model
forecast should beat. Ported from GrowthPredict's `baselineForecast.m`
(itself from SubEpiPredict), with the same numbers.

  * Point forecast: the mean of the last `window` observations (by default
    the last observation), the same at every horizon.
  * Uncertainty at horizon h: the same rule applied at every earlier time t
    of the series, with error `y[t+h] - mean(y[t-window+1:t])`. The
    predictive distribution is the point forecast plus these errors *and
    their negatives*, so its median stays at the point forecast (as in the
    COVID-19 Forecast Hub baseline) rather than projecting the epidemic's
    rise so far. Values below 0 are set to 0. With fewer than 5 errors at a
    horizon, the errors of the longest shorter horizon that has 5 are used
    (`borrowed`); if none has, the samples are NaN and only point scores
    exist.

Returns `(level, point, samples, n_errors, borrowed, window)`, where
`samples` is `horizon x n_samples`: evenly spaced quantiles of each
horizon's distribution. No random numbers are drawn.
"""
function baseline_forecast(ydata::AbstractVector, horizon::Integer;
                           window::Integer = 1, n_samples::Integer = 200)
    (!isempty(ydata) && all(isfinite, ydata)) ||
        error("baseline_forecast: the series must be non-empty and finite.")
    horizon >= 1 || error("baseline_forecast: horizon must be >= 1, got $horizon.")
    window >= 1 || error("baseline_forecast: window must be >= 1, got $window.")
    n_samples >= 1 || error("baseline_forecast: n_samples must be >= 1, got $n_samples.")

    y = Float64.(collect(ydata))
    n = length(y)
    w = min(window, n)
    level = mean(@view y[n-w+1:n])
    c = cumsum(vcat(0.0, y))
    lev = (c[w+1:n+1] .- c[1:n-w+1]) ./ w      # lev[k]: mean ending at t = w + k - 1

    samples = fill(NaN, horizon, n_samples)
    n_errors = zeros(Int, horizon)
    borrowed = falses(horizon)
    probs = ((1:n_samples) .- 0.5) ./ n_samples
    lastgood = Float64[]
    for h in 1:horizon
        norig = n - h - w + 1                     # origins t = w, ..., n - h
        e = norig >= 1 ? y[w+h:n] .- lev[1:norig] : Float64[]
        n_errors[h] = length(e)
        if length(e) >= 5
            lastgood = e
        elseif !isempty(lastgood)
            e = lastgood
            borrowed[h] = true
            n_errors[h] = length(e)
        else
            continue                              # uncertainty undefined here
        end
        both = sort(vcat(e, -e))
        samples[h, :] = max.(level .+ _matlab_quantile(both, probs), 0.0)
    end
    return (level = level, point = fill(level, horizon), samples = samples,
            n_errors = n_errors, borrowed = borrowed, window = w)
end

"""
    compute_forecast_performance(result, ydata_all, n_cal, forecast_horizon;
                                 baseline_window = 1)

Forecast-period performance metrics, ONE ROW PER FORECAST STEP (matches the
R/MATLAB toolboxes' MAEFS/MSEFS/PIFS/WISFS -- per-horizon-step granularity,
not a single collapsed number), each alongside the same scores for the flat
baseline (`baseline_forecast` on `ydata_all[1:n_cal]`, with
`baseline_window`): `y_pred_baseline`, `MAE_baseline`,
`Coverage_95PI_baseline`, `WIS_baseline` (NaN where the baseline's
uncertainty is undefined). Requires `ydata_all` (the full observed
series, including the held-out weeks beyond the calibration window) to have
at least `n_cal + forecast_horizon` entries; returns `nothing` with a
warning if it doesn't, mirroring the R version's length check.

This is the piece that was missing from the initial Julia port: bootstrap
already PRODUCES a forecast (`result.forecast_curves`/`forecast_noisy`
extend `forecast_horizon` steps past the calibration window), but nothing
previously compared that forecast against the actual observed values -- so
no forecast-performance CSV was ever generated, independent of how short
the horizon was.
"""
function compute_forecast_performance(result::BootstrapResult, ydata_all::AbstractVector,
                                      n_cal::Int, forecast_horizon::Int;
                                      baseline_window::Integer = 1)
    if forecast_horizon <= 0
        return nothing
    end
    if length(ydata_all) < n_cal + forecast_horizon
        @warn "compute_forecast_performance: ydata_all has $(length(ydata_all)) points, " *
              "need at least $(n_cal + forecast_horizon) to evaluate forecast_horizon=$forecast_horizon. " *
              "Returning nothing."
        return nothing
    end

    bl = baseline_forecast(@view(ydata_all[1:n_cal]), forecast_horizon;
                           window = baseline_window)
    rows = NamedTuple[]
    for h in 1:forecast_horizon
        t_idx = n_cal + h
        y_true = ydata_all[t_idx]

        noisy_col = filter(isfinite, result.forecast_noisy[t_idx, :])
        # Point forecast = issued predictive median (see
        # compute_calibration_performance). The noise-free model median is
        # kept alongside as `y_model_median`.
        y_pred = max(median(noisy_col), 0.0)
        y_model = median(filter(isfinite, result.forecast_curves[t_idx, :]))
        mae = abs(y_true - y_pred)
        mse = (y_true - y_pred)^2

        lb = max(quantile(noisy_col, 0.025), 0.0)
        ub = max(quantile(noisy_col, 0.975), 0.0)
        covered = (y_true >= lb) && (y_true <= ub)

        alphas = vcat(0.02, 0.05, collect(0.1:0.1:0.9))
        K = length(alphas)
        w0 = 0.5
        s = 0.0
        for alpha in alphas
            w_k = alpha / 2
            l = max(quantile(noisy_col, alpha / 2), 0.0)
            u = max(quantile(noisy_col, 1 - alpha / 2), 0.0)
            is_score = (u - l) + (2 / alpha) * (l - y_true) * (y_true < l) +
                       (2 / alpha) * (y_true - u) * (y_true > u)
            s += w_k * is_score
        end
        m = quantile(noisy_col, 0.5)
        wis = (1 / (K + 0.5)) * (w0 * abs(y_true - m) + s)

        # The flat baseline, scored the same way on the same observation.
        yb = bl.point[h]
        bs = @view bl.samples[h, :]
        if all(isfinite, bs)
            lb_b = max(quantile(bs, 0.025), 0.0)
            ub_b = max(quantile(bs, 0.975), 0.0)
            cov_b = (lb_b <= y_true <= ub_b) ? 100.0 : 0.0
            wis_b = _wis(y_true, bs)
        else
            cov_b = NaN
            wis_b = NaN
        end

        push!(rows, (horizon_step=h, y_true=y_true, y_pred=y_pred,
                     y_model_median=y_model, MAE=mae, MSE=mse,
                     Coverage_95PI=covered ? 100.0 : 0.0, LB95=lb, UB95=ub, WIS=wis,
                     y_pred_baseline=yb, MAE_baseline=abs(y_true - yb),
                     Coverage_95PI_baseline=cov_b, WIS_baseline=wis_b))
    end
    return rows
end

end # module
