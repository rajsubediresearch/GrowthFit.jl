"""
FitGrowthModel.jl -- point-estimate fitting via NLopt's SLSQP (the same
algorithm family as MATLAB's fmincon+SQP, chosen specifically because plain
gradient descent / L-BFGS-B was found to converge to a materially worse
local optimum on collinear surfaces like GRM under negative-binomial error --
see project history). Supports normal (LSQ), Poisson, and NB1 error
structures via a single `dist` argument.
"""
module FitGrowthModel

# Only Tsit5 is used, so depend on that solver package directly rather than
# on the DifferentialEquations meta-package. That pulled in every solver in
# the stack (Rosenbrock, BDF, SDIRK, Verner, NonlinearSolve, LinearSolve,
# MKL) for one explicit RK method, which cost roughly fifteen minutes of
# precompilation on a cold install and exposed users to version conflicts
# between sibling OrdinaryDiffEq packages that this package never touches.
using OrdinaryDiffEqTsit5: Tsit5
using SciMLBase: ODEProblem, solve
# ForwardDiff must be LOADED, not merely declared as a dependency:
# `AutoForwardDiff()` below is only a marker type from ADTypes, and
# DifferentiationInterface supplies the actual implementation through a
# package extension that activates when ForwardDiff is in the session.
# This used to happen by accident, because `using DifferentialEquations`
# pulled ForwardDiff in transitively. With the narrower solver dependency
# it no longer does, and every solve fails with a MethodError on
# `_prepare_pushforward_aux`. (Aqua's stale-deps check flags the same
# problem from the other direction: a [deps] entry that is never imported.)
import ForwardDiff
using Optimization, OptimizationNLopt
using SpecialFunctions: loggamma
using Random
using Logging: with_logger, NullLogger
using ADTypes: AutoForwardDiff

using ..GrowthModels: growth_rhs!, MODEL_NPARAMS

export solve_incidence, negloglik, fit_growth_model, FitResult, ERROR_STRUCTURES,
       K_BOUND_MODES

"""
    solve_incidence(flag, r, p_exp, a, K, I0, timevect; reltol=1e-8, abstol=1e-8)

Solve the growth ODE for the given parameters and return WEEKLY INCIDENCE
(not cumulative) at each time in `timevect`. Returns `nothing` if the solve
fails or produces non-finite output, so callers can treat that as an invalid
parameter region (mirrors R's `solve_ode()` returning NA).

Time in the Gompertz model is measured from `timevect[1]` (see
`growth_rhs!`), so its `r` is the growth rate at the first time point.
"""
function solve_incidence(flag, r, p_exp, a, K, I0, timevect; reltol=1e-8, abstol=1e-8)
    tspan = (timevect[1], timevect[end])
    params = (flag, r, p_exp, a, K, timevect[1])
    # Promote the initial condition to match the parameter element type (Dual
    # during AD, Float64 otherwise) so OrdinaryDiffEq's dual-number
    # propagation works correctly through the solve.
    T = typeof(r)
    u0 = T[max(I0, 0.01)]
    prob = ODEProblem(growth_rhs!, u0, tspan, params)
    # The optimizer routinely probes parameter regions where the solve fails,
    # and OrdinaryDiffEq emits a `dt_NaN` warning each time. That is expected
    # -- the failure is detected below and the objective treats the point as
    # infeasible -- but a single fit can produce hundreds of warnings, and a
    # 300-replicate bootstrap tens of thousands, which buries any real output.
    #
    # `verbose=false` no longer works: OrdinaryDiffEq v7 rejects a Bool and
    # wants `SciMLLogging.None()`, which would mean taking on another direct
    # dependency for one keyword. NullLogger is in the Logging stdlib, costs
    # nothing to install, and is scoped to this call -- so warnings raised by
    # this package elsewhere (notably `fit_growth_model`'s "no start
    # converged") still reach the user. Measured overhead is ~6% on a trivial
    # solve and less on a realistic one.
    sol = try
        with_logger(NullLogger()) do
            # maxiters caps the solver's steps. A sensible trajectory over the
            # series needs a few hundred; extreme trial points (very large r
            # with small p) make the equation stiff, and at the default cap of
            # 100,000 each such trial took seconds just to fail. Benchmarked
            # in v0.4.0: one random restart per bootstrap replicate cost ~4 s.
            solve(prob, Tsit5(); saveat=timevect, reltol=reltol, abstol=abstol,
                  maxiters=10_000)
        end
    catch e
        @debug "solve_incidence: ODE solve threw" exception=(e, catch_backtrace())
        return nothing
    end
    if sol.retcode !== :Success && sol.retcode !== :Default && Symbol(sol.retcode) !== :Success
        return nothing
    end
    cumulative = [u[1] for u in sol.u]
    if length(cumulative) != length(timevect) || any(!isfinite, cumulative)
        return nothing
    end
    incidence = abs.(vcat(cumulative[1], diff(cumulative)))
    return incidence
end

"""
    negloglik(yfit, ydata, dist, alpha; d = 1.0)

Negative log-likelihood for the fitted incidence `yfit` against observed
`ydata`, under the chosen error structure:
  dist = :normal  -- sum of squared errors (minimizing SSE == maximizing a
                     Gaussian likelihood with constant variance)
  dist = :poisson -- Poisson NLL
  dist = :nb1     -- Negative binomial, Var = mean + alpha*mean (NB1),
                     using the log-gamma form (numerically identical to the
                     explicit sum-of-logs loop used in the R/MATLAB code,
                     but vectorized and stable via `loggamma`)
  dist = :nb2     -- Negative binomial, Var = mean + alpha*mean^2 (since v0.4.0)
  dist = :nbpow   -- Negative binomial, Var = mean + alpha*mean^d, with the
                     exponent `d` passed as a keyword (since v0.4.0)

All three negative binomials are the same likelihood with size
`mean^(2-d)/alpha`; NB1 is `d = 1`. As for Poisson, the data-only
`log(y!)` term is omitted.

Includes the same numerical sanity guard used in the R fix: rejects
implausibly-scaled `yfit` (more than 50x the max observed value) up front,
since a technically-finite but wildly-scaled trajectory can otherwise
produce a spuriously "good" NLL under NB1 and mislead the optimizer into a
flat, unidentifiable region (this was the root cause of the original R/GRM
bug this whole toolbox redesign is meant to avoid repeating).
"""
function negloglik(yfit::AbstractVector, ydata::AbstractVector, dist::Symbol, alpha::Real;
                   d::Real = 1.0)
    if any(!isfinite, yfit)
        return 1e10
    end
    max_plausible = 50 * max(maximum(ydata), 1.0)
    if maximum(yfit) > max_plausible
        return 1e10
    end
    yfit = max.(yfit, 0.001)

    if dist == :normal
        return sum((ydata .- yfit) .^ 2)
    elseif dist == :poisson
        return -sum(ydata .* log.(yfit) .- yfit)
    elseif dist == :nb1
        c = 1.0 / alpha
        # sum_{j=0}^{y-1} log(j + c*yfit) = loggamma(y + c*yfit) - loggamma(c*yfit)
        s = 0.0
        for i in eachindex(ydata)
            y = ydata[i]
            if y > 0
                s += loggamma(y + c * yfit[i]) - loggamma(c * yfit[i])
            end
            s += y * log(alpha) - (y + c * yfit[i]) * log(1 + alpha)
        end
        return -s
    elseif dist == :nb2 || dist == :nbpow
        dd = dist == :nb2 ? 2.0 : d
        s = 0.0
        for i in eachindex(ydata)
            y = ydata[i]
            mu = yfit[i]
            # Var = mu + alpha*mu^dd  <=>  NB size = mu^(2 - dd) / alpha
            sz = mu^(2 - dd) / alpha
            if y > 0
                # loggamma(y + sz) - loggamma(sz). When sz is huge (alpha
                # near zero, or d < 1 at large counts) the two terms cancel
                # catastrophically; there the expansion
                # y*log(sz) + y*(y - 1)/(2*sz) is exact to O(y^3/sz^2), and
                # the likelihood tends smoothly to Poisson.
                s += sz > 1e4 * (y + 1) ? y * log(sz) + y * (y - 1) / (2 * sz) :
                                          loggamma(y + sz) - loggamma(sz)
                s += y * (log(mu) - log(sz + mu))
            end
            s -= sz * log1p(mu / sz)   # = sz * log(sz / (sz + mu)), stably
        end
        return -s
    else
        error("Unknown error structure: $dist")
    end
end

# Models whose deceleration exponent p is estimated; for these, r has units
# of cases^(1-p) per unit time and its interval is scaled to the data.
const _P_FREE_MODELS = (:ggm, :glm, :grm)

"""
    default_rbounds(flag, timevect, ydata) -> (lower, upper)

The interval `fit_growth_model` searches for `r` when `rbounds` is not given:
`(1e-4, max(20, 10*max(ydata)/Δt))` for `:ggm`, `:glm` and `:grm`, and
`(1e-4, 20)` for the other models. `run_bootstrap` computes it once from the
observed data and gives every replicate the same interval.
"""
function default_rbounds(flag::Symbol, timevect::AbstractVector, ydata::AbstractVector)
    rlb, rub = 1e-4, 20.0
    if flag in _P_FREE_MODELS
        n = length(timevect)
        dt = n > 1 ? (timevect[end] - timevect[1]) / (n - 1) : 1.0
        dt = dt > 0 ? dt : 1.0
        rub = max(rub, 10 * max(maximum(ydata), 1.0) / dt)
    end
    return (rlb, rub)
end

function _check_rbounds(rb)
    length(rb) == 2 || error("rbounds must be (lower, upper), got $rb")
    lo, hi = Float64(rb[1]), Float64(rb[2])
    (0 < lo <= hi && isfinite(hi)) ||
        error("rbounds must satisfy 0 < lower <= upper < Inf, got ($lo, $hi)")
    return (lo, hi)
end

"""
    ERROR_STRUCTURES

The error structures `fit_growth_model` accepts:
`(:normal, :poisson, :nb1, :nb2, :nbpow)`.
"""
const ERROR_STRUCTURES = (:normal, :poisson, :nb1, :nb2, :nbpow)

# Names of the seven coordinates of the search vector, in order.
const _PARAM_NAMES = (:r, :p, :a, :K, :alpha, :d, :I0)

"""
    K_BOUND_MODES

How the saturation level `K` of GLM, GRM, LM and Richards is bounded below:

  * `:latent` (default since v0.4.1) -- the only floor is the initial value,
    `K > I0`. Noisy counts can add up to more than the mean final size, so the
    fitted `K` may be below the observed total, and below 20.
  * `:legacy` -- the bounds of v0.4.0: `K >= 20` for LM and `K >= 1` for the
    other three, with nothing tying `K` to `I0`. Reproduces earlier results.

Follows GrowthPredict v1.2.2 (`kBoundMode`, `"latent"` / `"legacy"`).
"""
const K_BOUND_MODES = (:latent, :legacy)

const _SATURATING = (:glm, :grm, :lm, :rich)

# Search limits that come from the data: the upper limit on K and the interval
# for the initial value. run_bootstrap computes them once from the observed
# series and hands them to every replicate (`box`), so a replicate's interval
# does not move with its own noise (GrowthPredict passes the observed-data box
# to every bootstrap refit). In :legacy mode replicates recompute them, as in
# v0.4.0.
function _search_box(flag::Symbol, ydata::AbstractVector, Kmax_mult::Real,
                     fix_I0::Bool, kbound::Symbol)
    data_sum = sum(ydata)
    y1 = Float64(ydata[1])
    latent = kbound == :latent && flag in _SATURATING
    Kmax = max(Kmax_mult * data_sum, 1000.0)
    if fix_I0
        I0lo = I0hi = y1
    else
        I0hi = 5 * max(1.0, y1)
        # Through v0.4.0 the initial value was also capped at the observed
        # total for models with a K. Under :latent the K > I0 constraint
        # replaces that cap.
        (!latent && flag in _SATURATING) && (I0hi = min(I0hi, max(20.0, data_sum)))
        I0lo = min(max(1.0, 0.2 * y1), I0hi)
    end
    return (Kmax = Float64(Kmax), I0lo = Float64(I0lo), I0hi = Float64(I0hi))
end

# Parameters an error structure adds to the trajectory parameters, for AICc:
# the residual variance under :normal, alpha under the negative binomials,
# and alpha and d under :nbpow.
function _n_dispersion(dist::Symbol)
    dist == :poisson && return 0
    dist == :nbpow && return 2
    dist in ERROR_STRUCTURES && return 1
    error("Unknown error structure: $dist")
end

"""
    FitResult

A fitted growth model. `alpha` depends on `dist`: the overdispersion under
`:nb1`, `:nb2` and `:nbpow`; the residual standard deviation `sqrt(SSE / (n - 1 - k))`
under `:normal` (NaN when no degrees of freedom remain); 1 under
`:poisson`. `objective` is the negative log-likelihood (SSE under
`:normal`) of observations 2 to n; the first is the initial condition.
`d` is the variance exponent: estimated under `:nbpow`, 2 under `:nb2`,
1 otherwise. `I0` is the initial value, `I0_fixed` whether it was held at the
first observation (the default) or estimated (`fix_I0 = false`).

`at_lower` and `at_upper` list the estimated parameters (among `:r`, `:p`,
`:a`, `:K`, `:alpha`, `:d`, `:I0`) whose estimate ended on the lower or
upper end of its search interval. An estimate on a bound means the data
did not locate that parameter inside the interval: read it, and the
parameters it trades off against, with care. Held-fixed parameters are
never listed.
"""
struct FitResult
    flag::Symbol
    r::Float64
    p_exp::Float64
    a::Float64
    K::Float64
    I0::Float64
    alpha::Float64
    fitcurve::Vector{Float64}
    objective::Float64
    converged::Bool
    d::Float64
    I0_fixed::Bool
    at_lower::Vector{Symbol}
    at_upper::Vector{Symbol}
end

"""
    fit_growth_model(flag, timevect, ydata; dist=:nb1, alpha0=1.0,
                      # dist: :normal, :poisson, :nb1, :nb2 or :nbpow
                      n_restarts=5, Kmax_mult=1000.0, polish=true,
                      rbounds=nothing, start=nothing, fix_I0=true,
                      kbound=:latent)

Fit a single growth model to `ydata` via SLSQP (NLopt) with `n_restarts`
random restarts (plus one warm start from a simple heuristic guess), keeping
the best (lowest-objective) result. Bounds on K are scaled to the data
(`Kmax_mult * sum(ydata)`), not a fixed huge constant -- this is the fix that
kept the optimizer from wandering into a flat, unidentifiable-K region on
collinear models like GRM (same fix as in the R version, ported directly).

After the multistart search, the best point is polished with a
derivative-free COBYLA pass and the lower objective is kept (`polish=true`,
the default). This matters most under `dist=:normal`, where SLSQP can stall
and return its starting point; see the comment at the polish step. Pass
`polish=false` to recover pre-v0.2.0 behaviour.

## Bounds on the growth rate `r`

For the models with a free deceleration exponent (`:ggm`, `:glm`, `:grm`),
`r` is searched in `[1e-4, max(20, 10*max(ydata)/Δt)]`, where `Δt` is the
mean spacing of `timevect`. In `dx = r*x^p*(...)` the unit of `r` is
cases^(1-p) per unit time, so with `p < 1` it scales with the counts, and
the fixed cap of 20 used through v0.3.0 could bind on real data. The
scaling follows GrowthPredict v1.1.0; the floor of 20 keeps the interval
from ever being narrower than before. The other models keep `[1e-4, 20]`.

## Initial value

By default the initial value is the first observation, which the model then
reproduces exactly, so that observation is left out of the likelihood.
With `fix_I0 = false` the initial value is estimated in
`[max(1, 0.2*y1), 5*max(1, y1)]` (for models with a carrying capacity, kept
below `K`; under `kbound = :legacy`, capped at the observed total instead),
the first observation is part of the likelihood,
and the extra parameter is counted in AICc and in the least-squares residual
degrees of freedom. Follows GrowthPredict (`fixI0 = 0`, v1.1.2-v1.1.3).

## Saturation level `K`

For GLM, GRM, LM and Richards, `K` is searched between the initial value and
`max(Kmax_mult * sum(ydata), 1000)`, and every point the optimizer tries has
`K > I0` (by a relative margin of 1e-6). With an estimated initial value the
search coordinate for `K` is the gap `K - I0`, on the log scale, so the
constraint holds without cutting off part of either interval. The fitted `K`
can be below the observed total: counts are noisy, and their sum can exceed
the mean final size. `kbound = :legacy` restores the v0.4.0 floors (20 for LM,
1 otherwise, no link to `I0`); see `K_BOUND_MODES`. Follows GrowthPredict
v1.2.2, which reports better interval coverage for logistic growth under
Poisson noise with the new bound.

## Starting point

`start = (r, p, a, K, alpha[, d[, I0]])` adds a starting point to the heuristic warm
start (it does not replace it); values are clamped to the bounds and
entries the model fixes are ignored. `run_bootstrap` uses it so every
replicate starts from both the point estimate and the heuristic guess.

## Search coordinates

Since v0.4.0 the optimizer works on the unit cube: each estimated parameter
is mapped onto [0, 1], `r`, `K` and `alpha` on the log scale, and the
objective is normalised by its magnitude at the warm start. Restart points
are uniform on the cube, so log-uniform in `r`, `K` and `alpha`. Bounds and
results are in the model's own units as before.

`rbounds = (lower, upper)` replaces the interval for any model. With GRM,
`r` can still end on its upper bound when `a` is near zero, because the
two trade off; read `r` and `a` of such a fit together.

Returns a `FitResult`.
"""
function fit_growth_model(flag::Symbol, timevect::AbstractVector, ydata::AbstractVector;
                           dist::Symbol=:nb1, alpha0::Float64=1.0,
                           n_restarts::Int=5, Kmax_mult::Float64=1000.0,
                           polish::Bool=true,
                           rbounds=nothing,
                           start=nothing,
                           fix_I0::Bool=true,
                           kbound::Symbol=:latent,
                           box=nothing,
                           rng=Random.default_rng())
    dist in ERROR_STRUCTURES ||
        error("Unknown error structure: $dist. One of $(join(ERROR_STRUCTURES, ", ")).")
    kbound in K_BOUND_MODES ||
        error("Unknown kbound: $kbound. One of $(join(K_BOUND_MODES, ", ")).")
    I0 = ydata[1]
    data_sum = sum(ydata)
    data_max = maximum(ydata)
    # `box` is internal: run_bootstrap passes the observed series' limits.
    bx = box === nothing ? _search_box(flag, ydata, Kmax_mult, fix_I0, kbound) : box
    latent = kbound == :latent && flag in _SATURATING

    # Bounds: [r, p_exp, a, K, alpha]. Unused entries for a given flag are
    # still bounded (kept fixed at 1 via LB==UB) so the optimizer's
    # parameter vector length stays constant across models.
    Kmax = bx.Kmax
    # Lower limit on K before the K > I0 constraint (v0.4.1): none under
    # :latent; under :legacy 20 for LM and 1 for the others, as in v0.4.0.
    Klo_lm, Klo = latent ? (0.0, 0.0) : (20.0, 1.0)
    rlb, rub = rbounds === nothing ? default_rbounds(flag, timevect, ydata) :
                                     _check_rbounds(rbounds)

    bounds = Dict(
        :exp  => (lb=[rlb, 1.0, 1.0, 1.0],       ub=[rub, 1.0, 1.0, 1.0]),
        :ggm  => (lb=[rlb, 0.01, 1.0, 1.0],      ub=[rub, 1.0, 1.0, 1.0]),
        :glm  => (lb=[rlb, 0.01, 1.0, Klo],      ub=[rub, 1.0, 1.0, Kmax]),
        :grm  => (lb=[rlb, 0.01, 0.0, Klo],      ub=[rub, 1.0, 10.0, Kmax]),
        :lm   => (lb=[rlb, 1.0, 1.0, Klo_lm],    ub=[rub, 1.0, 1.0, Kmax]),
        :rich => (lb=[rlb, 1.0, 0.0, Klo],       ub=[rub, 1.0, 10.0, Kmax]),
        :gom  => (lb=[rlb, 1.0, 0.0, 1.0],       ub=[rub, 1.0, 10.0, 1.0]),
    )
    lb4, ub4 = bounds[flag].lb, bounds[flag].ub
    # 5th coordinate alpha, 6th the variance exponent d. alpha is searched in
    # [1e-8, 1e4] for all three negative binomials and d in [0.6, 5] under
    # :nbpow, as in GrowthPredict v1.2.0 (NB1's upper bound was 1e3 through
    # v0.3.2). Otherwise both are held fixed.
    isnb = dist in (:nb1, :nb2, :nbpow)
    dfix = dist == :nb2 ? 2.0 : 1.0
    lb = vcat(lb4, isnb ? 1e-8 : 1.0, dist == :nbpow ? 0.6 : dfix)
    ub = vcat(ub4, isnb ? 1e4  : 1.0, dist == :nbpow ? 5.0 : dfix)
    # 7th coordinate: the initial value (see the docstring).
    y1 = Float64(ydata[1])
    push!(lb, bx.I0lo); push!(ub, bx.I0hi)
    i1 = fix_I0 ? 2 : 1          # first observation in the likelihood

    # K > I0 (v0.4.1, GrowthPredict v1.2.2). With K below the initial value
    # the curve declines from the start and the incidence is negative; through
    # v0.4.0 nothing ruled that out, and negloglik floored such values at
    # 0.001 instead of rejecting them. The margin depends only on the bounds
    # of I0, never on a bootstrap replicate's counts.
    gap = 0.0
    joint = false
    if latent
        gap = 1e-6 * max(1.0, lb[7])
        lb[4] = max(lb[4], lb[7] + gap)
        ub[7] = min(ub[7], ub[4] - gap)
        (lb[7] < 0 || lb[4] > ub[4] || ub[7] < lb[7]) &&
            error("Infeasible bounds: need 0 <= I0 < K, but the initial value " *
                  "($(lb[7])) is not below the upper limit on K ($(ub[4])). " *
                  "Raise Kmax_mult.")
        # Both free and overlapping: search K through the gap K - I0.
        joint = ub[4] > lb[4] && ub[7] > lb[7] && ub[7] + gap > lb[4]
    end

    # ---- Objective in the model's own units ------------------------------
    # The closure reads z by index rather than destructuring it into r, p_exp,
    # a, K and alpha. Through v0.3.2 it assigned those names, which the
    # enclosing function also assigns at the end, so Julia shared them between
    # the two as boxed, untyped variables, and every objective evaluation the
    # optimizer made paid for that.
    function nll_z(z)
        yfit = solve_incidence(flag, z[1], z[2], z[3], z[4], z[7], timevect)
        yfit === nothing && return 1e10
        # The first observation is the initial condition (I0 = ydata[1]), so
        # the model reproduces it by construction: it carries no information
        # about the parameters and is conditioned out of the likelihood
        # (since v0.3.2; GrowthPredict v1.1.2).
        # With fix_I0 = false the first observation is predicted, not
        # reproduced, and is part of the likelihood (i1 = 1).
        return negloglik(@view(yfit[i1:end]), @view(ydata[i1:end]), dist, z[5]; d = z[6])
    end

    # ---- Search coordinates (v0.4.0) --------------------------------------
    # The optimizer sees only the estimated coordinates (UB > LB), each mapped
    # onto [0, 1]: r, K and alpha on the log10 scale, the rest linearly. In
    # raw units SLSQP's step tolerances are relative to a vector holding K in
    # the thousands next to p near 1, so it could stop after moving r or p by
    # far less than their uncertainty; that is the stall diagnosed in v0.2.0.
    # On the unit cube every coordinate is on the same footing, restarts
    # explore K on the log scale instead of almost always near its upper
    # bound, and the objective is divided by its magnitude at the warm start
    # so it is of order one. Follows GrowthPredict / QuantDiffForecast
    # (fit_model.m, November 2026).
    free = findall(ub .> lb)
    logc = [(i == 1 || i == 4 || i == 5) && lb[i] > 0 for i in free]
    tlb = [logc[j] ? log10(lb[i]) : lb[i] for (j, i) in enumerate(free)]
    tub = [logc[j] ? log10(ub[i]) : ub[i] for (j, i) in enumerate(free)]

    # Under `joint`, K's unit coordinate spans the feasible gap K - I0 at the
    # current I0, on the log scale: from max(gap, lb_K - I0) to ub_K - I0.
    jK = joint ? findfirst(==(4), free) : 0
    gap_limits(I0v) = (lo = max(gap, lb[4] - I0v); (lo, max(lo, ub[4] - I0v)))

    function to_z(u)
        z = Vector{eltype(u)}(undef, 7)
        for i in 1:7
            z[i] = lb[i]
        end
        for (j, i) in enumerate(free)
            t = tlb[j] + u[j] * (tub[j] - tlb[j])
            z[i] = logc[j] ? exp10(t) : t
        end
        if joint
            lo, hi = gap_limits(z[7])
            llo, lhi = log10(lo), log10(hi)
            w = exp10(lhi > llo ? llo + u[jK] * (lhi - llo) : llo)
            z[4] = clamp(z[7] + w, lb[4], ub[4])
        end
        return z
    end
    function to_u(z)
        u = [clamp(((logc[j] ? log10(max(z[i], lb[i])) : z[i]) - tlb[j]) /
                   (tub[j] - tlb[j]), 0.0, 1.0) for (j, i) in enumerate(free)]
        if joint
            I0v = clamp(z[7], lb[7], ub[7])
            lo, hi = gap_limits(I0v)
            w = max(gap, z[4] - I0v)
            u[jK] = hi > lo ? clamp((log10(w) - log10(lo)) / (log10(hi) - log10(lo)),
                                    0.0, 1.0) : 0.0
        end
        return u
    end

    warm = clamp.([max(rlb, 0.1), 0.9, 1.0, min(data_sum, Kmax), alpha0, 1.0, y1], lb, ub)
    latent && (warm[4] = min(ub[4], max(warm[4], warm[7] + gap)))
    f_warm = nll_z(warm)
    fscale = (isfinite(f_warm) && 0 < abs(f_warm) < 1e10) ? abs(f_warm) : 1.0
    obj_u(u, _p) = nll_z(to_z(u)) / fscale

    optf = OptimizationFunction(obj_u, AutoForwardDiff())
    m = length(free)
    ulb, uub = zeros(m), ones(m)
    best_u = nothing
    best_obj = Inf            # in scaled units until the end
    first_error = nothing

    # Warm start + n_restarts points drawn uniformly on the unit cube, which
    # is log-uniform in r, K and alpha.
    guesses = Vector{Vector{Float64}}()
    push!(guesses, to_u(warm))
    # An extra start from the caller (the point estimate, in the bootstrap).
    # Added rather than substituted: where the fit is poorly determined, e.g.
    # a window ending just before the peak, the point estimate can sit on a
    # flat ridge in K, and replicates started only there stayed on it
    # (Richards, Jalisco, window ending week 24: forecast WIS 483.7 against
    # 148.5 with v0.3.2). The heuristic start reaches the other basin.
    if start !== nothing && length(start) in (5, 6, 7) && all(isfinite, start)
        z_s = vcat(collect(Float64, start), warm[length(start)+1:7])
        push!(guesses, to_u(clamp.(z_s, lb, ub)))
    end
    for _ in 1:n_restarts
        push!(guesses, rand(rng, m))
    end

    # Nothing to search when every coordinate is fixed (e.g. rbounds with
    # lower == upper under :poisson for :exp): evaluate the single point.
    m == 0 && (best_u = Float64[]; best_obj = 0.0)
    for u0 in (m > 0 ? guesses : Vector{Float64}[])
        prob = OptimizationProblem(optf, copy(u0), nothing; lb=ulb, ub=uub)
        sol = try
            # NLopt's per-attempt convergence messages are silenced, as the
            # ODE solver's are in solve_incidence: a single attempt that stops
            # early is expected and handled (the best attempt is kept), and a
            # bootstrap would otherwise print hundreds. A fit where every
            # attempt fails still warns, below.
            with_logger(NullLogger()) do
                solve(prob, NLopt.LD_SLSQP(); maxiters=2000, xtol_rel=1e-8, ftol_rel=1e-10)
            end
        catch e
            first_error === nothing && (first_error = e)
            nothing
        end
        if sol !== nothing && isfinite(sol.objective) && sol.objective < best_obj
            best_obj = sol.objective
            best_u = copy(sol.u)
        end
    end

    # ---- Derivative-free polish (since v0.2.0) -----------------------------
    # COBYLA from the best SLSQP point and from the warm start, keeping the
    # lowest objective. It rescued the raw-unit SLSQP stall under :normal
    # (Jalisco SSE 783,855 -> 83,440) and is a no-op where SLSQP converged.
    # With the rescaled coordinates SLSQP should rarely need it; it is kept
    # for the point fit, and run_bootstrap can skip it for replicates
    # (`polish_boot`). Pass polish=false to skip it here.
    if polish && m > 0
        polish_starts = Vector{Vector{Float64}}()
        best_u === nothing || push!(polish_starts, copy(best_u))
        if best_u === nothing || !isapprox(guesses[1], best_u; rtol=1e-8)
            push!(polish_starts, copy(guesses[1]))
        end
        for u_start in polish_starts
            prob_polish = OptimizationProblem(optf, u_start, nothing; lb=ulb, ub=uub)
            sol_polish = try
                # Same stopping rule as SLSQP. Without one, COBYLA ran to its
                # 20,000-evaluation cap on the unit cube, about 10 s per fit.
                with_logger(NullLogger()) do
                    solve(prob_polish, NLopt.LN_COBYLA(); maxiters=20_000,
                          xtol_rel=1e-8, ftol_rel=1e-10)
                end
            catch e
                first_error === nothing && (first_error = e)
                nothing
            end
            if sol_polish !== nothing && isfinite(sol_polish.objective) &&
               sol_polish.objective < best_obj
                best_obj = sol_polish.objective
                best_u = copy(sol_polish.u)
            end
        end
    end

    best = best_u === nothing ? nothing : to_z(best_u)
    # Report the objective in the model's own units, evaluated afresh at the
    # returned point so it is exactly the likelihood of that point.
    best === nothing || (best_obj = nll_z(best))

    # Which estimated coordinates ended on a bound (v0.4.0). Checked on the
    # unit cube, so the tolerance is relative to each search interval (on the
    # log scale for r, K and alpha). Follows GrowthPredict's fitDiagnostics
    # atLB / atUB. Under `joint`, K at its lower bound means K at the initial
    # value (GrowthPredict's effectiveLB).
    at_lower, at_upper = Symbol[], Symbol[]
    if best_u !== nothing
        for (j, i) in enumerate(free)
            best_u[j] <= 1e-6 && push!(at_lower, _PARAM_NAMES[i])
            best_u[j] >= 1 - 1e-6 && push!(at_upper, _PARAM_NAMES[i])
        end
    end

    if best === nothing
        if first_error !== nothing
            @warn "All optimizer attempts failed for flag=$flag. First exception was:" exception=(first_error, catch_backtrace())
        end
        return FitResult(flag, NaN, NaN, NaN, NaN, I0, alpha0, fill(NaN, length(timevect)),
                         Inf, false, NaN, fix_I0, Symbol[], Symbol[])
    end

    r, p_exp, a, K, alpha, d, I0 = best
    fitcurve = solve_incidence(flag, r, p_exp, a, K, I0, timevect)
    if dist == :normal && fitcurve !== nothing
        # Under least squares `alpha` is not estimated by the optimizer (it is
        # held at 1). Store the residual standard deviation instead, which is
        # what run_bootstrap uses as the Gaussian noise level. Through v0.3.1
        # the 1 was used as-is, so bootstrap noise had SD 1 case and :normal
        # intervals were far too narrow. Denominator: observations after the
        # first, minus free trajectory parameters (GrowthPredict v1.1.3).
        # Observations in the likelihood, minus fitted curve parameters
        # (including I0 when estimated; the variance is not one of them).
        df = length(ydata) - (i1 - 1) - MODEL_NPARAMS[flag] - (fix_I0 ? 0 : 1)
        sse = sum(abs2, @view(ydata[i1:end]) .- @view(fitcurve[i1:end]))
        alpha = df > 0 ? sqrt(sse / df) : NaN
    end
    return FitResult(flag, r, p_exp, a, K, I0, alpha,
                     fitcurve === nothing ? fill(NaN, length(timevect)) : fitcurve,
                     best_obj, true, d, fix_I0, at_lower, at_upper)
end

end # module
