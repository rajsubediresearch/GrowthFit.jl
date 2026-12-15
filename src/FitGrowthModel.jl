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

export solve_incidence, negloglik, fit_growth_model, FitResult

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
            solve(prob, Tsit5(); saveat=timevect, reltol=reltol, abstol=abstol)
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
    negloglik(yfit, ydata, dist, alpha)

Negative log-likelihood for the fitted incidence `yfit` against observed
`ydata`, under the chosen error structure:
  dist = :normal  -- sum of squared errors (minimizing SSE == maximizing a
                     Gaussian likelihood with constant variance)
  dist = :poisson -- Poisson NLL
  dist = :nb1     -- Negative binomial, Var = mean + alpha*mean (NB1),
                     using the log-gamma form (numerically identical to the
                     explicit sum-of-logs loop used in the R/MATLAB code,
                     but vectorized and stable via `loggamma`)

Includes the same numerical sanity guard used in the R fix: rejects
implausibly-scaled `yfit` (more than 50x the max observed value) up front,
since a technically-finite but wildly-scaled trajectory can otherwise
produce a spuriously "good" NLL under NB1 and mislead the optimizer into a
flat, unidentifiable region (this was the root cause of the original R/GRM
bug this whole toolbox redesign is meant to avoid repeating).
"""
function negloglik(yfit::AbstractVector, ydata::AbstractVector, dist::Symbol, alpha::Real)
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
    FitResult

A fitted growth model. `alpha` depends on `dist`: the NB1 overdispersion
under `:nb1`; the residual standard deviation `sqrt(SSE / (n - 1 - k))`
under `:normal` (NaN when no degrees of freedom remain); 1 under
`:poisson`. `objective` is the negative log-likelihood (SSE under
`:normal`) of observations 2 to n; the first is the initial condition.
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
end

"""
    fit_growth_model(flag, timevect, ydata; dist=:nb1, alpha0=1.0,
                      n_restarts=5, Kmax_mult=1000.0, polish=true,
                      rbounds=nothing)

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

Restart points for those three models draw `r` on the log scale, since the
interval can span several orders of magnitude.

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
                           rng=Random.default_rng())
    I0 = ydata[1]
    data_sum = sum(ydata)
    data_max = maximum(ydata)

    # Bounds: [r, p_exp, a, K, alpha]. Unused entries for a given flag are
    # still bounded (kept fixed at 1 via LB==UB) so the optimizer's
    # parameter vector length stays constant across models.
    Kmax = max(Kmax_mult * data_sum, 1000.0)
    rlb, rub = rbounds === nothing ? default_rbounds(flag, timevect, ydata) :
                                     _check_rbounds(rbounds)

    bounds = Dict(
        :exp  => (lb=[rlb, 1.0, 1.0, 1.0],       ub=[rub, 1.0, 1.0, 1.0]),
        :ggm  => (lb=[rlb, 0.01, 1.0, 1.0],      ub=[rub, 1.0, 1.0, 1.0]),
        :glm  => (lb=[rlb, 0.01, 1.0, 1.0],      ub=[rub, 1.0, 1.0, Kmax]),
        :grm  => (lb=[rlb, 0.01, 0.0, 1.0],      ub=[rub, 1.0, 10.0, Kmax]),
        :lm   => (lb=[rlb, 1.0, 1.0, 20.0],      ub=[rub, 1.0, 1.0, Kmax]),
        :rich => (lb=[rlb, 1.0, 0.0, 1.0],       ub=[rub, 1.0, 10.0, Kmax]),
        :gom  => (lb=[rlb, 1.0, 0.0, 1.0],       ub=[rub, 1.0, 10.0, 1.0]),
    )
    lb4, ub4 = bounds[flag].lb, bounds[flag].ub
    # alpha bound appended as a 5th dimension (only meaningful for dist=:nb1)
    lb = vcat(lb4, dist == :nb1 ? 1e-8 : 1.0)
    ub = vcat(ub4, dist == :nb1 ? 1e3  : 1.0)

    function objective(z, _p)
        r, p_exp, a, K, alpha = z
        yfit = solve_incidence(flag, r, p_exp, a, K, I0, timevect)
        yfit === nothing && return 1e10
        # The first observation is the initial condition (I0 = ydata[1]), so
        # the model reproduces it by construction: it carries no information
        # about the parameters and is conditioned out of the likelihood.
        # Through v0.3.1 it was included, which under :nb1 shifted alpha and
        # counted one observation too many in AICc. Follows GrowthPredict
        # v1.1.2.
        return negloglik(@view(yfit[2:end]), @view(ydata[2:end]), dist, alpha)
    end

    optf = OptimizationFunction(objective, AutoForwardDiff())
    best = nothing
    best_obj = Inf
    first_error = nothing

    # Warm-start guess + n_restarts random draws within bounds
    guesses = Vector{Vector{Float64}}()
    push!(guesses, [max(rlb, 0.1), 0.9, 1.0, min(data_sum, Kmax), alpha0])
    log_r = flag in _P_FREE_MODELS && ub[1] > lb[1]
    for _ in 1:n_restarts
        u = rand(rng, length(lb))
        z = lb .+ u .* (ub .- lb)
        # With a data-scaled interval, uniform draws would put nearly every
        # restart at an r far too large to evaluate. Same number of random
        # draws either way, so the other coordinates are unchanged.
        log_r && (z[1] = exp(log(lb[1]) + u[1] * (log(ub[1]) - log(lb[1]))))
        push!(guesses, z)
    end

    for z0 in guesses
        z0c = clamp.(z0, lb, ub)
        prob = OptimizationProblem(optf, z0c, nothing; lb=lb, ub=ub)
        sol = try
            solve(prob, NLopt.LD_SLSQP(); maxiters=2000, xtol_rel=1e-8, ftol_rel=1e-10)
        catch e
            if first_error === nothing
                first_error = e
            end
            nothing
        end
        if sol !== nothing && isfinite(sol.objective) && sol.objective < best_obj
            best_obj = sol.objective
            best = sol.u
        end
    end

    # ---- Derivative-free polish (added in v0.2.0) ------------------------
    # SLSQP's line search fails when the gradient is large relative to the
    # feasible region: it returns its starting point unchanged while
    # reporting Success, and extra restarts do not rescue it. Under
    # dist=:normal on the bundled Jalisco example this produced SSE 783,855,
    # against 135,363 from the reference MATLAB implementation on the same
    # problem.
    #
    # COBYLA is derivative-free and unaffected. Running it once from the best
    # point SLSQP found, and keeping whichever objective is lower, recovers
    # SSE 83,448 there — better than either the Julia or the MATLAB
    # least-squares fit. It is a no-op wherever SLSQP already converged:
    # started from the fitted NB1 optimum on the same data, COBYLA returns
    # the identical point to four significant figures.
    #
    # Ruled out as alternative fixes, all of which made things worse:
    # log-space reparameterization of r and K, narrowing Kmax_mult, and more
    # restarts. Automatic differentiation is not implicated — ForwardDiff
    # gradients agree with central differences to ~8 significant digits.
    #
    # Cost is one extra solve, roughly 10% of a 10-restart fit.
    # COBYLA is a local method: it descends from where it is started and
    # cannot cross between basins. Polishing only the best SLSQP point is
    # therefore not enough when SLSQP stalled somewhere unhelpful — on the
    # Jalisco example under :normal that alone takes SSE from 783,855 to
    # 125,037, an improvement but still short of the 83,448 reachable from
    # the warm start. So polish from both the best SLSQP result and the
    # data-informed warm start, and keep the lowest objective of the three.
    # Cost is two extra solves, roughly 20% of a 10-restart fit.
    if polish
        polish_starts = Vector{Vector{Float64}}()
        best === nothing || push!(polish_starts, copy(best))
        warm_c = clamp.(guesses[1], lb, ub)
        if best === nothing || !isapprox(warm_c, best; rtol=1e-8)
            push!(polish_starts, warm_c)
        end

        for z_start in polish_starts
            prob_polish = OptimizationProblem(optf, copy(z_start), nothing; lb=lb, ub=ub)
            sol_polish = try
                solve(prob_polish, NLopt.LN_COBYLA(); maxiters=20_000)
            catch e
                if first_error === nothing
                    first_error = e
                end
                nothing
            end
            if sol_polish !== nothing && isfinite(sol_polish.objective) &&
               sol_polish.objective < best_obj
                best_obj = sol_polish.objective
                best = sol_polish.u
            end
        end
    end

    if best === nothing
        if first_error !== nothing
            @warn "All optimizer attempts failed for flag=$flag. First exception was:" exception=(first_error, catch_backtrace())
        end
        return FitResult(flag, NaN, NaN, NaN, NaN, I0, alpha0, fill(NaN, length(timevect)), Inf, false)
    end

    r, p_exp, a, K, alpha = best
    fitcurve = solve_incidence(flag, r, p_exp, a, K, I0, timevect)
    if dist == :normal && fitcurve !== nothing
        # Under least squares `alpha` is not estimated by the optimizer (it is
        # held at 1). Store the residual standard deviation instead, which is
        # what run_bootstrap uses as the Gaussian noise level. Through v0.3.1
        # the 1 was used as-is, so bootstrap noise had SD 1 case and :normal
        # intervals were far too narrow. Denominator: observations after the
        # first, minus free trajectory parameters (GrowthPredict v1.1.3).
        df = length(ydata) - 1 - MODEL_NPARAMS[flag]
        sse = sum(abs2, @view(ydata[2:end]) .- @view(fitcurve[2:end]))
        alpha = df > 0 ? sqrt(sse / df) : NaN
    end
    return FitResult(flag, r, p_exp, a, K, I0, alpha,
                     fitcurve === nothing ? fill(NaN, length(timevect)) : fitcurve,
                     best_obj, true)
end

end # module
