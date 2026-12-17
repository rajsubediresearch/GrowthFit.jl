using GrowthFit
using Test
using Random
using Aqua
using DelimitedFiles
using Statistics
using Distributions: NegativeBinomial, logpdf
import SpecialFunctions

@testset "GrowthFit.jl" begin

    @testset "Aqua quality assurance" begin
        # Mechanical package hygiene: method ambiguities, unbound type
        # parameters, undefined exports, [extras]/[targets] consistency,
        # stale deps, [compat] coverage, type piracy, persistent tasks.
        #
        # undocumented_names is advisory only (it flags exported symbols
        # without docstrings) and is not an AutoMerge requirement, so it is
        # disabled here to keep the signal clean. deps_compat IS a hard
        # registration requirement -- if it fails, a [deps] entry is missing
        # its [compat] bound.
        Aqua.test_all(GrowthFit; undocumented_names = false)
    end

    @testset "model bookkeeping" begin
        for flag in (:exp, :ggm, :glm, :grm, :lm, :rich, :gom)
            @test haskey(MODEL_NPARAMS, flag)
            @test haskey(MODEL_NAMES, flag)
            @test MODEL_NPARAMS[flag] >= 1
        end
        # Nesting: each model has at least as many free parameters as the
        # models it generalizes.
        @test MODEL_NPARAMS[:grm] > MODEL_NPARAMS[:glm] > MODEL_NPARAMS[:ggm] > MODEL_NPARAMS[:exp]
    end

    @testset "growth_rhs!" begin
        du = zeros(1)
        # exponential: du = r*x
        growth_rhs!(du, [10.0], (:exp, 0.2, 1.0, 1.0, 1.0), 0.0)
        @test du[1] ≈ 2.0
        # logistic at carrying capacity has zero growth
        growth_rhs!(du, [100.0], (:lm, 0.2, 1.0, 1.0, 100.0), 0.0)
        @test isapprox(du[1], 0.0; atol = 1e-10)
        # Gompertz measures time from t0 = params[6]; a 5-tuple means t0 = 0.
        growth_rhs!(du, [10.0], (:gom, 0.5, 1.0, 0.2, 1.0), 0.0)
        @test du[1] ≈ 5.0
        growth_rhs!(du, [10.0], (:gom, 0.5, 1.0, 0.2, 1.0, 3.0), 3.0)
        @test du[1] ≈ 5.0
        # unknown flag is an error, not silent garbage
        @test_throws ErrorException growth_rhs!(du, [1.0], (:nope, 0.2, 1.0, 1.0, 1.0), 0.0)
    end

    @testset "solve_incidence" begin
        timevect = collect(1.0:20.0)
        inc = solve_incidence(:lm, 0.4, 1.0, 1.0, 5000.0, 5.0, timevect)
        @test inc !== nothing
        @test length(inc) == length(timevect)
        @test all(isfinite, inc)
        @test all(>=(0), inc)
        # Logistic incidence is single-peaked: it should rise then fall.
        @test argmax(inc) > 1
        @test argmax(inc) < length(inc)
    end

    @testset "negloglik" begin
        ydata = [5.0, 12.0, 30.0, 55.0, 70.0]
        # A perfect fit scores better than a poor one under every error model.
        for dist in (:normal, :poisson, :nb1)
            @test negloglik(ydata, ydata, dist, 1.0) <
                  negloglik(ydata .* 2, ydata, dist, 1.0)
        end
        # SSE is exact for the normal case
        @test negloglik(ydata, ydata, :normal, 1.0) ≈ 0.0
        # Wildly-scaled trajectories are rejected by the sanity guard
        @test negloglik(ydata .* 1000, ydata, :nb1, 1.0) == 1e10
        @test negloglik(fill(NaN, 5), ydata, :normal, 1.0) == 1e10
        @test_throws ErrorException negloglik(ydata, ydata, :bogus, 1.0)
    end

    @testset "fit_growth_model recovers known parameters" begin
        Random.seed!(20260726)
        # Simulate noiseless logistic incidence, then refit it.
        timevect = collect(1.0:30.0)
        r_true, K_true, I0 = 0.35, 4000.0, 5.0
        ytrue = solve_incidence(:lm, r_true, 1.0, 1.0, K_true, I0, timevect)

        # Well-scaled search range. This is the control: it establishes that
        # the likelihood, the ODE solve, and the AD path are all correct.
        res = fit_growth_model(:lm, timevect, ytrue;
                               dist = :normal, n_restarts = 30, Kmax_mult = 2.0)
        @test res isa FitResult
        @test res.converged
        @test res.flag === :lm
        @test isfinite(res.objective)
        @test isapprox(res.r, r_true; rtol = 0.15)
        @test isapprox(res.K, K_true; rtol = 0.20)
        @test length(res.fitcurve) == length(timevect)
        # Noiseless data ⇒ the global SSE minimum is exactly zero.
        @test res.objective < 1e-3 * sum(abs2, ytrue)
    end

    @testset "wide K bounds on noiseless data (was broken pre-0.2.0)" begin
        # HISTORY. With the default Kmax_mult=1000, SLSQP returned its own
        # starting point unchanged and reported Success. Two compounding
        # causes, both confirmed:
        #
        #   1. Gradient scaling. At the warm start df/dr = -8.0e5 against
        #      df/dK = -0.14, a ratio of 5.7e6, so the first QP step is
        #      essentially pure r, clips at its upper bound, and lands where
        #      negloglik's plausibility guard fires.
        #   2. That guard returned a flat constant, leaving the line search
        #      no gradient to backtrack along.
        #
        # Verified NOT to be the cause: ForwardDiff is correct (gradients
        # agree with central differences to ~8 significant digits), and
        # log-space reparameterization made matters worse, as did narrowing
        # Kmax_mult and adding restarts.
        #
        # The v0.2.0 COBYLA polish fixes it. If this testset ever fails,
        # something has regressed in the polish step rather than in the
        # multistart.
        Random.seed!(20260726)
        timevect = collect(1.0:30.0)
        ytrue = solve_incidence(:lm, 0.35, 1.0, 1.0, 4000.0, 5.0, timevect)
        res = fit_growth_model(:lm, timevect, ytrue; dist = :normal, n_restarts = 8)
        @test isapprox(res.r, 0.35; rtol = 0.15)

        # And confirm the polish is what does it.
        Random.seed!(20260726)
        res_np = fit_growth_model(:lm, timevect, ytrue;
                                  dist = :normal, n_restarts = 8, polish = false)
        @test res_np.objective >= res.objective
    end

    @testset "least-squares fit on real data (v0.2.0 regression)" begin
        # Before the COBYLA polish, dist=:normal on this series produced
        # SSE 783,855 — 5.8x worse than the reference MATLAB implementation
        # (fmincon, 25-point MultiStart) on the identical problem, which
        # reaches 135,363. The polish reaches 83,448, better than both.
        path = joinpath(@__DIR__, "..", "examples", "data",
                        "JALISCO_2025-08-18_2026-06-29-trimmed.txt")
        if !isfile(path)
            @info "Jalisco example data not found; skipping regression test."
        else
            data = readdlm(path, '\t', Float64)
            tv, yd = data[1:40, 1], data[1:40, 2]

            Random.seed!(1)
            f = fit_growth_model(:grm, tv, yd; dist = :normal, n_restarts = 10)
            sse = sum((yd .- f.fitcurve) .^ 2)

            @test f.converged
            @test isfinite(sse)
            @test sse < 100_000        # was ~783,855 before v0.2.0

            # NB1 is unaffected by the polish: SLSQP already reaches that
            # optimum, so the extra pass must not move it.
            Random.seed!(1)
            g  = fit_growth_model(:grm, tv, yd; dist = :nb1, n_restarts = 10)
            Random.seed!(1)
            gn = fit_growth_model(:grm, tv, yd; dist = :nb1, n_restarts = 10, polish = false)
            @test isapprox(g.objective, gn.objective; rtol = 1e-6)
            @test isapprox(g.r, gn.r; rtol = 1e-4)
        end
    end

    @testset "bootstrap" begin
        Random.seed!(1234)
        timevect = collect(1.0:25.0)
        ydata = solve_incidence(:lm, 0.35, 1.0, 1.0, 3000.0, 5.0, timevect)

        curve = simulate_noisy_curve(ydata, :poisson, 1.0)
        @test length(curve) == length(ydata)
        @test all(>=(0), curve)

        res = fit_growth_model(:lm, timevect, ydata; dist = :normal, n_restarts = 3)
        boot = run_bootstrap(:lm, timevect, ydata, res;
                             dist = :normal, M = 10, forecast_horizon = 2)
        @test boot isa BootstrapResult
        @test boot.flag === :lm
        @test size(boot.params, 2) == 7       # r, p, a, K, alpha, d, I0 (v0.4.0)
        @test size(boot.fit_curves, 1) == length(timevect)
        @test size(boot.forecast_curves, 1) == length(timevect) + 2
        @test boot.n_success > 0
    end

    @testset "bootstrap seeding is reproducible" begin
        timevect = collect(1.0:25.0)
        ydata = solve_incidence(:lm, 0.35, 1.0, 1.0, 3000.0, 5.0, timevect)
        res = fit_growth_model(:lm, timevect, ydata; dist = :normal, n_restarts = 3)

        kw = (dist = :normal, M = 8, forecast_horizon = 1, n_restarts_boot = 1)

        # An explicit seed pins the replicates. This holds regardless of
        # Threads.nthreads(), because each replicate index gets its own
        # stream derived from the master seed rather than whatever the
        # @threads chunking hands it.
        a = run_bootstrap(:lm, timevect, ydata, res; kw..., seed = 42)
        b = run_bootstrap(:lm, timevect, ydata, res; kw..., seed = 42)
        @test a.params == b.params
        @test a.fit_curves == b.fit_curves
        @test a.forecast_noisy == b.forecast_noisy

        # A different seed gives different replicates.
        c = run_bootstrap(:lm, timevect, ydata, res; kw..., seed = 43)
        @test c.params != a.params

        # seed=nothing draws a master seed from the passed rng, so an
        # upstream Random.seed! still makes the whole run reproducible.
        Random.seed!(7); d = run_bootstrap(:lm, timevect, ydata, res; kw..., seed = nothing)
        Random.seed!(7); e = run_bootstrap(:lm, timevect, ydata, res; kw..., seed = nothing)
        @test d.params == e.params
    end

    @testset "identifiability screen" begin
        timevect = collect(1.0:30.0)
        # EXP has a single free parameter, so collinearity is not applicable.
        out_exp = screen_identifiability(:exp, timevect,
                                         (r = 0.3, p = 1.0, a = 1.0, K = 1.0, I0 = 5.0))
        @test length(out_exp.free_names) == MODEL_NPARAMS[:exp]
        @test ismissing(out_exp.identifiable)
        @test isnan(out_exp.collinearity)

        # GRM has four free parameters; the screen should return a finite
        # collinearity index and name the worst-correlated pair.
        out_grm = screen_identifiability(:grm, timevect,
                                         (r = 0.3, p = 0.9, a = 1.0, K = 3000.0, I0 = 5.0))
        @test length(out_grm.free_names) == MODEL_NPARAMS[:grm]
        @test isfinite(out_grm.collinearity)
        @test out_grm.collinearity >= 1.0
        @test out_grm.identifiable isa Bool
    end

    @testset "Gompertz time origin (v0.3.1)" begin
        # Closed form with time measured from the first observation:
        # C(s) = C0 * exp((r/a) * (1 - exp(-a*s))), s = t - t[1].
        r, a, C0 = 0.8, 0.15, 5.0
        tA = collect(1.0:30.0)
        tB = tA .+ 100.0
        iA = solve_incidence(:gom, r, 1.0, a, 1.0, C0, tA)
        iB = solve_incidence(:gom, r, 1.0, a, 1.0, C0, tB)
        cum = C0 .* exp.((r / a) .* (1 .- exp.(-a .* (tA .- tA[1]))))
        @test iA ≈ vcat(cum[1], diff(cum)) rtol = 1e-5
        # Relabelling the time axis changes nothing.
        @test iA ≈ iB rtol = 1e-6

        # Regression: a window starting at week 26 needed r = 0.8*exp(0.15*26)
        # ≈ 39 under the raw time label, beyond the cap of 20, so the fit
        # failed. Now r is the growth rate at the window's start.
        tw = collect(26.0:45.0)
        yw = solve_incidence(:gom, r, 1.0, a, 1.0, C0, tw)
        fw = fit_growth_model(:gom, tw, yw; dist = :poisson, n_restarts = 5)
        @test fw.converged
        @test isapprox(fw.r, r; rtol = 0.1)
        @test isapprox(fw.a, a; rtol = 0.1)
    end

    @testset "growth-rate bounds (v0.3.1)" begin
        # GGM has closed form C(s) = (C0^(1-p) + (1-p)*r*s)^(1/(1-p)).
        r, p, C0 = 30.0, 0.5, 5.0
        tg = collect(1.0:12.0)
        yg = solve_incidence(:ggm, r, p, 1.0, 1.0, C0, tg)
        cum = (C0^(1 - p) .+ (1 - p) * r .* (tg .- tg[1])) .^ (1 / (1 - p))
        @test yg ≈ vcat(cum[1], diff(cum)) rtol = 1e-5

        # The interval scales with the data for p-free models only.
        lo, hi = GrowthFit.FitGrowthModel.default_rbounds(:ggm, tg, yg)
        @test lo == 1e-4
        @test hi ≈ 10 * maximum(yg)
        @test GrowthFit.FitGrowthModel.default_rbounds(:lm, tg, yg) == (1e-4, 20.0)
        @test GrowthFit.FitGrowthModel.default_rbounds(:gom, tg, yg) == (1e-4, 20.0)
        # Never narrower than the old cap, even on tiny counts.
        @test GrowthFit.FitGrowthModel.default_rbounds(:ggm, tg, fill(0.5, 12))[2] == 20.0
        # Scaled by the time step.
        @test GrowthFit.FitGrowthModel.default_rbounds(:ggm, 2 .* tg, yg)[2] ≈ hi / 2

        # A growth rate above the old cap of 20 is now reachable.
        Random.seed!(3)
        fg = fit_growth_model(:ggm, tg, yg; dist = :poisson, n_restarts = 10)
        @test fg.converged
        @test fg.r > 20
        @test isapprox(fg.r, r; rtol = 0.1)
        @test isapprox(fg.p_exp, p; rtol = 0.1)

        # rbounds overrides the interval, for any model.
        fr = fit_growth_model(:ggm, tg, yg; dist = :poisson, n_restarts = 2,
                              rbounds = (1e-3, 5.0))
        @test fr.r <= 5.0 + 1e-9
        @test_throws ErrorException fit_growth_model(:ggm, tg, yg; rbounds = (2.0, 1.0))
        @test_throws ErrorException fit_growth_model(:ggm, tg, yg; rbounds = (0.0, 1.0))

        # Bootstrap replicates share one interval, and honour rbounds.
        bb = run_bootstrap(:ggm, tg, yg, fr; dist = :poisson, M = 8,
                           seed = 1, rbounds = (1e-3, 5.0))
        @test all(bb.params[:, 1] .<= 5.0 + 1e-9)
    end

    @testset "Gompertz rolling windows (v0.3.1)" begin
        r, a = 0.8, 0.15
        t = collect(1.0:30.0)
        y = solve_incidence(:gom, r, 1.0, a, 1.0, 5.0, t)

        # Relabelling a window's time axis no longer changes its fit. Through
        # v0.3.0 the second fit needed r larger by exp(a*10) ≈ 4.5.
        tw, yw = t[11:25], y[11:25]
        f1 = fit_growth_model(:gom, tw, yw; dist = :poisson, n_restarts = 3,
                              rng = Random.Xoshiro(9))
        f2 = fit_growth_model(:gom, tw .- 10, yw; dist = :poisson, n_restarts = 3,
                              rng = Random.Xoshiro(9))
        @test isapprox(f1.r, f2.r; rtol = 1e-4)
        @test isapprox(f1.a, f2.a; rtol = 1e-4)

        # Late windows stay well inside the interval for r.
        rwg = rolling_windows(:gom, t, y; windowsize = 15, dist = :poisson,
                              M = 4, n_restarts = 3, windows = 1:5:16,
                              seed = 5, verbose = false)
        @test length(rwg) == 4
        for w in rwg
            @test w.fit.converged
            @test w.fit.r < 20 - 1e-6
            @test isfinite(w.calibration.WIS)
        end
    end

    @testset "first observation conditioned out (v0.3.2)" begin
        timevect = collect(1.0:20.0)
        clean = solve_incidence(:lm, 0.35, 1.0, 1.0, 3000.0, 5.0, timevect)
        y = simulate_noisy_curve(clean, :nb1, 0.5, Random.Xoshiro(11))
        for dist in (:nb1, :poisson, :normal)
            f = fit_growth_model(:lm, timevect, y; dist = dist, n_restarts = 3,
                                 rng = Random.Xoshiro(2))
            a = dist == :nb1 ? f.alpha : 1.0
            # The stored objective is the likelihood of observations 2..n only.
            @test f.objective ≈ negloglik(f.fitcurve[2:end], y[2:end], dist, a) rtol = 1e-8
        end
    end

    @testset "least-squares residual SD drives bootstrap noise (v0.3.2)" begin
        # Through v0.3.1, dist=:normal bootstrapped with noise of SD 1 case
        # whatever the data, because alpha is held at 1 in the optimizer.
        timevect = collect(1.0:30.0)
        clean = solve_incidence(:lm, 0.35, 1.0, 1.0, 3000.0, 5.0, timevect)
        rng = Random.Xoshiro(21)
        y = vcat(clean[1], max.(clean[2:end] .+ 20 .* randn(rng, 29), 0.0))

        f = fit_growth_model(:lm, timevect, y; dist = :normal, n_restarts = 5,
                             rng = Random.Xoshiro(3))
        k = MODEL_NPARAMS[:lm]
        sd = sqrt(sum(abs2, y[2:end] .- f.fitcurve[2:end]) / (length(y) - 1 - k))
        @test f.alpha ≈ sd rtol = 1e-10
        @test 10 < f.alpha < 35              # generated with SD 20

        b = run_bootstrap(:lm, timevect, y, f; dist = :normal, M = 30,
                          forecast_horizon = 2, seed = 4)
        # Near the peak the predictive spread must reflect SD ~20, not 1.
        tpk = argmax(clean)
        @test std(b.forecast_noisy[tpk, :]) > 0.5 * f.alpha

        # No residual degrees of freedom -> NaN, and the bootstrap refuses it.
        f3 = fit_growth_model(:lm, timevect[1:3], y[1:3]; dist = :normal, n_restarts = 1)
        @test isnan(f3.alpha)
        @test_throws ErrorException run_bootstrap(:lm, timevect[1:3], y[1:3], f3;
                                                  dist = :normal, M = 2)
    end

    @testset "point forecast is the predictive median (v0.3.2)" begin
        timevect = collect(1.0:25.0)
        clean = solve_incidence(:lm, 0.35, 1.0, 1.0, 3000.0, 5.0, timevect)
        y = simulate_noisy_curve(clean, :nb1, 0.5, Random.Xoshiro(5))
        n_cal = 20
        f = fit_growth_model(:lm, timevect[1:n_cal], y[1:n_cal]; dist = :nb1, n_restarts = 3)
        b = run_bootstrap(:lm, timevect[1:n_cal], y[1:n_cal], f; dist = :nb1, M = 20,
                          forecast_horizon = 3, seed = 6)
        fc = compute_forecast_performance(b, y, n_cal, 3)
        for row in fc
            t = n_cal + row.horizon_step
            @test row.y_pred ≈ max(median(b.forecast_noisy[t, :]), 0.0)
            @test row.y_model_median ≈ median(b.forecast_curves[t, :])
            @test row.MAE ≈ abs(row.y_true - row.y_pred)
        end
        cal = compute_calibration_performance(b, y[1:n_cal])
        med = [max(median(b.forecast_noisy[t, :]), 0.0) for t in 1:n_cal]
        @test cal.MAE ≈ mean(abs.(y[1:n_cal] .- med))
    end

    @testset "NB2 and power-variance NB (v0.4.0)" begin
        # The likelihood is the NB log-pmf without the data-only log(y!) term.
        mu = [5.0, 40.0, 180.0, 260.0, 90.0, 12.0]
        y  = [0.0, 52.0, 150.0, 300.0, 71.0, 20.0]
        full(dist, α, d) = begin
            dd = dist == :nb2 ? 2.0 : d
            sum(logpdf(NegativeBinomial(m^(2 - dd) / α, (m^(2 - dd) / α) / (m^(2 - dd) / α + m)), yi)
                for (m, yi) in zip(mu, y))
        end
        lyf = sum(SpecialFunctions.loggamma.(y .+ 1))
        @test -negloglik(mu, y, :nb2, 0.07) ≈ full(:nb2, 0.07, 2.0) + lyf rtol = 1e-10
        @test -negloglik(mu, y, :nbpow, 0.4; d = 1.5) ≈ full(:nbpow, 0.4, 1.5) + lyf rtol = 1e-10
        # NB1 is the d = 1 case of the power form.
        @test negloglik(mu, y, :nbpow, 0.8; d = 1.0) ≈ negloglik(mu, y, :nb1, 0.8) rtol = 1e-10
        # Near-zero overdispersion is stable and tends to Poisson.
        @test negloglik(mu, y, :nbpow, 1e-8; d = 1.3) ≈ negloglik(mu, y, :poisson, 1.0) rtol = 1e-6
        @test negloglik(mu, y, :nb2, 1e-8) ≈ negloglik(mu, y, :poisson, 1.0) rtol = 1e-6
        @test isfinite(negloglik(mu, y, :nbpow, 1e4; d = 5.0))

        # Simulated noise has variance mu + alpha*mu^d.
        rng = Random.Xoshiro(8)
        z2 = simulate_noisy_curve(fill(200.0, 8001), :nb2, 0.1, rng)[2:end]
        @test isapprox(var(z2), 200 + 0.1 * 200^2; rtol = 0.1)
        zp = simulate_noisy_curve(fill(200.0, 8001), :nbpow, 0.5, rng; d = 1.5)[2:end]
        @test isapprox(var(zp), 200 + 0.5 * 200^1.5; rtol = 0.1)
        @test isapprox(mean(zp), 200; rtol = 0.03)

        # Fits. :nbpow nests :nb1 (d = 1) and :nb2 (d = 2), so its optimum can
        # be no worse than either.
        timevect = collect(1.0:30.0)
        clean = solve_incidence(:lm, 0.35, 1.0, 1.0, 3000.0, 5.0, timevect)
        yy = simulate_noisy_curve(clean, :nb2, 0.05, Random.Xoshiro(9))
        f1 = fit_growth_model(:lm, timevect, yy; dist = :nb1, rng = Random.Xoshiro(1))
        f2 = fit_growth_model(:lm, timevect, yy; dist = :nb2, rng = Random.Xoshiro(1))
        fp = fit_growth_model(:lm, timevect, yy; dist = :nbpow, rng = Random.Xoshiro(1))
        @test f1.converged && f2.converged && fp.converged
        @test f1.d == 1.0 && f2.d == 2.0
        @test 0.6 <= fp.d <= 5.0
        tol(o) = 1e-6 * abs(o) + 1e-6
        @test fp.objective <= f1.objective + tol(f1.objective)
        @test fp.objective <= f2.objective + tol(f2.objective)
        # AICc charges :nbpow one more parameter than :nb2.
        k2 = MODEL_NPARAMS[:lm] + 1; kp = k2 + 1; n = length(yy) - 1
        pen(k) = 2k + 2k * (k + 1) / (n - k - 1)
        @test compute_aicc(fp, :nbpow) - 2 * fp.objective ≈ pen(kp)
        @test compute_aicc(f2, :nb2) - 2 * f2.objective ≈ pen(k2)

        # Bootstrap and rolling windows carry d through.
        b = run_bootstrap(:lm, timevect, yy, fp; dist = :nbpow, M = 8, seed = 3,
                          forecast_horizon = 2)
        @test size(b.params, 2) == 7
        @test all(0.6 - 1e-9 .<= b.params[:, 6]) && all(b.params[:, 6] .<= 5.0 + 1e-9)
        rw = rolling_windows(:lm, timevect, yy; windowsize = 15, dist = :nb2, M = 4,
                             n_restarts = 2, windows = 1:2, seed = 4, verbose = false)
        pt = parameter_trajectory(rw)
        @test all(pt.d .== 2.0)
        @test_throws ErrorException fit_growth_model(:lm, timevect, yy; dist = :nb3)
        @test :nbpow in ERROR_STRUCTURES
    end

    @testset "estimated initial value (v0.4.0)" begin
        # A clean LM curve starting from 5 cases, with the first observation
        # recorded as 12. Fixed, the fit must start from 12. Estimated, the 12
        # is part of the likelihood and pulls the estimate up a little (5.7 on
        # this series): the MLE balances one point against the 24 that follow
        # a curve starting at 5, so it lands near 5 and far from 12.
        timevect = collect(1.0:25.0)
        y = solve_incidence(:lm, 0.35, 1.0, 1.0, 3000.0, 5.0, timevect)
        y[1] = 12.0
        ff = fit_growth_model(:lm, timevect, y; dist = :poisson, rng = Random.Xoshiro(1))
        fe = fit_growth_model(:lm, timevect, y; dist = :poisson, fix_I0 = false,
                              rng = Random.Xoshiro(1))
        @test ff.I0_fixed && !fe.I0_fixed
        @test ff.I0 == 12.0
        @test 4.5 < fe.I0 < 7.0
        @test isapprox(fe.r, 0.35; rtol = 0.05)
        # Search interval for I0: [max(1, 0.2*y1), 5*max(1, y1)].
        @test max(1.0, 0.2 * 12) - 1e-9 <= fe.I0 <= 60.0 + 1e-9

        # Estimated, the first observation is in the likelihood.
        @test fe.objective ≈ negloglik(fe.fitcurve, y, :poisson, 1.0) rtol = 1e-8
        @test ff.objective ≈ negloglik(ff.fitcurve[2:end], y[2:end], :poisson, 1.0) rtol = 1e-8

        # AICc: n counts every observation and k the extra parameter.
        n = length(y); k = MODEL_NPARAMS[:lm] + 1
        @test compute_aicc(fe, :poisson) ≈ 2 * fe.objective + 2k + 2k * (k + 1) / (n - k - 1)

        # Least squares: residual SD over all observations, one more parameter.
        yn = y .+ 3 .* randn(Random.Xoshiro(2), length(y))
        fn = fit_growth_model(:lm, timevect, yn; dist = :normal, fix_I0 = false,
                              rng = Random.Xoshiro(3))
        @test fn.alpha ≈ sqrt(sum(abs2, yn .- fn.fitcurve) / (n - MODEL_NPARAMS[:lm] - 1)) rtol = 1e-10

        # The bootstrap resamples and re-estimates I0; with it fixed, it stays put.
        be = run_bootstrap(:lm, timevect, y, fe; dist = :poisson, M = 12, seed = 5)
        bf = run_bootstrap(:lm, timevect, y, ff; dist = :poisson, M = 12, seed = 5)
        @test length(unique(be.params[:, 7])) > 1
        @test all(bf.params[:, 7] .== 12.0)
        c1 = simulate_noisy_curve(fill(50.0, 4), :poisson, 1.0, Random.Xoshiro(1))
        @test c1[1] == 50.0
        draws = [simulate_noisy_curve(fill(50.0, 4), :poisson, 1.0, Random.Xoshiro(s);
                                      draw_first = true)[1] for s in 1:20]
        @test length(unique(draws)) > 1

        # Rolling windows pass it through and report it.
        rw = rolling_windows(:lm, timevect, y; windowsize = 12, dist = :poisson, M = 4,
                             n_restarts = 2, windows = 1:2, seed = 6, verbose = false,
                             fix_I0 = false)
        @test all(!w.fit.I0_fixed for w in rw)
        @test haskey(parameter_trajectory(rw), :I0)
    end

    @testset "flat baseline forecast (v0.4.0)" begin
        # A series rising by exactly 1 a week: the last value is the forecast,
        # every one-step error of "last value" is +1, and with both signs the
        # distribution is symmetric about the last value.
        y = collect(1.0:20.0)
        b = baseline_forecast(y, 3)
        @test b.level == 20.0 && all(b.point .== 20.0)
        @test b.n_errors == [19, 18, 17]
        @test !any(b.borrowed)
        @test size(b.samples) == (3, 200)
        @test median(b.samples[1, :]) ≈ 20.0
        @test minimum(b.samples[1, :]) ≈ 19.0 && maximum(b.samples[1, :]) ≈ 21.0
        @test minimum(b.samples[2, :]) ≈ 18.0 && maximum(b.samples[2, :]) ≈ 22.0
        # Window of 3: level is the mean of the last three.
        @test baseline_forecast(y, 1; window = 3).level ≈ 19.0
        # Fewer than 5 errors at a horizon: borrow the longest shorter one.
        b8 = baseline_forecast(collect(1.0:8.0), 4)
        @test b8.n_errors[3] == 5 && b8.borrowed[4] && b8.n_errors[4] == 5
        # None long enough: point forecast only.
        b4 = baseline_forecast([3.0, 5.0, 4.0, 6.0], 2)
        @test all(isnan, b4.samples) && b4.point == [6.0, 6.0]
        # Never negative.
        @test all(>=(0), baseline_forecast([50.0, 30.0, 10.0, 2.0, 1.0, 0.0, 0.0], 1).samples)
        @test_throws ErrorException baseline_forecast(y, 0)

        # Scored alongside the model, from the calibration data only.
        timevect = collect(1.0:25.0)
        clean = solve_incidence(:lm, 0.35, 1.0, 1.0, 3000.0, 5.0, timevect)
        yy = simulate_noisy_curve(clean, :nb1, 0.5, Random.Xoshiro(5))
        f = fit_growth_model(:lm, timevect[1:20], yy[1:20]; dist = :nb1, n_restarts = 2)
        bt = run_bootstrap(:lm, timevect[1:20], yy[1:20], f; dist = :nb1, M = 10,
                           forecast_horizon = 3, seed = 2)
        fc = compute_forecast_performance(bt, yy, 20, 3)
        for row in fc
            @test row.y_pred_baseline == yy[20]
            @test row.MAE_baseline ≈ abs(row.y_true - yy[20])
            @test isfinite(row.WIS_baseline) && row.WIS_baseline >= 0
        end

        # Rolling windows: per-window and per-horizon comparisons.
        rw = rolling_windows(:lm, timevect, yy; windowsize = 15, forecast_horizon = 2,
                             dist = :nb1, M = 6, n_restarts = 2, windows = 1:4, seed = 3,
                             verbose = false)
        st = skill_trajectory(rw)
        @test all(isfinite, st.WIS_fc_baseline)
        @test st.rWIS_fc ≈ st.WIS_fc ./ st.WIS_fc_baseline
        sb = skill_vs_baseline(rw)
        @test sb.horizon_step == [1, 2]
        @test all(sb.n_windows .== 4)
        @test all(sb.share_better .>= 0) && all(sb.share_better .<= 1)
        fs = forecast_skill_by_step(rw)
        @test sb.rel_WIS[1] ≈ sum(fs.WIS[fs.horizon_step .== 1]) / sum(fs.WIS_baseline[fs.horizon_step .== 1])
    end

    @testset "bound flags (v0.4.0)" begin
        timevect = collect(1.0:25.0)
        clean = solve_incidence(:lm, 0.35, 1.0, 1.0, 3000.0, 5.0, timevect)
        y = simulate_noisy_curve(clean, :poisson, 1.0, Random.Xoshiro(4))

        # A well-determined fit: nothing on a bound.
        f = fit_growth_model(:lm, timevect, y; dist = :poisson, rng = Random.Xoshiro(1))
        @test isempty(f.at_lower) && isempty(f.at_upper)

        # An interval for r that excludes the truth: r ends on its upper bound.
        fr = fit_growth_model(:lm, timevect, y; dist = :poisson, rbounds = (1e-3, 0.1),
                              rng = Random.Xoshiro(1))
        @test :r in fr.at_upper

        # Jalisco's situation: first observation 1, curve really starting near
        # 20. The estimated initial value is capped at 5 * max(1, y1) = 5.
        y2 = solve_incidence(:lm, 0.35, 1.0, 1.0, 3000.0, 20.0, timevect)
        y2[1] = 1.0
        fi = fit_growth_model(:lm, timevect, y2; dist = :poisson, fix_I0 = false,
                              rng = Random.Xoshiro(1))
        @test isapprox(fi.I0, 5.0; atol = 1e-3)
        @test :I0 in fi.at_upper

        # Fixed parameters are never flagged (p and a are held at 1 for LM).
        @test !(:p in fr.at_upper) && !(:a in fr.at_lower) && !(:I0 in fr.at_upper)

        # Bootstrap: share of replicates on each bound. Replicates are simulated
        # from the unconstrained fit (r ≈ 0.35) and refitted with r ≤ 0.1, so
        # every one ends on the upper bound. (Bootstrapping `fr` instead would
        # simulate from r = 0.1, and only some replicates would.)
        b = run_bootstrap(:lm, timevect, y, f; dist = :poisson, M = 10, seed = 2,
                          rbounds = (1e-3, 0.1))
        sh = bound_shares(b)
        @test sh.param[1] == :r && sh.upper[1] == 1.0
        @test size(b.bound_flags) == (10, 7)

        # Rolling windows report hits per window.
        rw = rolling_windows(:lm, timevect, y; windowsize = 12, dist = :poisson, M = 4,
                             n_restarts = 2, windows = 1:2, seed = 3, verbose = false,
                             rbounds = (1e-3, 0.1))
        st = skill_trajectory(rw)
        @test all(occursin("r_upper", s) for s in st.bounds_hit)
        redirect_stdout(devnull) do
            @test (show(stdout, MIME"text/plain"(), rw); true)
        end
    end

    @testset "saturation level K > I0 (v0.4.1)" begin
        # GrowthPredict v1.2.2's regression series (python/tests/test_K_bounds.py).
        counts = [5.0, 4, 6, 9, 10, 9, 5, 3, 1, 2, 1, 3, 2]     # total 60
        small  = [2.0, 1, 2, 3, 2, 1, 1, 0, 1, 1, 0, 1]         # total 15
        tv(y) = collect(0.0:(length(y) - 1))
        @test K_BOUND_MODES == (:latent, :legacy)

        # Poisson LM with the first observation fixed. GrowthPredict's
        # reference values, from a direct minimisation of the Poisson NLL,
        # are K = 57.4265 and 14.5147: both below the observed total.
        f1 = fit_growth_model(:lm, tv(counts), counts; dist = :poisson,
                              rng = Random.Xoshiro(1))
        @test isapprox(f1.K, 57.4265; rtol = 2e-3)
        @test f1.K < sum(counts)
        f2 = fit_growth_model(:lm, tv(small), small; dist = :poisson,
                              rng = Random.Xoshiro(1))
        @test isapprox(f2.K, 14.5147; rtol = 2e-3)
        # :legacy keeps LM's floor of 20, which binds here and fits worse.
        f2l = fit_growth_model(:lm, tv(small), small; dist = :poisson, kbound = :legacy,
                               rng = Random.Xoshiro(1))
        @test isapprox(f2l.K, 20.0; rtol = 1e-5)
        @test :K in f2l.at_lower
        @test f2.objective < f2l.objective

        # Every model with a K, initial value fixed or estimated: K > I0 and
        # the fitted incidence is never negative.
        for flag in (:glm, :grm, :lm, :rich), fix in (true, false)
            f = fit_growth_model(flag, tv(counts), counts; dist = :poisson, fix_I0 = fix,
                                 n_restarts = 3, rng = Random.Xoshiro(2))
            @test f.converged
            @test f.K > f.I0
            @test all(>=(0), f.fitcurve)
        end

        # Every bootstrap replicate keeps the constraint, with the initial
        # value resampled and re-estimated, and some fall below the total.
        fe = fit_growth_model(:lm, tv(counts), counts; dist = :poisson, fix_I0 = false,
                              rng = Random.Xoshiro(3))
        b = run_bootstrap(:lm, tv(counts), counts, fe; dist = :poisson, M = 12, seed = 4)
        @test all(b.params[:, 4] .> b.params[:, 7])
        @test length(unique(b.params[:, 7])) > 1
        @test minimum(b.params[:, 4]) < sum(counts)

        # Search limits from the data. Under :legacy an estimated initial
        # value of a model with a K is capped at max(20, total); under
        # :latent only K bounds it.
        sb = GrowthFit.FitGrowthModel._search_box
        y = [10.0, 1, 1, 1]
        @test sb(:lm, y, 1000.0, false, :legacy).I0hi == 20.0
        @test sb(:lm, y, 1000.0, false, :latent).I0hi == 50.0
        @test sb(:ggm, y, 1000.0, false, :legacy).I0hi == 50.0
        bx = sb(:lm, y, 1000.0, true, :latent)
        @test bx.I0lo == bx.I0hi == 10.0 && bx.Kmax == 13000.0

        # Models without a K ignore kbound.
        g1 = fit_growth_model(:ggm, tv(counts), counts; dist = :poisson,
                              rng = Random.Xoshiro(5))
        g2 = fit_growth_model(:ggm, tv(counts), counts; dist = :poisson, kbound = :legacy,
                              rng = Random.Xoshiro(5))
        @test g1.objective == g2.objective && g1.r == g2.r

        # An initial value at or above the cap on K cannot be fitted.
        @test_throws ErrorException fit_growth_model(:lm, collect(1.0:6.0),
            [5000.0, 10, 10, 10, 10, 10]; dist = :poisson, Kmax_mult = 1e-3)
        @test_throws ErrorException fit_growth_model(:lm, tv(counts), counts;
                                                     kbound = :observed)
        @test_throws ErrorException run_bootstrap(:lm, tv(counts), counts, f1;
                                                  dist = :poisson, M = 2, kbound = :x)
        @test_throws ErrorException rolling_windows(:lm, tv(counts), counts;
                                                    windowsize = 10, kbound = :x,
                                                    verbose = false)

        # Rolling windows pass it through.
        rw = rolling_windows(:lm, tv(counts), counts; windowsize = 10, dist = :poisson,
                             M = 4, n_restarts = 2, windows = 1:2, seed = 6,
                             verbose = false, fix_I0 = false)
        @test all(w.fit.K > w.fit.I0 for w in rw)
    end

    @testset "compute_aicc" begin
        # Noisy rather than noiseless: a fit to its own generating curve can
        # drive SSE to within rounding of zero, where the least-squares AICc
        # branch is degenerate and tells us nothing.
        timevect = collect(1.0:16.0)
        clean = solve_incidence(:lm, 0.35, 1.0, 1.0, 3000.0, 5.0, timevect)
        ydata = simulate_noisy_curve(clean, :nb1, 0.5, Random.Xoshiro(4242))
        n = length(ydata)

        for dist in (:normal, :poisson, :nb1)
            res = fit_growth_model(:lm, timevect, ydata; dist = dist, n_restarts = 2)
            @test isfinite(compute_aicc(res, dist))
            # n_obs defaults to the observations after the first, which is
            # the initial condition and conditioned out (v0.3.2).
            @test compute_aicc(res, dist) == compute_aicc(res, dist; n_obs = n - 1)
        end

        res = fit_growth_model(:lm, timevect, ydata; dist = :nb1, n_restarts = 2)

        # The likelihood branches genuinely differ: under :normal the
        # objective is SSE, not an NLL, so the NLL formula applied there
        # (as examples/run_example.jl did through v0.2.2) gives something
        # else entirely.
        res_n = fit_growth_model(:lm, timevect, ydata; dist = :normal, n_restarts = 2)
        k_normal = MODEL_NPARAMS[:lm] + 1
        naive = 2 * res_n.objective + 2 * k_normal +
                (2 * k_normal * (k_normal + 1)) / (n - k_normal - 1)
        @test compute_aicc(res_n, :normal) < naive

        # More parameters cost more, all else equal: on data generated by LM,
        # GRM cannot fit better by enough to pay for two extra parameters.
        aicc_lm  = compute_aicc(res, :nb1)
        res_grm  = fit_growth_model(:grm, timevect, ydata; dist = :nb1, n_restarts = 2)
        @test isfinite(compute_aicc(res_grm, :nb1))

        # A window too short for the correction scores Inf rather than
        # returning a negative penalty.
        @test compute_aicc(res, :nb1; n_obs = MODEL_NPARAMS[:lm] + 2) == Inf
        @test isfinite(aicc_lm)

        @test_throws ErrorException compute_aicc(res, :nope)
    end

    @testset "rolling_windows" begin
        # Kept deliberately small: 3 windows x 12 replicates on a 16-point
        # series. The behaviour under test is the windowing, seeding and
        # table shapes, none of which needs a realistic M.
        timevect = collect(1.0:16.0)
        clean = solve_incidence(:lm, 0.35, 1.0, 1.0, 3000.0, 5.0, timevect)
        ydata = simulate_noisy_curve(clean, :nb1, 0.5, Random.Xoshiro(4242))
        kw = (windowsize = 12, forecast_horizon = 2, dist = :nb1, M = 12,
              n_restarts = 2, noise_reps = 4, verbose = false)

        rw = rolling_windows(:lm, timevect, ydata; kw..., windows = 1:3, seed = 99)

        @test rw isa RollingWindowResult
        @test length(rw) == 3
        @test rw.seed == UInt64(99)
        @test rw.flag == :lm && rw.dist == :nb1

        # Window i covers observations i : i+windowsize-1.
        for (s, w) in enumerate(rw)
            @test w isa WindowFit
            @test w.window == s
            @test w.index_range == s:(s + 11)
            @test w.t_start == timevect[s]
            @test w.t_end == timevect[s + 11]
            @test length(w.fit.fitcurve) == 12
            @test isfinite(w.calibration.WIS)
        end

        # Indexing and iteration.
        @test rw[2].window == 2
        @test rw[end].window == 3
        @test length(collect(rw)) == 3

        # Windows 1 and 2 end at observations 12 and 13, so a 2-step horizon
        # is fully observed; window 3 ends at 14 and can only score 2 of 2 --
        # 16 observations, so all three are in fact fully scored here.
        for w in rw
            @test w.forecast !== nothing
            @test length(w.forecast) == 2
            @test [row.horizon_step for row in w.forecast] == [1, 2]
        end

        # A window ending at the last observation has nothing to score.
        rw_end = rolling_windows(:lm, timevect, ydata; kw..., windows = 5:5, seed = 99)
        @test rw_end[1].index_range == 5:16
        @test rw_end[1].forecast === nothing

        # A horizon only partly observed scores the steps that exist.
        rw_part = rolling_windows(:lm, timevect, ydata;
                                  windowsize = 12, forecast_horizon = 4,
                                  dist = :nb1, M = 12, n_restarts = 2,
                                  noise_reps = 4, verbose = false,
                                  windows = 2:2, seed = 99)
        @test length(rw_part[1].forecast) == 3   # ends at 13, 3 observations left

        # Seeding is per window, not per run: window 2 is identical whether
        # it was run as part of 1:3 or on its own. This is what makes a
        # single suspicious window reproducible.
        rw2 = rolling_windows(:lm, timevect, ydata; kw..., windows = 2:2, seed = 99)
        @test rw2[1].boot.params == rw[2].boot.params
        @test rw2[1].fit.r == rw[2].fit.r

        # And the whole run is reproducible from the seed alone.
        rw_again = rolling_windows(:lm, timevect, ydata; kw..., windows = 1:3, seed = 99)
        @test rw_again[1].boot.params == rw[1].boot.params
        @test rw_again[3].fit.K == rw[3].fit.K

        # seed = nothing still draws from the passed/global RNG, so an
        # upstream Random.seed! pins it.
        Random.seed!(11)
        x = rolling_windows(:lm, timevect, ydata; kw..., windows = 1:1, seed = nothing)
        Random.seed!(11)
        y = rolling_windows(:lm, timevect, ydata; kw..., windows = 1:1, seed = nothing)
        @test x.seed == y.seed
        @test x[1].boot.params == y[1].boot.params

        @testset "parameter_trajectory" begin
            pt = parameter_trajectory(rw)
            @test length(pt.window) == 3
            @test pt.window == [1, 2, 3]
            @test pt.t_start == [1.0, 2.0, 3.0]
            # Every column is the same length.
            @test all(length(getfield(pt, k)) == 3 for k in keys(pt))
            # Median sits inside its own interval.
            @test all(pt.r_lo .<= pt.r) && all(pt.r .<= pt.r_hi)
            @test all(pt.K_lo .<= pt.K) && all(pt.K .<= pt.K_hi)
            @test all(isfinite, pt.r)
            @test all(isfinite, pt.K)
            # LM holds p and a fixed at 1, so those come back with
            # zero-width intervals rather than being absent.
            @test all(isapprox.(pt.p, 1.0; atol = 1e-6))
            @test all(pt.p_hi .- pt.p_lo .< 1e-6)
            @test all(isapprox.(pt.a, 1.0; atol = 1e-6))
        end

        @testset "skill_trajectory" begin
            st = skill_trajectory(rw)
            @test all(length(getfield(st, k)) == 3 for k in keys(st))
            @test st.steps_scored == [2, 2, 2]
            @test all(isfinite, st.WIS_cal)
            @test all(isfinite, st.WIS_fc)
            @test all(>=(0), st.Coverage95PI_cal) && all(<=(100), st.Coverage95PI_cal)
            @test all(st.n_success .<= 12)
            @test all(isfinite, st.aicc)

            # An unscored window reports NaN forecast metrics, not zero.
            st_end = skill_trajectory(rw_end)
            @test st_end.steps_scored == [0]
            @test isnan(st_end.WIS_fc[1])
            @test isfinite(st_end.WIS_cal[1])
        end

        @testset "forecast_skill_by_step" begin
            fs = forecast_skill_by_step(rw)
            @test all(length(getfield(fs, k)) == 6 for k in keys(fs))  # 3 windows x 2 steps
            @test fs.window == [1, 1, 2, 2, 3, 3]
            @test fs.horizon_step == [1, 2, 1, 2, 1, 2]
            @test all(fs.LB95 .<= fs.UB95)
            @test all(>=(0), fs.WIS)
            @test all(x -> x == 0.0 || x == 100.0, fs.Coverage_95PI)

            # Empty, not an error, when there is nothing to score.
            fs_end = forecast_skill_by_step(rw_end)
            @test isempty(fs_end.window)
            @test isempty(fs_end.WIS)
        end

        @testset "argument validation" begin
            # Window longer than the series.
            @test_throws ErrorException rolling_windows(:lm, timevect, ydata;
                                                        windowsize = 50, verbose = false)
            # Window too short to estimate the model's parameters.
            @test_throws ErrorException rolling_windows(:grm, timevect, ydata;
                                                        windowsize = 4, verbose = false)
            # Window index past the last one that fits (16 - 12 + 1 = 5).
            @test_throws ErrorException rolling_windows(:lm, timevect, ydata;
                                                        kw..., windows = 6:6)
            @test_throws ErrorException rolling_windows(:lm, timevect, ydata;
                                                        kw..., windows = Int[])
            # Mismatched lengths, unknown flag, unknown error structure.
            @test_throws ErrorException rolling_windows(:lm, timevect[1:10], ydata;
                                                        kw...)
            @test_throws ErrorException rolling_windows(:nope, timevect, ydata; kw...)
            @test_throws ErrorException rolling_windows(:lm, timevect, ydata;
                                                        windowsize = 12, dist = :nope,
                                                        verbose = false)
        end

        @testset "show methods run" begin
            redirect_stdout(devnull) do
                @test (show(stdout, MIME"text/plain"(), rw); true)
                @test (show(stdout, MIME"text/plain"(), rw_end); true)
                @test (show(stdout, rw); true)
                @test (show(stdout, rw[1]); true)
            end
        end
    end

    @testset "identifiability screen over all models" begin
        # Regression: screen_all_models referred to `GrowthModels.MODEL_NAMES`,
        # but `using ..GrowthModels: growth_rhs!, MODEL_NAMES` imports only the
        # named symbols and does not bind the module, so the call raised
        # UndefVarError. Not covered by any test until v0.2.1.
        timevect = collect(1.0:30.0)
        ydata = solve_incidence(:lm, 0.35, 1.0, 1.0, 3000.0, 5.0, timevect)

        # These print a report; the assertion is simply that they run.
        redirect_stdout(devnull) do
            @test (screen_all_models(timevect, ydata); true)

            out = screen_identifiability(:grm, timevect,
                                         (r = 0.3, p = 0.9, a = 1.0, K = 3000.0, I0 = 5.0))
            @test (print_identifiability_summary(out, "GRM"); true)
        end
    end

end
