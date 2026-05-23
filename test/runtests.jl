using DynamicIterators
using DynamicIterators: dub, _lastiterate, Sampled, Controlled, AssignKey
using Random
using Supposition
using Test
using Trajectories
import DynamicIterators.dyniterate


@testset "Examples" begin
      include("../example/metropolishastings.jl")
      include("../example/cumsum.jl")
      include("../example/timelift.jl")
      include("../example/ressourcemanagement.jl")
      include("../example/edsl_commands.jl")
      include("../example/online_mean.jl")
      include("../example/weighted_particle_filter.jl")
      include("../example/interacting_pmcmc.jl")
      include("../example/nonlinear_growth_ipmcmc.jl")
      include("../example/event_synchronization.jl")
end

c = collect
cf = collectfrom

# Arnolds cat map, repeats after n iterations
# https://en.wikipedia.org/wiki/Arnold%27s_cat_map

@testset "Evolve" begin

      A = [ 0 0 0 0 0 0
            0 1 1 1 1 0
            0 1 0 0 1 0
            0 1 1 1 1 0
            0 1 0 0 1 0
            0 0 0 0 0 0
      ]
      arnold_imap(x, (m,n) = size(x)) = CartesianIndex(1 + (2x[1]+ x[2] - 3)%m, 1 + (x[1] + x[2] - 2) % n)
      arnold(A) = [A[arnold_imap(x, size(A))] for x in CartesianIndices(A)]
      A0 = copy(A)
      P = Evolve(arnold)
      let A = A0
            for i in 1:12
                  A = evolve(P, A)
            end
            @test A == A0
      end

      i, A = evolve(P, (0=>A0), 12)
      @test A == A0
      @test i == 12

      (i, A), _ = dyniterate(P, Input(0=>A0), 12)
      @test A == A0
      @test i == 12


      X = trace(P, (0=>A0), endtime(12))
      @test X isa Trajectory{Array{Int64,1},Array{Array{Int64,2},1}}
      @test keys(X) == 0:12
      @test last(values(X)) == A0

      As = collectfrom(P, A0, 13)
      @test As[1] == As[13]

      @test evolve(1:10, 5) == 6
      @test evolve(1:10, 10) == nothing

      # broken?
      @test evolve(1:10, 11) == nothing


end
@test collect(from(1:14, 10)) == [11, 12, 13, 14]

@testset "protocol hooks" begin
      @test payload(Start(1)) == 1
      @test Start(1) isa Command
      @test payload(Override(:x, :state)) == (:x, :state)
      @test payload(observed(:y)) == :y
      @test valueof(weighted(:x, -2.0)) == :x
      @test logweight(weighted(:x, -2.0)) == -2.0
      @test logweight(nothing, weighted(:x, -2.0)) == -2.0

      r = Xoshiro(1)
      s = Sampled(WhiteNoise(), r)
      @test getrng(s) === r
      @test getrng(withrng(s, Xoshiro(2))) isa Xoshiro

      p = InhomogeneousPoisson(x -> sin(x) + 1, 2.0)
      @test getrng(withrng(p, r)) === r

      mh = MetropolisHastings(:target, x -> x, (P, x) -> -x^2, r)
      @test getrng(mh) === r
      @test getrng(withrng(mh, Xoshiro(3))) isa Xoshiro
      @test logdensity(mh, 2) == -4
      @test finish(mh, nothing) === nothing
end

@testset "particle clouds" begin
      cloud = ParticleCloud([:a, :b, :c], log.([0.2, 0.3, 0.5]))

      @test WeightedParticles === ParticleCloud
      @test particlevalues(cloud) == [:a, :b, :c]
      @test logweights(cloud) == log.([0.2, 0.3, 0.5])
      @test valueof(cloud) == [:a, :b, :c]
      @test logweight(cloud) == logweights(cloud)
      @test sum(normalized_weights(cloud)) ≈ 1
      @test ess(cloud) ≈ inv(0.2^2 + 0.3^2 + 0.5^2)
      @test logevidence(cloud) == 0.0

      rng1 = Xoshiro(1)
      multinomial = resample_particles(cloud, rng1, MultinomialResampling())
      @test length(multinomial) == length(cloud)
      @test all(iszero, logweights(multinomial))
      @test length(multinomial.ancestors) == length(cloud)
      @test logevidence(multinomial) ≈ log(sum(exp, logweights(cloud))) - log(length(cloud))

      rng2 = Xoshiro(1)
      systematic = resample_particles(cloud, rng2, SystematicResampling())
      @test length(systematic) == length(cloud)
      @test all(iszero, logweights(systematic))
      @test length(systematic.ancestors) == length(cloud)

      rng3 = Xoshiro(1)
      stratified = resample_particles(cloud, rng3, StratifiedResampling())
      @test length(stratified) == length(cloud)
      @test all(iszero, logweights(stratified))
      @test length(stratified.ancestors) == length(cloud)
      @test all(1 .<= stratified.ancestors .<= length(cloud))

      workspace = ResamplingWorkspace(cloud)
      resample_indices!(workspace, cloud, Xoshiro(1), StratifiedResampling())
      @test all(1 .<= workspace.ancestors .<= length(cloud))
      @test sum(workspace.weights) ≈ 1
      @test workspace.cdf[end] ≈ 1

      allocation_rng = Xoshiro(1)
      resample_indices!(workspace, cloud, allocation_rng, StratifiedResampling())
      @test @allocated(resample_indices!(workspace, cloud, allocation_rng, StratifiedResampling())) == 0

      arena = ParticleArena()
      dest = acquire_cloud!(arena, Symbol, length(cloud); ancestors=true)
      arena_rng = Xoshiro(2)
      arena_cloud = resample_particles!(dest, cloud, workspace, arena_rng, StratifiedResampling())
      @test particlevalues(arena_cloud) === particlevalues(dest)
      @test logweights(arena_cloud) === logweights(dest)
      @test arena_cloud.ancestors === dest.ancestors
      @test all(iszero, logweights(arena_cloud))
      @test all(1 .<= arena_cloud.ancestors .<= length(cloud))

      values_buffer = particlevalues(arena_cloud)
      weights_buffer = logweights(arena_cloud)
      ancestors_buffer = arena_cloud.ancestors
      release_cloud!(arena, arena_cloud)
      reused = acquire_cloud!(arena, Symbol, length(cloud); ancestors=true)
      @test particlevalues(reused) === values_buffer
      @test logweights(reused) === weights_buffer
      @test reused.ancestors === ancestors_buffer

      arena_rng = Xoshiro(3)
      arena_scheme = StratifiedResampling()
      resample_particles!(reused, cloud, workspace, arena_rng, arena_scheme)
      @test @allocated(resample_particles!(reused, cloud, workspace, arena_rng, arena_scheme)) == 0

      command = resample(cloud, Xoshiro(2); scheme=SystematicResampling())
      @test command isa Resample
      @test payload(command)[1] === cloud

      resampled, next_state = drive(nothing, command)
      @test resampled === next_state
      @test all(iszero, logweights(resampled))
end

struct TestIPMCMCNode
      id::Int
end

function DynamicIterators.smc(node::TestIPMCMCNode, rng)
      ParticleCloud([(node.id, :a), (node.id, :b)], log.([0.2, 0.8]); logevidence=log(node.id))
end

function DynamicIterators.csmc(node::TestIPMCMCNode, retained, rng)
      ParticleCloud([retained, (node.id, :conditional)], log.([0.7, 0.3]); logevidence=log(node.id + 1))
end

@testset "interacting PMCMC" begin
      logz = log.([1.0, 2.0, 3.0, 4.0])
      @test conditional_node_logweights(logz, [1, 3], 1) == [logz[1], logz[2], -Inf, logz[4]]
      @test conditional_node_logweights(logz, [1, 3], 2) == [-Inf, logz[2], logz[3], logz[4]]
      sample_rng = Xoshiro(1)
      DynamicIterators._sample_logweights(sample_rng, logz)
      @test @allocated(DynamicIterators._sample_logweights(sample_rng, logz)) == 0

      sampler = IPMCMC([TestIPMCMCNode(i) for i in 1:4], 2; rng=Xoshiro(2))
      result, state = drive(sampler, start([(:x, 1), (:x, 2)]))

      @test result isa IPMCMCResult
      @test state isa IPMCMCState
      @test length(result.samples) == 2
      @test length(result.node_outputs) == 4
      @test length(result.lognormalizers) == 4
      @test length(unique(result.conditional_nodes)) == 2
      @test all(1 .<= result.conditional_nodes .<= 4)
      @test all(1 .<= result.particle_indices .<= 2)
      @test state.retained == result.samples
      @test state.conditional_nodes == result.conditional_nodes
      @test state.iteration == 1

      result2, state2 = drive(sampler, state)
      @test length(result2.samples) == 2
      @test state2.iteration == 2
end

@testset "time" begin
      @test dyniterate(1:10, Step(5, 3)) == (8, 8)
      @test drive(1:10, advance(5, 3)) == (8, 8)
      @test dyniterate(1:2:10, Step(nothing, 4)) == (7, 7)
      @test dyniterate(TimeLift(1:2:10), AssignKey(1=>nothing, 5)) == (5=>1, 5=>1)
      @test dyniterate(TimeLift(1:2:10), AdvanceTo(nothing, 5)) == (5=>1, 5=>1)
      @test drive(TimeLift(1:2:10), advance_to(nothing, 5)) == (5=>1, 5=>1)
      @test start(3) == Start(3)
      @test resume(4) == Resume(4)
      @test override(:x, :s) == Override(:x, :s)
      @test input(:s) == Input(:s)
      @test observe(:s) == Observe(:s)
      sm = draw(:s, Xoshiro(2))
      @test sm.state == :s
      @test sm.rng isa Xoshiro

end

@testset "Mix" begin
      M = mix((x,y) -> (x+y, y), 0:20000, 0:100)
      F = from(M, (0,0))
      @show x, s = iterate(F)
      @show x, s = iterate(F, s)
      @show x, s = iterate(F, s)
      @test _lastiterate(M, (0,0)) == (100*101÷2 + 100, 100)

      m = collectfrom(M, (0,0))
      @test m[end]  == (100*101÷2 + 100, 100)
      @test eltype(m) == Tuple{Int,Int}


end

@testset "random" begin
      @test all([Randn(0.0)] .== collectfrom(WhiteNoise(), Randn(0.0), 9))

      @test collectfrom(Sampled(WhiteNoise()), (0 => 0.1), 10) isa Array{Pair{Int64,Float64},1}

      @test Base.IteratorEltype(from(WhiteNoise(), Sample(0 => 0.0))) == Base.EltypeUnknown()

      @test Base.IteratorEltype(from(WhiteNoise(), Start(0 => DynamicIterators.Randn(0.0)))) == Base.HasEltype()
      @test eltype(from(WhiteNoise(), Start(0 => 0.0))) == typeof(0 => 0.0)

      @show collectfrom(WhiteNoise(), Sample(Start(0 => 0.0)), 10)
      @test collectfrom(WhiteNoise(), Sample(Start(0 => 0.0)), 10) isa Array{Pair{Int64,Float64},1}

      @test eltype(from(Sampled(WhiteNoise()), (0 => 0.1))) == Pair{Int64,Float64}


      @test eltype(Randn(10)) == Int
      @test eltype(Randn{Int}) == Int

      @test collectfrom(InhomogeneousPoisson(x -> sin(x) + 1, 2.0), (0.0=>0), 10) isa  Array{Pair{Float64,Int64},1}
end

collatz(n) = n % 2 == 0 ? n÷2 : 3n + 1

function bare_collatz(k, n)
      for i in 1:n-1
            k = collatz(k)
      end
      k
end


@testset "control" begin
      F = from(Controlled(1:2:20, Evolve(collatz)), 1=>14)
      ϕ = iterate(F)
      @test (1 => 14, (1, Input(1 => 14))) == ϕ
      ϕ = iterate(F, ϕ[2])
      @test (3 => 22, (3, Input(3 => 22))) == ϕ
      @test collectfrom(F, 1=>14) isa Array{Pair{Int64,Int64},1}

      F = from(Controlled(3:2:20, Evolve(collatz)), 1=>14)
      ϕ = iterate(F)
      @test (3 => 22, (3, Input(3 => 22))) == ϕ
      @test collectfrom(F, 1=>14) isa Array{Pair{Int64,Int64},1}

end
struct Squares <: DynamicIterator
end
dyniterate(S::Squares, (state,)::Resume) = (state*state, Resume(state+1))
dyniterate(S::Squares, ::Nothing) = (1, Resume(2))

struct LawCounter <: DynamicIterator
end
dyniterate(::LawCounter, state::Integer) = state + 1, state + 1
dyniterate(::LawCounter, (state,)::Resume) = state + 1, Resume(state + 1)
dyniterate(::LawCounter, (value, state)::Override) = value, state

const LAW_COUNTER = LawCounter()

@check max_examples=100 function semantic_law_resume_matches_plain_state(state=Data.Integers(-100, 100))
      wrapped_value, wrapped_next = drive(LAW_COUNTER, resume(state))
      plain_value, plain_next = drive(LAW_COUNTER, state)

      @test wrapped_value == plain_value
      @test payload(wrapped_next) == plain_next
end

@check max_examples=100 function semantic_law_advance_matches_repeated_resume(
      state=Data.Integers(-100, 100),
      n=Data.Integers(0, 20),
)
      P = Evolve(x -> x + 1)
      stepped_value, stepped_state = drive(P, advance(state, n))

      repeated = state
      for _ in 1:n
            repeated = evolve(P, repeated)
      end

      @test stepped_value == repeated
      @test stepped_state == repeated
end

@check max_examples=100 function semantic_law_advance_to_is_monotone(
      earlier=Data.Integers(1, 50),
      gap=Data.Integers(0, 50),
)
      later = earlier + gap
      timed = TimeLift(1:200)
      early_value, _ = drive(timed, advance_to(0 => nothing, earlier))
      late_value, _ = drive(timed, advance_to(0 => nothing, later))

      @test first(early_value) <= first(late_value)
      @test last(early_value) <= last(late_value)
end

@check max_examples=100 function semantic_law_weighted_roundtrips(
      value=Data.Integers(-100, 100),
      raw_logweight=Data.Integers(-1000, 1000),
)
      logw = raw_logweight / 10
      w = weighted(value, logw)

      @test valueof(w) == value
      @test payload(w) == value
      @test logweight(w) == logw
      @test logweight(nothing, w) == logw
end

@check max_examples=100 function semantic_law_particle_weights_normalize(
      a=Data.Integers(-100, 100),
      b=Data.Integers(-100, 100),
      c=Data.Integers(-100, 100),
)
      cloud = ParticleCloud([:a, :b, :c], [a, b, c] ./ 10)
      w = normalized_weights(cloud)

      @test sum(w) ≈ 1
      @test all(>=(0), w)
      @test 1 <= ess(cloud) <= length(cloud)
end

@check max_examples=100 function semantic_law_rng_ownership_roundtrips(seed=Data.Integers(1, 10_000))
      r = Xoshiro(seed)
      sampled = Sampled(WhiteNoise(), r)

      @test getrng(sampled) === r
      @test getrng(withrng(sampled, Xoshiro(seed + 1))) isa Xoshiro
end

@check max_examples=100 function semantic_law_override_only_replaces_visible_value(
      visible=Data.Integers(-100, 100),
      state=Data.Integers(-100, 100),
)
      value, next_state = drive(LAW_COUNTER, override(visible, state))

      @test value == visible
      @test next_state == state
      @test drive(LAW_COUNTER, next_state) == drive(LAW_COUNTER, state)
end

@testset "TimeLift" begin


      U = TimeLift(Squares())

      @test collect(from(bind(4:2:8, U), AdvanceKeys(Resume(1))))== [ 4 => 1
                                                                       6 => 9
                                                                       8 => 25]
      @test trace(U, nothing, u -> u[1] > 3) == Trajectory{Vector{Int64}, Vector{Int64}}([1, 2, 3, 4], [1, 4, 9, 16])
                                                            
end

@testset "Synchronize" begin
      P = InhomogeneousPoisson(x -> sin(x) + 1, 2.0)

      PP = synchronize(P, P)
      u = DynamicIterators.state(0.0 => (0,0), PP)
      @show u
      @show collectfrom(PP, u, 10)

end

@inferred _lastiterate(Evolve(collatz), 1=>6171, endtime(10000) )
@inferred lastiterate(Evolve(collatz), 1=>6171, endtime(10000) )
#using BenchmarkTools

let E = Evolve(collatz), st = endtime(10000)

      @test _lastiterate(E, 1=>6171, st )[2] == lastiterate(E, 1=>6171, st )[2] == bare_collatz(6171, 10000)
      @test @allocated(_lastiterate(E, 1=>6171, st ) ) == 0
      @test @allocated(lastiterate(E, 1=>6171, st ) ) == 0

      @time lastiterate(E, 1=>6171, st)
      @time _lastiterate(E, 1=>6171, st)
      @time bare_collatz(6171, 10000)
end

print("Done")
