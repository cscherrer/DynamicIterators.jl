module NonlinearGrowthIPMCMCExample

using DynamicIterators
using Random

struct NonlinearGrowthModel{Y,S}
    observations::Y
    process_noise::Float64
    observation_noise::Float64
    initial_noise::Float64
    nparticles::Int
    resampling::S
end

struct NonlinearGrowthNode{M}
    model::M
    id::Int
end

"""
Lazy trajectory view for one final particle. The SMC kernels keep dense
`states` and `ancestors` arrays while filtering, then expose each retained
trajectory as an `AbstractVector` without copying every particle path.
"""
struct ParticlePath{S,A} <: AbstractVector{Float64}
    states::S
    ancestors::A
    index::Int
end

const LOG2PI = log(2π)

transition_mean(x, t) = 0.5x + 25x / (1 + x^2) + 8cos(1.2t)
observation_mean(x) = x^2 / 20

function lognormal_density(x, μ, σ)
    z = (x - μ) / σ
    -0.5 * (LOG2PI + 2log(σ) + z^2)
end

function simulate(model::NonlinearGrowthModel, rng::AbstractRNG, nsteps::Integer)
    states = Vector{Float64}(undef, nsteps)
    observations = Vector{Float64}(undef, nsteps)

    states[1] = model.initial_noise * randn(rng)
    observations[1] = observation_mean(states[1]) + model.observation_noise * randn(rng)

    for t in 2:nsteps
        states[t] = transition_mean(states[t - 1], t) + model.process_noise * randn(rng)
        observations[t] = observation_mean(states[t]) + model.observation_noise * randn(rng)
    end

    states, observations
end

function logsumexp(xs)
    m = maximum(xs)
    m + log(sum(x -> exp(x - m), xs))
end

meanvalue(xs) = sum(xs) / length(xs)
lognormalizer_increment(logw) = logsumexp(logw) - log(length(logw))

Base.IndexStyle(::Type{<:ParticlePath}) = IndexLinear()
Base.size(path::ParticlePath) = (size(path.states, 1),)

function Base.getindex(path::ParticlePath, t::Int)
    @boundscheck checkbounds(path, t)
    ancestor = path.index
    for s in length(path):-1:(t + 1)
        ancestor = path.ancestors[s, ancestor]
    end
    path.states[t, ancestor]
end

function Base.:(==)(path::ParticlePath, other::AbstractVector)
    length(path) == length(other) && all(path[i] == other[i] for i in eachindex(path))
end
function Base.:(==)(left::ParticlePath, right::ParticlePath)
    length(left) == length(right) && all(left[i] == right[i] for i in eachindex(left))
end
Base.:(==)(other::AbstractVector, path::ParticlePath) = path == other

function particle_paths(states::AbstractMatrix, ancestors::AbstractMatrix{<:Integer})
    [ParticlePath(states, ancestors, i) for i in 1:size(states, 2)]
end

"""
    particle_filter(model, rng[, retained])

Run bootstrap SMC, or conditional SMC when `retained` is supplied. Full paths
are represented lazily from the state and ancestry arrays.
"""
function particle_filter(model::NonlinearGrowthModel, rng, retained=nothing)
    n = model.nparticles
    nsteps = length(model.observations)
    states = Matrix{Float64}(undef, nsteps, n)
    ancestors = Matrix{Int}(undef, nsteps, n)
    logw = Vector{Float64}(undef, n)
    index_cloud = ParticleCloud(Base.OneTo(n), logw)
    workspace = ResamplingWorkspace(n)

    if retained === nothing
        first_particle = 1
    else
        length(retained) == nsteps ||
            throw(ArgumentError("retained trajectory has the wrong length"))
        states[1, 1] = retained[1]
        logw[1] = lognormal_density(
            first(model.observations),
            observation_mean(retained[1]),
            model.observation_noise,
        )
        first_particle = 2
    end

    for i in first_particle:n
        x = model.initial_noise * randn(rng)
        states[1, i] = x
        logw[i] = lognormal_density(first(model.observations), observation_mean(x), model.observation_noise)
    end
    for i in 1:n
        ancestors[1, i] = i
    end

    logevidence = 0.0
    for t in 2:nsteps
        parent_indices = resample_indices!(workspace, index_cloud, rng, model.resampling)
        logevidence += lognormalizer_increment(logw)

        if retained === nothing
            first_particle = 1
        else
            parent_indices[1] = 1
            ancestors[t, 1] = 1
            states[t, 1] = retained[t]
            logw[1] = lognormal_density(
                model.observations[t],
                observation_mean(retained[t]),
                model.observation_noise,
            )
            first_particle = 2
        end

        for i in first_particle:n
            parent = parent_indices[i]
            ancestors[t, i] = parent
            x = transition_mean(states[t - 1, parent], t) + model.process_noise * randn(rng)
            states[t, i] = x
            logw[i] = lognormal_density(
                model.observations[t],
                observation_mean(x),
                model.observation_noise,
            )
        end
    end

    paths = particle_paths(states, ancestors)
    ParticleCloud(paths, logw; logevidence)
end

function DynamicIterators.smc(node::NonlinearGrowthNode, rng)
    particle_filter(node.model, rng)
end

function DynamicIterators.csmc(node::NonlinearGrowthNode, retained, rng)
    cloud = particle_filter(node.model, rng, retained)
    @assert particlevalues(cloud)[1] == retained
    cloud
end

function run_example()
    template = NonlinearGrowthModel(Float64[], 1.0, 1.0, 5.0, 48, StratifiedResampling())
    truth, observations = simulate(template, Xoshiro(10), 24)
    model = NonlinearGrowthModel(observations, 1.0, 1.0, 5.0, 48, StratifiedResampling())

    nodes = [NonlinearGrowthNode(model, i) for i in 1:6]
    initial = [fill(0.0, length(observations)), fill(1.0, length(observations))]
    sampler = IPMCMC(nodes, 2; rng=Xoshiro(20))

    state = IPMCMCState([1, 2], initial)
    result = nothing
    for _ in 1:12
        result, state = drive(sampler, state)
    end

    posterior_mean = [
        meanvalue(path[t] for path in result.samples)
        for t in eachindex(truth)
    ]
    rmse = sqrt(meanvalue(abs2.(posterior_mean .- truth)))

    @assert length(result.samples) == 2
    @assert all(path -> length(path) == length(observations), result.samples)
    @assert length(unique(result.conditional_nodes)) == 2
    @assert all(isfinite, result.lognormalizers)
    @assert all(i -> 1 <= i <= model.nparticles, result.particle_indices)
    @assert all(path -> all(isfinite, path), result.samples)
    @assert isfinite(rmse)
    @assert rmse < 25
    @assert state.retained == result.samples
    @assert state.iteration == 12

    (; truth, observations, result, state, posterior_mean, rmse)
end

demo = run_example()

end
