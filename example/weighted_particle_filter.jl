module WeightedParticleFilterExample

using DynamicIterators
using Random
import DynamicIterators: dyniterate, getrng, withrng

struct RandomWalkParticleFilter{R} <: DynamicIterator
    rng::R
    drift::Float64
    process_noise::Float64
    observation_noise::Float64
end

getrng(model::RandomWalkParticleFilter) = model.rng
withrng(model::RandomWalkParticleFilter, rng) =
    RandomWalkParticleFilter(rng, model.drift, model.process_noise, model.observation_noise)

function dyniterate(model::RandomWalkParticleFilter, command::Start)
    xs = Float64.(command.value)
    cloud = ParticleCloud(xs, zeros(length(xs)))
    cloud, cloud
end

function dyniterate(model::RandomWalkParticleFilter, command::Observe, y::Observed)
    previous = command.state
    old_xs = particlevalues(previous)
    xs = similar(old_xs, Float64)
    logw = Vector{Float64}(undef, length(old_xs))

    for i in eachindex(old_xs)
        x = old_xs[i] + model.drift + model.process_noise * randn(model.rng)
        residual = (valueof(y) - x) / model.observation_noise
        xs[i] = x
        logw[i] = -0.5 * residual^2
    end

    cloud = ParticleCloud(xs, logw; logevidence=logevidence(previous))
    cloud, cloud
end

model = RandomWalkParticleFilter(Xoshiro(11), 0.2, 0.1, 0.5)

cloud, state = drive(model, start(fill(0.0, 32)))
cloud, state = drive(model, observe(state), observed(0.4))
resampled, state = drive(model, resample(state, Xoshiro(12)))

@assert getrng(model) isa Xoshiro
@assert getrng(withrng(model, Xoshiro(12))) isa Xoshiro
@assert cloud isa ParticleCloud
@assert length(particlevalues(cloud)) == 32
@assert sum(normalized_weights(cloud)) ≈ 1.0
@assert 1 <= ess(cloud) <= 32
@assert all(iszero, logweights(resampled))
@assert length(resampled.ancestors) == 32
@assert logevidence(resampled) <= 0

end
