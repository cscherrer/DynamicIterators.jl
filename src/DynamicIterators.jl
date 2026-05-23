module DynamicIterators
using Trajectories

export collectfrom, DynamicIterator, dyniterate,
    drive, payload, getrng, withrng, logdensity, logweight, transition_logdensity, finish,
    valueof,
    ParticleCloud, WeightedParticles, particlevalues, logweights, normalized_weights,
    ess, logevidence, lognormalizer, Resample, resample, resample_particles,
    ParticleArena, acquire_vector!, release_vector!, acquire_cloud!, release_cloud!,
    resample_particles!,
    ResamplingWorkspace, resample_indices!,
    ResamplingScheme, MultinomialResampling, SystematicResampling, StratifiedResampling

export Evolution, evolve, timelift_evolve, from # evolution
export attach, Bind, bind, bindafter, Evolve, TimeLift, mix, synchronize, mixture # combinators

export trace, endtime, lastiterate # trajectories

export control, timed # control

# random
export WhiteNoise, Randn, InhomogeneousPoisson,
    MetropolisHastings #,Sampled

export IPMCMC, IPMCMCState, IPMCMCResult, smc, csmc, conditional_node_logweights

using Random, Base.Iterators
using Base: SizeUnknown, HasEltype
import Base: iterate, IteratorSize, @propagate_inbounds, IsInfinite, eltype, IteratorEltype,
    rand, EltypeUnknown, HasEltype, bind


# keyword arguments:
# jump, key, t

include("protocol.jl")

include("messages.jl")


Sample(x) = Sample(x, Random.GLOBAL_RNG)

Base.getindex(command::Command1) = getfield(command, 1)

iterate(command::Command2) = getfield(command, 1), 1
iterate(command::Command2, Any) = getfield(command, 2), nothing
iterate(command::Command2, ::Nothing) = nothing

iterate(command::Command1) = getfield(command, 1), nothing
iterate(command::Command1, Any) = nothing

export Command, Start, Input, Observe, BindOnce,
    Resume, Override, Step, Sample, AdvanceTo, AdvanceKeys

export start, resume, override, advance, advance_to, input, observe, draw,
    Observed, observed, Weighted, weighted


include("edsl.jl")

include("particles.jl")

include("ipmcmc.jl")

include("traits.jl")

include("evolution.jl")
include("time.jl")
include("combinators.jl")
include("trajectories.jl")
include("random.jl")
include("control.jl")
# Examples

end
