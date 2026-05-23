"""
    ParticleCloud(values, logweights; ancestors=nothing, logevidence=0.0)

Array-backed weighted particle ensemble. `values` are particles or full
trajectories, depending on the algorithm. `logweights` are unnormalized weights
for the current correction step. `logevidence` accumulates normalization
increments from completed correction/resampling steps.
"""
mutable struct ParticleCloud{X,W,A,L}
    values::X
    logweights::W
    ancestors::A
    logevidence::L

    function ParticleCloud(values::X, logweights::W; ancestors=nothing, logevidence=0.0) where {X,W}
        length(values) == length(logweights) ||
            throw(ArgumentError("particle values and logweights must have the same length"))
        isempty(values) && throw(ArgumentError("ParticleCloud cannot be empty"))
        new{X,W,typeof(ancestors),typeof(logevidence)}(values, logweights, ancestors, logevidence)
    end
end

const WeightedParticles = ParticleCloud

Base.length(cloud::ParticleCloud) = length(cloud.values)
Base.eltype(::Type{ParticleCloud{X,W,A,L}}) where {X,W,A,L} = eltype(X)

particlevalues(cloud::ParticleCloud) = cloud.values
logweights(cloud::ParticleCloud) = cloud.logweights
logevidence(cloud::ParticleCloud) = cloud.logevidence
valueof(cloud::ParticleCloud) = particlevalues(cloud)
logweight(cloud::ParticleCloud) = logweights(cloud)

function _logsumexp(xs)
    m = maximum(xs)
    m + log(sum(x -> exp(x - m), xs))
end

"""
    normalized_weights(cloud)

Return normalized probability weights derived from a cloud's unnormalized log
weights.
"""
function normalized_weights(cloud::ParticleCloud)
    logz = _logsumexp(logweights(cloud))
    exp.(logweights(cloud) .- logz)
end

"""
    ess(cloud)

Effective sample size computed from normalized weights.
"""
function ess(cloud::ParticleCloud)
    w = normalized_weights(cloud)
    inv(sum(abs2, w))
end

"""
    lognormalizer(cloud)

Return the accumulated log normalizing constant estimate represented by a
particle cloud, including the current unnormalized log weights:

    logevidence(cloud) + logsumexp(logweights(cloud)) - log(length(cloud))
"""
lognormalizer(cloud::ParticleCloud) =
    logevidence(cloud) + _logsumexp(logweights(cloud)) - log(length(cloud))

"""
    ParticleArena()

Optional type- and length-keyed vector pool for particle algorithms. The core
allocation-free API is still explicit destination passing through
`resample_particles!(dest, source, workspace, rng, scheme)`; an arena is only a
convenience for acquiring and recycling those destination buffers.

Buffers acquired from an arena must be returned with `release_vector!` or
`release_cloud!` before they can be reused.
"""
mutable struct ParticleArena
    buffers::Dict{Tuple{Any,Int},Vector{Any}}
end
ParticleArena() = ParticleArena(Dict{Tuple{Any,Int},Vector{Any}}())

function _buffer_bucket!(arena::ParticleArena, ::Type{T}, n::Integer) where {T}
    get!(arena.buffers, (T, Int(n))) do
        Any[]
    end
end

"""
    acquire_vector!(arena, T, n)

Return a `Vector{T}` of length `n`, reusing a released buffer when available.
"""
function acquire_vector!(arena::ParticleArena, ::Type{T}, n::Integer) where {T}
    bucket = _buffer_bucket!(arena, T, n)
    isempty(bucket) ? Vector{T}(undef, n) : pop!(bucket)::Vector{T}
end

"""
    release_vector!(arena, buffer)

Return a vector to `arena` for later reuse. The caller must not use `buffer`
again until it is reacquired.
"""
function release_vector!(arena::ParticleArena, buffer::Vector{T}) where {T}
    push!(_buffer_bucket!(arena, T, length(buffer)), buffer)
    nothing
end

_release_if_vector!(arena::ParticleArena, buffer::Vector) = release_vector!(arena, buffer)
_release_if_vector!(arena::ParticleArena, buffer) = nothing

"""
    acquire_cloud!(arena, T, n; weight_type=Float64, ancestors=false, logevidence=0.0)

Acquire arena-backed buffers and wrap them in a `ParticleCloud`.
"""
function acquire_cloud!(
    arena::ParticleArena,
    ::Type{T},
    n::Integer;
    weight_type=Float64,
    ancestors::Bool=false,
    logevidence=0.0,
) where {T}
    values = acquire_vector!(arena, T, n)
    logw = acquire_vector!(arena, weight_type, n)
    ancestor_buffer = ancestors ? acquire_vector!(arena, Int, n) : nothing
    ParticleCloud(values, logw; ancestors=ancestor_buffer, logevidence)
end

"""
    release_cloud!(arena, cloud)

Return vector buffers owned by `cloud` to `arena`. The caller must not use the
released cloud or its arrays again until they are reacquired.
"""
function release_cloud!(arena::ParticleArena, cloud::ParticleCloud)
    _release_if_vector!(arena, particlevalues(cloud))
    _release_if_vector!(arena, logweights(cloud))
    _release_if_vector!(arena, cloud.ancestors)
    nothing
end

abstract type ResamplingScheme end

"""
    ResamplingWorkspace(n; weight_type=Float64)

Reusable buffers for particle resampling. `weights` holds normalized weights,
`cdf` holds their cumulative sum, and `ancestors` receives selected ancestor
indices.
"""
struct ResamplingWorkspace{W,C,A}
    weights::W
    cdf::C
    ancestors::A
end

ResamplingWorkspace(n::Integer; weight_type=Float64) =
    ResamplingWorkspace(
        Vector{weight_type}(undef, n),
        Vector{weight_type}(undef, n),
        Vector{Int}(undef, n),
    )

ResamplingWorkspace(cloud::ParticleCloud; weight_type=Float64) =
    ResamplingWorkspace(length(cloud); weight_type)

"""
    MultinomialResampling()

Sample each new particle independently from the normalized weights.
"""
struct MultinomialResampling <: ResamplingScheme
end

"""
    SystematicResampling()

Low-variance resampling using one random offset and evenly spaced positions.
"""
struct SystematicResampling <: ResamplingScheme
end

"""
    StratifiedResampling()

Low-variance resampling using one independent uniform draw in each stratum.
"""
struct StratifiedResampling <: ResamplingScheme
end

"""
    Resample(state, rng, scheme) <: Command

Command requesting resampling of a `ParticleCloud`.
"""
struct Resample{S,RNG,RS} <: Command
    state::S
    rng::RNG
    scheme::RS
end
payload(command::Resample) = (command.state, command.rng, command.scheme)

"""
    resample(state[, rng]; scheme=SystematicResampling())

Create a `Resample` command.
"""
resample(state, rng=Random.GLOBAL_RNG; scheme=SystematicResampling()) =
    Resample(state, rng, scheme)

function _check_workspace(workspace::ResamplingWorkspace, n::Integer)
    length(workspace.weights) == n ||
        throw(ArgumentError("workspace.weights must have length $n"))
    length(workspace.cdf) == n ||
        throw(ArgumentError("workspace.cdf must have length $n"))
    length(workspace.ancestors) == n ||
        throw(ArgumentError("workspace.ancestors must have length $n"))
    workspace
end

function _normalized_weights!(dest::AbstractVector, cloud::ParticleCloud)
    logz = _logsumexp(logweights(cloud))
    for i in eachindex(dest, logweights(cloud))
        dest[i] = exp(logweights(cloud)[i] - logz)
    end
    dest
end

function _resample_indices!(
    ancestors::AbstractVector{<:Integer},
    cdf::AbstractVector,
    weights::AbstractVector,
    rng::AbstractRNG,
    ::MultinomialResampling,
)
    cumsum!(cdf, weights)
    for i in eachindex(ancestors)
        ancestors[i] = searchsortedfirst(cdf, rand(rng))
    end
    ancestors
end

function _resample_indices!(
    ancestors::AbstractVector{<:Integer},
    cdf::AbstractVector,
    weights::AbstractVector,
    rng::AbstractRNG,
    ::SystematicResampling,
)
    cumsum!(cdf, weights)
    n = length(ancestors)
    offset = rand(rng) / n
    j = firstindex(cdf)
    for i in eachindex(ancestors)
        u = offset + (i - 1) / n
        while j < lastindex(cdf) && u > cdf[j]
            j += 1
        end
        ancestors[i] = j
    end
    ancestors
end

function _resample_indices!(
    ancestors::AbstractVector{<:Integer},
    cdf::AbstractVector,
    weights::AbstractVector,
    rng::AbstractRNG,
    ::StratifiedResampling,
)
    cumsum!(cdf, weights)
    n = length(ancestors)
    j = firstindex(cdf)
    for i in eachindex(ancestors)
        u = (i - 1 + rand(rng)) / n
        while j < lastindex(cdf) && u > cdf[j]
            j += 1
        end
        ancestors[i] = j
    end
    ancestors
end

"""
    resample_indices!(workspace, cloud, rng[, scheme])

Fill `workspace.ancestors` with ancestor indices sampled from `cloud`.
Reuses `workspace.weights` and `workspace.cdf`; systematic and stratified
schemes draw only scalar random values and do not allocate random vectors.
"""
function resample_indices!(
    workspace::ResamplingWorkspace,
    cloud::ParticleCloud,
    rng::AbstractRNG=Random.GLOBAL_RNG,
    scheme::ResamplingScheme=SystematicResampling(),
)
    n = length(cloud)
    _check_workspace(workspace, n)
    _normalized_weights!(workspace.weights, cloud)
    _resample_indices!(workspace.ancestors, workspace.cdf, workspace.weights, rng, scheme)
end

function _check_cloud_destination(dest::ParticleCloud, source::ParticleCloud)
    length(dest) == length(source) ||
        throw(ArgumentError("destination cloud must have length $(length(source))"))
    length(logweights(dest)) == length(source) ||
        throw(ArgumentError("destination logweights must have length $(length(source))"))
    if !(dest.ancestors === nothing) && length(dest.ancestors) != length(source)
        throw(ArgumentError("destination ancestors must have length $(length(source))"))
    end
    dest
end

"""
    resample_particles!(dest, source, workspace, rng[, scheme])

Resample `source` into preallocated `dest` using `workspace`. `dest.values`,
`dest.logweights`, and optionally `dest.ancestors` are reused. Returns a
`ParticleCloud` wrapper over the destination buffers with updated
`logevidence`. This is the primary allocation-free particle-resampling API for
hot filtering loops.
"""
function resample_particles!(
    dest::ParticleCloud,
    source::ParticleCloud,
    workspace::ResamplingWorkspace,
    rng::AbstractRNG=Random.GLOBAL_RNG,
    scheme::ResamplingScheme=SystematicResampling(),
)
    _check_cloud_destination(dest, source)
    ancestors = resample_indices!(workspace, source, rng, scheme)
    source_values = particlevalues(source)
    dest_values = particlevalues(dest)
    for i in eachindex(dest_values, ancestors)
        dest_values[i] = source_values[ancestors[i]]
    end
    fill!(logweights(dest), 0.0)
    ancestor_buffer = dest.ancestors
    if !(ancestor_buffer === nothing)
        copyto!(ancestor_buffer, ancestors)
    end
    logz = _logsumexp(logweights(source)) - log(length(source))
    dest.logevidence = logevidence(source) + logz
    dest
end

"""
    resample_particles!(arena, source, workspace, rng[, scheme])

Acquire destination buffers from `arena` and resample `source` into them. This
is an ownership convenience around the explicit-destination
`resample_particles!` method. Release the returned cloud with `release_cloud!`
when finished.
"""
function resample_particles!(
    arena::ParticleArena,
    source::ParticleCloud,
    workspace::ResamplingWorkspace,
    rng::AbstractRNG=Random.GLOBAL_RNG,
    scheme::ResamplingScheme=SystematicResampling(),
)
    dest = acquire_cloud!(arena, eltype(particlevalues(source)), length(source);
        weight_type=eltype(logweights(source)),
        ancestors=true,
        logevidence=logevidence(source),
    )
    resample_particles!(dest, source, workspace, rng, scheme)
end

"""
    resample_particles(cloud, rng[, scheme])

Allocating convenience wrapper for `resample_particles!`. Resample a
`ParticleCloud`, reset current log weights to zero, and add the current
normalization constant to `logevidence`.
"""
function resample_particles(
    cloud::ParticleCloud,
    rng::AbstractRNG=Random.GLOBAL_RNG,
    scheme::ResamplingScheme=SystematicResampling(),
)
    n = length(cloud)
    workspace = ResamplingWorkspace(n)
    ancestors = resample_indices!(workspace, cloud, rng, scheme)
    values = particlevalues(cloud)[ancestors]
    logw = fill(0.0, n)
    logz = _logsumexp(logweights(cloud)) - log(n)
    ParticleCloud(values, logw; ancestors=ancestors, logevidence=logevidence(cloud) + logz)
end

function dyniterate(iter, command::Resample)
    cloud = resample_particles(command.state, command.rng, command.scheme)
    cloud, cloud
end
