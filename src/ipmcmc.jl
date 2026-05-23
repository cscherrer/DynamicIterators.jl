"""
    smc(node, rng)

Run an unconditional SMC node and return a `ParticleCloud`. The cloud values
must be full candidate trajectories, its log weights must be final trajectory
weights, and `lognormalizer(cloud)` must be the node's marginal-likelihood
estimate.
"""
smc(node, rng) = throw(MethodError(smc, (node, rng)))

"""
    csmc(node, retained, rng)

Run a conditional SMC node conditioned on `retained`, returning a
`ParticleCloud`. The implementation must preserve the retained trajectory
according to the model's conditional SMC kernel.
"""
csmc(node, retained, rng) = throw(MethodError(csmc, (node, retained, rng)))

"""
    IPMCMC(nodes, nconditional; rng=Random.GLOBAL_RNG)

Interacting particle MCMC driver after Rainforth et al. (2016). `nodes` are
model-specific SMC/CSMC workers implementing `smc(node, rng)` and
`csmc(node, retained, rng)`. The driver orchestrates node execution,
conditional-node reassignment, and retained-trajectory selection; it does not
verify model-specific CSMC correctness.
"""
struct IPMCMC{N,R} <: DynamicIterator
    nodes::N
    nconditional::Int
    rng::R

    function IPMCMC(nodes::N, nconditional::Integer; rng=Random.GLOBAL_RNG) where {N}
        1 <= nconditional <= length(nodes) ||
            throw(ArgumentError("nconditional must be between 1 and length(nodes)"))
        new{N,typeof(rng)}(nodes, Int(nconditional), rng)
    end
end

getrng(P::IPMCMC) = P.rng
withrng(P::IPMCMC, rng) = IPMCMC(P.nodes, P.nconditional; rng)

"""
    IPMCMCState(conditional_nodes, retained[, iteration])

Runtime record for `IPMCMC`. `conditional_nodes[j]` stores the node index conditioned on
`retained[j]` at the next sweep.
"""
struct IPMCMCState{C,S}
    conditional_nodes::C
    retained::S
    iteration::Int
end
IPMCMCState(conditional_nodes, retained) = IPMCMCState(conditional_nodes, retained, 0)

"""
    IPMCMCResult(samples, conditional_nodes, particle_indices, node_outputs, lognormalizers)

Result of one iPMCMC sweep.
"""
struct IPMCMCResult{S,C,B,O,L}
    samples::S
    conditional_nodes::C
    particle_indices::B
    node_outputs::O
    lognormalizers::L
end

function dyniterate(P::IPMCMC, command::Start)
    retained = collect(command.value)
    length(retained) == P.nconditional ||
        throw(ArgumentError("Start value must contain nconditional retained trajectories"))
    state = IPMCMCState(collect(1:P.nconditional), retained)
    dyniterate(P, state)
end

"""
    conditional_node_logweights(lognormalizers, conditional_nodes, j)

Compute the unnormalized log probabilities for the `j`th conditional-node Gibbs
update. Nodes already used by the other conditional indices are assigned `-Inf`.
"""
function conditional_node_logweights(lognormalizers, conditional_nodes, j::Integer)
    blocked = Set(conditional_nodes[k] for k in eachindex(conditional_nodes) if k != j)
    [m in blocked ? -Inf : lognormalizers[m] for m in eachindex(lognormalizers)]
end

function _sample_logweights(rng::AbstractRNG, logw)
    m = -Inf
    for x in logw
        m = max(m, x)
    end
    isfinite(m) || throw(ArgumentError("cannot sample from all -Inf log weights"))

    total = 0.0
    for x in logw
        total += exp(x - m)
    end

    u = rand(rng) * total
    acc = zero(total)
    for i in eachindex(logw)
        acc += exp(logw[i] - m)
        u <= acc && return i
    end
    lastindex(logw)
end

function dyniterate(P::IPMCMC, state::IPMCMCState)
    nodes = P.nodes
    M = length(nodes)
    c = copy(state.conditional_nodes)
    length(c) == P.nconditional ||
        throw(ArgumentError("state has the wrong number of conditional nodes"))
    length(unique(c)) == length(c) ||
        throw(ArgumentError("conditional node indices must be unique"))

    node_outputs = Vector{Any}(undef, M)
    conditional_lookup = Dict(c[j] => j for j in eachindex(c))

    for m in eachindex(nodes)
        j = get(conditional_lookup, m, nothing)
        node_outputs[m] = j === nothing ? smc(nodes[m], P.rng) : csmc(nodes[m], state.retained[j], P.rng)
        node_outputs[m] isa ParticleCloud ||
            throw(ArgumentError("SMC and CSMC nodes must return ParticleCloud values"))
    end

    logz = map(lognormalizer, node_outputs)
    samples = Vector{Any}(undef, P.nconditional)
    particle_indices = Vector{Int}(undef, P.nconditional)

    for j in 1:P.nconditional
        c[j] = _sample_logweights(P.rng, conditional_node_logweights(logz, c, j))
        cloud = node_outputs[c[j]]
        particle_indices[j] = _sample_logweights(P.rng, logweights(cloud))
        samples[j] = particlevalues(cloud)[particle_indices[j]]
    end

    result = IPMCMCResult(samples, c, particle_indices, node_outputs, logz)
    next_state = IPMCMCState(c, samples, state.iteration + 1)
    result, next_state
end
