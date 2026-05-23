module InteractingPMCMCExample

using DynamicIterators
using Random

struct ToyNode
    id::Int
end

function DynamicIterators.smc(node::ToyNode, rng)
    values = [(node.id, :left), (node.id, :right)]
    logw = log.([0.25, 0.75])
    ParticleCloud(values, logw; logevidence=log(node.id + 1))
end

function DynamicIterators.csmc(node::ToyNode, retained, rng)
    values = [retained, (node.id, :fresh)]
    logw = log.([0.6, 0.4])
    ParticleCloud(values, logw; logevidence=log(node.id + 2))
end

nodes = [ToyNode(i) for i in 1:4]
sampler = IPMCMC(nodes, 2; rng=Xoshiro(7))

result, state = drive(sampler, start([(:init, 1), (:init, 2)]))

@assert length(result.samples) == 2
@assert length(unique(result.conditional_nodes)) == 2
@assert all(1 .<= result.conditional_nodes .<= 4)
@assert all(1 .<= result.particle_indices .<= 2)
@assert state.retained == result.samples
@assert state.iteration == 1

end
