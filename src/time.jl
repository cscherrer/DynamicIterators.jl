
struct TimeLift{T} <: DynamicIterator
    iter::T
end

dyniterate(iter::TimeLift, ::Nothing) = dyniterate(iter, 0=>nothing) 

function dyniterate(TL::TimeLift, (i, state)::Pair)
    x, state = @returnnothing dyniterate(TL.iter, state)
    i + 1 => x, (i + 1 => state)
end


function dyniterate(TL::TimeLift, command::AdvanceTo)
    state = command.state
    j = command.key
    x, state = @returnnothing dyniterate(TL.iter, state)
    j => x, (j => state)
end
function dyniterate(TL::TimeLift, command::AdvanceTo{<:Pair})
    i, state = command.state
    j = command.key
    x, state = @returnnothing dyniterate(TL.iter, Step(state, j-i))
    j => x, (j => state)
end
function dyniterate(TL::TimeLift, command::AdvanceKeys, key)
    u, state = @returnnothing dyniterate(TL, AdvanceTo(command.state, key))
    u, AdvanceKeys(state)
end
function dyniterate(TL::TimeLift, command::Start{<:AdvanceKeys}, key)
    ϕ = dyniterate(TL, AdvanceTo(command.value[], key))
    u, state = @returnnothing ϕ
    u, AdvanceKeys(state)
end

function dyniterate(TL::TimeLift, command::AssignKey{<:Pair})
    i, state = command.state
    j = command.key
    x, state = @returnnothing dyniterate(TL.iter, state)
    j => x, (j => state)
end


"""
    dyniterate(iter, state, step::Step)

Advance the iterator `steps` times, and for negative
numbers, if implemented, rewind the iterator `-steps`
times.
"""
function dyniterate(iter, steps::Step)
    state = steps.state
    n = steps.n
    @assert n ≥ 1
    local x
    for k in 1:n
        x, state = @returnnothing dyniterate(iter, state)
    end
    x, state
end
function dyniterate(iter, steps::Step{Nothing})
    n = steps.n
    @assert n ≥ 1
    ϕ = @returnnothing dyniterate(iter)
    n == 1 && return ϕ
    dyniterate(iter, Step(ϕ[2], n-1))
end
function dyniterate(iter::GEvolution, steps::Step{Nothing})
    n = steps.n
    @assert n ≥ 1
    ϕ = @returnnothing dyniterate(iter, nothing)
    n == 1 && return ϕ
    dyniterate(iter, Step(ϕ[2], n-1))
end
function dyniterate(iter::GEvolution, steps::Step)
    x = steps.state
    n = steps.n
    @assert n ≥ 0
    for k in 1:n
        x = @returnnothing evolve(iter, x)
    end
    dub(x)
end

Base.IteratorSize(tl::TimeLift) = Base.IteratorSize(tl.iter)
