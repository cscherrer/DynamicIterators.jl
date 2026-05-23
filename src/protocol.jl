"""
    DynamicIterator

Iterator-like objects that can be driven by explicit commands through
`dyniterate`.
"""
abstract type DynamicIterator
end

"""
    Command

Abstract supertype for values that drive `dyniterate` transitions.
"""
abstract type Command
end

macro returnnothing(exp)
    quote let ϕ = $(esc(exp)); if ϕ === nothing; return nothing; end; ϕ end end
end

function evolve
end

function dyniterate
end

"""
    getrng(iter)

Return the random number generator owned by `iter`, or `nothing` when `iter`
does not own one.
"""
getrng(iter) = nothing

"""
    withrng(iter, rng)

Return a copy of `iter` that uses `rng`.
"""
withrng(iter, rng) = throw(MethodError(withrng, (iter, rng)))

"""
    logdensity(model, x)

Optional stochastic hook for the log density or log mass assigned to `x` by
`model`.
"""
function logdensity
end

"""
    logweight(iter, x)

Optional stochastic hook for algorithms that emit weighted states or particles.
"""
function logweight
end

"""
    transition_logdensity(iter, from, to)

Optional stochastic hook for the log density or log mass of a transition from
`from` to `to`.
"""
function transition_logdensity
end

"""
    finish(iter, state)

Lifecycle hook called by higher-level drivers when they are done with `iter`.
The default is a no-op.
"""
finish(iter, state) = nothing

dub(x) = x === nothing ? nothing : (x, x)
dedub(x) = x === nothing ? nothing : x[1]
dubwith(x, c) = x === nothing ? nothing : (x, c(x))

# Keyword functions should not shadow non-keyword functions when keywords are
# absent.
iteratefallback(iter, state) = iterate(iter, state)
iteratefallback(iter, ::Nothing) = iterate(iter)
iteratefallback(iter::DynamicIterator, state) =
    throw(ArgumentError("Trying to use `iteration` fallback for DynamicIterator"))
iteratefallback(iter::DynamicIterator, ::Nothing) =
    throw(ArgumentError("Trying to use `iteration` fallback for DynamicIterator"))

dyniterate(iter, state) = iteratefallback(iter, state)

iterate(iter::DynamicIterator) = dyniterate(iter, nothing)
iterate(iter::DynamicIterator, state) = dyniterate(iter, state)
