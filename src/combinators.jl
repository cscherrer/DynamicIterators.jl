

struct Bind{T,S} <: DynamicIterator
    Y::S
    P::T
end
"""
    bind(Y, P::DynamicIterator)

Drive dynamic iterator `P` with successive values from iterator `Y`, passed as
the third argument to `dyniterate`.
"""
bind(Y,P::DynamicIterator) = Bind(Y,P)

function dyniterate(M::Bind, start::Start)
    v, q = @returnnothing dyniterate(M.Y, nothing)
    u, p = @returnnothing dyniterate(M.P, start, v)
    u, (q, p)
end
function dyniterate(M::Bind, ::Nothing)
    v, q = @returnnothing dyniterate(M.Y, nothing)
    u, p = @returnnothing dyniterate(M.P, nothing, v)
    u, (q, p)
end
function dyniterate(M::Bind, (q, p)::Tuple)
    v, q = @returnnothing iterate(M.Y, q)
    u, p = @returnnothing dyniterate(M.P, p, v)
    u, (q, p)
end


struct BindAfter{T,S} <: DynamicIterator
    Y::S
    P::T
end
"""
    bindafter(Y, P::DynamicIterator)

Drive `P` with the previous value from `Y`, advancing `Y` after each dynamic
step.
"""
bindafter(Y,P::DynamicIterator) = BindAfter(Y,P)

function dyniterate(M::BindAfter, start::Start)
    v, q = @returnnothing dyniterate(M.Y, nothing)
    u, p = @returnnothing dyniterate(M.P, start)
    u, (v, q, p)
end
function dyniterate(M::BindAfter, ::Nothing)
    v, q = @returnnothing dyniterate(M.Y, nothing)
    u, p = @returnnothing dyniterate(M.P, nothing)
    u, (q, p)
end
function dyniterate(M::BindAfter, (v, q, p)::Tuple)
    w, q = @returnnothing iterate(M.Y, q)
    u, p = @returnnothing dyniterate(M.P, p, v)
    u, (w, q, p)
end


"""

    mix(f, P, Q)

Mix two dynamic iterators by applying the mixing function `f`
to their states:

    x, y = f(x, y)

## Example
```
collectfrom(Mix((x,y) -> (x+y, y), 1:0, 1:100), (1,1)))
# last value 100*101/2 + 100
```
"""
struct Mix{F,T,S} <: DynamicIterator
    f::F
    P::T
    Q::S
end


dyniterate(M::Mix{<:Any, <:GEvolution, <:GEvolution}, u) = dub(evolve(M, u))
dyniterate(M::Mix{<:Any, <:GEvolution, <:GEvolution}, u::Override) = dub(evolve(M, u.value))
dyniterate(M::Mix{<:Any, <:GEvolution, <:GEvolution}, u::Start) = dub(evolve(M, u.value))
evolve(M::Mix{<:Any, <:GEvolution, <:GEvolution}, (i, pq)::Pair) = i+1 => evolve(M, pq)

function evolve(M::Mix{<:Any, <:GEvolution, <:GEvolution}, (p, q)::Tuple)
    p = evolve(M.P, p)
    p === nothing && return nothing
    q = evolve(M.Q, q)
    q === nothing && return nothing
    M.f(p, q)
end

function dyniterate(M::Mix, (value,)::Start)
    x, y = value
    ϕ = dyniterate(M.P, Start(x))
    ϕ === nothing && return nothing
    x, p = ϕ
    ψ = dyniterate(M.Q, Start(y))
    ψ === nothing && return nothing
    y, q = ψ
    x, y = M.f(x, y)
    (x, y), (p, q)
end
function dyniterate(M::Mix, command::Override)
    value = command.value
    u = command.state
    p, q = u
    x, y = value
    ϕ = dyniterate(M.P, Override(x, p))
    ϕ === nothing && return nothing
    x, p = ϕ
    ψ = dyniterate(M.Q, Override(y, q))
    ψ === nothing && return nothing
    y, q = ψ
    x, y = M.f(x, y)
    (x, y), (p, q)
end


mix(f, P, Q) = Mix(f, P, Q)


"""

    mixture(I, Ps)

    evolve(M::Mixture, (i, x))
Choose evolution in `Ps[i]` for `x` using iterate `i` of `I`.
"""
struct Mixture{S,T} <: Evolution
    I::S
    Ps::T
end


evolve(M::Mixture, (i, ix)::Pair) = i+1 => evolve(M, ix)

function evolve(M::Mixture, (i, x)::Tuple)
    i = evolve(M.I, i)
    x = evolve(M.Ps[i], x)
    (i, x)
end

mixture(I, args) = Mixture(I, args)





struct Synchronize{T} <: Evolution
    Ps::T
end

"""
    synchronize(Ps...)

Combine keyed evolutions and emit values at the earliest next key among them.
Each component advances only when its pending key is emitted.
Pending values with the same key are emitted simultaneously.
"""
synchronize(args...) = Synchronize(args)



state((t, xs), M::Synchronize) = (t => xs, Tuple(evolve.(M.Ps, Pair.(t, xs))))

_synchronized_value(t, x, u) = !isnothing(u) && u[1] == t ? u[2] : x
_synchronized_next(P, t, u) = !isnothing(u) && u[1] == t ? evolve(P, u) : u

function evolve(M::Synchronize, ((t, x), next)::T) where {T}
    all(u === nothing for u in next) && return nothing
    tᵒ = minimum(first.(Iterators.filter(u -> !isnothing(u), next)))
    xᵒ = ntuple(i -> _synchronized_value(tᵒ, x[i], next[i]), Val(length(x)))
    nextᵒ = ntuple(i -> _synchronized_next(M.Ps[i], tᵒ, next[i]), Val(length(next)))
    tᵒ => xᵒ, nextᵒ
end
