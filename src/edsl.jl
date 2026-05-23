"""
    drive(iter, command[, input])

User-facing alias for `dyniterate`. This reads naturally in command-oriented
statistical algorithms.
"""
drive(iter, command, input...) = dyniterate(iter, command, input...)

"""
    start([value])

Create a `Start` command.
"""
start(value=nothing) = Start(value)

"""
    resume(state)

Create a `Resume` command.
"""
resume(state) = Resume(state)

"""
    override(value, state)

Create an `Override` command.
"""
override(value, state) = Override(value, state)

"""
    advance(state[, n])

Create a `Step` command.
"""
advance(state, n::Integer=1) = Step(state, Int(n))

"""
    advance_to(state, key)

Create an `AdvanceTo` command.
"""
advance_to(state, key) = AdvanceTo(state, key)

"""
    input(state)

Create an `Input` command. Pass the exogenous input as the third argument to
`drive` or `dyniterate`.
"""
input(state) = Input(state)

"""
    observe(state)

Create an `Observe` command. Pass the observation, often `observed(y)`, as the
third argument to `drive` or `dyniterate`.
"""
observe(state) = Observe(state)

"""
    draw(state[, rng])

Create a `Sample` command.
"""
draw(state, rng=Random.GLOBAL_RNG) = Sample(state, rng)

"""
    Observed(value)

Wrapper marking a value as observed data in a statistical algorithm.
"""
struct Observed{T}
    value::T
end

"""
    observed(value)

Mark `value` as observed data.
"""
observed(value) = Observed(value)

"""
    Weighted(value, logweight)

Wrapper carrying a value together with its log weight.
"""
struct Weighted{V,W}
    value::V
    logweight::W
end

"""
    weighted(value, logweight)

Attach a log weight to `value`.
"""
weighted(value, logw) = Weighted(value, logw)

"""
    valueof(x)

Return the modeled value carried by `x`. Plain values return themselves;
`Observed` and `Weighted` wrappers return their wrapped value.
"""
valueof(x) = x
valueof(x::Observed) = x.value
valueof(x::Weighted) = x.value

payload(x::Observed) = x.value
payload(x::Weighted) = x.value

logweight(x::Weighted) = x.logweight
logweight(iter, x::Weighted) = x.logweight
