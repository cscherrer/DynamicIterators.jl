"""
    Command1 <: Command

Internal helper for commands with one payload field.
"""
abstract type Command1 <: Command
end

"""
    Command2 <: Command

Internal helper for commands with two payload fields.
"""
abstract type Command2 <: Command
end

"""
    payload(command)

Return the payload carried by a command. One-field commands return their single
payload; two-field commands return a tuple of both fields.
"""
payload(command::Command1) = getfield(command, 1)
payload(command::Command2) = (getfield(command, 1), getfield(command, 2))

"""
    Start(value) <: Command

Transient command to start iterating from the state corresponding to `value`.
"""
struct Start{T} <: Command1
    value::T
end

"""
    Input(state) <: Command

Persistent command for driving an iterator with an exogenous input supplied as
the third argument to `dyniterate` or `drive`.
"""
struct Input{T} <: Command1
    state::T
end

"""
    Observe(state) <: Command

Persistent command for driving an iterator with an observation supplied as the
third argument to `dyniterate` or `drive`.
"""
struct Observe{T} <: Command1
    state::T
end

const InputOrObserve{T} = Union{Input{T},Observe{T}}
const AnyInputOrObserve = Union{Input,Observe}
commandwrapper(::Input) = Input
commandwrapper(::Observe) = Observe

"""
    BindOnce(command, input)

Drive an iterator once with `command` and a third-argument `input`, then return
the unwrapped next command as state.
"""
struct BindOnce{S,T} <: Command1
    command::S
    input::T
end
function dyniterate(iter, (command, input)::BindOnce)
    value, command = @returnnothing dyniterate(iter, command, input)
    value, command[]
end

"""
    Resume(state) <: Command

Persistent command to resume iteration from `state`.
"""
struct Resume{T} <: Command1
    state::T
end

"""
    Override(value, state) <: Command

Transient command to continue from `state` after overriding the visible iterate
with `value`.
"""
struct Override{T,S} <: Command2
    value::T
    state::S
end

"""
    Step(state, n) <: Command

Command to advance from `state` by `n` steps.
"""
struct Step{T} <: Command2
    state::T
    n::Int
end

"""
    Sample(state[, rng]) <: Command

Persistent command to sample random iterates using `rng`.
"""
struct Sample{T,RNG} <: Command2
    state::T
    rng::RNG
end

"""
    AssignKey(state, key) <: Command

Internal keyed command that emits the next value at a newly assigned key.
"""
struct AssignKey{S,T} <: Command2
    state::S
    key::T
end

"""
    AdvanceTo(state, key) <: Command

Command to advance a keyed iterator from `state` to `key`.
"""
struct AdvanceTo{S,T} <: Command2
    state::S
    key::T
end

"""
    AdvanceKeys(state) <: Command

Persistent command to repeatedly advance a keyed iterator to keys supplied as
the third argument to `dyniterate`.
"""
struct AdvanceKeys{S} <: Command1
    state::S
end
AdvanceKeys() = AdvanceKeys(nothing)
