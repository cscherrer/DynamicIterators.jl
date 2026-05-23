module EdslCommandsExample

using DynamicIterators

P = Evolve(x -> x + 1)

value, state = drive(P, start(0))
@assert value == 1
@assert state == 1

value, state = drive(P, advance(0, 5))
@assert value == 5
@assert state == 5

timed = TimeLift(1:2:10)
@assert drive(timed, advance_to(nothing, 5)) == (5 => 1, 5 => 1)

y = observed(2.0)
particle = weighted(:particle, -0.25)
@assert valueof(y) == 2.0
@assert valueof(particle) == :particle
@assert logweight(particle) == -0.25

end
