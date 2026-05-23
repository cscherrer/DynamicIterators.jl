module OnlineMeanExample

using DynamicIterators
import DynamicIterators: dyniterate

struct OnlineMean <: DynamicIterator
end

function dyniterate(::OnlineMean, command::Start)
    x = Float64(command.value)
    state = (1, x)
    x, state
end

function dyniterate(::OnlineMean, command::Observe, y::Observed)
    n, mean = command.state
    n += 1
    mean += (valueof(y) - mean) / n
    mean, (n, mean)
end

model = OnlineMean()
mean, state = drive(model, start(1.0))

for y in (2.0, 3.0, 4.0)
    global mean, state
    mean, state = drive(model, observe(state), observed(y))
end

@assert state == (4, 2.5)
@assert mean == 2.5

end
