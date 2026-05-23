module CumsumExample

using DynamicIterators
import DynamicIterators: dyniterate

struct Summed <: DynamicIterator
end

function dyniterate(::Summed, ::Nothing, y)
    y, y
end

function dyniterate(::Summed, i, y)
    i + y, i + y
end

@assert collect(bind(1:5, Summed())) == [1, 3, 6, 10, 15]

end
