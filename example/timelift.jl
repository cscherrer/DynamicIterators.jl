module TimeLiftExample

using DynamicIterators

struct Squares
end
Base.iterate(S::Squares, state=1) = (state*state, state+1)

# Assign iterate number as key
T = TimeLift(Squares())
# Create a persistent keyed-advance slot
C = attach(AdvanceKeys, T)
# Bind iterator [1;4:2:8] to the control slot and collect
@assert collect(bind([1; 4:2:8], C)) == [1 => 1, 4 => 16, 6 => 36, 8 => 64]

end
