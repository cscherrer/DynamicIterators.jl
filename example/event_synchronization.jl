module EventSynchronizationExample

using DynamicIterators

struct Every{T} <: Evolution
    period::T
end

DynamicIterators.evolve(E::Every, (t, n)::Pair) = t + E.period => n + 1

fast = Every(1)
slow = Every(2)
events = synchronize(fast, slow)

sync_state = DynamicIterators.state(0 => (0, 0), events)

(event, pending) = sync_state = evolve(events, sync_state)
@assert event == (1 => (1, 0))

(event, pending) = sync_state = evolve(events, sync_state)
@assert event == (2 => (2, 1))

(event, pending) = sync_state = evolve(events, sync_state)
@assert event == (3 => (3, 1))

end
