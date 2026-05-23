# DynamicIterators.jl

## Command-driven transducers

DynamicIterators is a small protocol for command-driven state transducers.
Ordinary Julia iterators expose the next value from an opaque state. A dynamic
iterator also accepts explicit commands such as `Start`, `Resume`, `Observe`,
`Input`, `AdvanceTo`, `Override`, and `Sample`.

The primitive transition is:

```text
dyniterate(iter, command[, input]) -> nothing | (output, next_state_or_command)
```

This is the central contract. `nothing` means the transition cannot produce a
next output. Otherwise the iterator emits an output and a state or command that
can drive the next transition.

This places `DynamicIterator`s in several well-studied families:

- **Mealy machines and stream transducers:** `dyniterate(P, command[, input])`
  is a transition that consumes a command, optionally consumes an input, and
  emits an output.
- **Labelled transition systems:** commands such as `Start`, `Resume`,
  `Override`, `AdvanceTo`, `Input`, `Observe`, and `Sample` are labels/actions
  that drive state transitions.
- **Coalgebras:** ordinary iteration repeatedly exposes either `nothing` or
  `(value, state)`. Dynamic iteration generalizes the state token into an
  explicit command/state object.
- **Algebraic effects and handlers:** commands are close to effect
  operations, and a dynamic iterator is the handler for operations such as
  start, resume, observe, draw, advance to a key, or override a visible value.

For statistical modeling, the closest reading is controlled Markov kernels plus
optional Feynman-Kac weights:

```text
state --transition/draw--> state'
state' --observe/weight--> weighted state'
```

For keyed streams, the reading is discrete-event stream processing:
`synchronize(Ps...)` merges keyed streams by earliest pending key and handles
simultaneous keys together.

## Basic protocol

Dynamic iterators subtype `<:DynamicIterator`. Commands subtype `<:Command`.

For example, `Start(value)` communicates that `iter` should start at `value`
when that transition is implemented:

```julia
struct Start{T} <: Command
    value::T
end

dyniterate(iter, Start(value))
```

This is analogous to `iterate(iter)` communicating that `iter` should start at a
predefined value. A fallback keeps ordinary iterators usable:

```julia
dyniterate(iter, ::Nothing) = iterate(iter)
```

Some commands accept a third input. `bind` connects an ordinary iterator to that
input channel:

```julia
using DynamicIterators
import DynamicIterators: dyniterate

struct Summed <: DynamicIterator
end

function dyniterate(::Summed, ::Nothing, y)
    y, y
end

function dyniterate(::Summed, state, y)
    state + y, state + y
end

collect(bind(1:5, Summed())) == [1, 3, 6, 10, 15]
```

See `example/ressourcemanagement.jl` for a protocol-level example where a parent
iterator propagates a close signal to child iterators when iteration ends.

## Laws

The following laws are intended as design contracts for implementations:

- `Resume(state)` should be equivalent to continuing from `state`.
- `advance(state, n)` should equal `n` repeated resumes when defined.
- `AdvanceTo(state, key)` should be monotone for keyed or time-lifted streams.
- `weighted(x, logw)` represents an unnormalized log weight.
- `getrng(iter)` and `withrng(iter, rng)` define randomness ownership and
  reproducibility.
- `Override(x, state)` overrides the visible value associated with `state`; it
  should not mutate unrelated hidden state.

These contracts are also executable. The test suite uses `Supposition.jl` to
check the laws over generated command/state cases, so new commands and
combinators should add property checks when they extend the protocol surface.

## Command vocabulary

DynamicIterators uses several command families:

- operation commands: `Start`, `Resume`, and `Override`
- driving modifiers: `Step`, `AdvanceTo`, `Input`, `Observe`, and `Sample`
- persistent key drivers: `AdvanceKeys`

The lowercase EDSL constructors are the preferred spelling for new code:

```julia
drive(model, start(x0))
drive(model, resume(state))
drive(model, override(proposal, state))
drive(model, advance(state, 10))
drive(model, advance_to(state, t))
drive(model, observe(state), observed(y))
drive(model, draw(state, rng))
```

These lower to the command objects `Start`, `Resume`, `Override`, `Step`,
`AdvanceTo`, `Observe`, and `Sample`.

`Command1` and `Command2` are internal structural helpers for command payloads.
User code should prefer named fields such as `command.state` and
`command.value`, or the generic `payload(command)` accessor, instead of tuple
destructuring command objects.

A preliminary list of supported commands:

Command (and third argument) | Meaning
----------------------------|--------------------
`state` or `Resume(state)` | ordinary iteration from an existing state
`Start(nothing)`            | start the iterator at its default
`Start(x)`                  | start the iterate from the state corresponding to value `x`
`Override(x, state)` | continue from `state` after overriding the visible iterate with `x`
`AdvanceTo(state, key)` | advance an iterator over pairs of `key=>values` to `key`
`Step(state, n)` | advance the iterator `n` steps or possibly rewind if `n` negative
`Input(state), u` | exogenous input provided as third argument to dyniterate⋆
`Observe(state), observed(y)` | observation provided as third argument to dyniterate⋆
`Sample(state[,rng])`       | sample from iterates⋆
`AdvanceKeys(state), key`   | advance iterator to the keys provided as third argument to dyniterate⋆

⋆persistent commands: `dyniterate` returns a state again wrapped by the command

## Stochastic contracts

DynamicIterators is useful for stochastic algorithms because commands can express how a process is driven: start here, resume from this state, override a proposed value, advance to a key, draw with this RNG, incorporate an exogenous input, or condition on an observation.

The package intentionally keeps probability semantics optional. Algorithms that need auditable stochastic state can implement these hooks:

Function | Contract
---------|---------
`getrng(iter)` | return the RNG owned by `iter`, or `nothing` if randomness is supplied externally
`withrng(iter, rng)` | return a copy of `iter` using `rng`
`logdensity(model, x)` | log density or log mass assigned to `x`
`transition_logdensity(iter, from, to)` | log density or log mass of a transition
`logweight(iter, x)` | log weight for weighted particles or proposals
`finish(iter, state)` | lifecycle hook for cleanup/checkpointing by higher-level drivers

These hooks do not change the `dyniterate` protocol. They give stochastic code a common place to expose reproducibility, scoring, and cleanup semantics.

Two lightweight wrappers support common statistical EDSL patterns:

Wrapper | Meaning
--------|--------
`observed(y)` | mark `y` as observed data passed through an observation channel
`weighted(x, logw)` | carry a value with its log weight

Use `valueof(x)` to recover the modeled value from either wrapper. `logweight(weighted(x, logw)) == logw`.

## Particle filters

Efficient particle filtering should use an ensemble state rather than one
dynamic iterator per particle. `ParticleCloud(values, logweights)` is the
array-backed representation for this:

```julia
cloud = ParticleCloud(xs, logw)
sum(normalized_weights(cloud)) ≈ 1
ess(cloud)
```

The `logweights` are unnormalized weights for the current correction step.
The particle-filter contract is:

- `logweights(cloud)` are unnormalized current-step log weights.
- `normalized_weights(cloud)` is derived from those log weights and sums to one.
- `ess(cloud)` is the effective sample size computed from normalized weights.
- `logevidence(cloud)` stores normalization increments from completed
  correction/resampling steps.
- `lognormalizer(cloud)` is
  `logevidence(cloud) + logsumexp(logweights(cloud)) - log(length(cloud))`;
  this is the marginal-likelihood estimate exposed to algorithms such as
  iPMCMC.
- `resample(cloud, rng)` creates a `Resample` command. Driving that command
  samples ancestor indices, replaces values by their ancestors, resets current
  log weights to zero, stores the ancestors, and adds the current normalization
  increment to `logevidence`.

```julia
resampled, state = drive(model, resample(cloud, rng))
```

Three resampling schemes are included:

- `MultinomialResampling()` draws each ancestor independently from the
  categorical distribution defined by normalized weights.
- `SystematicResampling()` uses one random offset and evenly spaced positions.
- `StratifiedResampling()` uses one independent uniform draw in each stratum,
  for positions `((0:n-1) .+ rand(rng, n)) ./ n`.

`SystematicResampling()` and `StratifiedResampling()` generate sorted positions
and scan the cumulative weights once, so they avoid `n` independent categorical
searches and have lower ancestor-count variance than multinomial resampling.

The primary performance API is explicit and in-place. Use
`ResamplingWorkspace` with `resample_indices!` to reuse the normalized weight,
CDF, and ancestor buffers:

```julia
workspace = ResamplingWorkspace(cloud)
resample_indices!(workspace, cloud, rng, StratifiedResampling())
```

`SystematicResampling()` and `StratifiedResampling()` draw scalar uniforms
during the scan; they do not allocate a vector of random positions.

For full resampling, pass the destination particle cloud explicitly:

```julia
workspace = ResamplingWorkspace(cloud)
dest = ParticleCloud(
    similar(particlevalues(cloud)),
    similar(logweights(cloud));
    ancestors=Vector{Int}(undef, length(cloud)),
)

resampled = resample_particles!(dest, cloud, workspace, rng, StratifiedResampling())
```

This is the allocation-free core contract for hot loops: the caller owns
`dest`, `workspace`, and `rng`, and the algorithm mutates the destination in
place. The allocating `resample_particles(cloud, rng, scheme)` wrapper remains
available for experiments and examples.

When a filter needs to allocate destination buffers on demand and recycle them
later, `ParticleArena` can provide those explicit destinations:

```julia
arena = ParticleArena()
workspace = ResamplingWorkspace(cloud)
dest = acquire_cloud!(arena, eltype(particlevalues(cloud)), length(cloud);
    ancestors=true,
)

resampled = resample_particles!(dest, cloud, workspace, rng, StratifiedResampling())
release_cloud!(arena, resampled)
```

The arena is explicit ownership machinery, not part of the particle-filter
semantics. Once a vector or cloud has been released, user code must not read or
mutate it until it is reacquired.

Model-specific filters should implement propagation and observation as
`Start`/`Observe` transitions over `ParticleCloud` states. See
`example/weighted_particle_filter.jl`.

## Interacting PMCMC

`IPMCMC(nodes, nconditional; rng)` implements the interacting particle Markov
chain Monte Carlo sweep from Rainforth et al. (2016). The generic driver expects
each node to implement two hooks:

```julia
smc(node, rng) -> ParticleCloud
csmc(node, retained_trajectory, rng) -> ParticleCloud
```

The hook contract is strict:

- `smc(node, rng)` must run an unconditional SMC sweep for that node.
- `csmc(node, retained, rng)` must run a conditional SMC sweep that preserves
  the supplied retained trajectory according to the model's conditional SMC
  kernel.
- Each returned `ParticleCloud` must contain full candidate trajectories in
  `particlevalues(cloud)`, not only terminal states.
- `logweights(cloud)` must be the final trajectory log weights used to sample a
  retained trajectory from the selected node.
- `lognormalizer(cloud)` must be a valid marginal-likelihood estimate for that
  SMC/CSMC run; it is used for conditional-node reassignment.

```julia
sampler = IPMCMC(nodes, 2; rng)
result, state = drive(sampler, start([retained1, retained2]))
result, state = drive(sampler, state)
```

On each sweep, unconditional nodes run `smc`, conditional nodes run `csmc`, the
conditional node indices are Gibbs-updated from their log normalizer estimates,
and retained trajectories are sampled from the selected nodes' final weights.
The driver enforces shape constraints, uniqueness of conditional node indices,
and the `ParticleCloud` return type. It cannot verify that a user-provided
`csmc` kernel is mathematically conditional on the retained trajectory; that is
part of the node implementation's stochastic contract.
See `example/interacting_pmcmc.jl` for a minimal runnable node implementation.
See `example/nonlinear_growth_ipmcmc.jl` for a fuller nonlinear state-space
model with bootstrap SMC and conditional SMC nodes.

## Keyed and time-lifted values

Keyed scheduling uses `Pair`s as `key => value`. `AdvanceTo(state, key)`
advances a keyed stream to a target key. `AdvanceKeys(state)` is the persistent
form used when keys arrive through the third argument to `dyniterate`.

Time lifting is the common discrete-time case:

```julia
evolve(E, (i, x)::Pair) = i + 1 => evolve(E, x)
```

This is a protocol convention: if an algorithm's scientific state is itself a
`Pair`, wrap it in another container before using keyed commands such as
`AdvanceTo`, `AdvanceKeys`, `trace`, or `endtime`.

`AdvanceTo` should be monotone for keyed/time streams: advancing to a later key
must not produce an earlier key. `synchronize(Ps...)` assumes component
evolutions emit keyed values. On each step it emits the earliest pending key and
advances only the components scheduled at that key. Ties are simultaneous.


## `Evolution`: Evolution-type dynamic iterators
Typically, the state of an iterator is opaque. But for some iterators
the iterates *are* the states:

```julia
julia> value, state = iterate('A':'Z')
('A', 'A')

julia> value, state = iterate('A':'Z', 'X')
('Y', 'Y')
```

This means that the states/iterates of an iterator can be modified in a
transparent way. This allows iterators not only to depend on each other, but to
*interact*.

`DynamicIterators.jl` embeds a constrained iterator protocol for
iterators subtyping `<:Evolution`, which define
```julia
evolve(iterator, x) -> y
dub(x) = x === nothing ? nothing : (x,x)
iterate(iterator::Evolution, x) = dub(evolve(iterator, x))
```
which guarantees `value == state` and introduces a powerful set of combinators
for such iterators.

## Combinators

As a simple example take a Metropolis-Hastings chain

It can be described as a simple Evolution.
```julia
function evolve(MH::MetropolisHastings, (t,x)::Pair)
    P = MH.P
    Q = MH.proposal(x)
    xᵒ = rand(Q)
    Qᵒ = MH.proposal(xᵒ)
    if log(rand(MH.rng)) < MH.logpdf(P, xᵒ) - MH.logpdf(P, x) + MH.logpdf(Qᵒ, x) - MH.logpdf(Q, xᵒ)
        x = xᵒ
    end
    (t+1 => x)
end
```

The following example shows that the `Mixture` iterator combinator can be used to combine two Metropolis-Hastings chains into a component wise MetropolisHastings sampler:

```julia
using DynamicIterators
using Distributions

D = MvNormal([1.0, 0.5], [1.0 0.5; 0.5 1.5] )
struct Move{T}
    x::T
    σ::Float64
    i::Int
end
m1(x) = Move(x, 0.1, 1)
m2(x) = Move(x, 0.1, 2)
Base.rand(M::Move) = M.x + M.σ*randn()*[M.i-1, 2-M.i]
Distributions.logpdf(M::Move, x) = logpdf(Normal(M.x[M.i], M.σ), x[M.i])
MH1 = MetropolisHastings(D, m1, logpdf)
MH2 = MetropolisHastings(D, m2, logpdf)

I = Evolve(i->rand(1:2))

MH = mixture(I, (MH1, MH2))

X = values(trace(MH, 1=>(1, [0.0, 0.0]), endtime(2000)))
```

![img](https://raw.githubusercontent.com/mschauer/DynamicIterators.jl/master/asset/mh.png)

## Lifting time

Letting
```julia
evolve(E, (i, x)::Pair) = i + 1 => evolve(E, x)
```
constitutes a "lifting" of discrete time. This corresponds to enumerating the iterates of an evolution `x = f(x)` as `(1 => x1, 2 => x2, ...)`.

`DynamicIterators` control keywords treat `Pair`s as pair of key and value in concordance with the package `Trajectories` and somewhat in line with Julia's general convention.


## Traces

## Controlled Dynamic Iterators


## Examples

To illustrates the range of this I have picked some examples of very diverse nature.
