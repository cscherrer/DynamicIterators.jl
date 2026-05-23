# DynamicIterators examples

These examples are small runnable scripts. They are included from the test
suite so the documented interface stays executable.

## Core protocol

- `cumsum.jl` shows `bind`: a normal iterator supplies the third argument to a
  dynamic iterator.
- `timelift.jl` shows keyed iteration with `TimeLift`, `AdvanceKeys`, and `bind`.
- `ressourcemanagement.jl` shows how the dynamic protocol can propagate a close
  signal to child iterators when a parent iterator terminates.

## Statistical EDSL

- `edsl_commands.jl` shows the preferred lowercase command constructors:
  `drive`, `start`, `advance`, `advance_to`, `observed`, and `weighted`.
- `online_mean.jl` shows observed data arriving through `observe`.
- `weighted_particle_filter.jl` shows an array-backed `ParticleCloud` with
  normalized weights, ESS, evidence accumulation, and resampling.
- `interacting_pmcmc.jl` shows a toy implementation of interacting particle
  MCMC nodes using `smc`, `csmc`, and `IPMCMC`.
- `nonlinear_growth_ipmcmc.jl` shows iPMCMC on a nonlinear non-Gaussian
  state-space model with bootstrap SMC and conditional SMC nodes.
- `event_synchronization.jl` shows keyed event streams synchronized by earliest
  pending key.
- `metropolishastings.jl` shows a component-wise Metropolis-Hastings sampler.
