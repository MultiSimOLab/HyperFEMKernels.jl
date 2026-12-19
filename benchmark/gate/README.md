# Performance gate

Checks that a branch of HyperFEMKernels.jl is not slower, and does not allocate more, than `origin/main`, and that
the compiled backend is not slower than Gridap (the backend HyperFEM uses without compilation), on HyperFEM's
simulation tests, the examples and the benchmark problems of this repository. It runs by hand on a quiet
machine; it is not part of CI. Its deterministic part (paths of the groups, allocations, work done by `update`) is
in the test suite: `test/test_perf_invariants.jl`.

## When and how to run it

After the implementation and the independent review of a branch, before asking to push it, from the checkout of
the branch (or its worktree), with nothing else running on the machine:

```
benchmark/gate/gate.sh            # the branch against origin/main: every case, 1 and 4 threads (~1–1.5 h)
```

The first run in a work folder also resolves and precompiles two environments (one per checkout).
Other uses:

```
benchmark/gate/gate.sh --quick                                  # subset (simulations, EM, pattern build), to iterate
benchmark/gate/gate.sh --cases sims/Stokes,em_box_q2/jacobian --threads 4 --pairs 6   # repeat some cases
benchmark/gate/gate.sh --aa                                     # origin/main against itself: must PASS
benchmark/gate/gate.sh --threads 1,4,18                         # 18 threads too (informative)
benchmark/gate/gate.sh --inject 0.10                            # acceptance test: must FAIL
```

Output in `<folder containing _work>/_work/<branch>/gate/<date-time>/` (`latest` links to the newest run):
`report.md` (the table for the PR), `samples.csv` (every sample), `summary.toml`, `logs/`. Exit code: 0 PASS,
1 FAIL, 3 INCONCLUSIVE (the report gives the command that repeats the undecided cases with more pairs), 2 could not
run (git, environment, machine never quiet, a process died). A macOS notification tells when it ends.

## What is compared

For each case and thread count, two numbers of the compiled backend and one of memory:

- **branch / main**: time per call of the compiled backend, branch over main. FAIL when the whole 95 % interval
  is above 1.05 (1.25 for calls under 5 ms, where the noise is higher; simulations within 1 ms are not
  regressions);
- **compiled / Gridap**: in the same process (the state of the machine cancels), for the branch and for main.
  FAIL when the whole interval of the branch is above 1.02, or above the limit of an exception;
- **bytes per call**: the minimum over the samples. FAIL when the branch allocates more than main + 256 B for a
  call whose bytes are deterministic (assemblies, products, state updates). For other calls (builds, `update`,
  pattern build) and simulations the bytes change between processes running the same code (up to 25 % for a
  pattern build in the A/A runs), so more than 5 % + 64 KiB (calls) or 10 % + 1 MiB (simulations) is reported as
  a warning, not a failure;
- **results**: a norm of the result of each case, branch against main (relative 1e-10 for calls, 1e-7 for
  simulations; a non-finite result of the branch fails);
- **informative**: cold latency (build and first call, one sample per process), the deterministic facts of the
  kernel operators (nnz, bytes, path of each group) when they change, and the Gridap branch/main ratio of every
  case, which measures the bias of the pairs of processes (the same code runs in both).

Cases (`cases.jl`; groups in `groups.jl`): HyperFEM's nine simulation tests; EM monolithic Q2 box (residual,
Jacobian, build, `update`, matrix-free prepare and apply, SpMV, an energy `KernelFunctional`) and P1 plate; visco-hyperelastic residual,
Jacobian and internal-variable update; five micro forms on 40³ hexahedra; sparsity pattern build (elasticity Q1
40³, u–p Q1–Q1 30³); aorta P1–P1 on `TransientModel` (Jacobian, residual, LU of the step); aorta P2–P1
(`examples/aorta_cfd`: assembly of the step, `update`); hMRE + vacuum 2D (`examples/hmre_vacuum_2d`); complex-valued
Helmholtz 3D Q2 with a wavenumber that depends on x on an unstructured copy of 12³ (residual, Jacobian, a complex
`KernelFunctional`, which a base without complex functionals sums with Gridap) and harmonic elastodynamics 3D Q2 on
8³ with a complex modulus that depends on x (residual, Jacobian); group `complex`, needs a base with complex-valued
spaces; three fields on four subdomains of a mapped 2D P2 mesh, real and
complex (residual, Jacobian); an integral across two of them with an FE function as data plus a boundary integral
with the normal; the fluid–structure interfaces between regions, real and complex, and a complex `KernelFunctional` of the three fields
with those interfaces; and a frequency sweep with those
interfaces (`update` with another wavenumber and the Jacobian, against a new Gridap operator) (group `subdomains`; a
base without regions assembles them with Gridap); linear systems with `AffineKernelOperator` (matrix and vector of
`assemble_matrix_and_vector!` against Gridap's affine assembly): real elasticity Q1 40³ and complex Helmholtz Q2 16³ with
complex Dirichlet and Robin data, and a Q2 2D 120² system with a skeleton term in `a` (`affine/skeleton`) (group
`affine`; a base without `AffineKernelOperator`, or whose operator refuses skeleton terms, assembles the same system
with a `KernelOperator` of `a − l`, `b = −r(0)`), and a new load with the same bilinear form on the elasticity problem,
`update(op, l)` + `assemble_vector!` against Gridap's `assemble_vector!` (`affine/load`; a base without
`update(op, l)` calls `update(op, a, l)`); constraints between dofs (group `constraints`): residual and Jacobian of
neo-Hookean Q1 2D with 1 % hand-written slaves and of a linear vector Laplacian Q2 2D on a mesh with real hanging nodes
(HyperFEM's MeshAdaptation, 5 % slaves; needs HyperFEM ≥ 0.4.3),
against Gridap with `FESpaceWithLinearConstraints`. A base without constraints solves another problem (the forms
without them): there the cases are new, judged only against Gridap, with no verdict against main (time, bytes) — a case
whose info has `new_feature` in the base process. Both
processes load the cases from the branch, so that they solve the same problems.

## How it measures

Two processes with the same code differ in a stable way (1–4 % on simulations, up to ~30 % on calls under 5 ms:
A/A experiment of 2026-11-21), so the unit of evidence is a pair of processes, not a repetition.

1. Stage 1, per thread count: one process of `origin/main` and one of the branch (built and warmed up one after
   the other, never together), all cases, 7 rounds. In each round every case is sampled by both processes in turn
   (ABBA), and each process times Gridap and the kernel alternately; a sample is the minimum time (and bytes) per
   call over a batch of each backend (at least 0.25 s and 3 calls; 2 calls from 1 s per call, 1 from 5 s). The estimate of a pair is the median over its
   rounds of the per-round ratios (one sample twice as long, seen inside a process, does not move it). A round is
   repeated (up to 3 times) when a fixed calibration computation drifts by more than 10 % across it (a gross
   disturbance; the CPU frequency alone moves it by a few per cent), or when other processes use a core or more
   (not with `--force`).
2. Suspect cases (branch/main above 1.03, or 1.25 under 5 ms; compiled/Gridap above its limit) are measured by 2
   more pairs of processes, which build the groups of those cases and warm up and measure only them. With
   `--cases`, every selected case gets the extra pairs.
   The pairs of stage 2 load only the suspect cases (less memory in use than the first pair); main and branch are
   affected alike.
3. Verdict per case on the t interval over the pairs (`stats.jl`): FAIL when the whole interval is above the
   limit, PASS when it is below, INCONCLUSIVE otherwise (then repeat with more pairs, as the report says). The
   smallest regression stage 1 catches has not been measured; a regression of a few per cent can pass it when the
   bias of that pair goes the other way.

Before the measurements the gate waits (up to 10 min) for the other processes to use less than one core; `--force`
measures anyway and says so in the report. The two environments must resolve the same packages (every version in
the Manifests, except HyperFEMKernels itself: checked before measuring).

Calls under 5 ms use a 25 % threshold (their bias between processes reached ~24 % in the A/A runs); a case that
measures slower without reaching its threshold shows it in the verdict column ("ok (+10 %, under the 25 %
threshold)"). Their regressions are guarded mainly by the deterministic checks of the test suite. BLAS threads are left at their default (what users get); every measuring
process, of main and of the branch, starts with `OPENBLAS_THREAD_TIMEOUT=20` (set by `driver.jl`, whatever the caller's
environment), the setting the user guide recommends with several threads: without it the OpenBLAS threads keep
spinning ~0.27 s after each LU and slow the cases that follow. The report gives the BLAS threads and this setting of
each process.

## Exceptions

`exceptions.toml`: a case that may be slower than Gridap, or than main, or allocate more bytes per call than the
default rule allows, up to a limit, with the reason, the measurement and the decision. Every exception is a decision of Jesús; the limit stays checked, and the report
lists the exceptions in force. A bytes exception (`bytes_max`) is an absolute number of bytes per call (the measured
bytes of the branch + 256 B), not an amount over main: after the merge it keeps guarding the case, and a later
increase needs a new decision.

## Files

`gate.sh` (worktree of origin/main, environments, driver, notification), `setup.jl` and `Project.toml` (one
environment per checkout), `driver.jl` (processes, rounds, stages, report; plain Julia), `worker.jl` (measuring
process), `cases.jl`, `groups.jl`, `aorta_transient.jl` (aorta P1–P1 problem), `stats.jl`, `exceptions.toml`.
