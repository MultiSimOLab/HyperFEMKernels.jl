# Changelog

## Unreleased

## 0.3.4

Abstract supertypes of the operators and `matches_pattern`, so that HyperFEM and a distributed operator dispatch on
the family of the operator (#128, #130). Only additions; nothing changes for serial users.

- **Abstract supertypes of the operators (#128).** New public (not exported) `AbstractKernelOperator <:
  NonlinearOperator` and `AbstractAffineKernelOperator`, supertypes of `KernelOperator` and `AffineKernelOperator`, so
  that HyperFEM and a distributed operator dispatch on the family of the operator; and `matches_pattern(A, op)`, whether
  `op` can assemble into `A` (the structure check of the assembly, as a `Bool`; `true` for a `MatrixFreeJacobian`).
  Only additions.
- New public (not exported) `retarget!(op, A0, rows, cols)`: assemble the Jacobian of a `KernelOperator` or an
  `AffineKernelOperator` directly into matrices with the structure of `A0`, in another numbering of the rows and columns
  (also the parts assembled by Gridap). For matrices whose layout is imposed from outside, such as the local matrix of
  a distributed one, without a second matrix and a copy. Not available with `jacobian = :matrixfree`, `constraints` or
  `LaggedAssembled`. Only additions; nothing changes without it.

## 0.3.3

The matrix-free Jacobian with constraints between dofs (hanging nodes), clear errors for the preconditioners that do
not take them yet, and `empty_caches!` for mesh changes (#122). Only additions; nothing changes without constraints.

- **The matrix-free Jacobian with constraints between dofs.** `KernelOperator(…; jacobian = :matrixfree,
  constraints = c)` is accepted: `prepare!` evaluates the tangents at the state with the slaves filled and `mul!` gives
  `Cᵀ J C dx` on the masters and `d · dx[s]` on the slaves (`d = slave_diagonal`, 1 by default), computed on the fly
  from the condensation of the operator (0–3 % over the product without constraints at a few per cent of slaves).
  `LaggedAssembled` assembles the condensed matrix; `BlockJacobi` (and so `Chebyshev`) and `PMultigrid` give a clear
  error with constraints. New public (not exported) `empty_caches!()`: drops the geometry tables of the states kept by
  triangulation, for mesh changes. Without constraints nothing changes. Only additions.

## 0.3.2

Constraints between dofs for hanging nodes (#120), integrals on triangulations without cells skipped (#118, #119),
`update_residual` public (#117). No breaking changes.

- **Constraints between dofs (hanging nodes): `constraints = c` in `KernelOperator` and `AffineKernelOperator`.**
  `residual!`, `jacobian!` and `assemble_matrix_and_vector!` give the condensed system (`Cᵀ r`, `Cᵀ J C`,
  `Cᵀ (b − K x⁰)`) on the full vector, evaluated at the state with the slaves filled; slave rows and columns hold only a
  diagonal (`slave_diagonal`, by default the mean of the assembled slave diagonals of each field). New public names
  (not exported): `DofConstraints`, `fill_slaves!`. Any object with the fields `slaves`, `masters`, `weights` is
  accepted (HyperFEM's `hanging_constraints`). Without constraints nothing changes (same code path, pattern and
  results). Not yet with `jacobian = :matrixfree` (0.3.3 adds it). New public API, only additions (#120).
- A measure on a triangulation without cells (e.g. a tag with no faces) is no longer a hybrid fallback: its integrals
  are skipped when the weak form is read, with no warning, and the Jacobian keeps its pattern by field blocks. Before,
  each one was a fallback with a warning (`BoundsError` on the first cell), which reserved every block between fields.
  `update` and `update_residual` of an operator whose spaces have no cells stay in the kernels. On complex spaces a
  `KernelFunctional` keeps the type of its skipped integrals (`ComplexF64` for a complex integrand, as Gridap). With
  `reduce = :min / :max` such an integral was an error; now it adds no point, and a functional whose integrals are all
  empty returns `Inf` / `-Inf`. `BlockJacobi` on a Jacobian with no integrals in the kernels gives a clear error. In
  the future this also covers the parts of a distributed mesh without those cells (the package does not run on
  distributed meshes yet) (#118).
- `update_residual(op, res)` is declared `public` (HyperFEM uses it for the explicit stages of `TransientModel`), with a
  test of its own and the type of its result documented (#117).
- Docs: with several Julia threads, set `OPENBLAS_THREAD_TIMEOUT=20` before starting Julia (user guide); the
  performance gate sets it in its measuring processes and reports it.

## 0.3.1

`AffineKernelOperator` for linear problems as Gridap's `AffineFEOperator`, now with skeleton and interface integrals,
H(div) fields, parts assembled by Gridap, `update(op, l)` and load-only operators (#109, #112); faster field tables
for multi-component spaces (#110); threaded residuals with their own minimum work per task (#111); the extended CI
tests split in two jobs. No breaking changes; changes that can affect users:

- `HFK_WORK_PER_TASK = 0` (or any value ≤ 0) now gives a warning and the default (20000); before, 0 meant a minimum
  of 1, i.e. as many tasks as possible. The same holds for the new `HFK_RES_WORK_PER_TASK` (default 2000) (#111).
- Threaded residuals are split into tasks with their own count: small residuals with many dofs per cell no longer
  spawn tasks, medium meshes split a few more colours (a few KiB more per call from task buffers). Results are
  bit-identical (#111).

- **`AffineKernelOperator`: skeleton and interface integrals in `a`, H(div) fields, parts assembled by Gridap (#112).** The
  Dirichlet lift of a facet matrix covers its four blocks (plus and minus sides as trial and as test, each with the
  fields of its region), real and complex; H(div) fields are lifted on the matrix with the dof signs applied; the parts
  of `a` or `l` assembled by Gridap (hybrid fallback, unsupported spaces) are added with Gridap's own lift on their
  triangulations (`collect_cell_matrix_and_vector`). These were errors in the first version. `jacobian = :matrixfree`
  stays an error, whose message points to a `KernelOperator` of `a − l`.
- **`update(op::AffineKernelOperator, l)`: a new load with the same bilinear form (#112)**, which is not read again (groups,
  pattern and lift kept; a load of another structure compiles only its own groups). Bit-identical to `update(op, a, l)`,
  with less work. **`AffineKernelOperator(nothing, l, V, V)`**: a load-only operator (`assemble_vector!`, `update(op, l)`;
  the matrix calls are an `ArgumentError`).
- **Performance: field tables of multi-component spaces (#110).** `FieldTable` keeps one scalar function per node, but it
  took the gradients and Hessians of every dof of the vector-valued basis from Gridap, whose cost grows as `nc³`
  with the number of components `nc`: the polynomial basis is now evaluated once and only the scalar function of each
  node is combined with Gridap's change-of-basis matrix, with the same terms in the same order (one path for any
  `nc`; other bases keep Gridap's evaluation). The tables are bit-identical. Building a table goes from 135 to 0.3 ms
  on a Q1 field with 9 components (vector or tensor 3×3), 531 to 2.0 ms on Q2 with 9, 2.5 to 0.19 ms on Q2 vec3, and
  is not slower on scalar fields (Q1 hexahedra 0.048 → 0.017 ms). A table is built once per field and operator;
  the cost was visible in small problems with a tensor field, such as HyperFEM's L2 projection of a stress.
- **Threaded residuals: their own minimum work per task (#111).** `run_cells!` split a residual pass into tasks with the
  Jacobian's count, cells × points × dofs², which overstates the work of an element vector by a factor `ndl`. A
  residual now counts cells × points × dofs per cell, with its own minimum `HFK_RES_WORK_PER_TASK` (default 2000);
  Jacobians, block passes and `KernelFunctional` keep `HFK_WORK_PER_TASK` (20000). Both come from one rule, a task of
  at least ~6 µs (a residual costs ~3 ns per unit; our measurement, M5 Max, 4 threads), in `cell_tasks`. Small
  residuals with many dofs per cell (the projection of a 9-component field on colours of 2 cells in
  `sims/ViscoElastic`) no longer spawn tasks; the residuals of medium meshes split a few more colours (+1.3–3.1 KiB
  per call from task buffers in the subdomain cases). Results are bit-identical (cells of one colour share no dofs).
  `HFK_WORK_PER_TASK` and `HFK_RES_WORK_PER_TASK` ≤ 0 now give a warning and the default (`HFK_WORK_PER_TASK = 0`
  gave 1 before).
- **`AffineKernelOperator(a, l, U, V)`: linear problems as Gridap's `AffineFEOperator` (#109).** `assemble_matrix_and_vector!(A, b, op)`
  assembles `A = K` of `a(du, v)` and `b = l − K_fD u_D` in one pass: the Dirichlet lift is computed with the element
  matrices of the Jacobian, on the cells with Dirichlet trial dofs, before they are scattered (also with one matrix per
  cell shape, complex spaces, linear maps and factorised Jacobians, fields on different subdomains). It is bilinear in
  `u_D`: on complex spaces a `'` on the trial function (`∇(du)'`) no longer conjugates the Dirichlet values, which
  `b = −r(0)` of a `KernelOperator` of `a − l` did. Also `allocate_matrix_and_vector(op)`, `assemble_matrix!(A, op)`,
  `assemble_vector!(b, op)` (the load only, as Gridap's `assemble_vector`), `update(op, a, l)` (fast path) and
  `l = nothing`. Zero allocations per assembly with one thread. Skeleton, interface and H(div) terms and parts assembled
  by Gridap: see the entry above. On real problems `b` differs from `−r(0)` by
  round-off only (~1e-15 relative). `jacobian!` and `residual!` are unchanged.
- **CI: the extended tests run in two jobs.** `HFK_TEST_GROUP=extended` now ends at `test_block_pattern.jl` and the
  new group `extended2` holds the files after it (factorised Jacobians, performance invariants, uniform groups, complex
  spaces, affine operators and files appended later); `all` still runs every file once. The single extended job took
  37–80 min and reached the 90-min limit in one combination of almost every run since 0.3.0.

## 0.3.0

Complex-valued spaces (assembly, skeletons, interfaces, `KernelFunctional`, `update_states!`), fields on different
subdomains (operators and functionals, with interfaces between them), one element matrix per cell shape, an API
clean-up, and fixes of wrong results (#90, #94). Changes that can break code written for 0.2:

- `KernelFunctional` has a third type parameter, the type of its value (`KernelFunctional{F,US,T}`).
- A term of a residual without test function, or of a Jacobian without test or trial function, is an `ArgumentError`
  (before, the kernels dropped it); so are fields or measures on different background models.
- A term linear only where its state inputs are positive takes the dual numbers instead of the linear maps (#90).
- The errors of fields on different subdomains are `ArgumentError`; `work_summary(op).fallback` entries are
  `(kind, location, why)`.

- **`KernelState` on a part of the triangulation of the spaces (#95)**: `∫(s * (u * v))dΩs` with `s` built on `dΩs`
  and the spaces on the whole triangulation is compiled (before, an error). The state is only defined on its own cells:
  integrating it elsewhere is an error. Gridap's `CellState` does not support this.
- **Fix: a number in a boundary integral allocated at every assembly (#92)** (112 B with 1 thread, 2.4 kB with 4):
  Gridap stores it per face, and it was read as auxiliary data. It is now a constant of the kernel, as in a volume
  integral.
- **Fix: piecewise-linear operations taken as linear (#90).** The linearity check of the linear-map shortcut used
  one random input, always positive, so `a > 0 ? a * v : 0` applied to the unknown was taken as linear and gave a
  wrong residual and Jacobian. The check now uses an input with both signs, its opposite and both times 1000, and a
  term that throws on them is not linear: such a term takes the dual numbers. A branch on the sign of an input (or of
  a combination of inputs) is always seen; one at another threshold `t`, unless every input is below `|t|/1000`.
  Linear terms take the same path, with the same values. A term linear only where its inputs are positive
  (`abs(ρ) * v`, `max(ρ, 0.0) * v` of a density) now takes the dual numbers too: write it without the branch to keep
  the linear maps (`HFK_DEBUG_LINEAR=1` reports it).
- **Fix: fields or measures on different background models (#94)** are an `ArgumentError` when an operator or a
  functional is built or updated. Before, the kernels read the geometry of the model of the first field and gave a
  wrong result.

- **`KernelFunctional` of fields on different subdomains.** A functional of a multi-field space whose fields live on
  different cells is compiled by regions as the operator, real and complex, instead of being summed entirely by Gridap:
  volume and boundary integrals once per region they cross, skeleton and interface integrals by pairs of regions (a
  field on a side of a facet where its space is not defined is zero there, as in Gridap, with a warning; facets
  without any of the fields evaluate the integrand at zero). `reduce = :min`/`:max` work across regions. An integral
  that uses a field on cells where its space is not defined is still summed by Gridap, with a warning (Gridap takes
  the field as zero there: integrate on the cells of the field to compile it); so is a functional of fields on
  different subdomains that the kernels cannot number by regions (H(div) fields, cells of several types). With every
  field on every cell nothing changes (bit-identical). Performance gate, case `subdomains_cif/functional` (a complex
  power with three fields on four regions and two interfaces, Mac M5 Max, Julia 1.13): 0.64 ms (Gridap 5.1 ms) with
  1 thread, 0.28 ms with 4.
- **Complex spaces: the unknown is captured with complex values.** The weak form was read with real mock values of the
  unknown, so a function that fails or has no method for a real zero (`sqrt ∘ (p - 1.0)`, `log`, a non-integer power,
  a function with a `Complex` argument) sent the whole residual, Jacobian or functional to Gridap. They are compiled
  now. With fields on different subdomains, a field on a side of a facet where it is not defined is a complex zero:
  `sqrt ∘ (s.⁻ - 1.0)` gave a `DomainError` when the residual was assembled.
- **A term without test function is an error.** A term of the residual without test function, or of the Jacobian
  without test or trial function, also inside a sum (`∫(u * v + u * u)dΩ`), is an `ArgumentError` when the operator is
  built or updated. Before, the kernels dropped it without warning; Gridap adds it to every entry of the element
  vector, or fails when it assembles. A constant addend (`∫(a(u, v) + 0.0)dΩ`) counts as such a term: write `c * v`.
- **Fix: a real `KernelFunctional` whose integrand cannot be evaluated at zero** (`sqrt ∘ (u - 1.0)`) threw when it was
  built (since the complex functionals): its type is the value type of the spaces again, and Gridap sums it.

- **`KernelFunctional` on complex-valued spaces.** The integrand is evaluated with complex field values (real and
  imaginary parts through the real tables) and `fun(x)` returns its type, fixed when the functional is built: `Float64`
  for a real integrand (`abs2 ∘ u`, `real ∘ (…)`, `imag ∘ (…)`), `ComplexF64` for a complex one (`u * (conj ∘ w)`), as
  `sum(∫(…))` in Gridap. `conj` of the unknown and of data works as any other operation. Volume, boundary and skeleton
  integrals; `update` on the fast path with other coefficients; contributions the kernels cannot read are summed by
  Gridap with their type. `reduce = :min`/`:max` need a real integrand (clear error otherwise); a complex integrand on
  real spaces and H(div) fields with complex values are clear errors. The type of the integrand is a type parameter
  (`KernelFunctional{F,US,T}`), so `fun(x)` is inferred; real functionals are unchanged (bit-identical). Performance
  gate: cases `helmholtz_c/functional` and `em_box_q2/energy` (the first case of a functional in the gate).
- **Fix: `KernelFunctional` with fewer chunks of cells than tasks.** A group whose cells were split into fewer chunks
  than the tasks reserved for it (5 cells in 4 tasks are 3 chunks) read an uninitialised partial result: `reduce = :min`
  could return 0 instead of the minimum, and `:sum` could add garbage. It happened with small groups and many threads
  (the injectivity step and the energy of a line search on small meshes). The partial results are now initialised.

- **API and diagnostics.**
  - `residual!`, `jacobian!`, `allocate_residual` and `allocate_jacobian` are exported (Gridap's algebraic interface,
    which `using Gridap` does not export): a linear problem no longer needs `Gridap.Algebra.` before each call (guide,
    "A linear problem").
  - Declared `public` (not exported): the diagnostics `work_summary`, `counters`, `reset_counters!`,
    `read_env_settings!`, the accessors `same_pattern(op, previous)` and `forms(op)`, and the hooks of the matrix-free
    solver used by HyperFEM (`MatrixFreeSolverNS`, `linear_converged`, `linear_iterations`, `linear_indefinite`,
    `set_tolerance!`, `tolerance`, `preconditioner_builds`, `numerical_setup_state`, `numerical_setup_state!`).
  - `work_summary` also gives, per group, whether it qualifies for one element matrix per cell shape (`uniform`) and
    its region, and for the operator the value type, the number of regions and threads, and every part assembled by
    Gridap with where and why (`fallback`; the operator keeps the reasons). `show(op)` prints a one-line summary.
  - Clear errors: `nthreads < 1` in the constructors (before, a `DivideError` at the first assembly), and `mf * x` on a
    `MatrixFreeJacobian` that was not prepared (before, zeros). `eigenvalue_bounds(mf, BlockJacobi())` accepts a
    preconditioner slot (set up at the prepared Jacobian).
  - Messages: the warning of a part assembled by Gridap names the size of its triangulation, without the repeated
    prefix; the errors of fields on different subdomains are all `ArgumentError` and no longer cite the closed issue
    #85; `HFK_DEBUG_LINEAR` says whether it is the residual or the Jacobian.
  - Every boolean `HFK_*` switch accepts `1`/`0`, `true`/`false`, `yes`/`no`, `on`/`off` (before, `HFK_DEBUG_*=true`
    did nothing and `HFK_AFFINE_GEOMETRY=maybe` was taken as on); the guide says when each one is read (some at every
    assembly) and has a "Diagnostics" section. README and docstrings cover complex spaces and fields on different
    subdomains.

- **Skeleton and interface integrals of complex-valued spaces.** They are compiled instead of going to the Gridap
  fallback, in one region (interior penalty, DG) and between regions (fluid–structure interfaces), point by point
  with the real facet kernels on the real and imaginary parts, as volume integrals; they take the linear-map
  and factorised paths as on real spaces (a number inside a skeleton integral is data per facet, so the residual of
  `c * (jump(v) * jump(u))` goes by dual numbers, as on real spaces) and `update` with another wavenumber or coefficient takes the fast path. No element matrix products
  on skeletons (as on real spaces). Performance gate: case `subdomains_cif` (the complex subdomains case with the
  interfaces).

- **Interfaces between fields on different subdomains.** Skeleton and interface integrals whose facets join two
  regions (a fluid–structure interface with the pressure on one side and the displacement on the other) are compiled:
  the facets are grouped by the pair of regions of their cells, the element vector holds the fields of the plus
  region and then those of the minus region, and each side of the integrand is numbered with the fields of its
  region. A field on a side where its space is not defined is zero there, as in Gridap (`jump(s)` on the boundary of
  the subdomain of `s` is `±s`, `mean(s)` is `s/2`), with a warning once per field and side (complex spaces: entry
  above). Submarine-like 2D problem (313 449 dofs, Mac M5 Max, Julia 1.13,
  `HFK_UNIFORM_CELLS=0`), with the interfaces: Jacobian 146 ms (Gridap 752 ms) with 1 thread. Performance gate: cases `subdomains_if` (interfaces) and `subdomains_sweep` (`update` with
  another wavenumber and the Jacobian).

- **Auxiliary data filled only on the cells of each group.** FE functions and Gridap arrays used as data (a normal,
  a previous state) are evaluated only on the cells (or faces) the group integrates: a boundary integral split into
  classes of faces, or an integral across several regions, no longer fills every cell of its triangulation for each
  group. Boundary integral with the normal on 28 faces in 4 classes: 53 696 → 24 128 B per assembly; across two
  regions: 80 544 → 31 264 B.

- **Fields on different subdomains.** A multi-field space whose fields live on different cells (a sub-triangulation
  each, or the same cells in another order) is compiled: the cells are grouped into regions with the same set of
  fields, each region with its own numbering, element size and nonzero positions, and each integral is compiled once
  per region it crosses, with the fields of that region (the integrand renumbered). Volume and boundary integrals, real
  and complex (integrals on skeletons and interfaces between regions: entries above).
  A field used on cells where its space is not defined is an error at construction; `jacobian = :matrixfree`, H(div)
  fields and `nonzero_positions` give clear errors with several regions. With every field on every cell nothing
  changes (one region). Submarine-like 2D problem, P2 triangles, 313 449 dofs, three fields on four regions (Mac,
  Julia 1.13, `HFK_UNIFORM_CELLS=0` as on an unstructured mesh), volume integrals: Jacobian 140 ms (Gridap 711 ms) with 1 thread, 38 ms (706 ms) with 4; complex
  206 ms (1069 ms) and 56 ms (1069 ms). A group `subdomains` in the performance gate (issue #85).

- **`update` and constants.** Integers that are not coefficients (exponents, indices) and booleans are structure:
  another value takes the full path (the compiled kernels are reused); before, the fast path could keep linear maps without
  the entries such a value opens, a wrong result without warning (also for a zero integer coefficient). Complex
  numbers written with integers and integer coefficients are converted to floats when the form is captured, so they
  stay parameters. A safety net checks on the fast path that the linear maps reproduce every term with the new values
  and takes the full path when they do not. Multi-field operators read the Dirichlet values of their field spaces
  without copying the spaces (288 B per assembly with fields of one space type).

- **Linear maps, factorised Jacobians and the matrix-product residual on complex-valued spaces.** The linear-map
  shortcut and the factorised Jacobian are built with complex values (`LinearForm` and `FactorForm` with the value
  type of the spaces; linearity checked with complex random inputs, so a form linear over the reals only does not take
  the linear maps); complex constant vectors and tensors are taken with random values when the positions of the maps
  are found, as real ones (a zero component at construction does not hide a position after `update`, also on real
  spaces); the complex residual on node-contiguous fields is a product node by node with the real and
  imaginary coefficients accumulated together. The real path compiles the same code. Helmholtz Q2 64² with a
  complex k(x) (Mac, Julia 1.13, 1 thread), Jacobian outside the uniform path: 5.0–5.4 ms (Gridap 10.5–10.8 ms;
  unstructured copy 5.1–5.4 vs 14.1–14.6 ms; non-affine mesh 5.3–5.8 vs 9.9–10.2 ms), residual 2.3–2.5 ms (Gridap
  3.2–4.9 ms). Helmholtz 3D, unstructured, 1 thread: Q2 16³ Jacobian 136 ms (Gridap 668 ms), residual 19 ms (52 ms);
  Q3 10³ Jacobian 259 ms (1408 ms), residual 17 ms (56 ms). A complex case in the performance gate (group `complex`).

- **Complex-valued FE spaces.** `KernelOperator` assembles spaces with real shape functions and complex values
  (`vector_type = Vector{ComplexF64}`): the integrand is evaluated once per point in complex arithmetic with real dual
  slots, and the real and imaginary parts of the residual coefficients and of the tangent are contracted with the real
  element kernels, which are not changed (the real path compiles the same code). The Jacobian on node-contiguous
  fields is a matrix product with the real and imaginary parts interleaved by rows (one real product per block).
  Gridap's bilinear convention. Complex numbers in volume integrals and complex scalars multiplying integrals are
  parameters (`update` with another wavenumber takes the fast path). The uniform Jacobian groups (one element matrix
  per cell shape) work with complex values. Real spaces keep accepting complex data reduced to real values inside the
  integrand; a complex integrand on real spaces, a real unknown for a complex operator and a real `b` or `A` are clear
  errors. Helmholtz Q2 64² (Mac, Julia 1.13, 1 thread), Jacobian outside the uniform path: 7.7–8.3 ms with k(x) on
  the Cartesian mesh (Gridap 10.5–10.7 ms), 7.7–8.3 ms on its unstructured copy (Gridap 14.0–14.2 ms), 8.2–8.8 ms on
  a non-affine mesh (Gridap 9.9–10.0 ms); on the uniform path 0.22 ms (Gridap 1.2 ms). Not yet for complex spaces: the matrix-free Jacobian, H(div) fields (clear errors).
- **One element matrix per cell shape.** When the cells of a Jacobian group are translates of at most 8 shapes
  (detected once from the node coordinates, with the round-off tolerance of the affine-cell detection) and the
  integrand reads only test and trial functions and numbers (no unknown, no data that changes from cell to cell),
  the element matrix of each shape is computed on one cell at every assembly (so it follows `update`) and added at
  the positions of every cell, on one task. Gridap does the same on Cartesian grids with constant coefficients,
  where the compiled Jacobian was slower (2D Q2 64², 1 thread: 3.55 ms, Gridap 1.01 ms → 0.10 ms; 3D Q2 24³:
  260 → 3.3 ms, Gridap 40 ms; 3D Q1 24³: 21 → 0.25 ms, Gridap 2.4 ms; P2 tetrahedra 12³: 20 → 0.31 ms; Mac M5 Max,
  Julia 1.13). It also applies to unstructured copies of such meshes and to simplexified ones. Results change at
  round-off level and no longer depend on the number of threads on this path. `HFK_UNIFORM_CELLS=0` disables it.
- **A field on other cells no longer fails.** A multi-field space with a field whose space lives on other cells than
  the first field (a sub-triangulation, or the same cells in another order) made `KernelOperator` fail
  (`BoundsError`) or, with as many cells, assemble a wrong matrix without warning, and `KernelFunctional` read out of
  bounds. The operator now compiles them by regions ("Fields on different subdomains" above), and a functional of them
  too (first entry).
- **p-multigrid transfers without tasks on one thread.** `prolongate!`/`restrict!` no longer spawn a task for a
  colour handled by one chunk (they allocated ~8 KB per call with one thread).
- **Docs:** after changing a value the form uses (a number in it, or a value read inside one of its functions), call
  `update`; the compiled operator may keep the previous value until then.

## 0.2.6

- **Factorised Jacobians.** A Jacobian term of the form c·W(N(A, B)), with A depending only on the test function,
  B only on the trial function, N one of ⋅, ⊙, * and c, W multipliers and divisors that depend on the state (sums
  and signs distributed), is assembled from T[i, j] = c·W(N(∂A/∂s_i, ∂B/∂r_j)) with one level of dual numbers,
  seeded only on the slots of the factors, instead of nested dual numbers over all slots. Groups the linear maps
  already take are unchanged; a group that does not take this form keeps the nested path, and the generated code is
  checked at construction against the integrand at random points and parameters (falls back if it does not match).
  On the stabilised P1–P1 aorta (HyperFEM CFD, 1 thread) the Jacobian goes from 1.02 s to 0.24 s (Gridap: 0.68 s;
  4 threads: 0.285 → 0.066 s) and a time step from 1.93 to 1.17 s; construction takes +2 % and the first step
  compiles less (cold start to the second step: 85 → 81 s). Mac M5 Max, Julia 1.13.0. `HFK_FACTORISE=0` disables it;
  `HFK_DEBUG_FACTORISE=1` prints the reason when a group is not factorised.

- **Sparsity pattern by field blocks, as Gridap.** The Jacobian stored every (test, trial) pair of the local dofs of
  every cell, also for pairs of fields that no term couples. It now stores a block only on the cells (and facets)
  of the integrals that couple the two fields, decided from the structure of the captured form: the pattern is
  Gridap's (colptr and rowval equal in the tests). Unstabilised Stokes loses the pressure–pressure block, and
  couplings on a subdomain or a boundary reserve only those cells. `update` keeps the pattern when the new form
  fits in it (a lost block keeps the matrices of the driver) and builds a new one when a block is added: a matrix
  allocated before must be allocated again, and `jacobian!` now compares the structure of a matrix it has not seen
  (once per matrix) and refuses one with another pattern, also when the number of nonzeros is the same. With a
  Gridap-assembled (fallback) part the pattern keeps every block on every cell. A block without a term has no
  stored diagonal, as in Gridap (ILU/SOR on such a block fail). Building the pattern costs the same as before
  (elasticity Q1 40³: 0.517 → 0.511–0.520 s; u–p Q1–Q1 30³: 0.322–0.326 s both, nnz −7 %; Mac M5 Max, 4 threads).
- **Cheaper `update` on small problems.** The values of the linear maps are re-evaluated at every `update` (exactly,
  as before) without dynamic dispatch: the slot counts and the kind reach the dual-number evaluation as type
  parameters. On HyperFEM's simulation tests (a few cells, two `update`s per load or time step) the compiled backend
  is up to 25 % faster than with 0.2.5 (none slower) and on par with Gridap on `ViscoElastic`, where it was 12–24 %
  slower (Mac M5 Max, Julia 1.13.0, 1 and 4 threads). The first construction of an operator may take a little longer
  (the specialised evaluation is compiled: +5 % on a coupled u–φ Q2–Q1 form, unchanged on elasticity Q2).
- **Fewer tasks for small meshes.** FE functions and functions of the coordinates in the form are filled with at
  least `HFK_AUX_WORK_PER_TASK` quadrature points per task (default 512): no task below twice that, one per thread
  from `512 × nthreads` points on, as before. Volume and boundary groups only; skeleton groups, auxiliary data
  evaluated by Gridap and `update_states!` are unchanged.

## 0.2.5

- **Symmetric tensors in the linear maps.** The number of components of a state input or parameter was taken as
  `length(T)`, which for `SymTensorValue{D}` is D² while the value stores D(D+1)/2 entries (and
  `SymTracelessTensorValue` one less). Building the unit inputs threw, so every residual with the symmetric
  gradient `ε(u)` (linear elasticity) was assembled by Gridap through the hybrid fallback, and a traceless
  constant sent the whole form there. The linear maps now use the independent components, in the storage order
  of `x.data`.
- **No allocation in repeated assemblies with one thread.** The element buffers of each task (and the local
  dof vectors of FE functions in the form) are kept in the compiled groups (`GroupWork`) and reused, shared by
  the groups `update` rebinds; the Dirichlet values are gathered into a vector of the operator; with one thread
  (or one chunk) no task is spawned. `residual!` and `jacobian!` then allocate nothing when the auxiliary data
  is evaluated by the engine (FE functions, functions of x); with threads only the tasks allocate, a fixed amount
  per call. An operator is not reentrant: the same operator, or operators `update` derived from it (they share
  the buffers), must not be assembled from two tasks at the same time.
- `HFK_MATRIX_PRODUCTS`, `HFK_WORK_PER_TASK` and `HFK_POINT_BLOCK` are read when the package is loaded
  (`__init__`), not frozen at precompilation; `HyperFEMKernels.read_env_settings!()` reads them again (for
  operators built afterwards: the block size of an operator's buffers is fixed when it is built). A value
  that is not a boolean or an integer gives a warning and the default.
- `update`: the structural signature records which auxiliary data share a slot. Gridap arrays that are equal
  in one capture and different in the next (e.g. gradients of two functions of x built from closures of the
  same type, `∇(CellField(make(Λ), Ω))`, with equal captured values at `Λ = 0`) no longer make `update` fail
  with "the weak form changed its structure": the form is compiled again. The same for operations: two
  closures of the same type with equal captures share one slot; the signature records it.
- Documented: on a `CartesianDiscreteModel` with a nonlinear `map` in 3D, Gridap's boundary faces are affine
  while the cells are trilinear; the kernel integrates on the faces of the cells and agrees with Gridap on
  the unstructured copy of the model (test added).
- **Functions of the coordinates compiled.** `CellField(f, Ω)`, a Julia function `f` used directly in the
  weak form (`f * v`, `Operation(g)(f, uh)`), on volume, boundary, skeleton and subdomain triangulations,
  are read as a new auxiliary leaf (`CoordArray`) and evaluated by the engine: `f(x)` at Gridap's physical
  quadrature points (read once per group after checking them against the group's geometry, so that a
  function discontinuous on a face gives Gridap's values), only on the cells or faces the group
  integrates, with the operations above them compiled into the integrand. Before, they were evaluated cell by cell through Gridap's lazy
  arrays (e.g. `∫(2 * cfun * H(uf) * v)dΩ` on 64 000 hexahedra, one thread: 47 MB and ~11 ms per assembly).
  A group whose geometry does not reproduce Gridap's points keeps Gridap's array (same values;
  `HFK_DEBUG_COORD=1` prints why). Not yet by the engine: `∇(CellField(f, Ω))` and functions of x
  passed to `update_states!` (still Gridap's arrays).
- `update`: the type of a function of the coordinates is part of the structure; the same function, or a
  closure of the same type with other captured values, is rebound (the new values are used), another
  type compiles again (documented in `update` and the README).
- **Geometry once per cell on affine cells.** At construction each cell is checked for an affine map (every
  node on the affine map through the Jacobian at one point: simplices of order 1, rectangles,
  parallelograms and parallelepipeds — also in unstructured meshes —, straight-sided higher-order cells);
  on those cells the kernels compute `Jt`, `inv(Jt)` and the measure once and reuse them at every
  quadrature point (residual, Jacobian, matrix-free `prepare!`, skeletons, functionals, FE functions in
  the form, `update_states!`). Curved or deformed cells keep the per-point computation; results change only
  by round-off. `HFK_AFFINE_GEOMETRY=0` (read when the package is loaded) disables it.

## 0.2.4

- **Gridap 0.20**: Gridap 0.19 is no longer supported (`[compat] Gridap = "0.20"`). H(div)
  (Raviart–Thomas) spaces are read from the cell basis of Gridap 0.20, where the sign flips are a diagonal
  change of basis per cell. The rest of the engine needed no change.

## 0.2.3

- Second derivatives (`∇∇`, `Δ`) on skeleton integrals: `jump(∇∇(u))`, `mean(∇∇(u))`, `mean(Δ(u))`, … of
  the unknown, test and trial functions are compiled by the facet kernels (C⁰ interior-penalty terms,
  Hessian-jump regularisations ⟦∇∇u⟧:⟦∇∇v⟧), with the Hessian push-forward of each side (its Jt⁻¹ and the
  curvature of its cell map: exact on non-affine quadrilaterals and hexahedra); residual, assembled and
  matrix-free Jacobian. They no longer send the skeleton to the Gridap fallback.
- `KernelFunctional` evaluates skeleton integrals with the facet kernels (energies of jump penalties such
  as `½ ∫ c ⟦∇u⟧:⟦∇u⟧ dΛ` and `½ ∫ c ⟦∇∇u⟧:⟦∇∇u⟧ dΛ`, used by the Armijo line search; `:min`/`:max` over the
  facet points). Before, those terms were summed by the Gridap fallback.

## 0.2.2

- p-multigrid preconditioner `PMultigrid` for `MatrixFreeSolver`: nested Lagrangian levels on the same mesh
  (Q2 → Q1, Q3 → Q1, Q3 → Q2 → Q1), Chebyshev smoothing (`Chebyshev`, default degree 2) on the matrix-free
  working order, assembled coarse level with its own solver (e.g. one GAMG V-cycle); the coarse operators are
  rediscretised from the Newton's forms at the injected state, and the levels follow load steps (`update`) and
  the Dirichlet projection.
- Transfers between nested spaces: `Prolongation`, `prolongate!`, `restrict!` (exact transpose), `inject!`.
- Nodal blocks from the stored point tangents (`block_diagonal!` route `:tangents`, ×3.5 cheaper than the
  element pass), also for `BlockJacobi`.
- `preconditioner_ok`: a non-finite tangent, a singular nodal block or an indefinite tangent makes the linear
  solve fail at once (no exception), so the Newton cuts back.
- Order-3 tensor-product tables and matrix-free product tested in CI.

## 0.2.1

- Second derivatives of the unknown, test and trial functions (`∇∇(u)`, `∇(∇(u))`, `Δ(u)`) compiled by
  the kernels, with Gridap's layout; exact on non-affine quadrilaterals and hexahedra (curvature of the
  cell map, where Gridap's `∇∇` is not defined); residual, assembled Jacobian and matrix-free Jacobian;
  `∇∇` of FE functions that are not the unknown read from their nodal values. `∇∇` on skeleton
  integrals and of H(div) fields goes to the Gridap fallback.
- Hybrid fallback by triangulation: an integral the engine cannot translate (e.g. `∇(u*w)`) sends only
  the integrals of its triangulation to Gridap, not the whole weak form.
- Cheap `update`: forms with the structure of the operator's (same measures, operations and constants
  up to their values, same FE functions) rebind the compiled groups — nothing is compiled or allocated
  per cell per load step; `HFK_CHECK_REBIND=1` checks the fast path against a full compilation. The
  same for `KernelFunctional`.
- Numbers of the integrand are read as parameters also on simplexified meshes; `HFK_DEBUG_LINEAR` is
  read at run time.

## 0.2.0

- `KernelOperator(…; jacobian = :matrixfree)`, `MatrixFreeSolver` (Krylov.jl) with the preconditioner
  slots `LaggedAssembled` and `BlockJacobi`, `KernelFunctional`; lazy sparsity pattern
  (`sparsity_pattern`, `nonzero_positions`; `op.A0`/`op.nzpos` removed).
