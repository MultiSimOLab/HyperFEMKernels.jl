# Introspection for the deterministic performance checks (test/test_perf_invariants.jl) and the performance gate
# (benchmark/gate): which path each group takes, and counters of the work done by operator-level calls. Not exported.
#
# The counters are incremented by operator-level calls (construction, `update`, pattern build, code generation,
# assemblies of the Gridap part), never inside the loops over cells or points.

const COUNTER_NAMES = (:update_fast, :update_full, :patterns_built, :codegen, :linear_maps_evaluated, :fallback_assemblies,
                       :factorise_errors)
const COUNTERS = NamedTuple{COUNTER_NAMES}(ntuple(_ -> Threads.Atomic{Int}(0), length(COUNTER_NAMES)))

"Increment the counter `name` (one of `COUNTER_NAMES`)."
@inline bump!(name::Symbol) = (Threads.atomic_add!(getfield(COUNTERS, name), 1); nothing)

"""
    HyperFEMKernels.counters() -> NamedTuple

Work done since the last `reset_counters!()` (process-wide, all operators):

- `update_fast`, `update_full`: calls of `update` that rebound the groups (same structure) or compiled them again;
- `patterns_built`: sparsity patterns built (construction, `update` with a new pattern, first assembled use of a
  matrix-free operator);
- `codegen`: functions generated (element kernels, linear maps, state updaters);
- `linear_maps_evaluated`: values of the linear maps of a group evaluated again in `update` (one per group with
  linear maps and rebind);
- `fallback_assemblies`: assemblies of a part of the weak form by Gridap (hybrid fallback);
- `factorise_errors`: Jacobian groups whose factorisation check threw an error (they keep the nested dual numbers;
  a form outside the accepted ones does not count here).
"""
counters() = NamedTuple{COUNTER_NAMES}(map(c -> c[], values(COUNTERS)))

"Set every counter of `counters()` to zero."
reset_counters!() = (foreach(c -> (c[] = 0), values(COUNTERS)); nothing)

"Function generated at run time from the expression `ex` (counted by `counters().codegen`)."
generated(ex) = (bump!(:codegen); RuntimeGeneratedFunction(@__MODULE__, @__MODULE__, ex))

"""
    HyperFEMKernels.work_summary(op) -> NamedTuple

What the operator does, for checks that do not depend on timings:

- `groups`: one entry per compiled group, `(kind, group, domain, cells, points, path, uniform, region)` with `kind`
  `:residual` or `:jacobian`, `domain` `:volume`, `:boundary` or `:skeleton`, `cells` the integration cells (facets
  on a skeleton), `points` the quadrature points per cell, `path` `:linear_maps` (coefficients from linear maps of
  the state inputs), `:factorised` (Jacobian: test factor × trial factor, `factorforms.jl`) or `:duals` (dual
  numbers: one level for a residual, nested for a Jacobian), `uniform` whether the group qualifies for one element
  matrix per geometry class (taken by Jacobian groups whose fields have no dof signs, when `HFK_UNIFORM_CELLS` is
  on) and `region` the region of its cells (the plus
  side on a skeleton);
- `fallback_residual`, `fallback_jacobian`: number of triangulations assembled by Gridap;
- `fallback`: one entry per part assembled by Gridap, `(kind, location, why)`;
- `value_type`: `Float64` or `ComplexF64`; `regions`: number of regions (cells grouped by the fields they carry; 1
  when every field is on every cell, 0 when the whole form is assembled by Gridap or the spaces have no cells); `nthreads`;
- `jacobian`: `:assembled` or `:matrixfree`;
- `nnz`, `pattern_bytes`: nonzeros of the sparsity pattern and bytes of the pattern and positions (`-1` when the
  pattern is not built, as for a matrix-free operator never assembled).
"""
function work_summary(op::KernelOperator)
    groups = NamedTuple{(:kind, :group, :domain, :cells, :points, :path, :uniform, :region),Tuple{Symbol,Int,Symbol,Int,Int,Symbol,Bool,Int}}[]
    Dc = num_cell_dims(get_triangulation(field_spaces(op.U)[1]))
    for (kind, gs) in ((:residual, op.rgroups), (:jacobian, op.jgroups)), (i, g) in enumerate(gs)
        domain = g isa SkeletonGroup ? :skeleton : num_cell_dims(g.trian) == Dc ? :volume : :boundary
        cells = g isa SkeletonGroup ? length(g.facets) : count(!iszero, g.cellmap)
        push!(groups, (kind=kind, group=i, domain=domain, cells=cells, points=g.geo.np,
                       path=g.lin === nothing ? :duals : g.lin isa FactorForm ? :factorised : :linear_maps,
                       uniform=is_uniform(g), region=g isa SkeletonGroup ? Int(g.skel.pair[1]) : g.region))
    end
    p = op.pattern
    built = p.A0 !== nothing
    pbytes = built ? Base.summarysize(p.A0) + sum(sizeof, p.nzpos; init=0) + sum(sd -> sizeof(sd.nzpos), op.skel; init=0) : -1
    fb = op.fallback
    parts = [(kind=k, location=fallback_where(t), why=strip_prefix(w)) for (k, ts, ws) in ((:residual, fb.rtrians, fb.rwhy), (:jacobian, fb.jtrians, fb.jwhy))
             for (t, w) in zip(ts, ws)]
    (groups=groups, fallback_residual=length(fb.rtrians), fallback_jacobian=length(fb.jtrians), fallback=parts,
     value_type=value_type(op), regions=length(op.regions), nthreads=op.nthreads,
     jacobian=op.jacobian, nnz=built ? nnz(p.A0) : -1, pattern_bytes=pbytes)
end

"""
    HyperFEMKernels.same_pattern(op, previous) -> Bool

Whether `op` shares the sparsity pattern of `previous` (an operator from `update(previous, …)` keeps it unless the
parts assembled by Gridap changed), so a matrix allocated for `previous` can be reused.
"""
same_pattern(op::KernelOperator, previous) = previous isa KernelOperator && op.pattern === previous.pattern

matches_pattern(A::SparseMatrixCSC, op::KernelOperator) = (build_pattern!(op); has_pattern(A, op.pattern))
matches_pattern(::MatrixFreeJacobian, ::KernelOperator) = true

"""
    HyperFEMKernels.forms(op) -> (res, jac)

The residual and Jacobian forms the operator was built (or updated) with.
"""
forms(op::KernelOperator) = (op.res, op.jac)

function Base.show(io::IO, op::KernelOperator)
    Us = field_spaces(op.U)
    nf = length(Us)
    print(io, "KernelOperator(", nf, nf == 1 ? " field, " : " fields, ", sum(num_free_dofs, Us), " dofs, ",
          value_type(op), ", ", length(op.rgroups), " residual + ", length(op.jgroups), " Jacobian groups")
    length(op.regions) > 1 && print(io, ", ", length(op.regions), " regions")
    nfb = length(op.fallback.rtrians) + length(op.fallback.jtrians)
    nfb > 0 && print(io, ", ", nfb, nfb == 1 ? " part" : " parts", " assembled by Gridap")
    op.jacobian === :matrixfree && print(io, ", matrix-free")
    op.condensation === nothing || print(io, ", ", length(op.condensation.slaves), " constrained dofs")
    print(io, ")")
end
