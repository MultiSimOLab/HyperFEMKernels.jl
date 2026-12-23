# Affine operators: the matrix and the vector of a linear problem a(u, v) = l(v), as Gridap's `AffineFEOperator`.
#
# The vector is b = l − K_fD u_D: the load `l` (the residual groups of an operator whose residual is `l`) minus the
# Jacobian of `a` applied to the Dirichlet values (the lift), computed in the same pass as the matrix: after the
# element matrix of a cell with Dirichlet trial dofs, and before it is scattered, `Ke[test, dir] * u_D` is
# subtracted from the free test rows of the cell (`lift_cell!`; a facet matrix of a skeleton or an interface: its four
# blocks, `lift_facet!`). Parts assembled by Gridap are lifted by Gridap (`fallback_affine!`). The lift uses only the bilinear form, so it is
# linear in u_D (nothing is conjugated, as in Gridap), unlike −r(0) of the residual of `a − l`, which evaluates `a`
# at the Dirichlet values (a `'` on the trial function conjugates them on complex spaces). `jacobian!` passes
# `nothing` instead of a lift and is unchanged.

"Residual of the operator inside an `AffineKernelOperator`: the load `l(v)` (a callable struct, not a closure)."
struct AffineResidual{L}
    l::L
end
(r::AffineResidual)(u, v) = r.l(v)
(r::AffineResidual{Nothing})(u, v) = DomainContribution()          # no load: b = −K_fD u_D
"Jacobian of the operator inside an `AffineKernelOperator`: the bilinear form `a(du, v)`."
struct AffineJacobian{A}
    a::A
end
(j::AffineJacobian)(u, du, v) = j.a(du, v)
(j::AffineJacobian{Nothing})(u, du, v) = DomainContribution()     # no bilinear form: a load-only operator

"""
Dirichlet lift of an assembly: the vector `b` it is subtracted from and, per region, whether each cell (column of
the numbering of the region) has a Dirichlet trial dof. Mutable, so that it is passed by reference to the groups
(called with dynamic dispatch, as the operator) and `b` is set without allocating at every assembly.
"""
mutable struct DirichletLift{V<:AbstractVector}
    b::V
    const masks::Vector{Vector{Bool}}
end

"Per region, whether each cell has a Dirichlet trial dof of some field (computed once per operator)."
function dirichlet_masks(regions::Vector{Region})
    map(regions) do r
        mask = zeros(Bool, region_ncells(r))
        for fl in r.fields, c in axes(fl.trial_ids, 2), j in 1:fl.nd
            fl.trial_ids[j, c] < 0 && (mask[c] = true)
        end
        mask
    end
end

# entries K[test i, trial j] of an element matrix, from its storage
"`KeT[j, i]`: an element matrix stored transposed (trial, test), real or complex."
@inline entry(KeT::AbstractMatrix, j::Int, i::Int) = @inbounds KeT[j, i]
"Complex element matrix with the real and imaginary parts interleaved by rows (`K2`, see `SplitWork`)."
struct InterleavedEntries
    K2::Matrix{Float64}
end
@inline entry(E::InterleavedEntries, j::Int, i::Int) = @inbounds complex(E.K2[2j-1, i], E.K2[2j, i])
"Class `k` of the element matrices of a uniform group (`g.Ke`, in the order of the positions: entry `i + (j - 1) ndl`)."
struct ClassEntries
    Ke::Matrix{Float64}
    k::Int
    ndl::Int
end
@inline entry(E::ClassEntries, j::Int, i::Int) = @inbounds E.Ke[i+(j-1)*E.ndl, E.k]
"The same on complex spaces: real parts in column `k`, imaginary parts in column `nc + k`."
struct SplitClassEntries
    Ke::Matrix{Float64}
    k::Int
    nc::Int
    ndl::Int
end
@inline entry(E::SplitClassEntries, j::Int, i::Int) = (e = i + (j - 1) * E.ndl; @inbounds complex(E.Ke[e, E.k], E.Ke[e, E.nc+E.k]))

"""
Subtract the element matrix `E` (`entry`) of cell `sc` of region `region` applied to its Dirichlet values from the
free test rows of the lift vector; nothing for `lift = nothing` (`jacobian!`) or a cell without Dirichlet trial dofs.
"""
@inline lift_cell!(::Nothing, E, fields, dvals, sc, region) = nothing
@inline function lift_cell!(lift::DirichletLift, E, fields::Vector{FieldLayout}, dvals, sc::Integer, region::Int)
    @inbounds lift.masks[region][sc] || return nothing
    lift_block!(lift.b, E, fields, sc, 0, fields, sc, 0, dvals)
end

"""
The same for a facet matrix (`(ndl⁺ + ndl⁻)²`, the plus side first): its four blocks (plus/minus trial × plus/minus
test), each side with the fields and the cell of its region (`pair`); nothing when neither cell has Dirichlet dofs.
"""
@inline lift_facet!(::Nothing, E, fp, fm, dvals, cp, cm, ndl, pair) = nothing
@inline function lift_facet!(lift::DirichletLift, E, fp::Vector{FieldLayout}, fm::Vector{FieldLayout}, dvals, cp::Integer,
                             cm::Integer, ndl::Int, pair::NTuple{2,Int})
    @inbounds (lift.masks[pair[1]][cp] || lift.masks[pair[2]][cm]) || return nothing
    b = lift.b
    lift_block!(b, E, fp, cp, 0, fp, cp, 0, dvals); lift_block!(b, E, fp, cp, 0, fm, cm, ndl, dvals)
    lift_block!(b, E, fm, cm, ndl, fp, cp, 0, dvals); lift_block!(b, E, fm, cm, ndl, fm, cm, ndl, dvals)
    nothing
end

"""
One block of the lift: the trial dofs of `fus` on cell `cu` (local dofs from `su` in `E`) that are Dirichlet, times
their values, subtracted from the free test rows of `fvs` on cell `cv` (local dofs from `sv`).
"""
@inline function lift_block!(b, E, fus::Vector{FieldLayout}, cu::Integer, su::Int, fvs::Vector{FieldLayout}, cv::Integer, sv::Int, dvals)
    for fu in fus
        dv = dvals[fu.field]
        for jj in 1:fu.nd
            idu = @inbounds fu.trial_ids[jj, cu]
            idu < 0 || continue
            ud = @inbounds dv[-idu]
            for fv in fvs
                off = fv.test_off
                @inbounds for ii in 1:fv.nd
                    idv = fv.test_ids[ii, cv]
                    idv > 0 && (b[off+idv] -= entry(E, su + fu.loc + jj, sv + fv.loc + ii) * ud)
                end
            end
        end
    end
    nothing
end

"Dirichlet lift of a uniform group, from its class matrices, for the cells with Dirichlet trial dofs (calling task)."
lift_uniform!(::Nothing, op, g, dvals) = nothing
function lift_uniform!(lift::DirichletLift, op::KernelOperator, g::Group, dvals)
    reg = group_region(op, g)
    fields, ndl, mask = reg.fields, reg.ndl, lift.masks[g.region]
    class, cells, cellmap = g.class, g.ucells, g.cellmap
    nc = length(g.reps)
    for i in eachindex(cells)
        sc = @inbounds cellmap[cells[i]]
        @inbounds mask[sc] || continue
        lift_cell!(lift, class_entries(g, @inbounds(class[i]), nc, ndl), fields, dvals, sc, g.region)
    end
    nothing
end
@inline class_entries(g::Group, k, nc, ndl) = ClassEntries(g.Ke, k, ndl)
@inline class_entries(g::SplitGroup, k, nc, ndl) = SplitClassEntries(g.Ke, k, nc, ndl)

"""
    AffineKernelOperator(a, l, U, V; nthreads = Threads.nthreads(), linear_maps = true, cache_aux = false,
                         jacobian = :assembled, constraints = nothing, slave_diagonal = nothing)

Compiled operator of the linear problem `a(u, v) = l(v)`, with Gridap's names and semantics (`AffineFEOperator`):
`allocate_matrix_and_vector(op)` returns `(A, b)`, and `assemble_matrix_and_vector!(A, b, op)` assembles the matrix
`A = K` of `a(du, v)` and the vector `b = l − K_fD u_D`, with the Dirichlet values `u_D` read from `U` at the call
(write new values into `U` in place with `Gridap.FESpaces.TrialFESpace!(U, g)`, not exported by Gridap, and assemble
again). The lift is linear in `u_D`: nothing is
conjugated on complex spaces, also with a `'` on the trial function (`∇(du)'`). `l = nothing`: no load,
`b = −K_fD u_D`. `a = nothing`: a load-only operator (no matrix; the sparsity pattern is not built), for
`assemble_vector!` and `update(op, l)`.
`assemble_matrix!(A, op)` assembles `K` only and `assemble_vector!(b, op)` the load `l` only (no lift, as Gridap's
`assemble_vector`). `update(op, a, l)`: new forms of the same structure take the fast path of `update` on
`KernelOperator`; `update(op, l)`: a new load only, `a` not read again (see `update`). Real and complex-valued spaces
(`vector_type = Vector{ComplexF64}`), one or several fields, fields on different subdomains; volume, boundary, skeleton
and interface integrals (the lift of a facet matrix covers its four blocks, plus and minus sides as trial and as test),
H(div) fields (the lift runs on the matrix with the dof signs applied; skeleton terms of H(div) fields are assembled by
Gridap), the linear-map, factorised and uniform-cell
paths of the Jacobian, threads. Parts of `a` or `l` that the engine cannot compile (hybrid fallback, or spaces it does
not support) are assembled by Gridap on their triangulations with Gridap's own lift (`collect_cell_matrix_and_vector`),
so nothing is counted twice. The vector costs the load and, on the cells and facets with Dirichlet dofs, one product of
their element matrix already computed for `A`. A repeated `assemble_matrix_and_vector!` with one thread allocates
nothing when the auxiliary data is evaluated by the engine and nothing is assembled by Gridap.

`constraints` (as in `KernelOperator`): `assemble_matrix_and_vector!` gives the condensed system, `Ā = Cᵀ K C` (slave
rows and columns with only a diagonal) and `b̄ = Cᵀ (b − K x⁰)`, where `x⁰` holds the Dirichlet part of the slaves;
`A \\ b` gives zero slaves and `fill_slaves!(x, op)` their values. `assemble_matrix!` gives `Ā` and `assemble_vector!`
`Cᵀ l`.

`jacobian = :matrixfree` is an error: the lift needs the Dirichlet columns of the matrix. For a matrix-free solve
use a `KernelOperator` of the residual `a(u, v) − l(v)` with `jacobian = :matrixfree` (real spaces).

Not reentrant, as `KernelOperator`: the same operator, or two operators derived from it by `update` (they share the
element buffers and the lift), must not be assembled from two tasks at the same time (each assembly is threaded
internally).

The compiled `KernelOperator` (residual `l`, Jacobian `a`) is the field `op.op`; `sparsity_pattern(op)`,
`HyperFEMKernels.work_summary(op)`, `HyperFEMKernels.same_pattern(op, previous)` and `HyperFEMKernels.forms(op)`
(`(a, l)`) read it.
"""
struct AffineKernelOperator{A,L,O<:KernelOperator,T} <: AbstractAffineKernelOperator
    a::A
    l::L
    op::O
    x0::Vector{T}                          # zeros: the point at which the Jacobian (independent of it) is assembled
    masks::Vector{Vector{Bool}}            # cells with Dirichlet trial dofs, per region (`dirichlet_masks`)
    lift::DirichletLift{Vector{T}}         # shared by the operators `update` derives (not reentrant, as `KernelOperator`)
end

function AffineKernelOperator(a, l, U::FESpace, V::FESpace; nthreads::Int=Threads.nthreads(), linear_maps::Bool=true,
                              cache_aux::Bool=false, jacobian::Symbol=:assembled, constraints=nothing, slave_diagonal=nothing)
    jacobian === :assembled ||
        throw(ArgumentError("HyperFEMKernels: AffineKernelOperator assembles its matrix (jacobian = :assembled; got :$jacobian): " *
                            "the Dirichlet lift needs the matrix. For a matrix-free solve use " *
                            "KernelOperator((u, v) -> a(u, v) - l(v), (u, du, v) -> a(du, v), U, V; jacobian = :matrixfree)"))
    check_arity(a, l)
    op = KernelOperator(AffineResidual(l), AffineJacobian(a), U, V; nthreads, cache_aux, linear_maps, constraints, slave_diagonal)
    x0 = zero_initial_guess(op)
    masks = dirichlet_masks(op.regions)
    AffineKernelOperator(a, l, op, x0, masks, DirichletLift(similar(x0, 0), masks))
end

"""
    update(op::AffineKernelOperator, a, l) -> AffineKernelOperator

The operator of new forms `a`, `l` on the same spaces: the fast path of `update` when they have the structure of the
previous ones (another coefficient, frequency or load), a new compilation otherwise (see `update` on `KernelOperator`).
"""
function update(op::AffineKernelOperator, a, l)
    check_arity(a, l)
    kop = update(op.op, AffineResidual(l), AffineJacobian(a))
    AffineKernelOperator(a, l, kop, op.x0, op.masks, op.lift)    # regions (and masks) are kept by `update`
end

"""
    update(op::AffineKernelOperator, l) -> AffineKernelOperator

The operator of a new load `l` with the same bilinear form, which is not read again: its groups, linear maps, matrices
of the uniform cells, sparsity pattern and lift are kept (a value changed inside `a` needs `update(op, a, l)`). The
load takes the fast path when it has the structure of the previous one; a load of another structure compiles only its
own groups. The results are those of `update(op, a, l)`, bit for bit. When only data read by the load changes in
place (the values of an FE function, the Dirichlet values of `U`, a `CellState`), no `update` is needed:
`assemble_vector!(b, op)` reads them at every call, without allocating.
"""
function update(op::AffineKernelOperator, l)
    check_arity(op.a, l)
    kop = update_residual(op.op, AffineResidual(l))
    AffineKernelOperator(op.a, l, kop, op.x0, op.masks, op.lift)
end

"A load-only operator (`a = nothing`) has no matrix: an `ArgumentError` for the calls that need one."
check_matrix_form(op::AffineKernelOperator) = op.a === nothing &&
    throw(ArgumentError("HyperFEMKernels: this AffineKernelOperator has no bilinear form (a = nothing), so it has no matrix: " *
                        "assemble the load with assemble_vector!(b, op), change it with update(op, l), or give a bilinear form " *
                        "with update(op, a, l)"))

"Whether `f` has a method that takes `n` positional arguments."
takes(f, n::Int) = any(m -> m.nargs - 1 == n || (m.isva && m.nargs - 2 <= n), methods(f))
"""
The forms of an affine problem have the arities of Gridap's: `a(u, v)` and `l(v)` (or `nothing`). Checked when the
operator is built or updated, so that a swapped or missing form (`update(op, a)` meant as a new bilinear form) is a
clear error at once, not a part assembled by Gridap that fails later.
"""
function check_arity(a, l)
    a === nothing || takes(a, 2) ||
        throw(ArgumentError("HyperFEMKernels: the bilinear form of an AffineKernelOperator is a function a(u, v) (or nothing)"))
    l === nothing || takes(l, 1) ||
        throw(ArgumentError("HyperFEMKernels: the load of an AffineKernelOperator is a function l(v) (or nothing); " *
                            "update(op, l) changes the load only, update(op, a, l) both forms"))
    nothing
end

"`(A, b)`: the sparse matrix (pattern of `a`) and the vector of `op`, of its value type (`Float64` or `ComplexF64`)."
Algebra.allocate_matrix_and_vector(op::AffineKernelOperator) =
    (check_matrix_form(op); (allocate_jacobian(op.op, op.x0), allocate_residual(op.op, op.x0)))

"""
    assemble_matrix_and_vector!(A, b, op::AffineKernelOperator) -> (A, b)

`A = K` (the matrix of `a`) and `b = l − K_fD u_D` in one pass over the cells (see `AffineKernelOperator`).
"""
function FESpaces.assemble_matrix_and_vector!(A::SparseMatrixCSC, b::AbstractVector, op::AffineKernelOperator)
    kop, x = op.op, op.x0
    check_matrix_form(op)
    check_assembly_types(kop, b, x)
    build_pattern!(kop)
    check_matrix(A, kop.pattern)
    check_assembly_types(kop, A, x)
    dvals = refresh_dirichlet_values!(kop)                 # once, for the load and the lift
    fill!(b, 0.0)
    for g in kop.rgroups                                   # the compiled load l (zero without one)
        run_cells!(Val(:res), b, nothing, kop, g, x, dvals)
    end
    fill!(nonzeros(A), 0.0)
    lift = lift_for(op, b)
    for g in kop.jgroups
        run_cells!(Val(:jac), lift, nonzeros(A), kop, g, x, dvals)
    end
    fallback_affine!(A, b, op)
    c = kop.condensation
    c === nothing || condense_affine!(A, b, kop, c, dvals)
    (A, b)
end

"The condensed system of an affine operator: `b ← Cᵀ (b − A x⁰)` with `x⁰` the Dirichlet part of the slaves, then `A`."
function condense_affine!(A::SparseMatrixCSC, b::AbstractVector, kop::KernelOperator, c::Condensation, dvals)
    x0 = fill_slaves!(fill!(c.xf, 0), c, dvals, false)      # zero masters: only the Dirichlet part
    nz, rv, cp = nonzeros(A), rowvals(A), SparseArrays.getcolptr(A)
    @inbounds for s in c.slaves
        v = x0[s]
        iszero(v) && continue
        for q in cp[s]:cp[s+1]-1
            b[rv[q]] -= nz[q] * v
        end
    end
    condense_vector!(b, c)
    condense_matrix!(nz, kop.pattern.plan::CondensationPlan, c)
    nothing
end

"""
The parts of `a` and `l` assembled by Gridap (hybrid fallback, or the whole forms on spaces the engine does not
compile), each restricted to its own triangulations, with Gridap's lift (`zero(U)`: the Dirichlet values at the call).
"""
function fallback_affine!(A, b, op::AffineKernelOperator)
    fb, U, V = op.op.fallback, op.op.U, op.op.V
    isempty(fb.rtrians) && isempty(fb.jtrians) && return nothing
    bump!(:fallback_assemblies)
    v = get_fe_basis(V)
    am = op.a === nothing || isempty(fb.jtrians) ? DomainContribution() : restrict(op.a(get_trial_fe_basis(U), v), fb.jtrians)
    lv = op.l === nothing || isempty(fb.rtrians) ? DomainContribution() : restrict(op.l(v), fb.rtrians)
    assemble_matrix_and_vector_add!(in_dof_numbering(A, op.op.pattern), b, fb.assem, collect_cell_matrix_and_vector(U, V, am, lv, zero(U)))
    nothing
end
"The lift of `op` writing into `b` (the operator's own one when `b` has its type: no allocation)."
lift_for(op::AffineKernelOperator, b::AbstractVector) = lift_for(op.lift, b)
lift_for(lift::DirichletLift{V}, b::V) where {V<:AbstractVector} = (lift.b = b; lift)
lift_for(lift::DirichletLift, b::AbstractVector) = DirichletLift(b, lift.masks)

"""
    assemble_matrix!(A, op::AffineKernelOperator) -> A

The matrix `K` of `a` only.
"""
FESpaces.assemble_matrix!(A::SparseMatrixCSC, op::AffineKernelOperator) = (check_matrix_form(op); jacobian!(A, op.op, op.x0))

"""
    assemble_vector!(b, op::AffineKernelOperator) -> b

The load `l` only, without the Dirichlet lift (as Gridap's `assemble_vector(l, V)`); zero without a load.
"""
function FESpaces.assemble_vector!(b::AbstractVector, op::AffineKernelOperator)
    residual!(b, op.op, op.x0)
    b
end

sparsity_pattern(op::AffineKernelOperator) = sparsity_pattern(op.op)
retarget!(op::AffineKernelOperator, A0::SparseMatrixCSC, rows, cols) = (check_matrix_form(op); retarget!(op.op, A0, rows, cols); op)
work_summary(op::AffineKernelOperator) = work_summary(op.op)
same_pattern(op::AffineKernelOperator, previous) = previous isa AffineKernelOperator && same_pattern(op.op, previous.op)
"Whether `op` can assemble its matrix into `A` (false without a bilinear form)."
matches_pattern(A, op::AffineKernelOperator) = op.a !== nothing && matches_pattern(A, op.op)
forms(op::AffineKernelOperator) = (op.a, op.l)

function Base.show(io::IO, op::AffineKernelOperator)
    print(io, "AffineKernelOperator(", op.a === nothing ? "no bilinear form, " : "", op.l === nothing ? "no load" : "with a load", ", ")
    show(io, op.op)
    print(io, ")")
end

"""
    fill_slaves!(x, op; homogeneous = false) -> x

Write into the slave dofs of the free vector `x` the values their constraints give from the masters and the
Dirichlet values of the trial space of `op` at the call (`homogeneous = true`: without them, for increments). Call it
after a solve with the condensed system of `op` (which gives `x[s] = 0`) and before reading `x` elsewhere. Nothing to
do for an operator without constraints.
"""
fill_slaves!(x::AbstractVector, op::KernelOperator; homogeneous::Bool=false) =
    op.condensation === nothing ? x : fill_slaves!(x, op.condensation, refresh_dirichlet_values!(op), homogeneous)

fill_slaves!(x::AbstractVector, op::AffineKernelOperator; homogeneous::Bool=false) = fill_slaves!(x, op.op; homogeneous)
