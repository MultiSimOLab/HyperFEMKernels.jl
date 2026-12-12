# Affine operators: the matrix and the vector of a linear problem a(u, v) = l(v), as Gridap's `AffineFEOperator`.
#
# The vector is b = l − K_fD u_D: the load `l` (the residual groups of an operator whose residual is `l`) minus the
# Jacobian of `a` applied to the Dirichlet values (the lift), computed in the same pass as the matrix: after the
# element matrix of a cell with Dirichlet trial dofs, and before it is scattered, `Ke[test, dir] * u_D` is
# subtracted from the free test rows of the cell (`lift_cell!`). The lift uses only the bilinear form, so it is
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
    b = lift.b
    for fu in fields
        dv = dvals[fu.field]
        for jj in 1:fu.nd
            idu = @inbounds fu.trial_ids[jj, sc]
            idu < 0 || continue
            ud = @inbounds dv[-idu]
            for fv in fields
                off = fv.test_off
                @inbounds for ii in 1:fv.nd
                    idv = fv.test_ids[ii, sc]
                    idv > 0 && (b[off+idv] -= entry(E, fu.loc + jj, fv.loc + ii) * ud)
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
                         jacobian = :assembled)

Compiled operator of the linear problem `a(u, v) = l(v)`, with Gridap's names and semantics (`AffineFEOperator`):
`allocate_matrix_and_vector(op)` returns `(A, b)`, and `assemble_matrix_and_vector!(A, b, op)` assembles the matrix
`A = K` of `a(du, v)` and the vector `b = l − K_fD u_D`, with the Dirichlet values `u_D` read from `U` at the call
(write new values into `U` in place with `Gridap.FESpaces.TrialFESpace!(U, g)`, not exported by Gridap, and assemble
again). The lift is linear in `u_D`: nothing is
conjugated on complex spaces, also with a `'` on the trial function (`∇(du)'`). `l = nothing`: no load,
`b = −K_fD u_D`. `assemble_matrix!(A, op)` assembles `K` only and `assemble_vector!(b, op)` the load `l` only (no
lift, as Gridap's `assemble_vector`). `update(op, a, l)`: new forms of the same structure take the fast path of
`update` on `KernelOperator`. Real and complex-valued spaces (`vector_type = Vector{ComplexF64}`), one or several
fields, fields on different subdomains; volume and boundary integrals, the linear-map, factorised and uniform-cell
paths of the Jacobian, threads. The vector costs the load and, on the cells with Dirichlet dofs, one product of
their element matrix already computed for `A`. A repeated `assemble_matrix_and_vector!` with one thread allocates
nothing when the auxiliary data is evaluated by the engine.

Not available yet (clear errors): skeleton and interface integrals in `a` (they may be in `l`), parts of `a` or `l`
assembled by Gridap (hybrid fallback, unsupported spaces), H(div) fields and `jacobian = :matrixfree` (the keyword only
gives that error).

Not reentrant, as `KernelOperator`: the same operator, or two operators derived from it by `update` (they share the
element buffers and the lift), must not be assembled from two tasks at the same time (each assembly is threaded
internally).

The compiled `KernelOperator` (residual `l`, Jacobian `a`) is the field `op.op`; `sparsity_pattern(op)`,
`HyperFEMKernels.work_summary(op)`, `HyperFEMKernels.same_pattern(op, previous)` and `HyperFEMKernels.forms(op)`
(`(a, l)`) read it.
"""
struct AffineKernelOperator{A,L,O<:KernelOperator,T}
    a::A
    l::L
    op::O
    x0::Vector{T}                          # zeros: the point at which the Jacobian (independent of it) is assembled
    masks::Vector{Vector{Bool}}            # cells with Dirichlet trial dofs, per region (`dirichlet_masks`)
    lift::DirichletLift{Vector{T}}         # shared by the operators `update` derives (not reentrant, as `KernelOperator`)
end

function AffineKernelOperator(a, l, U::FESpace, V::FESpace; nthreads::Int=Threads.nthreads(), linear_maps::Bool=true,
                              cache_aux::Bool=false, jacobian::Symbol=:assembled)
    jacobian === :assembled ||
        throw(ArgumentError("HyperFEMKernels: AffineKernelOperator assembles its matrix (jacobian = :assembled); a matrix-free " *
                            "affine operator is not available yet (got jacobian = :$jacobian)"))
    op = KernelOperator(AffineResidual(l), AffineJacobian(a), U, V; nthreads, cache_aux, linear_maps)
    check_affine(op)
    x0 = zero_initial_guess(op)
    masks = dirichlet_masks(op.regions)
    AffineKernelOperator(a, l, op, x0, masks, DirichletLift(similar(x0, 0), masks))
end

"The parts of `op` that the affine assembly does not lift yet: an `ArgumentError` naming them."
function check_affine(op::KernelOperator)
    pre = "HyperFEMKernels: AffineKernelOperator does not support yet "
    isempty(op.regions) &&
        throw(ArgumentError(pre * "spaces the engine cannot compile (the whole form would be assembled by Gridap: " *
                            "$(join(op.fallback.jwhy, "; "))); use Gridap's AffineFEOperator"))
    if !isempty(op.fallback.rtrians) || !isempty(op.fallback.jtrians)
        why = join(unique(vcat(op.fallback.jwhy, op.fallback.rwhy)), "; ")
        throw(ArgumentError(pre * "parts of the form assembled by Gridap (hybrid fallback: $why)"))
    end
    any(g -> g isa SkeletonGroup, op.jgroups) &&
        throw(ArgumentError(pre * "skeleton or interface integrals in the bilinear form `a` (in the load `l` they are supported)"))
    op.signed && throw(ArgumentError(pre * "H(div) fields (dof signs)"))
    nothing
end

"""
    update(op::AffineKernelOperator, a, l) -> AffineKernelOperator

The operator of new forms `a`, `l` on the same spaces: the fast path of `update` when they have the structure of the
previous ones (another coefficient, frequency or load), a new compilation otherwise (see `update` on `KernelOperator`).
"""
function update(op::AffineKernelOperator, a, l)
    kop = update(op.op, AffineResidual(l), AffineJacobian(a))
    check_affine(kop)
    AffineKernelOperator(a, l, kop, op.x0, op.masks, op.lift)    # regions (and masks) are kept by `update`
end

"`(A, b)`: the sparse matrix (pattern of `a`) and the vector of `op`, of its value type (`Float64` or `ComplexF64`)."
Algebra.allocate_matrix_and_vector(op::AffineKernelOperator) = (allocate_jacobian(op.op, op.x0), allocate_residual(op.op, op.x0))

"""
    assemble_matrix_and_vector!(A, b, op::AffineKernelOperator) -> (A, b)

`A = K` (the matrix of `a`) and `b = l − K_fD u_D` in one pass over the cells (see `AffineKernelOperator`).
"""
function FESpaces.assemble_matrix_and_vector!(A::SparseMatrixCSC, b::AbstractVector, op::AffineKernelOperator)
    kop, x = op.op, op.x0
    check_assembly_types(kop, b, x)
    build_pattern!(kop)
    check_matrix(A, kop.pattern)
    check_assembly_types(kop, A, x)
    dvals = refresh_dirichlet_values!(kop)                 # once, for the load and the lift
    fill!(b, 0.0)
    for g in kop.rgroups                                   # the load l (zero without one): `residual!` without a fallback,
        run_cells!(Val(:res), b, nothing, kop, g, x, dvals)   # which `check_affine` refuses
    end
    fill!(nonzeros(A), 0.0)
    lift = lift_for(op, b)
    for g in kop.jgroups
        run_cells!(Val(:jac), lift, nonzeros(A), kop, g, x, dvals)
    end
    (A, b)
end
"The lift of `op` writing into `b` (the operator's own one when `b` has its type: no allocation)."
lift_for(op::AffineKernelOperator, b::AbstractVector) = lift_for(op.lift, b)
lift_for(lift::DirichletLift{V}, b::V) where {V<:AbstractVector} = (lift.b = b; lift)
lift_for(lift::DirichletLift, b::AbstractVector) = DirichletLift(b, lift.masks)

"""
    assemble_matrix!(A, op::AffineKernelOperator) -> A

The matrix `K` of `a` only.
"""
FESpaces.assemble_matrix!(A::SparseMatrixCSC, op::AffineKernelOperator) = jacobian!(A, op.op, op.x0)

"""
    assemble_vector!(b, op::AffineKernelOperator) -> b

The load `l` only, without the Dirichlet lift (as Gridap's `assemble_vector(l, V)`); zero without a load.
"""
function FESpaces.assemble_vector!(b::AbstractVector, op::AffineKernelOperator)
    residual!(b, op.op, op.x0)
    b
end

sparsity_pattern(op::AffineKernelOperator) = sparsity_pattern(op.op)
work_summary(op::AffineKernelOperator) = work_summary(op.op)
same_pattern(op::AffineKernelOperator, previous) = previous isa AffineKernelOperator && same_pattern(op.op, previous.op)
forms(op::AffineKernelOperator) = (op.a, op.l)

function Base.show(io::IO, op::AffineKernelOperator)
    print(io, "AffineKernelOperator(", op.l === nothing ? "no load" : "with a load", ", ")
    show(io, op.op)
    print(io, ")")
end
