# Operator and assembly.

const EMPTY_SLOTS = SVector{0,Float64}()
# Tuning switches, read from the environment when the package is loaded (`__init__`, `read_env_settings!`),
# not frozen at precompilation.
"Element residual/Jacobian as matrix products on node-contiguous fields (`HFK_MATRIX_PRODUCTS`, default 1)."
const MATRIX_PRODUCTS = Ref(true)
"Minimum work per task of threaded Jacobians, block passes and `KernelFunctional`s, in points × entries computed per cell (element-matrix entries; element-vector entries for a functional; `HFK_WORK_PER_TASK`, default 20000). See `cell_tasks`."
const WORK_PER_TASK = Ref(20000)
"Minimum work per task of threaded residuals, in points × element-vector entries per cell (`HFK_RES_WORK_PER_TASK`, default 2000). See `cell_tasks`."
const RES_WORK_PER_TASK = Ref(2000)
"""
Minimum number of quadrature points per task when the engine fills the auxiliary arrays it evaluates itself (FE
functions and functions of the coordinates on volume and boundary groups, whose cost per point is small and bounded; `HFK_AUX_WORK_PER_TASK`,
default 512): below `AUX_WORK_PER_TASK` points no task is spawned, from `AUX_WORK_PER_TASK × nthreads` points on there
are as many tasks as threads. Arrays evaluated by Gridap (arbitrary operations, e.g. on `CellState`s, with unbounded
cost per point) keep one task per thread.
"""
const AUX_WORK_PER_TASK = Ref(512)

"Global numbering of one field: cell dof ids of test and trial spaces and offsets."
struct FieldLayout
    test_ids::Matrix{Int32}     # ndofs × ncells, ids in the test space (negative: Dirichlet)
    trial_ids::Matrix{Int32}    # same, trial space
    test_off::Int               # offset of the field in the global free vector (test)
    trial_off::Int              # same, trial
    loc::Int                    # offset of the field in the element vector
    nd::Int
    signs::Matrix{Int8}         # ndofs × ncells, ±1 per cell dof of an H(div) field (`cell_signs`); 0 × 0 if none
    field::Int                  # index of the field among the fields of the operator (its Dirichlet values in `dvals`)
end
FieldLayout(test_ids, trial_ids, test_off, trial_off, loc, nd, signs=Matrix{Int8}(undef, 0, 0); field::Int) =
    FieldLayout(test_ids, trial_ids, test_off, trial_off, loc, nd, signs, field)
has_signs(fl::FieldLayout) = !isempty(fl.signs)

"""
A region: the cells of the model on which the same fields are defined (`regions.jl`), and their numbering: the
`FieldLayout` of each field present, in the order of the fields of the operator (`loc` counted in the element vector
of the region; columns: the cells of the region), and the size `ndl` of that element vector. `cells`: the cells of the
model, in the order of the triangulation of the first field of the region; `scells`: their positions in that
triangulation (the geometry of the groups); both empty for the single region of fields all on the same cells; `offset`: the first cell of the region in the colouring, which numbers the
cells of all the regions one after the other. The groups of a region gather, assemble and scatter with its numbering
(`group_region`). With every field on every cell the operator has a single region, whose numbering is also
`op.fields` and `op.ndl`.
"""
struct Region
    fields::Vector{FieldLayout}
    ndl::Int
    cells::Vector{Int32}
    scells::Vector{Int32}
    offset::Int
end
Region(fields::Vector{FieldLayout}, ndl::Int) = Region(fields, ndl, Int32[], Int32[], 0)
"Region of each cell of the model (0: no field there) and the index of the cell in its region (`Region.cells`)."
struct RegionMap
    region::Vector{Int32}
    rcell::Vector{Int32}
end
RegionMap() = RegionMap(Int32[], Int32[])

"""
A field used on cells where its space is not defined (`∫(p * q)dΩ` with `p` on a part of `Ω`): an error in an
operator, never a fallback; in a functional that integral is summed by Gridap (`strict = false` in `compile_groups`).
"""
struct FieldNotDefined <: Exception
    msg::String
end
Base.showerror(io::IO, e::FieldNotDefined) = print(io, e.msg)

"Number of cells of region `r`."
region_ncells(r::Region) = isempty(r.fields) ? 0 : size(r.fields[1].test_ids, 2)

"Triangulations assembled by Gridap (`[:all]` = every contribution), why (one reason per triangulation), and the Gridap assembler."
struct Fallback
    rtrians::Vector{Any}
    jtrians::Vector{Any}
    assem::SparseMatrixAssembler
    rwhy::Vector{String}
    jwhy::Vector{String}
end
Fallback(rfb::Vector, jfb::Vector, assem) =
    Fallback(Any[t for (t, _) in rfb], Any[t for (t, _) in jfb], assem, String[w for (_, w) in rfb], String[w for (_, w) in jfb])

"""
Facets of a skeleton triangulation whose plus and minus cells lie in the regions `pair` (one region: `(1, 1)`): the
cell of each side in its region, the facet colouring and the positions of the facet matrices ((ndl⁺ + ndl⁻)², the
plus region's dofs first) in the nonzeros of the global matrix (see `skeleton.jl`). With fields on different
subdomains a skeleton is split by the pair of regions of its facets: the facets of other pairs have cells 0 and are
in no colour.
"""
mutable struct SkeletonData
    trian::Triangulation
    cells::Matrix{Int32}            # 2 × nfacets: cell of the plus and of the minus side (in their regions; 0: another pair)
    colors::Vector{Vector{Int32}}   # facets per colour (two facets of a colour share no free test dof)
    nzpos::Matrix{Int32}            # (ndl⁺ + ndl⁻)² × facets of the pair, filled by `sparsity`
    pair::NTuple{2,Int}             # regions of the plus and of the minus cells
    slot::Vector{Int32}             # column of `nzpos` of each facet of the skeleton (0: another pair); empty: the facet itself
end
SkeletonData(trian, cells, colors, nzpos, pair=(1, 1)) = SkeletonData(trian, cells, colors, nzpos, pair, Int32[])
"Column of the positions of facet `f` in `sd.nzpos`."
@inline nzcol(sd::SkeletonData, f::Integer) = isempty(sd.slot) ? Int(f) : Int(@inbounds sd.slot[f])

"A compiled group of terms (volume or boundary cells: `Group`; skeleton facets: `SkeletonGroup`)."
abstract type AbstractGroup end

"""
Work buffers of a group, created with the group (one set) and reused by every assembly (shared by the
groups `update` rebinds): element buffers of the residual (`BR`) and of the Jacobian (`BJ`) per task
(`task_buffers`; a set per task, copied from the first one when more tasks are used) and the local dof
vector of each auxiliary FE function per task (`fe_buffer`). Their types are parameters of the group, so
the element loops are called without dynamic dispatch. An operator is therefore not reentrant: two
assemblies of the same operator must not run at the same time.
"""
struct GroupWork{BR,BJ}
    res::Vector{BR}
    jac::Vector{BJ}
    fe::Dict{Int,Vector{Any}}
end
GroupWork(r, j) = GroupWork{typeof(r),typeof(j)}([r], [j], Dict{Int,Vector{Any}}())

"A compiled group of terms: same triangulation and quadrature."
mutable struct Group{NSV,NSU,PF,TT,AUX,SV,SU,D,NF,LF,JF,UU,RB,GW} <: AbstractGroup   # mutable: passed by reference
    const pf::PF
    const lin::LF               # LinearForm (no dual numbers) or nothing
    const locs::NTuple{NF,Int}  # offset of each field in the element vector
    const tables::TT          # FieldTable per field
    const use::UU             # FieldUse per field: derivatives of the unknown evaluated at the points
    const rb::RB              # reference weights of the test slots per field (`residual_weights`), for the matrix-product residual
    const geo::GeoTable{D,JF}
    const aux::Tuple          # auxiliary arrays: Gridap arrays (evaluated per cell, lazily), FE functions (`FEArray`) and
                        # functions of x (`CoordArray`) evaluated by the engine; their types are not part of the group's type,
                        # so that a changed auxiliary expression does not recompile the kernels)
                        # AUX: type of the dense values of `aux` at the points (NTuple of Matrix{T}, see materialize_aux)
    const smv::SV             # slot specs (test) per field
    const smu::SU             # slot specs (trial) per field
    const trian::Triangulation
    const xq::Vector          # reference quadrature points
    const auxcache::Base.RefValue{Any}   # dense auxiliary values (buffers reused across assemblies; see aux_data)
    const cellmap::Vector{Int32}         # integration cell → cell of the FE spaces
    const colors::Vector{Vector{Int32}}  # integration cells per colour
    const wkey::UInt                     # identity of the quadrature weights of its terms (`rebind`)
    const work::GW                       # element buffers per task (`GroupWork`, `task_buffers`), reused across assemblies
    const ucells::Vector{Int32}          # uniform Jacobian group (`is_uniform`): its integration cells (those of its colours;
                                         # a boundary group's columns are all the faces), in increasing order
    const class::Vector{Int32}           # geometry class of each cell of `ucells`
    const reps::Vector{Int32}            # representative integration cell of each class; the three are empty if not uniform
    const Ke::Matrix{Float64}            # ndl² × number of classes: element matrix of each class in the order of `nzpos`
    const region::Int                    # region of its cells (`Region`, `op.regions`): numbering and positions it uses
    const fmap::Vector{Int}              # local index of each field of the operator in the region (0: absent); empty when the
                                         # fields of the region are those of the operator (`local_terms`, applied again by `rebind`)
    const cols::Vector{Int32}            # integration cells of its colours, in increasing order: the columns of its
                                         # auxiliary data that the engine fills (`materialize_aux!`)
end

"Numbering (`Region`) of the cells of group `g` in operator or functional `op`."
@inline group_region(op, g::Group) = @inbounds op.regions[g.region]

"""
Whether group `g` qualifies for a Jacobian assembled from one element matrix per geometry class
(`uniform_jacobian!`): the cells are translates of a few shapes (`geometry_classes`) and the integrand reads
nothing that changes from cell to cell (no unknown, no auxiliary data). `run_cells!` takes that path only when,
besides, the fields have no dof signs (H(div)) and `HFK_UNIFORM_CELLS` is not `0`.
"""
is_uniform(g) = false
is_uniform(g::Group) = !isempty(g.reps)

"""
Whether Jacobian groups that qualify (`is_uniform`) take the path of one element matrix per geometry class. Read from
`HFK_UNIFORM_CELLS` by `read_env_settings!` (when the package is loaded); read at every assembly, so changing it
affects operators already built.
"""
const UNIFORM_CELLS = Ref(true)

"Derivatives of the unknown of field `f` (on `side`) that the terms evaluate at the points."
function field_use(terms::Vector{Term}, f::Int; side::Symbol=:cell)
    ls = [l for l in leaves(terms, :unknown) if l.field == f && l.side === side]
    FieldUse{any(l -> l.deriv == 0, ls),any(l -> l.deriv == 1, ls),any(l -> l.deriv == 2, ls)}()
end

"""
    hess_use(g) -> Val{true/false}

Whether any field of the group uses Hessians (as test, trial or unknown), decided from the group's
type: `point_curvature` is then evaluated per point (`nothing` otherwise).
"""
@generated function hess_use(::Group{NSV,NSU,PF,TT,AUX,SV,SU,D,NF,LF,JF,UU}) where {NSV,NSU,PF,TT,AUX,SV,SU,D,NF,LF,JF,UU}
    hs(T) = any(t -> t.parameters[5] === true, T.parameters)   # SlotSpec{NC,LV,HV,HG,HH,...}
    hu(T) = any(t -> t.parameters[3] === true, T.parameters)   # FieldUse{HV,HG,HH}
    :(Val{$(hs(SV) || hs(SU) || hu(UU))}())
end

"`Val(true)` if a field's test or trial slots include its Hessian (its physical weights W need the Hessian columns)."
@inline hess_weights(::SlotSpec{NC1,LV1,HV1,HG1,HH1}, ::SlotSpec{NC2,LV2,HV2,HG2,HH2}) where {NC1,LV1,HV1,HG1,HH1,NC2,LV2,HV2,HG2,HH2} = Val{HH1 || HH2}()

function Group(terms::Vector{Term}, trian::Triangulation, Uspaces, locs, D::Int, cellmap, colors, previous=Any[];
               linear_maps::Bool=true, boundary=nothing, region::Int=1, fmap::Vector{Int}=Int[], scells=nothing)
    pf = PointForm(terms; nf=length(Uspaces))
    ls = vcat(pf.test.leaves, pf.trial.leaves, leaves(terms, :unknown))
    isempty(ls) && error("HyperFEMKernels: integral without unknown, test or trial functions")
    all(l -> l.side === :cell, ls) || error("HyperFEMKernels: plus/minus traces outside a skeleton triangulation")
    w = uniform_value(terms[1].weights, "the quadrature weights")
    # quadrature points in the reference cell (for a boundary group: the face points mapped to the cell)
    xq = boundary === nothing ? uniform_value(get_data(ls[1].points), "the quadrature points") : boundary.xq
    # reuse geometry and shape-function tables of a previous operator with the same quadrature
    k = findfirst(g -> g isa Group && g.trian === trian && g.region == region && g.xq == xq && g.geo.w == w, previous)
    if k === nothing
        strian = get_triangulation(Uspaces[1])
        # cells of the triangulation of the first field (a group of one region among several: its cells mapped through the
        # region, the cells of other regions, which it does not integrate, to any cell)
        gcells = scells === nothing ? cellmap : geometry_cells(cellmap, scells)
        geo = boundary === nothing ? GeoTable(strian, xq, w; cells=gcells) : GeoTable(strian, xq, w; cells=gcells, Jf=boundary.Jf)
        tables = Tuple(field_table(s, xq, D) for s in Uspaces)
    else
        geo, tables = previous[k].geo, previous[k].tables
    end
    smv = Tuple(SlotSpec(t, slot_map(pf.test, f, ncomps(field_types(t)[1]), D), D) for (f, t) in enumerate(tables))
    smu = Tuple(SlotSpec(t, slot_map(pf.trial, f, ncomps(field_types(t)[1]), D), D) for (f, t) in enumerate(tables))
    use = Tuple(field_use(terms, f) for f in eachindex(tables))
    any(((t, u),) -> t isa PiolaTable && has_hess(u), zip(tables, use)) &&
        error("HyperFEMKernels: second derivatives (∇∇) of H(div) fields are not supported")
    rb = Tuple(residual_weights(t, sp, geo.np) for (t, sp) in zip(tables, smv))
    cols = group_columns(colors)
    aux = Tuple(engine_aux(a.array, geo, () -> cols, eachindex(cellmap)) for a in pf.aux)
    AUX = Tuple{(Matrix{eltype(eltype(a))} for a in aux)...}
    NF = length(tables)
    Tv = space_value_type(Uspaces)
    lin = linear_maps ? linear_form(terms, pf, tables, aux, pf.trial.nslots == 0 ? :res : :jac, Tv) : nothing
    if lin === nothing && linear_maps && pf.trial.nslots > 0 && FACTORISE[]     # Jacobian not linear in its inputs
        lin = FactorForm(terms, pf, tables, aux, Tv)
    end
    ndl = locs[end] + ndofs(tables[end])
    work = group_work(tables, smv, smu, geo.np, ndl, Tv, rb)
    ucells, class, reps = uniform_classes(pf, terms, geo, cols)
    Ke = zeros(isempty(reps) ? 0 : ndl^2, (Tv === Float64 ? 1 : 2) * length(reps))   # complex: real parts, then imaginary parts
    Group{pf.test.nslots,pf.trial.nslots,typeof(pf),typeof(tables),AUX,typeof(smv),typeof(smu),D,NF,typeof(lin),typeof(geo.Jf),typeof(use),typeof(rb),typeof(work)}(
        pf, lin, NTuple{NF,Int}(locs), tables, use, rb, geo, aux, smv, smu, trian, collect(xq), Ref{Any}(nothing), cellmap, colors,
        objectid(terms[1].weights), work, ucells, class, reps, Ke, region, fmap, cols)
end

function geometry_cells(cellmap::Vector{Int32}, scells::Vector{Int32})
    c0 = scells[cellmap[findfirst(!iszero, cellmap)]]
    Int32[c == 0 ? c0 : scells[c] for c in cellmap]
end

"Geometry classes of a Jacobian group whose integrand reads only test and trial functions and numbers (`is_uniform`); empty otherwise."
function uniform_classes(pf::PointForm, terms::Vector{Term}, geo::GeoTable, cols::Vector{Int32})
    none = (Int32[], Int32[], Int32[])
    pf.trial.nslots > 0 && pf.test.nslots > 0 && isempty(pf.aux) && isempty(leaves(terms, :unknown)) || return none
    cells = cols
    class, reps = geometry_classes(geo.coords, cells)
    isempty(reps) ? none : (cells, class, reps)
end

# ---------------------------------------------------------------------------------------------
# Cheap `update`: groups rebound to a capture of the same structure
#
# A capture with the same signature (`signature`) as the one a group was built from has the same
# generated code, slot layouts, tables, colouring and linear-map positions: the group is rebound by
# re-reading from the new tree only what carries values — the operations (same types), coefficients,
# parameters and the auxiliary arrays — and by re-evaluating the values of the linear maps; the
# compiled functions, tables (Hessians included), geometry, colours, slot specs and the dense
# auxiliary buffers (`auxcache`, refilled from the new arrays at every assembly) are shared.

"Terms of `forms` a group was built from: those of its triangulation with its quadrature weights."
function terms_of(g::AbstractGroup, forms::Vector{Form})
    k = findfirst(f -> f.trian === g.trian, forms)
    k === nothing && error("HyperFEMKernels: no form on the triangulation of a group (rebinding a capture of another structure)")
    Term[t for t in forms[k].terms if objectid(t.weights) == g.wkey]
end

"The linear maps or factorised tangent of a group rebound to `terms` (same structure)."
rebind_lin(::Nothing, terms, pf, tables, aux) = nothing
rebind_lin(lf::LinearForm, terms, pf, tables, aux) = (bump!(:linear_maps_evaluated); LinearForm(terms, pf, tables, aux, lf))
rebind_lin(ff::FactorForm, terms, pf, tables, aux) = FactorForm(terms, pf, ff)

"The group `g` with its values (operations, coefficients, parameters, auxiliary arrays, linear maps) read from `terms`."
function rebind(g::Group, terms::Vector{Term})
    isempty(g.fmap) || (terms = local_terms(terms, g.fmap, g.trian))
    pf = PointForm(terms, g.pf)
    aux = Tuple(engine_aux(a.array, g.geo, () -> g.cols, eachindex(g.cellmap)) for a in pf.aux)
    lin = rebind_lin(g.lin, terms, pf, g.tables, aux)
    typeof(g)(pf, lin, g.locs, g.tables, g.use, g.rb, g.geo, aux, g.smv, g.smu, g.trian, g.xq, g.auxcache, g.cellmap, g.colors, g.wkey, g.work,
              g.ucells, g.class, g.reps, g.Ke, g.region, g.fmap, g.cols)
end

rebind_groups(groups::Vector{Any}, forms::Vector{Form}) = Any[rebind(g, terms_of(g, forms)) for g in groups]

"The groups rebound to new forms of the same structure, or `nothing` when the safety net asks for the full path (`check_map`)."
function rebind_all(op, rforms, jforms)
    try
        (rebind_groups(op.rgroups, rforms), jforms === nothing ? op.jgroups : rebind_groups(op.jgroups, jforms))
    catch err
        err isa StructureChanged || rethrow()
        debug_update() && println("HyperFEMKernels: update takes the full path: ", err.why)
        nothing
    end
end

"Whether `update` checks its fast path against a full compilation (`HFK_CHECK_REBIND=1`)."
check_rebind() = env_flag("HFK_CHECK_REBIND", false)

"""
Compare rebound groups with freshly compiled ones (debugging an incomplete signature): same types,
generated code, operation types, parameter values, coefficients, auxiliary types and linear maps.
"""
function verify_rebind(rebound::Vector{Any}, fresh::Vector{Any}, what::String)
    length(rebound) == length(fresh) || error("HyperFEMKernels: rebind check ($what): $(length(rebound)) rebound groups, $(length(fresh)) compiled")
    for (a, b) in zip(rebound, fresh)
        typeof(a) == typeof(b) || error("HyperFEMKernels: rebind check ($what): group types differ")
        a.pf.expr == b.pf.expr || error("HyperFEMKernels: rebind check ($what): generated code differs")
        a.pf.coefs == b.pf.coefs || error("HyperFEMKernels: rebind check ($what): coefficients differ")
        all(k -> a.pf.ops[k] == b.pf.ops[k], a.pf.consts) || error("HyperFEMKernels: rebind check ($what): parameters differ")
        typeof.(a.pf.ops) == typeof.(b.pf.ops) || error("HyperFEMKernels: rebind check ($what): operation types differ")
        typeof.(a.aux) == typeof.(b.aux) || error("HyperFEMKernels: rebind check ($what): auxiliary data types differ")
        ((a.lin === nothing) == (b.lin === nothing) && (a.lin isa FactorForm) == (b.lin isa FactorForm)) ||
            error("HyperFEMKernels: rebind check ($what): linear-map or factorised path differs")
        a.lin === nothing && continue
        if a.lin isa FactorForm
            a.lin.expr == b.lin.expr || error("HyperFEMKernels: rebind check ($what): factorised tangent differs")
            a.lin.coefs == b.lin.coefs || error("HyperFEMKernels: rebind check ($what): factorised coefficients differ")
            all(k -> a.lin.ops[k] == b.lin.ops[k], a.lin.consts) || error("HyperFEMKernels: rebind check ($what): factorised parameters differ")
            continue
        end
        a.lin.expr == b.lin.expr || error("HyperFEMKernels: rebind check ($what): state function differs")
        pos(m) = [(e[1], e[2], e[3]) for e in m]
        all(((m, n),) -> pos(m) == pos(n), zip(a.lin.maps, b.lin.maps)) || error("HyperFEMKernels: rebind check ($what): linear-map positions differ")
        va, vb = collect(a.lin.vals), collect(b.lin.vals)
        norm(va - vb) <= 1e-12 * max(norm(vb), 1.0) || error("HyperFEMKernels: rebind check ($what): linear-map values differ (relative $(norm(va - vb) / max(norm(vb), 1.0)))")
    end
    nothing
end

"""
Sparsity pattern of the Jacobian (`A0`, structural zeros) and positions of the element entries in
its nonzeros (`nzpos`, per region of the operator: `ndl² × ncells` of the region). Built at construction with `jacobian = :assembled`; with
`jacobian = :matrixfree` only on first use (an assembled matrix requested through
`sparsity_pattern`/`jacobian`), so that a purely matrix-free run never allocates it.
"""
mutable struct Sparsity
    A0::Union{Nothing,SparseMatrixCSC{Float64,Int}}
    nzpos::Vector{Matrix{Int32}}
    spec::Any                    # `BlockSpec` the pattern is built from, or `nothing` (every block on every cell)
    const checked::Vector{NTuple{2,WeakRef}}   # (colptr, rowval) of matrices known to have this pattern (`check_matrix`)
    const lock::ReentrantLock
    plan::Any                    # `CondensationPlan` of the constraints of the operator, or `nothing`
    target::Union{Nothing,NTuple{2,Vector{Int32}}}   # row and column in `A0` of each dof (`retarget!`), or `nothing`: the dof itself
end
Sparsity(spec=nothing) = Sparsity(nothing, Matrix{Int32}[], spec, NTuple{2,WeakRef}[], ReentrantLock(), nothing, nothing)

"""
Whether `A` has the sparsity pattern of `p` (built). Two patterns with the same size and number of nonzeros can differ
(a block exchanged for another of the same size), so the structure is compared, once per matrix: a matrix that passed
is remembered by its column pointers and row indices (weak references) and the next calls only compare identities.
"""
function has_pattern(A::SparseMatrixCSC, p::Sparsity)
    A0 = p.A0::SparseMatrixCSC{Float64,Int}
    size(A) == size(A0) && nnz(A) == nnz(A0) || return false
    rv, cp = rowvals(A), SparseArrays.getcolptr(A)
    rv === rowvals(A0) && cp === SparseArrays.getcolptr(A0) && return true
    lock(p.lock) do
        any(((wc, wr),) -> wc.value === cp && wr.value === rv, p.checked) && return true
        cp == SparseArrays.getcolptr(A0) && rv == rowvals(A0) || return false
        _forget_dead!(p.checked)
        push!(p.checked, (WeakRef(cp), WeakRef(rv)))
        true
    end
end

"Check that `A` has the sparsity pattern of `p` (built, see `has_pattern`) before writing its nonzeros through the positions of `p`."
function check_matrix(A::SparseMatrixCSC, p::Sparsity)
    has_pattern(A, p) && return A
    A0 = p.A0::SparseMatrixCSC{Float64,Int}
    size(A) == size(A0) && nnz(A) == nnz(A0) ||
        error("HyperFEMKernels: the matrix ($(size(A)), $(nnz(A)) nonzeros) does not have the sparsity pattern of the operator ($(size(A0)), $(nnz(A0)))")
    error("HyperFEMKernels: the matrix does not have the sparsity pattern of the operator (same size and number of " *
          "nonzeros, other structure: was it allocated for an operator before an `update` that changed the coupled blocks? " *
          "allocate it again with `allocate_jacobian`, after calling `retarget!` again if the old pattern was retargeted)")
end
_forget_dead!(c) = filter!(((wc, wr),) -> wc.value !== nothing && wr.value !== nothing, c)
"Remember `A` (a copy of the pattern of `p`) as checked."
function register_matrix!(A::SparseMatrixCSC, p::Sparsity)
    lock(p.lock) do
        _forget_dead!(p.checked)
        push!(p.checked, (WeakRef(SparseArrays.getcolptr(A)), WeakRef(rowvals(A))))
    end
    A
end

"""
Blocks of the Jacobian that the pattern reserves, decided from the structure of the captured forms (never from
values: a term multiplied by a number that is zero keeps its block). `cells`: per set of integration cells of the
volume and boundary groups (one entry per triangulation, with the `cellmap` of its groups), a mask `nf × nf` of the
(test field, trial field) pairs with a term. `skel`: per skeleton triangulation, a mask `2nf × 2nf` over
(side, field), plus side first. Terms assembled by Gridap (fallback) are added with Gridap's own pattern.
This is the pattern Gridap allocates: a (test, trial) pair of dofs is stored if some term couples their fields on a
cell (or facet) they both belong to. With a Jacobian part assembled by Gridap (hybrid fallback) the operator keeps
the pattern with every block on every cell (`spec = nothing`): the fallback part can change in `update` without
changing the signature, and that pattern covers whatever it adds on the cells.
"""
struct BlockSpec
    cells::Vector{Tuple{Triangulation,Vector{Int32},BitMatrix,Int}}   # (triangulation, cell map, mask over the fields of the region, region)
    skel::Vector{Tuple{Triangulation,BitMatrix}}
end

# fields (and sides) of the leaves of `role` in an expression
function _block_leaves(n::Node, role::Symbol)
    found = Leaf[]
    _walk_leaves!(found, role, n)
    found
end

"Mask of the (test, trial) blocks of `terms`: per additive part of each integrand, its test fields × its trial fields."
function form_blocks(terms::Vector{Term}, nf::Int; skeleton::Bool=false)
    n = skeleton ? 2nf : nf
    m = falses(n, n)
    # on a skeleton, index (side, field): plus side 1:nf, minus side nf+1:2nf (a leaf without a side counts on both)
    idx(l) = !skeleton ? (l.field:l.field) : l.side === :plus ? (l.field:l.field) :
             l.side === :minus ? (nf+l.field:nf+l.field) : (l.field:nf:nf+l.field)
    for t in terms, (part, _) in split_sum(t.expr)
        ts, us = _block_leaves(part, :test), _block_leaves(part, :trial)
        for a in ts, b in us, i in idx(a), j in idx(b)
            m[i, j] = true
        end
    end
    m
end

"The `BlockSpec` of the Jacobian forms `jforms` compiled into `jgroups` (forms assembled by Gridap have no group: their pattern is Gridap's)."
function block_spec(jforms::Vector{Form}, jgroups::Vector{Any}, nf::Int, regions::Vector{Region}=Region[])
    cells = Tuple{Triangulation,Vector{Int32},BitMatrix,Int}[]
    sk = Tuple{Triangulation,BitMatrix}[]
    for form in jforms
        k = findfirst(g -> g.trian === form.trian, jgroups)
        k === nothing && continue
        if jgroups[k] isa SkeletonGroup
            m = form_blocks(form.terms, nf; skeleton=true)
            e = findfirst(x -> x[1] === form.trian, sk)
            e === nothing ? push!(sk, (form.trian, m)) : (sk[e][2] .|= m)
        else
            m = form_blocks(form.terms, nf)
            for g in jgroups                       # one entry per region of the triangulation (its fields)
                g isa Group && g.trian === form.trian || continue
                r = g.region
                mr = by_regions(regions, nf) ? m[region_fields(regions[r]), region_fields(regions[r])] : m
                e = findfirst(x -> x[1] === form.trian && x[4] == r, cells)
                e === nothing ? push!(cells, (form.trian, g.cellmap, mr, r)) : (cells[e][3] .|= mr)
            end
        end
    end
    BlockSpec(cells, sk)
end

"Whether the pattern built from `old` holds every entry the pattern of `new` would hold (same triangulations, masks ⊆)."
covers(::Nothing, new) = true
covers(old::BlockSpec, ::Nothing) = false
function covers(old::BlockSpec, new::BlockSpec)
    all(((tr, _, m, r),) -> any(((tr0, _, m0, r0),) -> tr0 === tr && r0 == r && all(m .<= m0), old.cells), new.cells) &&
        all(((tr, m),) -> any(((tr0, m0),) -> tr0 === tr && all(m .<= m0), old.skel), new.skel)
end

"""
    KernelOperator(res, jac, U, V; nthreads = Threads.nthreads(), cache_aux = false, linear_maps = true,
                   jacobian = :assembled, constraints = nothing, slave_diagonal = nothing)

Gridap `NonlinearOperator` that assembles `res(u, v)` and `jac(u, du, v)` with fused, threaded
kernels. `res` and `jac` are written as for Gridap's `FEOperator`. Use [`update`](@ref) to change
`res`/`jac` (e.g. a new load factor) while keeping tables, sparsity pattern and colouring.

With `linear_maps = true` (default) residual coefficients and tangents are obtained by applying
precomputed linear maps to the state inputs of each term (no dual numbers) whenever the weak
form allows it (see `linearmaps.jl`); otherwise Jacobian tangents whose terms are products of a test
factor and a trial factor are built with one level of dual numbers (factorised, see `factorforms.jl`;
`HFK_FACTORISE=0` disables it), and the rest by exact differentiation with nested dual numbers. With
`linear_maps = false` every group takes the nested dual numbers (neither linear maps nor factorisation).
`HFK_FACTORISE` is read when a group is compiled (construction, or an `update` that compiles again): an
`update` of the same structure keeps the path of each group.

The auxiliary data (fields that do not depend on the unknown, e.g. a previous state or an
interpolated field) is evaluated into dense buffers owned by the operator — by the engine for FE
functions and functions of the coordinates, by Gridap otherwise — allocated at the first assembly
and refilled in place at every assembly. With `cache_aux = true` it is evaluated only once per
operator (the buffers are not refilled, also after `update`). Only safe when that data does not change
while the operator is used (e.g. it must not be built from the FE function that holds the current
Newton iterate).

Complex-valued spaces (real shape functions, `vector_type = Vector{ComplexF64}`) are assembled with the same element
kernels on the real and imaginary parts (`complex.jl`; Gridap's bilinear convention, nothing conjugated):
`zero_initial_guess`, `allocate_residual` and `allocate_jacobian` return complex arrays (`sparsity_pattern(op)` stays
real). Skeleton and interface integrals of complex spaces are assembled point by point (no element matrix products).
Not yet for them: `jacobian = :matrixfree`, H(div) fields.

The fields of a multi-field space may live on different cells (a sub-triangulation each, as a pressure in a fluid and
a displacement in a solid): the cells are grouped into regions with the same fields, each integral is compiled once
per region it crosses, and skeleton and interface integrals join the regions of their two sides (a field on a side
where its space is not defined is zero there, as in Gridap, with a warning). A field used on cells where its space is
not defined is an error. Not yet with several regions: `jacobian = :matrixfree`, `BlockJacobi`, p-multigrid, H(div)
fields and `nonzero_positions` (clear errors).

Building the operator compiles the weak form (seconds, more the first time in a session); it pays off when the same
operator is assembled many times (Newton iterations, load or time steps, a frequency sweep with `update`).
`HyperFEMKernels.work_summary(op)` tells which path each group takes and which parts, if any, Gridap assembles and why.

`jacobian = :assembled` (default): `allocate_jacobian` returns the sparse matrix and `jacobian!`
assembles it. `jacobian = :matrixfree`: `allocate_jacobian` returns a [`MatrixFreeJacobian`](@ref)
and `jacobian!` prepares it at the state (`prepare!`), so a Newton solver applies the tangent
without forming it; the sparsity pattern is then only built if an assembled matrix is requested.

After changing a value the form uses — a number written in it, or a value read inside one of its functions (a
closure over a `Ref`, a mutable struct or a global) — call `update(op, res, jac)`: the compiled operator may keep the
previous value until then (the linear maps, for instance, evaluate their coefficients when the operator is built or
updated), while Gridap reads it at every assembly.

`constraints`: linear constraints between dofs, as hanging nodes give (a [`DofConstraints`](@ref) or any object with
its fields; one per field of a multi-field space, `nothing` for a field without them). The operator is then the
condensed one: at a state `x` it evaluates the forms at `x` with the slaves filled (`x[slaves]` is not read and `x`
is not modified), and `residual!` gives `Cᵀ r` and `jacobian!` `Cᵀ J C`, with zero slave entries in the residual and
slave rows and columns that hold only a diagonal (`slave_diagonal`: a number, or one per field with `nothing` for the
default, `0` for a mass matrix; by default the mean of `|A[s,s]|` over the slaves of each field before condensing,
over all the slaves for a field whose mean is zero, such as a pressure without a diagonal block, and 1 when that is
zero too). With a positive diagonal a solve on the full vector gives zero slaves: [`fill_slaves!`](@ref) gives
their values. `check` and `allocations` do not take constrained operators. The pattern holds the master–master entries the
condensation adds. Masters and slaves are dofs of the same field. With `jacobian = :matrixfree` the
[`MatrixFreeJacobian`](@ref) applies `Cᵀ J C` and the slave diagonal (`slave_diagonal`, or 1 by default: there is no
`A[s,s]` to average; a Krylov solve with a condensed right-hand side never reaches the slaves, so the value does not
change it); `BlockJacobi`, `Chebyshev` and `PMultigrid` do not take it yet, `LaggedAssembled` does.

Not reentrant: the element buffers live in the compiled groups (`GroupWork`) and are shared by the
operators that `update` derives through its fast path, so the same operator, or two operators derived
from the same one, must not be assembled from two tasks at the same time (each assembly is threaded
internally). A repeated `residual!`/`jacobian!` with one thread allocates nothing when the auxiliary data
is evaluated by the engine.
"""
mutable struct KernelOperator{R,J,US,VS} <: AbstractKernelOperator   # mutable: passed by reference (no boxing per group)
    const res::R
    const jac::J
    const U::US
    const V::VS
    const fields::Vector{FieldLayout}      # numbering of the fields: that of the only region; empty with several regions
                                           # (fields on different subdomains) and when assembled by Gridap
    const ndl::Int
    const regions::Vector{Region}          # numbering of the cells of each region (`Region`; one region: `fields`, `ndl`)
    const rmap::RegionMap                  # region of each cell of the model and its index in the region
    const rgroups::Vector{Any}
    const jgroups::Vector{Any}
    const pattern::Sparsity                # sparsity pattern and nonzero positions (see `Sparsity`)
    const colors::Vector{Vector{Int32}}
    const nthreads::Int
    const cache_aux::Bool
    const linear_maps::Bool
    const fallback::Fallback
    const skel::Vector{SkeletonData}       # skeleton triangulations with groups (facet cells, colours, positions)
    const signed::Bool                     # some field has dof signs (H(div)): applied at gather/scatter
    const jacobian::Symbol                 # :assembled (allocate_jacobian gives the sparse matrix) or :matrixfree (a MatrixFreeJacobian)
    const rsig::Any                        # structural signatures of the captured residual and Jacobian (`signature`; cheap `update`)
    const jsig::Any
    const dvals::AbstractVector            # Dirichlet values of each field, refilled at every assembly (`refresh_dirichlet_values!`)
    const condensation::Union{Nothing,Condensation{Float64},Condensation{ComplexF64}}   # constraints between dofs (`constraints.jl`)
end

"The Dirichlet values of each field of the trial space, refilled in the operator's vector (no allocation)."
function refresh_dirichlet_values!(op::KernelOperator)
    dv = op.dvals
    U = op.U
    if U isa MultiFieldFESpace
        refresh_fields!(dv, U.spaces)
    else
        refresh_dirichlet(U) && (dv[1] = get_dirichlet_dof_values(U))
    end
    dv
end
# a space without Dirichlet dofs, or an unconstrained (test) space, has fixed (zero) Dirichlet values, and
# Gridap builds a new zero vector at every call: keep the one read at construction
refresh_dirichlet(s) = !(s isa UnconstrainedFESpace) && num_dirichlet_dofs(s) > 0
initial_dirichlet_values(U) = [get_dirichlet_dof_values(s) for s in field_spaces(U)]
# function barrier: specialised on the type of the vector of spaces, so a space stored inline (a vector of one concrete
# space type) is read in place instead of copied to be passed to a dynamic call (two copies per assembly)
function refresh_fields!(dv, spaces::Vector)
    for i in eachindex(spaces)                     # not `enumerate`: its iterator would be boxed (abstract eltype)
        s = @inbounds spaces[i]
        refresh_dirichlet(s) && (dv[i] = get_dirichlet_dof_values(s))
    end
    nothing
end

"A skeleton (interior facets with a plus and a minus cell): its glue to the cells is a `SkeletonPair`."
is_skeleton(trian::Triangulation, D::Int) = num_cell_dims(trian) == D - 1 && Geometry.get_glue(trian, Val(D)) isa Geometry.SkeletonPair

"Skeletons that have Jacobian groups (their facets enter the sparsity pattern)."
jacobian_skeletons(skel::Vector{SkeletonData}, jgroups) = filter(sd -> any(g -> g isa SkeletonGroup && g.skel === sd, jgroups), skel)

"""
    integration_cells(trian, space_trian) -> Vector{Int32}

Cell of the FE spaces for each cell of the integration triangulation `trian` (a subset of the
cells of the spaces, e.g. a subdomain or, in MPI, the owned cells of a part).
"""
function integration_cells(trian::Triangulation, space_trian::Triangulation)
    n = num_cells(trian)
    trian === space_trian && return Int32.(1:n)
    D = num_cell_dims(space_trian)
    glue = Geometry.get_glue(trian, Val(D))
    glue isa Geometry.FaceToFaceGlue ||
        error("HyperFEMKernels: integrals on this triangulation are not supported yet (no glue to the cells of the FE spaces)")
    t2m = glue.tface_to_mface
    s2m = Geometry.get_glue(space_trian, Val(D)).tface_to_mface
    m2s = Dict{Int,Int32}()
    for (sc, m) in enumerate(s2m)
        m2s[m] = sc
    end
    cmap = Vector{Int32}(undef, n)
    for (tc, m) in enumerate(t2m)
        sc = get(m2s, m, Int32(0))
        sc > 0 || error("HyperFEMKernels: the integration domain contains cells where the FE spaces are not defined")
        cmap[tc] = sc
    end
    cmap
end

"""
Integration cells grouped by the colour of their FE-space cell. Several integration cells may
map to the same FE cell (faces of a boundary): they are put in different colours.
"""
function group_colors(colors::Vector{Vector{Int32}}, cmap::Vector{Int32}, nspace::Int; subset=nothing, offset::Int=0)
    color_of = zeros(Int32, nspace)
    for (c, cells) in enumerate(colors), cell in cells
        color_of[cell] = c
    end
    out = Dict{Tuple{Int32,Int},Vector{Int32}}()
    seen = Dict{Int32,Int}()
    for tc in (subset === nothing ? eachindex(cmap) : subset)
        sc = cmap[tc] + offset            # the colouring numbers the cells of all the regions one after the other
        k = get(seen, sc, 0) + 1
        seen[sc] = k
        push!(get!(out, (color_of[sc], k), Int32[]), Int32(tc))
    end
    [out[k] for k in sort!(collect(keys(out)))]
end

"""
Compile the groups of the forms; forms whose compilation fails (unsupported triangulation,
quadrature or operation) are added to `fallback` with the reason and are assembled by Gridap. A field used on cells
where its space is not defined is an error (`strict`, the operator); with `strict = false` (a functional) that form
goes to Gridap too, which takes the field as zero there.
"""
function compile_groups(forms::Vector{Form}, U, locs, D::Int, colors, previous=Any[];
                        linear_maps::Bool=true, fallback=Tuple{Any,String}[],
                        skel::Vector{SkeletonData}=SkeletonData[], previous_skel::Vector{SkeletonData}=SkeletonData[],
                        fields::Vector{FieldLayout}=FieldLayout[], nrows::Int=0, ndl::Int=0, facet_colors::Bool=true,
                        regions::Vector{Region}=Region[], rmap::RegionMap=RegionMap(), strict::Bool=true)
    groups = Any[]
    Us = field_spaces(U)
    several = by_regions(regions, length(Us))   # fields on different subdomains: groups per region (`regions.jl`)
    strian = get_triangulation(Us[1])
    Dc = num_cell_dims(strian)        # dimension of the cells of the spaces (< D on a manifold triangulation)
    for form in forms
        fgroups = Any[]
        try
            if is_skeleton(form.trian, Dc)
                if several
                    append!(fgroups, region_skeleton_groups(form, Us, regions, rmap, D, Dc, skel, previous_skel, nrows,
                                                            previous; linear_maps, facet_colors))
                    append!(groups, fgroups)
                    continue
                end
                # facets with two cells: the data of the skeleton (cells per facet, colouring) is shared by the
                # classes of all the forms on it and reused from a previous operator (`update`)
                k = findfirst(s -> s.trian === form.trian, skel)
                if k === nothing
                    kp = findfirst(s -> s.trian === form.trian, previous_skel)
                    sd = kp === nothing ? skeleton_data(form.trian, strian, fields, nrows; colored=facet_colors) :
                         SkeletonData(form.trian, previous_skel[kp].cells, previous_skel[kp].colors, previous_skel[kp].nzpos,
                                      previous_skel[kp].pair)
                    push!(skel, sd)
                else
                    sd = skel[k]
                end
                bykey = Dict{UInt,Vector{Term}}()
                order = UInt[]
                for t in form.terms
                    kk = objectid(t.weights)
                    haskey(bykey, kk) || (push!(order, kk); bykey[kk] = Term[])
                    push!(bykey[kk], t)
                end
                for kk in order, cls in skeleton_classes(form.trian, bykey[kk], Dc)
                    push!(fgroups, SkeletonGroup(bykey[kk], form.trian, Us, locs, D, ndl, sd, cls, previous; linear_maps))
                end
                append!(groups, fgroups)
                continue
            end
            if several
                append!(fgroups, region_groups(form, Us, regions, rmap, D, Dc, colors, previous; linear_maps))
                append!(groups, fgroups)
                continue
            end
            # the cell map and the colouring of a triangulation only depend on the triangulation: reuse those of
            # a previous operator (`update`) instead of recomputing them (both are O(cells))
            prev = findfirst(g -> g isa Group && g.trian === form.trian, previous)
            cmap = prev === nothing ? integration_cells(form.trian, strian) : previous[prev].cellmap
            bykey = Dict{UInt,Vector{Term}}()
            order = UInt[]
            for t in form.terms
                k = objectid(t.weights)
                haskey(bykey, k) || (push!(order, k); bykey[k] = Term[])
                push!(bykey[k], t)
            end
            if num_cell_dims(form.trian) == Dc
                gcolors = prev === nothing ? group_colors(colors, cmap, num_cells(strian)) : previous[prev].colors
                for k in order
                    push!(fgroups, Group(bykey[k], form.trian, Us, locs, D, cmap, gcolors, previous; linear_maps))
                end
            else
                # boundary: one group per class of faces with the same points in the reference cell
                for k in order, b in boundary_classes(form.trian, bykey[k], Dc)
                    gcolors = group_colors(colors, cmap, num_cells(strian); subset=b.faces)
                    push!(fgroups, Group(bykey[k], form.trian, Us, locs, D, cmap, gcolors, previous; linear_maps, boundary=b))
                end
            end
        catch err
            (err isa InterruptException || (strict && err isa FieldNotDefined)) && rethrow()
            hint = err isa FieldNotDefined ? ". Gridap takes the field as zero there; integrate on the cells of the field to compile it" : ""
            push!(fallback, (form.trian, sprint(showerror, err) * hint))
            continue
        end
        append!(groups, fgroups)
    end
    groups
end

"""
Groups of a volume or boundary form whose cells may lie in several regions: one group per region (and per quadrature
and class of faces), with the fields of the region renumbered (`local_terms`) and the cells of the other regions left
out of its colours (cell map 0). The cell map and colours of a previous operator on the same triangulation and region
are reused (`update`).
"""
function region_groups(form::Form, Us, regions::Vector{Region}, rmap::RegionMap, D::Int, Dc::Int, colors, previous; linear_maps)
    out = Any[]
    reg, rc = integration_regions(form.trian, rmap, Dc)
    ntot = sum(region_ncells, regions)
    bykey = Dict{UInt,Vector{Term}}()
    order = UInt[]
    for t in form.terms
        k = objectid(t.weights)
        haskey(bykey, k) || (push!(order, k); bykey[k] = Term[])
        push!(bykey[k], t)
    end
    for r in Int.(sort!(unique(reg)))
        R = regions[r]
        Ur = Us[region_fields(R)]
        locs = Tuple(fl.loc for fl in R.fields)
        gl = field_map(R, length(Us))
        prev = findfirst(g -> g isa Group && g.trian === form.trian && g.region == r, previous)
        cmap = prev === nothing ? Int32[reg[i] == r ? rc[i] : Int32(0) for i in eachindex(reg)] : previous[prev].cellmap
        cells = Int32[i for i in eachindex(reg) if reg[i] == r]
        for k in order
            terms = local_terms(bykey[k], gl, form.trian)
            if num_cell_dims(form.trian) == Dc
                gcolors = prev === nothing ? group_colors(colors, cmap, ntot; subset=cells, offset=R.offset) : previous[prev].colors
                push!(out, Group(terms, form.trian, Ur, locs, D, cmap, gcolors, previous; linear_maps, region=r, fmap=gl, scells=R.scells))
            else
                for b in boundary_classes(form.trian, terms, Dc)
                    faces = filter(i -> reg[i] == r, b.faces)
                    isempty(faces) && continue
                    gcolors = group_colors(colors, cmap, ntot; subset=faces, offset=R.offset)
                    push!(out, Group(terms, form.trian, Ur, locs, D, cmap, gcolors, previous; linear_maps, boundary=b,
                                     region=r, fmap=gl, scells=R.scells))
                end
            end
        end
    end
    out
end

# ---------------------------------------------------------------------------------------------
# Boundary integrals: faces of a lower-dimensional triangulation glued to the cells of the spaces.
#
# The quadrature points of a face are mapped to the reference cell through the glue; faces with
# the same mapped points (same local face and cell type) form a class and share the tables. The
# normal and any field of the volume evaluated on the faces are ordinary auxiliary data (Gridap
# arrays, materialised per face), so no new node type is needed.

"Faces with the same reference-cell points: (faces, xq, Jf) per class."
function boundary_classes(trian::Triangulation, terms::Vector{Term}, D::Int)
    pts = get_data(_first_points(terms))
    glue = Geometry.get_glue(trian, Val(D))
    cpts = lazy_map(evaluate, glue.tface_to_mface_map, pts)
    jf = lazy_map(∇, glue.tface_to_mface_map)
    classes = Dict{Vector{Float64},Vector{Int32}}()
    data = Dict{Vector{Float64},Any}()
    cache = array_cache(cpts); jcache = array_cache(jf)
    for face in 1:num_cells(trian)
        x = getindex!(cache, cpts, face)
        key = round.(reduce(vcat, [collect(p.data) for p in x]); digits=10)
        if !haskey(classes, key)
            classes[key] = Int32[]
            Jf = evaluate(getindex!(jcache, jf, face), pts[face])[1]
            data[key] = (xq=collect(x), Jf=Jf)
        end
        push!(classes[key], Int32(face))
    end
    [(faces=classes[k], xq=data[k].xq, Jf=data[k].Jf) for k in sort!(collect(keys(classes)))]
end

function _first_points(terms::Vector{Term})
    for t in terms
        l = _first_leaf(t.expr)
        l === nothing || return l.points
    end
    error("HyperFEMKernels: integral without unknown, test or trial functions")
end
_first_leaf(n::Leaf) = n
_first_leaf(n::Op) = (for a in n.args; l = _first_leaf(a); l === nothing || return l; end; nothing)
_first_leaf(n) = nothing

# ---------------------------------------------------------------------------------------------
# Hybrid fallback: contributions the engine cannot translate are assembled by Gridap.
#
# The user's `res`/`jac` are evaluated with Gridap's own arguments (FEFunction and bases); of the
# resulting `DomainContribution` only the triangulations in the fallback list are kept (the others
# are lazy and never evaluated) and assembled with Gridap's `SparseMatrixAssembler` into the same
# vector/matrix, whose sparsity pattern is the union of the kernel's and Gridap's.

"Keep the contributions of `dc` on `trians` (matched by identity; `[:all]` keeps everything)."
function restrict(dc::DomainContribution, trians::Vector{Any})
    any(t -> t === :all, trians) && return dc
    out = DomainContribution()
    for (trian, arr) in dc.dict
        any(t -> t === trian, trians) && (out.dict[trian] = arr)
    end
    out
end

fallback_residual_dc(op, x) = restrict(op.res(FEFunction(op.U, x), get_fe_basis(op.V)), op.fallback.rtrians)
fallback_jacobian_dc(op, x) = restrict(op.jac(FEFunction(op.U, x), get_trial_fe_basis(op.U), get_fe_basis(op.V)), op.fallback.jtrians)

function fallback_residual!(b, op, x)
    isempty(op.fallback.rtrians) && return b
    bump!(:fallback_assemblies)
    assemble_vector_add!(b, op.fallback.assem, collect_cell_vector(op.V, fallback_residual_dc(op, x)))
    b
end
function fallback_jacobian!(A, op, x)
    isempty(op.fallback.jtrians) && return A
    bump!(:fallback_assemblies)
    assemble_matrix_add!(A, op.fallback.assem, collect_cell_matrix(op.U, op.V, fallback_jacobian_dc(op, x)))
    A
end

"Sparsity pattern of the Gridap-assembled part of the Jacobian (nothing when there is none)."
function fallback_pattern(fb::Fallback, U, V, jac)
    isempty(fb.jtrians) && return nothing
    x = zeros(eltype(get_vector_type(U)), sum(num_free_dofs, field_spaces(U)))
    dc = restrict(jac(FEFunction(U, x), get_trial_fe_basis(U), get_fe_basis(V)), fb.jtrians)
    allocate_matrix(fb.assem, collect_cell_matrix(U, V, dc))
end

"""
Every term of a residual has a test function, and every term of a Jacobian a test and a trial function, also the
terms of a sum inside an integral (`∫(u * v + u * u)dΩ`). Gridap adds a term without them to every entry of the
element vector or matrix, or fails when it assembles; the kernels have no slot for it.
"""
function check_slots(rforms::Vector{Form}, jforms::Vector{Form})
    for (forms, what, roles, sig) in ((rforms, "residual", (:test,), "res(u, v)"), (jforms, "Jacobian", (:test, :trial), "jac(u, du, v)"))
        for fm in forms, t in fm.terms, role in roles
            has_slot(t.expr, role) ||
                throw(ArgumentError("HyperFEMKernels: a term of the $what on $(fallback_where(fm.trian)) (or an addend of a sum " *
                                    "inside the integral) has no $role function: every term of `$sig` is linear in its " *
                                    "$(join(roles, " and ")) function$(length(roles) > 1 ? "s" : "") (write a constant as `c * v`)"))
        end
    end
end
"Whether every term of the sums of `n` has a leaf of `role`."
has_slot(n::Leaf, role::Symbol) = n.role === role
has_slot(n::Op, role::Symbol) = (n.f === (+) || n.f === (-)) ? all(a -> has_slot(a, role), n.args) : any(a -> has_slot(a, role), n.args)
has_slot(n::Node, role::Symbol) = false

"Where a contribution assembled by Gridap is, in words (the whole form, or the kind and size of its triangulation)."
fallback_where(trian, whole="the whole form") = trian === :all ? whole : "a $(nameof(typeof(trian))) of $(num_cells(trian)) cells"
strip_prefix(why::AbstractString) = replace(why, r"^HyperFEMKernels: " => "")

function warn_fallback(kind, list)
    for (trian, why) in list
        where = trian === :all ? "whole $kind is" : "$kind on $(fallback_where(trian)) is"
        msg = "HyperFEMKernels: the $where assembled by Gridap (hybrid fallback): $(strip_prefix(why))"
        kind == "functional" ||
            (msg *= "\n(`HyperFEMKernels.work_summary(op).fallback` lists every part assembled by Gridap and why)")
        @warn msg maxlog = 1 _id = hash(msg)
    end
end

function KernelOperator(res, jac, U::FESpace, V::FESpace; nthreads::Int=Threads.nthreads(), cache_aux::Bool=false,
                        linear_maps::Bool=true, jacobian::Symbol=:assembled, constraints=nothing, slave_diagonal=nothing)
    jacobian in (:assembled, :matrixfree) || throw(ArgumentError("HyperFEMKernels: jacobian must be :assembled or :matrixfree (got :$jacobian)"))
    check_nthreads(nthreads)
    cond = condensation(constraints, slave_diagonal, U, V, eltype(get_vector_type(U)))
    Us, Vs = field_spaces(U), field_spaces(V)
    length(Us) == length(Vs) || error("HyperFEMKernels: test and trial spaces have different numbers of fields")
    if U isa MultiFieldFESpace
        MultiFieldStyle(U) isa ConsecutiveMultiFieldStyle ||
            error("HyperFEMKernels: only ConsecutiveMultiFieldStyle multi-field spaces are supported")
    end
    trian = get_triangulation(Us[1])
    D = num_point_dims(trian)         # physical dimension (the cells may be lower-dimensional: manifold, see `GeoTable`)
    check_same_model(vcat(collect(Us), collect(Vs)))
    why = unsupported_spaces(Us, Vs)
    why === nothing || return gridap_operator(res, jac, U, V, why, SparseMatrixAssembler(U, V), nthreads, cache_aux, linear_maps, jacobian, cond)
    regions, rmap, nrows = field_regions(Us, Vs)          # regions.jl: one region when every field is on every cell
    one = !by_regions(regions, length(Us)) && !isempty(regions)   # every field on every cell
    fields, ndl = one ? (regions[1].fields, regions[1].ndl) : (FieldLayout[], 0)
    signed = any(r -> any(has_signs, r.fields), regions)
    if by_regions(regions, length(Us))
        jacobian === :matrixfree &&
            throw(ArgumentError("HyperFEMKernels: jacobian = :matrixfree is not available yet for fields on different subdomains"))
        signed && throw(ArgumentError("HyperFEMKernels: H(div) fields are not available yet for fields on different subdomains"))
    end
    rforms, rfb = capture(res, probes(U, :unknown), probes(V, :test))
    jforms, jfb = capture(jac, probes(U, :unknown), probes(U, :trial), probes(V, :test))
    check_form_models(rforms, Us); check_form_models(jforms, Us)
    check_value_types(Us, Vs, rforms, jforms, jacobian, signed)   # complex.jl
    check_slots(rforms, jforms)
    rsig, jsig = signature(rforms, rfb), signature(jforms, jfb)   # before compiling: the compile-time fallbacks follow from the structure
    locs = Tuple(fl.loc for fl in fields)
    colors = color_cells(regions, nrows)
    skel = SkeletonData[]
    rgroups = compile_groups(rforms, U, locs, D, colors; linear_maps, fallback=rfb, skel, fields, nrows, ndl, regions, rmap)
    jgroups = compile_groups(jforms, U, locs, D, colors, rgroups; linear_maps, fallback=jfb, skel, fields, nrows, ndl, regions, rmap)   # tables shared with the residual
    warn_fallback("residual", rfb); warn_fallback("Jacobian", jfb)
    fb = Fallback(rfb, jfb, SparseMatrixAssembler(U, V))
    pattern = Sparsity(isempty(fb.jtrians) ? block_spec(jforms, jgroups, length(Us), regions) : nothing)
    op = KernelOperator(res, jac, U, V, fields, ndl, regions, rmap, rgroups, jgroups, pattern, colors, nthreads, cache_aux, linear_maps, fb, skel,
                        signed, jacobian, rsig, jsig, initial_dirichlet_values(U), cond)
    eager_pattern(op) && build_pattern!(op)
    op
end

"Cells of the background model of the cells of the triangulation of space `s`, in the order of the space."
function model_cells(s)
    t = get_triangulation(s)
    g = Geometry.get_glue(t, Val(num_cell_dims(t)))
    g === nothing ? Base.OneTo(num_cells(t)) : g.tface_to_mface
end

"""
An operator whose residual and Jacobian are assembled entirely by Gridap (hybrid fallback of the whole form, with a
warning), for spaces the engine cannot compile (`unsupported_spaces`): no fields, groups or colours; the sparsity pattern
is Gridap's, built for the forms given.
"""
function gridap_operator(res, jac, U, V, why::String, assem, nthreads, cache_aux, linear_maps, jacobian, cond)
    fb = Tuple{Any,String}[(:all, why)]
    warn_fallback("residual", fb); warn_fallback("Jacobian", fb)
    sig = signature(Form[], fb)
    op = KernelOperator(res, jac, U, V, FieldLayout[], 0, Region[], RegionMap(), Any[], Any[], Sparsity(nothing), Vector{Int32}[], nthreads, cache_aux,
                        linear_maps, Fallback(fb, fb, assem), SkeletonData[], false, jacobian, sig, sig,
                        initial_dirichlet_values(U), cond)
    jacobian === :assembled && build_pattern!(op)
    op
end

"Whether `update` prints its path and timings (`HFK_DEBUG_UPDATE=1`)."
debug_update() = env_flag("HFK_DEBUG_UPDATE", false)

"""
    update(op, res, jac)

New operator with other `res`/`jac` on the same spaces. When the new forms have the structure of
the ones `op` was built from (same measures, same operations and constants up to their values, same
FE functions: see `signature`) — a load step, a new time step, another material parameter — every
group is rebound (`rebind`): compiled code, tables, colouring, sparsity pattern, positions and the
dense auxiliary buffers are reused and only the values change. Otherwise the groups are compiled
again, reusing tables, geometry, colouring and the sparsity pattern and positions when the new forms fit in
the pattern (the same fallback and skeleton triangulations, no (test, trial) block added on a triangulation:
a form that loses a block keeps the pattern and the matrices already allocated). A form that adds a block
gets a new pattern: allocate the matrix again (`jacobian!` refuses one with another pattern). `HFK_CHECK_REBIND=1` compiles the fast path again from scratch and
compares (debugging).

Structure and values: the types of the operations of the form and of the functions of the coordinates
(`CellField(f, Ω)`, or `f` used directly) are structure; what they capture is a value. A closure created
again with other captured values (`make(a) = x -> a * x[1]`, then `make(2.0)`, `make(3.0)`) has the same
type and is rebound, and the new values are used at the next assembly; a function of another type
(another anonymous function, another named function) is a new structure and is compiled again.
With `cache_aux = true` the auxiliary buffers are shared and never refilled, so data read through
them (FE functions, functions of x and other `CellField`s) keeps its first values.
"""
update(op::KernelOperator, res, jac) = update_forms(op, res, jac, false)

"""
    update_residual(op, res) -> KernelOperator

`op` with another residual `res` and the same Jacobian, which is not read again: its groups, the sparsity pattern and
the facet data of its skeletons are kept. The residual takes the fast path of `update` (rebind) when it has the
structure of the previous one; otherwise only the residual groups are compiled again. Used by `update(op, l)` of
`AffineKernelOperator` (a new load) and by HyperFEM for stages that never evaluate the Jacobian.

As with `update`, the residual type parameter of the result is `typeof(res)`: a closure of the same definition with
other captured values keeps the type of `op`. `jacobian!` of the result evaluates the Jacobian of `op`, with the
values it captured.
"""
update_residual(op::KernelOperator, res) = update_forms(op, res, op.jac, true)

"The operator of `update` (`keepjac = false`) or of `update_residual` (`keepjac = true`: `jac` is `op.jac`, not read again)."
function update_forms(op::KernelOperator, res, jac, keepjac::Bool)
    # no regions: assembled entirely by Gridap (`gridap_operator`), or spaces without cells (compiled below: no groups)
    why = isempty(op.regions) ? unsupported_spaces(field_spaces(op.U), field_spaces(op.V)) : nothing
    if why !== nothing
        bump!(:update_full)
        keepjac && return KernelOperator(res, jac, op.U, op.V, op.fields, op.ndl, op.regions, op.rmap, op.rgroups, op.jgroups, op.pattern,
                                         op.colors, op.nthreads, op.cache_aux, op.linear_maps, op.fallback, op.skel, op.signed, op.jacobian,
                                         op.rsig, op.jsig, op.dvals, op.condensation)   # the same Jacobian: its pattern is kept
        return gridap_operator(res, jac, op.U, op.V, why, op.fallback.assem, op.nthreads, op.cache_aux, op.linear_maps, op.jacobian,
                               op.condensation)
    end
    D = num_point_dims(get_triangulation(field_spaces(op.U)[1]))
    locs = Tuple(fl.loc for fl in op.fields)
    prev = vcat(op.rgroups, op.jgroups)
    lm = op.linear_maps
    what = keepjac ? "update of the residual" : "update"
    t0 = time()
    rforms, rfb = capture(res, probes(op.U, :unknown), probes(op.V, :test))
    jforms, jfb = keepjac ? (nothing, Tuple{Any,String}[]) : capture(jac, probes(op.U, :unknown), probes(op.U, :trial), probes(op.V, :test))
    check_form_models(rforms, field_spaces(op.U)); keepjac || check_form_models(jforms, field_spaces(op.U))
    rsig = signature(rforms, rfb)
    jsig = keepjac ? op.jsig : signature(jforms, jfb)
    t1 = time()
    rebound = rsig == op.rsig && jsig == op.jsig ? rebind_all(op, rforms, jforms) : nothing
    if rebound !== nothing
        rgroups, jgroups = rebound
        warn_fallback("residual", rfb); keepjac || warn_fallback("Jacobian", jfb)   # the same fallbacks as before (once per process)
        debug_update() && println("HyperFEMKernels: $what (fast path): capture $(round(1e3 * (t1 - t0), digits=1)) ms, rebind $(round(1e3 * (time() - t1), digits=1)) ms")
        if check_rebind()
            nrows = sum(num_free_dofs, field_spaces(op.V))
            for (groups, forms, fb, kind) in ((rgroups, rforms, rfb, "residual"), (jgroups, jforms, jfb, "Jacobian"))
                forms === nothing && continue
                verify_rebind(groups, compile_groups(forms, op.U, locs, D, op.colors, prev; linear_maps=lm, fallback=copy(fb),
                                                     skel=SkeletonData[], previous_skel=op.skel, fields=op.fields, nrows, ndl=op.ndl,
                                                     regions=op.regions, rmap=op.rmap), kind)
            end
        end
        bump!(:update_fast)
        return KernelOperator(res, jac, op.U, op.V, op.fields, op.ndl, op.regions, op.rmap, rgroups, jgroups, op.pattern, op.colors, op.nthreads, op.cache_aux,
                              op.linear_maps, op.fallback, op.skel, op.signed, op.jacobian, rsig, jsig, op.dvals, op.condensation)
    end
    bump!(:update_full)
    check_value_types(field_spaces(op.U), field_spaces(op.V), rforms, something(jforms, Form[]), op.jacobian, op.signed)
    check_slots(rforms, something(jforms, Form[]))
    nrows = sum(num_free_dofs, field_spaces(op.V))
    # a kept Jacobian keeps the facet data (positions in its pattern) of its skeletons
    skel = keepjac ? jacobian_skeletons(op.skel, op.jgroups) : SkeletonData[]
    rgroups = compile_groups(rforms, op.U, locs, D, op.colors, prev; linear_maps=lm, fallback=rfb, skel, previous_skel=op.skel,
                             fields=op.fields, nrows, ndl=op.ndl, regions=op.regions, rmap=op.rmap)
    warn_fallback("residual", rfb)
    if keepjac
        jgroups, pattern = op.jgroups, op.pattern
        fb = Fallback(Any[t for (t, _) in rfb], op.fallback.jtrians, op.fallback.assem, String[w for (_, w) in rfb], op.fallback.jwhy)
    else
        jgroups = compile_groups(jforms, op.U, locs, D, op.colors, prev; linear_maps=lm, fallback=jfb, skel, previous_skel=op.skel,
                                 fields=op.fields, nrows, ndl=op.ndl, regions=op.regions, rmap=op.rmap)
        warn_fallback("Jacobian", jfb)
        fb = Fallback(rfb, jfb, op.fallback.assem)
        jskel, jskel0 = jacobian_skeletons(skel, jgroups), jacobian_skeletons(op.skel, op.jgroups)
        same = length(fb.jtrians) == length(op.fallback.jtrians) && all(t -> any(s -> s === t, op.fallback.jtrians), fb.jtrians) &&
               length(jskel) == length(jskel0) && all(s -> any(t -> t.trian === s.trian, jskel0), jskel)
        # the pattern is kept when the new forms fit in it (a form that loses a block keeps the matrices the driver
        # allocated); a form that adds a block or cells gets a new pattern
        spec = isempty(fb.jtrians) ? block_spec(jforms, jgroups, length(field_spaces(op.U)), op.regions) : nothing
        pattern = same && covers(op.pattern.spec, spec) ? op.pattern : Sparsity(spec)
    end
    newop = KernelOperator(res, jac, op.U, op.V, op.fields, op.ndl, op.regions, op.rmap, rgroups, jgroups, pattern, op.colors, op.nthreads, op.cache_aux,
                           op.linear_maps, fb, skel, op.signed, op.jacobian, rsig, jsig, op.dvals, op.condensation)
    keepjac || (eager_pattern(newop) && build_pattern!(newop))
    if debug_update()
        why = rsig != op.rsig ? "residual: $(signature_diff(rsig, op.rsig))" : "Jacobian: $(signature_diff(jsig, op.jsig))"
        println("HyperFEMKernels: $what (full path; $why): capture $(round(1e3 * (t1 - t0), digits=1)) ms, compile $(round(1e3 * (time() - t1), digits=1)) ms")
    end
    newop
end

"""
Whether the sparsity pattern is built with the operator: an assembled Jacobian with something to assemble (a load-only
operator, with no Jacobian groups and nothing assembled by Gridap, builds it only if a matrix is requested).
"""
eager_pattern(op::KernelOperator) = op.jacobian === :assembled && !(isempty(op.jgroups) && isempty(op.fallback.jtrians))

# ---------------------------------------------------------------------------------------------
# Sparsity pattern and nonzero positions

"Build the sparsity pattern and the nonzero positions of `op` if not built yet (also the facet positions of its skeletons)."
function build_pattern!(op::KernelOperator)
    p = op.pattern
    p.A0 === nothing || return p
    bump!(:patterns_built)
    nrows, ncols = sum(num_free_dofs, field_spaces(op.V)), sum(num_free_dofs, field_spaces(op.U))
    skel = jacobian_skeletons(op.skel, op.jgroups)
    extra = fallback_pattern(op.fallback, op.U, op.V, op.jac)
    c = op.condensation
    A0, nzpos = sparsity(op.regions, nrows, ncols, extra; skel, spec=p.spec, fill=c)   # with the fill of the constraints
    c === nothing || (p.plan = condensation_plan(A0, c, op.nthreads))
    p.A0, p.nzpos = A0, nzpos
    p
end

"""
    sparsity_pattern(op) -> SparseMatrixCSC

Sparsity pattern of the Jacobian of `op` (structural zeros; `allocate_jacobian` copies it). Built on
first use with `jacobian = :matrixfree`.
"""
sparsity_pattern(op::KernelOperator) = build_pattern!(op).A0::SparseMatrixCSC{Float64,Int}

"""
Positions of the `ndl × ndl` element Jacobian entries in the nonzeros of the pattern (0 = not stored). With fields on
different subdomains there is one matrix per region (not available here).
"""
function nonzero_positions(op::KernelOperator)
    p = build_pattern!(op)
    by_regions(op.regions, length(field_spaces(op.U))) &&
        throw(ArgumentError("HyperFEMKernels: nonzero_positions is not available yet for fields on different subdomains (one matrix of positions per region)"))
    isempty(p.nzpos) ? zeros(Int32, 0, 0) : p.nzpos[1]
end

"""
    HyperFEMKernels.retarget!(op, A0::SparseMatrixCSC, rows, cols) -> op

Assemble the Jacobian of `op` into matrices with the structure of `A0`, in another numbering: the entry of the free
dofs `(i, j)` goes to `(rows[i], cols[j])`. `A0` holds at least the entries of `sparsity_pattern(op)` in the new
numbering and can have more rows, columns and entries (they stay zero). This serves a matrix whose layout is imposed from outside (e.g. the local matrix of a distributed one),
without a second matrix and a copy.

Only the matrix changes: residuals, loads and unknowns keep the numbering of the spaces. From then on
`sparsity_pattern(op)` and `allocate_jacobian` have the structure of `A0` (its index arrays are shared, not copied; its
values are not read). A matrix allocated before is accepted only if it has that structure (as when `A0` is the old
pattern under a permutation): it then receives the new numbering. Residual and Jacobian are in different numberings, so
a standard Newton solver (`solve!` of Gridap, `residual_and_jacobian!` followed by a solve) gives wrong results: the
caller maps the vectors. It holds for every operator that shares the pattern (`same_pattern`), before or after it by
`update`; an `update` that changes the pattern goes back to the numbering of the spaces, so call it again when
`same_pattern` is false. An operator assembled entirely by Gridap (`gridap_operator`) gets a new pattern at every
`update`, so it loses the new numbering each time.

Once per pattern. Not available with `jacobian = :matrixfree`, `constraints` or the `LaggedAssembled` preconditioner
(it assembles in the numbering of the spaces). `rows[i] ≤ 0` (`cols[j] ≤ 0`) marks a dof without entries (as the `-1`
of GridapDistributed).
"""
function retarget!(op::KernelOperator, A0::SparseMatrixCSC{<:Any,Int}, rows::AbstractVector{<:Integer}, cols::AbstractVector{<:Integer})
    op.jacobian === :assembled ||
        throw(ArgumentError("HyperFEMKernels: retarget! needs an assembled Jacobian (got jacobian = :$(op.jacobian))"))
    op.condensation === nothing ||
        throw(ArgumentError("HyperFEMKernels: retarget! is not available with constraints between dofs"))
    p = build_pattern!(op)
    p.target === nothing || throw(ArgumentError("HyperFEMKernels: the pattern of the operator was already retargeted"))
    old = p.A0::SparseMatrixCSC{Float64,Int}
    target = (target_indices(rows, size(old, 1), size(A0, 1), "row"), target_indices(cols, size(old, 2), size(A0, 2), "column"))
    newpos = target_positions(old, A0, target...)              # it can throw: nothing is changed before
    foreach(nzpos -> move_positions!(nzpos, newpos), p.nzpos)  # in place: the operators of `update` share these arrays
    foreach(sd -> move_positions!(sd.nzpos, newpos), jacobian_skeletons(op.skel, op.jgroups))
    empty!(p.checked)
    p.A0 = SparseMatrixCSC(size(A0)..., SparseArrays.getcolptr(A0), rowvals(A0), zeros(nnz(A0)))
    p.target = target
    op
end

"The indices given to `retarget!`, checked: one per dof, in the matrix (or ≤ 0: absent, stored as 0), all different."
function target_indices(ids, ndofs::Int, n::Int, what::String)
    length(ids) == ndofs || throw(DimensionMismatch("HyperFEMKernels: retarget! needs one $what per dof ($ndofs; got $(length(ids)))"))
    seen = falses(n)
    for i in ids
        i <= 0 && continue
        1 <= i <= n && !seen[i] || throw(ArgumentError("HyperFEMKernels: retarget! got the $what $i twice or outside the matrix ($n)"))
        seen[i] = true
    end
    Int32[max(i, 0) for i in ids]
end

"Position in the nonzeros of `A0` of each nonzero of `old`."
function target_positions(old::SparseMatrixCSC, A0::SparseMatrixCSC, rows::Vector{Int32}, cols::Vector{Int32})
    newpos = zeros(Int32, nnz(old))
    rv, rv0, cp0 = rowvals(old), rowvals(A0), SparseArrays.getcolptr(A0)
    for j in axes(old, 2), k in nzrange(old, j)
        r, c = rows[rv[k]], cols[j]
        r > 0 && c > 0 && (newpos[k] = stored_position(rv0, cp0[c], cp0[c+1] - 1, r))
        newpos[k] > 0 || throw(ArgumentError("HyperFEMKernels: the matrix given to retarget! does not store the entry of the dofs ($(rv[k]), $j)"))
    end
    newpos
end

function move_positions!(nzpos::Matrix{Int32}, newpos::Vector{Int32})
    Threads.@threads for e in eachindex(nzpos)
        @inbounds k = nzpos[e]
        k > 0 && (nzpos[e] = newpos[k])
    end
    nzpos
end

"A matrix that Gridap fills in the numbering of the spaces, stored in that of `retarget!` (the parts it assembles)."
struct Renumbered{T,M<:AbstractMatrix{T}} <: AbstractMatrix{T}
    A::M
    rows::Vector{Int32}
    cols::Vector{Int32}
end
Base.size(R::Renumbered) = (length(R.rows), length(R.cols))
@inline Algebra.add_entry!(combine::Function, R::Renumbered, v, i, j) = add_entry!(combine, R.A, v, R.rows[i], R.cols[j])
@inline Algebra.add_entry!(::Function, R::Renumbered, ::Nothing, i, j) = R

"`A` as Gridap has to see it, to add entries in the numbering of the spaces."
in_dof_numbering(A, p::Sparsity) = p.target === nothing ? A : Renumbered(A, p.target...)

"Pattern and positions of one set of fields on every cell (`ncells` cells)."
function sparsity(fields::Vector{FieldLayout}, ndl::Int, ncells::Int, nrows::Int, ncols::Int, extra=nothing; kw...)
    A0, nzpos = sparsity([Region(fields, ndl)], nrows, ncols, extra; kw...)
    A0, nzpos[1]
end

"Global free rows and columns of the local dofs of each cell of a region (`0`: Dirichlet)."
function cell_dofs(fields::Vector{FieldLayout}, ndl::Int, ncells::Int)
    grow = zeros(Int32, ndl, ncells)
    gcol = zeros(Int32, ndl, ncells)
    for fl in fields, cell in 1:ncells, j in 1:fl.nd
        r = fl.test_ids[j, cell]
        c = fl.trial_ids[j, cell]
        grow[fl.loc+j, cell] = r > 0 ? fl.test_off + r : 0
        gcol[fl.loc+j, cell] = c > 0 ? fl.trial_off + c : 0
    end
    grow, gcol
end

"""
Sparsity pattern of the Jacobian of `regions` (plus the pattern `extra` of the part assembled by Gridap, the facets
of the skeletons `skel` and, with `fill` (a `Condensation`), the entries its condensation writes) and the positions of
the element entries of each region in its nonzeros.
"""
function sparsity(regions::Vector{Region}, nrows::Int, ncols::Int, extra=nothing;
                  skel::Vector{SkeletonData}=SkeletonData[], spec=nothing, fill=nothing)
    keys = UInt64[]
    dofs = Tuple{Matrix{Int32},Matrix{Int32}}[]
    fulls = Bool[]
    for (k, reg) in enumerate(regions)
        ncells, ndl = region_ncells(reg), reg.ndl
        grow, gcol = cell_dofs(reg.fields, ndl, ncells)
        cmask = cell_block_mask(spec, k, length(reg.fields), ncells)
        full = cmask === nothing    # every (test, trial) pair of every cell: the plain pattern
        full ? full_keys!(keys, grow, gcol, ndl, ncells) : block_keys!(keys, cmask, reg.fields, grow, gcol, ncells)
        push!(dofs, (grow, gcol)); push!(fulls, full)
    end
    if extra !== nothing   # union with the pattern of the Gridap-assembled part
        rv, cp = rowvals(extra), SparseArrays.getcolptr(extra)
        for c in 1:ncols, p in cp[c]:cp[c+1]-1
            push!(keys, (UInt64(c) << 32) | UInt64(rv[p]))
        end
    end
    for sd in skel          # coupling between the two cells of every facet
        k = spec === nothing ? nothing : findfirst(x -> x[1] === sd.trian, spec.skel)
        mask = k === nothing ? nothing : region_skeleton_mask(spec.skel[k][2], regions, sd.pair)
        a, b = sd.pair
        skeleton_keys!(keys, sd, dofs[a]..., dofs[b]..., regions[a].ndl, regions[b].ndl; fields_p=regions[a].fields,
                       fields_m=regions[b].fields, mask)
    end
    sort!(keys)
    unique!(keys)
    fill === nothing || add_fill_keys!(keys, fill)     # the entries the condensation of constraints writes
    cnt = zeros(Int, ncols)
    rowval = Vector{Int}(undef, length(keys))
    for (k, key) in enumerate(keys)
        cnt[Int(key >> 32)] += 1
        rowval[k] = Int(key & 0xffffffff)
    end
    colptr = Vector{Int}(undef, ncols + 1)
    colptr[1] = 1
    for c in 1:ncols
        colptr[c+1] = colptr[c] + cnt[c]
    end
    A0 = SparseMatrixCSC(nrows, ncols, colptr, rowval, zeros(length(keys)))
    for sd in skel
        a, b = sd.pair
        skeleton_positions!(sd, dofs[a]..., dofs[b]..., regions[a].ndl, regions[b].ndl, colptr, rowval)
    end
    nzpos = Matrix{Int32}[]
    for (k, reg) in enumerate(regions)
        ndl, ncells = reg.ndl, region_ncells(reg)
        push!(nzpos, cell_positions!(zeros(Int32, ndl * ndl, ncells), dofs[k]..., ndl, ncells, colptr, rowval, Val(fulls[k])))
    end
    A0, nzpos
end

"""
Blocks of each cell (`nf² × ncells`): the union of the masks of the triangulations the cell belongs to, so that
overlapping triangulations (volume and boundary, subdomains) add each key once; `nothing` when every block of
every cell is set (or `spec === nothing`).
"""
function cell_block_mask(spec, region::Int, nf::Int, ncells::Int)
    spec === nothing && return nothing
    cmask = falses(nf * nf, ncells)
    for (_, cmap, m, r) in spec.cells
        r == region || continue
        for cell in cmap, k in eachindex(m)
            cell > 0 && m[k] && (cmask[k, cell] = true)    # 0: a cell of another region
        end
    end
    all(cmask) ? nothing : cmask
end

"Keys of every free (test, trial) pair of every cell."
function full_keys!(keys::Vector{UInt64}, grow::Matrix{Int32}, gcol::Matrix{Int32}, ndl::Int, ncells::Int)
    sizehint!(keys, ncells * ndl * ndl)
    for cell in 1:ncells
        cell_keys!(keys, grow, gcol, cell, 1:ndl, 1:ndl)
    end
    keys
end

"Keys of the blocks set in `cmask` on each cell."
function block_keys!(keys::Vector{UInt64}, cmask::BitMatrix, fields::Vector{FieldLayout}, grow::Matrix{Int32},
                     gcol::Matrix{Int32}, ncells::Int)
    nf = length(fields)
    n = 0
    for k in 1:nf*nf
        n += count(view(cmask, k, :)) * fields[mod1(k, nf)].nd * fields[fld1(k, nf)].nd
    end
    sizehint!(keys, n)
    for cell in 1:ncells, fj in 1:nf, fi in 1:nf
        cmask[fi+(fj-1)*nf, cell] || continue
        cell_keys!(keys, grow, gcol, cell, fields[fi].loc+1:fields[fi].loc+fields[fi].nd,
                   fields[fj].loc+1:fields[fj].loc+fields[fj].nd)
    end
    keys
end

"""
Positions of the entries of every cell in the nonzeros. `FULL`: every free pair is stored (no membership test);
otherwise a pair of a block without a term gets 0.
"""
function cell_positions!(nzpos::Matrix{Int32}, grow::Matrix{Int32}, gcol::Matrix{Int32}, ndl::Int, ncells::Int,
                         colptr::Vector{Int}, rowval::Vector{Int}, ::Val{FULL}) where {FULL}
    Threads.@threads for cell in 1:ncells
        for jj in 1:ndl
            c = gcol[jj, cell]
            c > 0 || continue
            lo, hi = colptr[c], colptr[c+1] - 1
            for ii in 1:ndl
                r = grow[ii, cell]
                r > 0 || continue
                nzpos[ii+(jj-1)*ndl, cell] = FULL ? searchsortedfirst(view(rowval, lo:hi), r) + lo - 1 :
                                             stored_position(rowval, lo, hi, r)
            end
        end
    end
    nzpos
end

"Add the keys `(col << 32) | row` of the free (rows × cols) pairs of the local dofs of `cell`."
@inline function cell_keys!(keys::Vector{UInt64}, grow::Matrix{Int32}, gcol::Matrix{Int32}, cell, rows, cols)
    for jj in cols
        c = gcol[jj, cell]
        c > 0 || continue
        for ii in rows
            r = grow[ii, cell]
            r > 0 && push!(keys, (UInt64(c) << 32) | UInt64(r))
        end
    end
    keys
end

"Position of row `r` in the stored rows `rowval[lo:hi]` of a column, or 0 if it is not stored."
@inline function stored_position(rowval, lo::Int, hi::Int, r)
    p = searchsortedfirst(view(rowval, lo:hi), r) + lo - 1
    p <= hi && rowval[p] == r ? Int32(p) : Int32(0)
end

# ---------------------------------------------------------------------------------------------
# Algebra interface

Algebra.allocate_residual(op::KernelOperator, x::AbstractVector) = zeros(value_type(op), sum(num_free_dofs, field_spaces(op.V)))
Algebra.allocate_jacobian(op::KernelOperator, x::AbstractVector) =
    op.jacobian === :matrixfree ? MatrixFreeJacobian(op) : register_matrix!(pattern_matrix(sparsity_pattern(op), value_type(op)), op.pattern)
Algebra.zero_initial_guess(op::KernelOperator) = zeros(value_type(op), sum(num_free_dofs, field_spaces(op.U)))
"A matrix with the structure of the pattern `A0` and zero values of type `T`."
pattern_matrix(A0::SparseMatrixCSC, ::Type{Float64}) = copy(A0)
pattern_matrix(A0::SparseMatrixCSC, ::Type{T}) where {T} =
    SparseMatrixCSC(size(A0)..., copy(SparseArrays.getcolptr(A0)), copy(rowvals(A0)), zeros(T, nnz(A0)))

function Algebra.residual!(b::AbstractVector, op::KernelOperator, x::AbstractVector)
    c = op.condensation
    c === nothing ? assemble_residual!(b, op, x) : constrained_residual!(b, op, x, c)
end

function Algebra.jacobian!(A::SparseMatrixCSC, op::KernelOperator, x::AbstractVector)
    c = op.condensation
    c === nothing ? assemble_jacobian!(A, op, x) : constrained_jacobian!(A, op, x, c)
end

"The residual of the forms of `op` at `x`, without the condensation of its constraints."
function assemble_residual!(b::AbstractVector, op::KernelOperator, x::AbstractVector)
    check_assembly_types(op, b, x)
    fill!(b, 0.0)
    dvals = refresh_dirichlet_values!(op)
    for g in op.rgroups
        run_cells!(Val(:res), b, nothing, op, g, x, dvals)
    end
    fallback_residual!(b, op, x)
end

"The Jacobian of the forms of `op` at `x` in the pattern of `op`, without the condensation of its constraints."
function assemble_jacobian!(A::SparseMatrixCSC, op::KernelOperator, x::AbstractVector)
    build_pattern!(op)             # positions (cells and facets) exist even if `A` was not allocated by `op`
    check_matrix(A, op.pattern)
    check_assembly_types(op, A, x)
    fill!(nonzeros(A), 0.0)
    dvals = refresh_dirichlet_values!(op)
    for g in op.jgroups
        run_cells!(Val(:jac), nothing, nonzeros(A), op, g, x, dvals)   # the nonzeros (a heap vector: no boxing per group)
    end
    # renumbered here, not in `fallback_jacobian!`: the matrix-free fallback (`Afb`) stays in the dof numbering. The
    # wrapper only when there is a fallback: building it allocates
    isempty(op.fallback.jtrians) || fallback_jacobian!(in_dof_numbering(A, op.pattern), op, x)
    A
end

function Algebra.residual_and_jacobian!(b::AbstractVector, A::AbstractMatrix, op::KernelOperator, x::AbstractVector)
    residual!(b, op, x)
    jacobian!(A, op, x)
    (b, A)
end

# ---------------------------------------------------------------------------------------------
# Auxiliary data: dense values at the quadrature points
#
# Auxiliary data (fields that do not depend on the unknown/test/trial functions: previous states,
# interpolated fields, functions of x, constants) is evaluated (by the engine for FE functions and
# functions of x, by Gridap otherwise) into dense `np × ncells` arrays, so the element kernels only read plain arrays (requirement for GPU execution). The arrays
# are allocated once per group (first assembly) and refilled in place at every assembly, so that a
# field that changes between assemblies (a previous state updated per load step) is always current
# and the assembly allocates nothing for them; with `cache_aux = true` they are filled only once.
# Only the columns a group integrates (`Group.cols`, its colours) are filled: the other columns (cells of other
# regions, faces of other classes) are never read and stay uninitialised.

"Dense values (np × ncells) of the auxiliary arrays of a group (a tuple of type `AUX`), newly allocated."
function materialize_aux(g::Group{NSV,NSU,PF,TT,AUX}, nthreads::Int) where {NSV,NSU,PF,TT,AUX}
    np, ncells = g.geo.np, size(g.geo.coords, 2)
    vals = ntuple(length(g.aux)) do k
        a = g.aux[k]                                   # not inferred: function barrier below
        a isa StateColumns && return a.M               # a KernelState: its matrix is the dense value
        Matrix{eltype(eltype(a))}(undef, np, ncells)
    end
    materialize_aux!(AUX(vals)::AUX, g, nthreads)      # the assertion keeps the callers' inference precise (Julia 1.10)
end

"""
Refills the dense auxiliary values `vals` of a group in place: FE functions by the engine
(`materialize_fe!`, from their current nodal values), functions of the coordinates by the engine
(`materialize_coord!`, at Gridap's physical points stored with the group's geometry), other arrays by Gridap; KernelStates
are read directly, not copied.
"""
function materialize_aux!(vals::AUX, g::Group{NSV,NSU,PF,TT,AUX}, nthreads::Int) where {NSV,NSU,PF,TT,AUX}
    for k in 1:length(g.aux)
        materialize_one!(vals[k], g.aux[k], g, max(1, nthreads), k)    # one dynamic call per array (heap arguments only)
    end
    vals
end

"Number of tasks to fill an auxiliary array of `ncols` columns of `np` points with `nt` threads: at least `AUX_WORK_PER_TASK` points per task."
aux_tasks(nt::Int, ncols::Int, np::Int) = clamp((ncols * np) ÷ max(1, AUX_WORK_PER_TASK[]), 1, max(1, nt))

# One auxiliary array of a group: one task (no spawn, no allocation) or one per chunk of cells.
function materialize_one!(M::Matrix, a::CoordArray, g::Group, nt::Int, k::Int)
    # a function of the coordinates kept by `engine_aux`: f at Gridap's points stored with the geometry,
    # only on the columns the group integrates (a boundary group: the faces of its class)
    np = g.geo.np
    ncols = length(g.geo.points[][1])
    nt = aux_tasks(nt, ncols, np)
    if nt == 1 || ncols <= 1
        materialize_coord!(M, a, 1:ncols, np, g.geo)
    else
        @sync for ch in Iterators.partition(1:ncols, cld(ncols, nt))
            Threads.@spawn materialize_coord!(M, a, ch, np, g.geo)
        end
    end
    M
end
function materialize_one!(M::Matrix, a::FEArray, g::Group, nt::Int, k::Int)
    np, ncells = g.geo.np, size(g.geo.coords, 2)
    # cell integrals at the points of the FE leaf's basis table; anything else (boundary integrals,
    # other points) takes Gridap's lazy array, which gives the same values
    (g.geo.Jf === nothing && length(a) == ncells && size(a.fe.N, 1) == np) || return materialize_gridap!(M, a, g, nt)
    # only the cells the group integrates (one region, one class of faces): a range when it integrates them all, so the
    # tasks capture ranges as before (no views)
    length(g.cols) == ncells ? fill_fe!(M, a, g, nt, k, 1:ncells) : fill_fe!(M, a, g, nt, k, g.cols)
end
function fill_fe!(M::Matrix, a::FEArray, g::Group, nt::Int, k::Int, cells)
    np, n = g.geo.np, length(cells)
    nt = aux_tasks(nt, n, np)
    if nt == 1 || n <= 1
        materialize_fe!(M, a, cells, np, g.geo, fe_buffer(g, k, 1, a))
    else
        chunks = Iterators.partition(cells, cld(n, nt))
        for t in 1:length(chunks)
            fe_buffer(g, k, t, a)                    # allocated serially, before the tasks
        end
        @sync for (t, ch) in enumerate(chunks)
            Threads.@spawn materialize_fe!(M, a, ch, np, g.geo, fe_buffer(g, k, t, a))
        end
    end
    M
end
materialize_one!(M::Matrix, a, g::Group, nt::Int, k::Int) = materialize_gridap!(M, a, g, nt)
function materialize_gridap!(M::Matrix, a, g::Group, nt::Int)
    a isa StateColumns && return M               # a KernelState (states.jl): its matrix is the dense value
    ncells = size(g.geo.coords, 2)
    length(g.cols) == ncells ? fill_gridap!(M, a, g, nt, 1:ncells) : fill_gridap!(M, a, g, nt, g.cols)
end
function fill_gridap!(M::Matrix, a, g::Group, nt::Int, cells)
    np, n = g.geo.np, length(cells)
    if nt == 1 || n <= 1
        _materialize!(M, a, cells, np)
    else
        @sync for ch in Iterators.partition(cells, cld(n, nt))
            Threads.@spawn _materialize!(M, a, ch, np)
        end
    end
    M
end

"Local dof vector of the auxiliary FE function `a` (slot `k` of the group) for task `t`, allocated once."
function fe_buffer(g::AbstractGroup, k::Int, t::Int, a::FEArray)
    T = eltype(a.fe.free)
    nd = a.fe.nd
    v = get(g.work.fe, k, nothing)
    v === nothing && (v = g.work.fe[k] = Any[])
    while length(v) < t
        push!(v, zeros(T, nd))
    end
    b = v[t]
    (b isa Vector{T} && length(b) == nd) || (b = v[t] = zeros(T, nd))
    b::Vector{T}
end
function _materialize!(M::Matrix, a, cells, np::Int)
    cache = array_cache(a)
    for cell in cells
        v = getindex!(cache, a, cell)
        @inbounds for q in 1:np
            M[q, cell] = v[q]
        end
    end
    M
end

function aux_data(op, g::Group{NSV,NSU,PF,TT,AUX}) where {NSV,NSU,PF,TT,AUX}   # op: KernelOperator or KernelFunctional (nthreads, cache_aux)
    if g.auxcache[] === nothing
        g.auxcache[] = materialize_aux(g, op.nthreads)                 # first assembly: allocate and fill
    elseif !op.cache_aux
        materialize_aux!(g.auxcache[]::AUX, g, op.nthreads)            # refill the same buffers
    end
    g.auxcache[]::AUX
end

# ---------------------------------------------------------------------------------------------
# Element computations (no assembly): gather, element residual/Jacobian, scatter.
# The element functions only read dense arrays; the scatter is the part that changes for MPI
# (local numbering + communication) and GPU (atomics or colours).

"Local values of the unknowns of `cell` (free values and Dirichlet values), from position `shift` of `xl`."
@inline function gather_cell!(xl, fields::Vector{FieldLayout}, x, dvals, cell::Integer, shift::Int=0)
    for fl in fields
        off = fl.trial_off
        dv = dvals[fl.field]
        @inbounds for j in 1:fl.nd
            id = fl.trial_ids[j, cell]
            xl[shift+fl.loc+j] = id > 0 ? x[off+id] : dv[-id]
        end
    end
    xl
end

"Jacobian (transposed, `Jt[K, i] = ∂x_i/∂ξ_K`) of the cell map at point `q` of `cell`, completed on manifold cells."
@inline function point_jacobian(geo::GeoTable{D}, q::Int, cell::Integer) where {D}
    Jt = zero(TensorValue{D,D,Float64,D * D})
    @inbounds for n in 1:geo.ng
        Jt += outer(geo.dM[q, n], geo.coords[n, cell])
    end
    geo.dc < D && (Jt = complete_frame(Jt, geo.dc))
    Jt
end

"Geometry at point `q` of `cell`: (dV, inverse of Jt, Jt)."
@inline function point_geometry(geo::GeoTable{D}, q::Int, cell::Integer) where {D}
    Jt = point_jacobian(geo, q, cell)
    (geo.w[q] * measure(Jt, geo.Jf), inv(Jt), Jt)
end

"""
Geometry of a cell computed once when its map is affine (`GeoTable.cellaff`): `Jt`, its inverse and the
measure factor (`dV = w_q ⋅ m`), the same at every point. `affine = false`: computed per point.
"""
struct CellGeometry{D,N}
    affine::Bool
    m::Float64
    iJt::TensorValue{D,D,Float64,N}
    Jt::TensorValue{D,D,Float64,N}
end

"`CellGeometry` of `cell` (one Jacobian, its inverse and determinant for an affine cell; nothing computed otherwise)."
@inline function cell_geometry(geo::GeoTable{D}, cell::Integer) where {D}
    if @inbounds geo.cellaff[cell]
        Jt = point_jacobian(geo, 1, cell)
        return CellGeometry{D,D * D}(true, measure(Jt, geo.Jf), inv(Jt), Jt)
    end
    z = zero(TensorValue{D,D,Float64,D * D})
    CellGeometry{D,D * D}(false, 0.0, z, z)
end

"Geometry at point `q` of `cell` with the cell's `CellGeometry`: reused on affine cells, per point otherwise."
@inline point_geometry(geo::GeoTable, cg::CellGeometry, q::Int, cell::Integer) =
    cg.affine ? (@inbounds(geo.w[q]) * cg.m, cg.iJt, cg.Jt) : point_geometry(geo, q, cell)

"Curvature of the cell map at point `q` (`point_curvature`): zero on an affine cell."
@inline point_curvature(geo::GeoTable{D}, cg::CellGeometry, q::Int, cell::Integer, hu::Val{false}) where {D} = nothing
@inline point_curvature(geo::GeoTable{D}, cg::CellGeometry, q::Int, cell::Integer, hu::Val{true}) where {D} =
    cg.affine ? ntuple(_ -> zero(SMatrix{D,D,Float64,D * D}), Val(D)) : point_curvature(geo, q, cell, hu)

"""
    complete_frame(Jt, dc)

`Jt` of a manifold cell (rows `1:dc`: the tangent vectors ∂x/∂ξ_K; rows `dc+1:D`: zero, from the
zero-padded reference gradients) completed with an orthonormal frame of the normal space, so that
`|det| = meas` of the cell and `inv(Jt)` restricted to the first `dc` columns is `pinvJt` of the
rectangular Jacobian (the normal rows are orthogonal to the tangent ones). Branch-free arithmetic
per point (GPU-compatible).
"""
@inline complete_frame(Jt::TensorValue{1,1}, dc::Int) = Jt
@inline function complete_frame(Jt::TensorValue{2,2,Float64}, dc::Int)
    t1, t2 = Jt[1, 1], Jt[1, 2]
    s = 1.0 / sqrt(t1 * t1 + t2 * t2)
    TensorValue{2,2,Float64,4}((t1, -t2 * s, t2, t1 * s))          # column-major: rows (t; n̂)
end
@inline function complete_frame(Jt::TensorValue{3,3,Float64}, dc::Int)
    t = VectorValue(Jt[1, 1], Jt[1, 2], Jt[1, 3])
    if dc == 2                                                      # surface: n̂ = t1 × t2 / |t1 × t2|
        t2 = VectorValue(Jt[2, 1], Jt[2, 2], Jt[2, 3])
        n = _cross3(t, t2)
        n = n / sqrt(n ⋅ n)
        return TensorValue{3,3,Float64,9}((t[1], t2[1], n[1], t[2], t2[2], n[2], t[3], t2[3], n[3]))
    end
    # curve: two unit normals, from the coordinate axis least aligned with t
    a = abs(t[1]) <= abs(t[2]) && abs(t[1]) <= abs(t[3]) ? VectorValue(1.0, 0.0, 0.0) :
        abs(t[2]) <= abs(t[3]) ? VectorValue(0.0, 1.0, 0.0) : VectorValue(0.0, 0.0, 1.0)
    n1 = _cross3(t, a)
    n1 = n1 / sqrt(n1 ⋅ n1)
    n2 = _cross3(t, n1)
    n2 = n2 / sqrt(n2 ⋅ n2)
    TensorValue{3,3,Float64,9}((t[1], n1[1], n2[1], t[2], n1[2], n2[2], t[3], n1[3], n2[3]))
end
@inline _cross3(a::VectorValue{3}, b::VectorValue{3}) =
    VectorValue(a[2] * b[3] - a[3] * b[2], a[3] * b[1] - a[1] * b[3], a[1] * b[2] - a[2] * b[1])

"""
Signs of the local dofs of `cell` (±1 on the H(div) fields, 1 elsewhere) into `sg` from position
`shift`. The local values are multiplied by them after `gather_cell!` and the element residual and
Jacobian before the scatter (`apply_signs!`): the kernels then see the unsigned reference shape functions.
"""
@inline function cell_signs!(sg, fields::Vector{FieldLayout}, cell::Integer, shift::Int=0)
    for fl in fields
        if has_signs(fl)
            @inbounds for j in 1:fl.nd
                sg[shift+fl.loc+j] = fl.signs[j, cell]
            end
        else
            @inbounds for j in 1:fl.nd
                sg[shift+fl.loc+j] = 1.0
            end
        end
    end
    sg
end
@inline function apply_signs!(v::AbstractVector, sg, n::Int)
    @inbounds @simd for i in 1:n
        v[i] *= sg[i]
    end
    v
end
@inline function apply_signs!(K::AbstractMatrix, sg, n::Int)
    @inbounds for jj in 1:n
        s = sg[jj]
        @simd for ii in 1:n
            K[ii, jj] *= s * sg[ii]
        end
    end
    K
end
@inline measure(Jt, ::Nothing) = meas(Jt)           # volume
@inline measure(Jt, Jf) = meas(Jf ⋅ Jt)             # surface: Jacobian of the face map composed with the cell map

"Element residual of `cell` into `re` (local numbering of the element)."
function element_residual!(re, g::Group{NSV,NSU,PF,TT,AUX,SV,SU,D,NF,LF,JF}, xl, auxd,
                           cell::Integer) where {NSV,NSU,PF,TT,AUX,SV,SU,D,NF,LF,JF}
    fill!(re, 0.0)
    tables, locs, pf = g.tables, g.locs, g.pf
    zsv = zero(SVector{NSV,Float64})
    hu = hess_use(g)
    cg = cell_geometry(g.geo, cell)          # Jt, inv(Jt) and the measure once if the cell is affine
    for q in 1:g.geo.np
        dV, iJt, Jt = point_geometry(g.geo, cg, q, cell)
        Φ = point_curvature(g.geo, cg, q, cell, hu)
        FV = field_values(tables, locs, g.use, xl, q, iJt, Jt, Φ)
        Aq = map(a -> @inbounds(a[q, cell]), auxd)
        R = if LF === Nothing
            ForwardDiff.gradient(s -> pf.core(pf.ops, pf.coefs, FV, Aq, s, EMPTY_SLOTS), zsv)
        else
            apply_maps(g.lin, g.lin.state(g.lin.ops, FV, Aq), Val(NSV))
        end
        map((t, l, sm) -> contract_residual!(re, t, l, sm, R, q, iJt, Jt, Φ, dV), tables, locs, g.smv)
    end
    re
end

"""
Element residual of `cell` as matrix products (node-contiguous dofs): the point loop only stores the
transformed slot coefficients `C_f[(q,jj), c]`; then `re_f = B_f · C_f` per field with the reference
weight table `B_f` (`residual_weights`), so the sum over the points runs in registers.
Buffers from `rm_buffers`.
"""
function element_residual_mm!(re, g::Group{NSV,NSU,PF,TT,AUX,SV,SU,D,NF,LF,JF}, xl, auxd, cell::Integer,
                              Cb, Mb) where {NSV,NSU,PF,TT,AUX,SV,SU,D,NF,LF,JF}
    fill!(re, 0.0)
    tables, locs, pf = g.tables, g.locs, g.pf
    np = g.geo.np
    zsv = zero(SVector{NSV,Float64})
    hu = hess_use(g)
    cg = cell_geometry(g.geo, cell)          # Jt, inv(Jt) and the measure once if the cell is affine
    for q in 1:np
        dV, iJt, Jt = point_geometry(g.geo, cg, q, cell)
        Φ = point_curvature(g.geo, cg, q, cell, hu)
        FV = field_values(tables, locs, g.use, xl, q, iJt, Jt, Φ)
        Aq = map(a -> @inbounds(a[q, cell]), auxd)
        R = if LF === Nothing
            ForwardDiff.gradient(s -> pf.core(pf.ops, pf.coefs, FV, Aq, s, EMPTY_SLOTS), zsv)
        else
            apply_maps(g.lin, g.lin.state(g.lin.ops, FV, Aq), Val(NSV))
        end
        map((t, sm, C) -> residual_coefs!(C, t, sm, R, q, iJt, Jt, Φ, dV), tables, g.smv, Cb)
    end
    residual_products_all!(re, tables, locs, g.smv, g.rb, Cb, Mb, np)
    re
end

"""
`re_f += B_f · C_f` (nn × R times R × nc, R = np·LV) through the work matrix `M` (nn × nc), then
added at the dof positions. With few columns (nc ≤ 3) the plain loops — points outer, nodes inner
(unit stride in `B`), the nc accumulators of each node updated together — run faster than the
tiled `gemm_add!` of the Jacobian.
"""
@inline function residual_products!(re, t::AbstractFieldTable{D,T,NN,NC,true}, loc::Int, sp::SlotSpec{NC,LV}, B, C, M,
                                    np::Int) where {D,T,NN,NC,LV}
    LV == 0 && return re
    LR = lvref(t, sp)
    fill!(M, 0.0)
    @inbounds for r in 1:np*LR
        cr = ntuple(c -> C[r, c], Val(NC))
        @simd for n in 1:NN
            b = B[n, r]
            for c in 1:NC
                M[n, c] = muladd(b, cr[c], M[n, c])
            end
        end
    end
    @inbounds for c in 1:NC
        o = loc + t.ldof[1, c] - 1
        @simd for n in 1:NN
            re[o+n] += M[n, c]
        end
    end
    re
end

"`residual_products!` of every field; generated (no closures over the tuples, which would allocate)."
@inline @generated function residual_products_all!(re, tables::NTuple{NF,Any}, locs, smv, rb, Cb, Mb, np) where {NF}
    calls = [:(residual_products!(re, tables[$f], locs[$f], smv[$f], rb[$f], Cb[$f], Mb[$f], np)) for f in 1:NF]
    quote
        $(calls...)
        re
    end
end

"Buffers of the matrix-product residual: coefficients (np·LR × nc, `lvref`) and work matrix (nn × nc) per field."
rm_buffers(g::Group) = rm_buffers(g.tables, g.smv, g.geo.np)
function rm_buffers(tables, smv, np::Int)
    Cb = map((t, sm) -> zeros(np * lvref(t, sm), t.nc), tables, smv)
    Mb = map(t -> zeros(t.nn, t.nc), tables)
    Cb, Mb
end

"Element Jacobian of `cell` into `KeT` (transposed: KeT[trial, test], local numbering)."
function element_jacobian!(KeT, g::Group{NSV,NSU,PF,TT,AUX,SV,SU,D,NF,LF,JF}, xl, auxd, cell::Integer,
                           dNb) where {NSV,NSU,PF,TT,AUX,SV,SU,D,NF,LF,JF}
    fill!(KeT, 0.0)
    tables, locs, pf = g.tables, g.locs, g.pf
    hu = hess_use(g)
    cg = cell_geometry(g.geo, cell)          # Jt, inv(Jt) and the measure once if the cell is affine
    for q in 1:g.geo.np
        dV, iJt, Jt = point_geometry(g.geo, cg, q, cell)
        Φ = point_curvature(g.geo, cg, q, cell, hu)
        map((t, W, sv, su) -> point_weights!(W, t, q, iJt, Jt, Φ, hess_weights(sv, su)), tables, dNb, g.smv, g.smu)
        FV = field_values(tables, locs, g.use, xl, q, iJt, Jt, Φ)
        Aq = map(a -> @inbounds(a[q, cell]), auxd)
        T = point_tangent(g.lin, pf, FV, Aq, Val(NSV), Val(NSU))   # T[test slot, trial slot]
        map((tf, lf, smf, bf) -> map((tg, lg, smg, bg) ->
                contract_jacobian!(KeT, tf, lf, smf, bf, tg, lg, smg, bg, T, dV),
                tables, locs, g.smu, dNb),
            tables, locs, g.smv, dNb)
    end
    KeT
end

"""
Element Jacobian of `cell` as matrix products (requires node-contiguous dofs); buffers from
`mm_buffers`. The quadrature points are processed in blocks of `POINT_BLOCK[]` points so that
the G and B buffers of a block stay in L1 cache during the products (0 = all points at once).
"""
function element_jacobian_mm!(KeT, g::Group{NSV,NSU,PF,TT,AUX,SV,SU,D,NF,LF,JF}, xl, auxd, cell::Integer,
                              Wb, Bb, Gb, qb::Int=point_block(g.geo.np)) where {NSV,NSU,PF,TT,AUX,SV,SU,D,NF,LF,JF}
    # `qb`: points per block, the one the buffers `Bb`, `Gb` were sized for (`mm_buffers`)
    fill!(KeT, 0.0)
    tables, locs, pf = g.tables, g.locs, g.pf
    np = g.geo.np
    hu = hess_use(g)
    cg = cell_geometry(g.geo, cell)          # Jt, inv(Jt) and the measure once if the cell is affine
    for q0 in 1:qb:np
        nq = min(qb, np - q0 + 1)
        for ql in 1:nq
            q = q0 + ql - 1
            dV, iJt, Jt = point_geometry(g.geo, cg, q, cell)
            Φ = point_curvature(g.geo, cg, q, cell, hu)
            map((t, W, sv, su) -> point_weights!(W, t, q, iJt, Jt, Φ, hess_weights(sv, su)), tables, Wb, g.smv, g.smu)
            FV = field_values(tables, locs, g.use, xl, q, iJt, Jt, Φ)
            Aq = map(a -> @inbounds(a[q, cell]), auxd)
            T = point_tangent(g.lin, pf, FV, Aq, Val(NSV), Val(NSU))   # T[test slot, trial slot]
            map((t, sm, W, B) -> store_test_weights!(B, sm, W, ql, t.nn), tables, g.smv, Wb, Bb)
            map((smf, Gf) -> map((tg, smg, Wg, G) -> store_trial_block!(G, smf, smg, Wg, T, ql, dV, tg.nn),
                                 tables, g.smu, Wb, Gf), g.smv, Gb)
        end
        map((tf, lf, smf, B, Gf) -> map((tg, lg, smg, G) -> block_products!(KeT, tf, lf, smf, B, tg, lg, smg, G, nq),
                                        tables, locs, g.smu, Gf), tables, locs, g.smv, Bb, Gb)
    end
    KeT
end

"Points per block of the matrix-product path (`HFK_POINT_BLOCK`, 0 = all points of the cell)."
const POINT_BLOCK = Ref(12)

"`nthreads` of a constructor, checked (at least one task)."
check_nthreads(n::Integer) = n >= 1 ? n : throw(ArgumentError("HyperFEMKernels: nthreads must be at least 1 (got $n)"))

function env_flag(name, default::Bool)
    v = lowercase(strip(get(ENV, name, "")))
    isempty(v) && return default
    v in ("1", "true", "yes", "on") && return true
    v in ("0", "false", "no", "off") && return false
    @warn "HyperFEMKernels: $name=$(ENV[name]) is not a boolean; using $default" maxlog = 1 _id = Symbol(name)
    default
end
function env_int(name, default::Int)
    v = strip(get(ENV, name, ""))
    isempty(v) && return default
    n = tryparse(Int, v)
    n === nothing && @warn "HyperFEMKernels: $name=$v is not an integer; using $default"
    something(n, default)
end
"An integer switch that must be positive: a value ≤ 0 gives a warning and the default, like a non-integer one."
function env_pos_int(name, default::Int)
    n = env_int(name, default)
    n >= 1 && return n
    @warn "HyperFEMKernels: $name=$(strip(ENV[name])) is not positive; using $default"
    default
end

"Read the tuning switches from the environment (called by `__init__`; call again after changing `ENV`)."
function read_env_settings!()
    MATRIX_PRODUCTS[] = env_flag("HFK_MATRIX_PRODUCTS", true)
    WORK_PER_TASK[] = env_pos_int("HFK_WORK_PER_TASK", 20000)
    RES_WORK_PER_TASK[] = env_pos_int("HFK_RES_WORK_PER_TASK", 2000)
    AUX_WORK_PER_TASK[] = max(1, env_int("HFK_AUX_WORK_PER_TASK", 512))
    POINT_BLOCK[] = env_int("HFK_POINT_BLOCK", 12)
    AFFINE_GEOMETRY[] = affine_geometry_from_env()
    FACTORISE[] = env_flag("HFK_FACTORISE", true)
    UNIFORM_CELLS[] = env_flag("HFK_UNIFORM_CELLS", true)
    nothing
end
point_block(np::Int) = (qb = POINT_BLOCK[]; qb <= 0 ? np : min(qb, np))

"Buffers for the matrix-product path: weights per field, B per field, G per block (f, g)."
mm_buffers(g::Group) = mm_buffers(g.tables, g.smv, g.smu, g.geo.np)
function mm_buffers(tables, smv, smu, npts::Int)
    np = point_block(npts)
    lv(sp::SlotSpec{NC,LV}) where {NC,LV} = LV
    Wb = map(t -> zeros(t.nn, wcols(t)), tables)
    Bb = map((t, sm) -> zeros(np * lv(sm), t.nn), tables, smv)
    Gb = map((tf, smf) -> map((tg, smg) -> zeros(tg.nn, np * lv(smf), tg.nc, tf.nc), tables, smu), tables, smv)
    (Wb, Bb, Gb)
end

"True if every field of the group has node-contiguous dofs (matrix-product path available)."
contiguous(g::Group) = all(t -> t isa AbstractFieldTable{<:Any,<:Any,<:Any,<:Any,true}, g.tables)

"Add an element residual (from position `shift` of `re`) to the global vector (serial numbering)."
@inline function scatter_residual!(b, fields::Vector{FieldLayout}, re, cell::Integer, shift::Int=0)
    for fl in fields
        off = fl.test_off
        @inbounds for j in 1:fl.nd
            id = fl.test_ids[j, cell]
            id > 0 && (b[off+id] += re[shift+fl.loc+j])
        end
    end
    b
end

"Add an element Jacobian to the nonzeros of the global matrix with precomputed positions."
@inline function scatter_jacobian!(nzv, nzpos::Matrix{Int32}, KeT, ndl::Int, cell::Integer)
    @inbounds for jj in 1:ndl, ii in 1:ndl
        p = nzpos[ii+(jj-1)*ndl, cell]
        p > 0 && (nzv[p] += KeT[jj, ii])
    end
    nzv
end

# ---------------------------------------------------------------------------------------------
# Threaded CPU driver: colours, then chunks of cells per task.

"""
    cell_tasks(work, work_per_task, ncells, nthreads) -> Int
    cell_tasks(kind::Val, ncells, np, ndl, nthreads) -> Int

Number of tasks for `ncells` cells (a colour) that compute `work` units: `work ÷ work_per_task`, at least 1, at
most `nthreads` and `ncells`. Tasks appear from `2 × work_per_task` units and each gets at least `work_per_task`.
The second form counts the work of a pass `kind` with `np` points and `ndl` dofs per cell: `ncells × np × ndl` for
a residual (`Val(:res)`, `RES_WORK_PER_TASK`) and a functional (`Val(:fun)`, `WORK_PER_TASK`), `ncells × np × ndl²`
otherwise (`WORK_PER_TASK`). A skeleton group counts with the `ndl` of its plus region, although its element vector
and matrix hold the entries of both sides (`ndl⁺ + ndl⁻`): a conservative estimate (fewer tasks, later).

One time constant behind both minima: a task pays off from about `T ≈ 6 µs` of work, so per pass
`W = T / c`, with `c` the cost of one unit. Our measurements (Mac M5 Max, Julia 1.13, 4 threads, 2026-12-13): a
`@sync` of a few tasks costs ~13 µs, colours of 12–14 µs break even in serial (`2T`); a residual costs 0.75–4.8 ns
(~3) per point × element-vector entry, hence `W = 2000`; a Jacobian 0.3–1.7 ns (~1) per point × element-matrix
entry (W ≈ 6000) and a functional ~0.5 ns, both kept at the conservative 20000.
"""
cell_tasks(work::Int, work_per_task::Int, ncells::Int, nthreads::Int) =
    clamp(work ÷ max(1, work_per_task), 1, max(1, min(nthreads, ncells)))
cell_tasks(kind::Val, ncells::Int, np::Int, ndl::Int, nthreads::Int) =
    cell_tasks(ncells * np * task_entries(kind, ndl), work_per_task(kind), ncells, nthreads)
task_entries(::Union{Val{:res},Val{:fun}}, ndl::Int) = ndl
task_entries(::Val, ndl::Int) = ndl^2
work_per_task(::Val{:res}) = RES_WORK_PER_TASK[]
work_per_task(::Val) = WORK_PER_TASK[]

function run_cells!(kind::Val, b, A, op::KernelOperator, g::AbstractGroup, x, dvals)
    if kind === Val(:jac) && is_uniform(g) && UNIFORM_CELLS[] && !op.signed
        return uniform_jacobian!(A, op, g, x, dvals, b)   # b: `nothing`, or the Dirichlet lift (`DirichletLift`, affine.jl)
    end
    auxd = aux_data(op, g)
    # a skeleton group counts with the ndl of its plus region (the element arrays hold both sides): conservative
    ndl = g isa Group ? group_region(op, g).ndl : op.regions[g.skel.pair[1]].ndl
    for color in g.colors
        nchunks = cell_tasks(kind, length(color), g.geo.np, ndl, op.nthreads)
        if nchunks == 1
            cells!(kind, b, A, op, g, x, dvals, auxd, color, task_buffers(g, kind, op, 1))   # no task: no allocation
        else
            chunks = Iterators.partition(color, cld(length(color), nchunks))
            for t in 1:length(chunks)
                task_buffers(g, kind, op, t)                 # allocated serially (first assembly), before the tasks
            end
            @sync for (t, ch) in enumerate(chunks)
                Threads.@spawn cells!(kind, b, A, op, g, x, dvals, auxd, ch, task_buffers(g, kind, op, t))
            end
        end
    end
    nothing
end

"""
Jacobian of a uniform group (`is_uniform`) into the nonzeros `nzv`: the element matrix of each geometry class,
computed on its representative cell with the usual element kernels at every assembly (so it follows `update`),
is added at the precomputed positions of every cell, in their natural order on the calling task. With a Dirichlet
lift (`lift::DirichletLift`, affine.jl) the class matrix of each cell with Dirichlet trial dofs is also applied to
its Dirichlet values (`lift_uniform!`), on the same task; `lift = nothing` (`jacobian!`) does nothing more.
"""
function uniform_jacobian!(nzv, op::KernelOperator, g::Group, x, dvals, lift=nothing)
    auxd = aux_data(op, g)
    buf = task_buffers(g, Val(:jac), op, 1)
    reg = group_region(op, g)
    ndl, Ke, KeT = reg.ndl, g.Ke, buf.KeT
    mm = MATRIX_PRODUCTS[] && buf.Wb !== nothing
    for (k, r) in enumerate(g.reps)
        gather_cell!(buf.xl, reg.fields, x, dvals, g.cellmap[r])
        if mm
            element_jacobian_mm!(KeT, g, buf.xl, auxd, r, buf.Wb, buf.Bb, buf.Gb, buf.qb)
        else
            element_jacobian!(KeT, g, buf.xl, auxd, r, buf.dNb)
        end
        @inbounds for jj in 1:ndl, ii in 1:ndl
            Ke[ii+(jj-1)*ndl, k] = KeT[jj, ii]
        end
    end
    # the scatter runs on the calling task, cells in their natural order: it costs about one read and one add
    # per matrix entry, and the result does not depend on the number of threads. A scatter split into short tasks
    # was measured to slow down the next threaded residual on macOS in some runs (Mac M5 Max, Julia 1.13, 3D Q2
    # 24³, 4 threads: 8.1–8.9 → 11.4–12.5 ms; not reproduced in others), so it is kept on one task
    scatter_uniform!(nzv, op.pattern.nzpos[g.region], g, ndl^2)
    lift_uniform!(lift, op, g, dvals)
    nothing
end

"Add the class matrix of each cell of the group at its positions in `nzv`."
function scatter_uniform!(nzv, nzpos::Matrix{Int32}, g::Group, n2::Int)
    Ke, class, cells, cellmap = g.Ke, g.class, g.ucells, g.cellmap
    @inbounds for i in eachindex(cells)
        k, sc = class[i], cellmap[cells[i]]
        for e in 1:n2
            p = nzpos[e, sc]
            p > 0 && (nzv[p] += Ke[e, k])
        end
    end
    nzv
end

"""
Element buffers of group `g` for the assembly `kind` (`:res`, or `:jac`/`:blocks`) and task `t`,
allocated at their first use and kept in the group (`GroupWork`).
"""
@inline function task_buffers(g::AbstractGroup, ::Val{K}, op, t::Int) where {K}
    v = K === :res ? g.work.res : g.work.jac
    while length(v) < t
        push!(v, deepcopy(v[1]))                 # one more task: the same shapes
    end
    @inbounds v[t]
end

"Work buffers of a group with `tables`: one set for the residual and one for the Jacobian (`GroupWork`)."
function group_work(tables, smv, smu, np::Int, ndl::Int)
    contig = all(t -> t isa AbstractFieldTable{<:Any,<:Any,<:Any,<:Any,true}, tables)
    Cb, Mb = contig ? rm_buffers(tables, smv, np) : (nothing, nothing)
    Wb, Bb, Gb = contig ? mm_buffers(tables, smv, smu, np) : (nothing, nothing, nothing)
    r = (xl=zeros(ndl), sg=zeros(ndl), re=zeros(ndl), Cb=Cb, Mb=Mb)
    # the block size is fixed with the buffers: changing `POINT_BLOCK` later does not resize them
    j = (xl=zeros(ndl), sg=zeros(ndl), dNb=map(t -> zeros(t.nn, wcols(t)), tables), KeT=zeros(ndl, ndl), Wb=Wb, Bb=Bb, Gb=Gb,
         qb=point_block(np))
    GroupWork(r, j)
end

function cells!(::Val{K}, b, A, op::KernelOperator, g::Group{NSV,NSU,PF,TT,AUX,SV,SU,D},
                x, dvals, auxd, cells, buf) where {K,NSV,NSU,PF,TT,AUX,SV,SU,D}
    reg = group_region(op, g)
    fields, ndl = reg.fields, reg.ndl
    xl, sg = buf.xl, buf.sg
    signed = op.signed
    if K === :res
        re = buf.re
        Cb, Mb = buf.Cb, buf.Mb
        mm = MATRIX_PRODUCTS[] && Cb !== nothing
        for cell in cells
            sc = g.cellmap[cell]
            gather_cell!(xl, fields, x, dvals, sc)
            signed && apply_signs!(xl, cell_signs!(sg, fields, sc), ndl)
            if mm
                element_residual_mm!(re, g, xl, auxd, cell, Cb, Mb)
            else
                element_residual!(re, g, xl, auxd, cell)
            end
            signed && apply_signs!(re, sg, ndl)
            scatter_residual!(b, fields, re, sc)
        end
    else
        dNb, KeT = buf.dNb, buf.KeT
        if K === :jac
            nzv = A                                # the nonzeros of the matrix (`jacobian!`)
            nzpos = op.pattern.nzpos[g.region]
        end
        Wb, Bb, Gb = buf.Wb, buf.Bb, buf.Gb
        mm = MATRIX_PRODUCTS[] && Wb !== nothing
        for cell in cells
            sc = g.cellmap[cell]
            gather_cell!(xl, fields, x, dvals, sc)
            signed && apply_signs!(xl, cell_signs!(sg, fields, sc), ndl)
            if mm
                element_jacobian_mm!(KeT, g, xl, auxd, cell, Wb, Bb, Gb, buf.qb)
            else
                element_jacobian!(KeT, g, xl, auxd, cell, dNb)
            end
            signed && apply_signs!(KeT, sg, ndl)
            if K === :jac
                lift_cell!(b, KeT, fields, dvals, sc, g.region)   # b: `nothing` (`jacobian!`) or a `DirichletLift`
                scatter_jacobian!(nzv, nzpos, KeT, ndl, sc)
            else                                   # :blocks — nodal block diagonal (preconditioners.jl)
                scatter_blocks!(A, KeT, sc)
            end
        end
    end
    nothing
end
