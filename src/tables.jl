# Reference tables, generated from Gridap objects.
#
# One cell type per triangulation. Two kinds of field tables:
# - `FieldTable`: Lagrangian (nodal) spaces, whose vector shape functions are scalar functions times
#   unit vectors, dof (n, c) = N_n e_c. Tables store the scalar functions per node, so contractions
#   work per node and not per vector dof.
# - `PiolaTable`: H(div)-conforming (Raviart–Thomas) spaces, whose shape functions are vector-valued
#   and mapped from the reference cell by the contravariant Piola map, with a sign per cell dof.
#   Tables store the reference vector shape functions and their reference gradients per dof; the
#   Piola map is applied per point (to the field and to the residual coefficients, like the chain
#   rule of the gradients of a `FieldTable`) and the signs at gather/scatter (`cell_signs`).

"Field tables share the layout parameters: dimension, value type, dofs-or-nodes, components, contiguity."
abstract type AbstractFieldTable{D,T,NN,NC,CONTIG} end

"Return the single value of a cell-wise array that is uniform across cells, or fail."
function uniform_value(a::AbstractArray, what::String)
    if a isa Fill
        return a.value
    elseif a isa CompressedArray
        length(a.values) == 1 && return a.values[1]
    end
    v = a[1]
    error("HyperFEMKernels: $what differs between cells (mixed cell types are not supported yet)")
end

"""
Geometry: values and gradients of the geometric shape functions at the quadrature points, weights,
coordinates. For a boundary group `Jf` is the (constant) Jacobian of the map from the reference
face to the reference cell, so that the surface measure is `w * meas(Jf ⋅ Jt)`; `nothing` for
volume groups.

`D` is the dimension of the physical space and `dc` that of the cells. On a manifold triangulation
(`dc < D`: an FE space on a curve in 2D/3D or on a surface in 3D, e.g. on an interface) the
reference gradients are padded with zeros to `D` components, so that `Jt` has zero rows in the
directions normal to the cell; `point_geometry` fills them with an orthonormal frame of the normal
space (`complete_frame`). The completed `Jt` is square: `meas(Jt)` is the measure of the manifold
cell (√det(Jt Jtᵀ) of the rectangular Jacobian) and `inv(Jt)` applied to a zero-padded reference
gradient is the tangential gradient `pinvJt(Jt) ⋅ ∇̂` that Gridap uses, so the kernels need no other
change.
"""
mutable struct GeoTable{D,JF}     # mutable: passed by reference (no boxing in dynamically dispatched calls)
    const np::Int
    const ng::Int
    const dM::Matrix{VectorValue{D,Float64}}      # np × ng, reference gradients (at the cell points), zero-padded to D
    const w::Vector{Float64}                       # np
    const coords::Matrix{VectorValue{D,Float64}}   # ng × ncells (of the integration triangulation)
    const Jf::JF
    const dc::Int                                  # dimension of the cells (dc < D: manifold)
    const ddM::Array{Float64,3}                    # D² × np × ng, reference Hessians of the geometric shape functions (column-major
                                             # entries of each D × D Hessian, zero-padded on manifold cells); concrete eltype
    const affine::Bool                             # the reference Hessians vanish (simplices): the cell maps are affine
    const Mv::Matrix{Float64}                      # np × ng, values of the geometric shape functions at the points (`point_coordinate`)
    const points::Base.RefValue{Union{Nothing,Tuple{Vector{Int32},Vector{Matrix{VectorValue{D,Float64}}}}}}
                                             # nothing, or (columns integrated, point sets: Gridap's physical points
                                             # np × length(columns)), for the functions of x of the groups (`coord_points!`)
    const cellaff::Vector{Bool}                    # per column: the cell map is affine (Jt constant in the cell, `affine_cells`), so
                                             # the kernels compute Jt, inv(Jt) and the measure once per cell (`cell_geometry`)
end

"""
    GeoTable(trian, xq, w; cells = 1:num_cells(trian), Jf = nothing)

Geometry of the cells `cells` of `trian` (the FE-space triangulation) at the reference points
`xq`: column `i` of `coords` holds the nodes of cell `cells[i]` (a face of a boundary group maps
to its cell).
"""
function GeoTable(trian::Triangulation, xq::AbstractVector, w::AbstractVector; cells=1:num_cells(trian), Jf=nothing)
    reffes = Geometry.get_reffes(trian)
    length(reffes) == 1 || error("HyperFEMKernels: mixed cell types are not supported yet")
    M = get_shapefuns(reffes[1])
    dM = evaluate(Broadcasting(∇)(M), xq)
    D = num_point_dims(trian)
    cc = get_cell_coordinates(trian)
    ng = size(dM, 2)
    coords = Matrix{VectorValue{D,Float64}}(undef, ng, length(cells))
    cache = array_cache(cc)
    for (i, cell) in enumerate(cells)
        xc = getindex!(cache, cc, cell)
        for n in 1:ng
            coords[n, i] = xc[n]
        end
    end
    dc = num_cell_dims(trian)
    dc >= 1 || error("HyperFEMKernels: integrals on 0-dimensional cells are not supported")
    dc == D || Jf === nothing ||
        error("HyperFEMKernels: boundary or skeleton integrals of FE spaces on a manifold triangulation (cells of dimension $dc in $D-D) are not supported yet")
    dMp = Matrix{VectorValue{D,Float64}}(undef, size(dM))
    for i in eachindex(dM)
        dMp[i] = pad_vector(dM[i], Val(D))
    end
    # reference Hessians of the geometry (the curvature of non-affine cell maps, see `point_curvature`)
    ddM = evaluate(Broadcasting(∇∇)(M), xq)
    ddMp = Array{Float64,3}(undef, D * D, size(ddM)...)
    for q in axes(ddM, 1), n in axes(ddM, 2)
        h = pad_tensor(ddM[q, n], Val(D))
        for i in 1:D*D
            ddMp[i, q, n] = h.data[i]
        end
    end
    affine = all(iszero, ddMp)
    cellaff = affine_cells(coords, dMp, reffes[1], D)
    Mv = Matrix{Float64}(evaluate(M, xq))
    GeoTable{D,typeof(Jf)}(length(xq), ng, dMp, collect(Float64, w), coords, Jf, dc, ddMp, affine, Mv,
        Ref{Union{Nothing,Tuple{Vector{Int32},Vector{Matrix{VectorValue{D,Float64}}}}}}(nothing), cellaff)
end

"""
Whether the kernels use one geometry per affine cell. Read from `HFK_AFFINE_GEOMETRY` when the package is
loaded (`__init__`): `0` or `false` disables it (per point everywhere). Applies to geometry tables built
afterwards.
"""
const AFFINE_GEOMETRY = Ref(true)
affine_geometry_from_env() = env_flag("HFK_AFFINE_GEOMETRY", true)

"""
    affine_cells(coords, dM, reffe, D) -> Vector{Bool}

Per column of `coords` (the nodes of a cell), whether the cell map is affine: with `Jt` the
Jacobian at the first point (`dM`: reference gradients of the geometric shape functions, zero-padded
to `D`), every node satisfies `x_n - x_1 = (ξ_n - ξ_1) ⋅ Jt` (ξ the reference node coordinates).
Lagrangian shape functions reproduce affine maps, so this holds exactly when the cell map is affine
(simplices of order 1, parallelograms and parallelepipeds, straight-sided higher-order cells with
evenly placed nodes) and fails on curved or deformed cells. The tolerance is round-off of the
coordinates (`1e-13` of the cell size plus a few ulps of the coordinates), so a cell taken as
affine changes the results only by round-off. All `false` with `HFK_AFFINE_GEOMETRY=0`.
"""
function affine_cells(coords::Matrix{VectorValue{D,Float64}}, dM::Matrix{VectorValue{D,Float64}}, reffe, ::Int) where {D}
    ng, nc = size(coords)
    out = fill(false, nc)
    AFFINE_GEOMETRY[] || return out
    ξ = VectorValue{D,Float64}[pad_vector(VectorValue(Float64.(p.data)), Val(D)) for p in get_node_coordinates(reffe)]
    length(ξ) == ng || return out
    _affine_cells!(out, coords, dM, ξ)
end
function _affine_cells!(out::Vector{Bool}, coords::Matrix{VectorValue{D,Float64}}, dM::Matrix{VectorValue{D,Float64}},
                        ξ::Vector{VectorValue{D,Float64}}) where {D}
    ng = size(coords, 1)
    @inbounds for i in eachindex(out)
        Jt = zero(TensorValue{D,D,Float64,D * D})
        for n in 1:ng
            Jt += outer(dM[1, n], coords[n, i])
        end
        x1 = coords[1, i]
        h = 0.0
        for n in 2:ng
            h = max(h, norm(coords[n, i] - x1))
        end
        ok = true
        for n in 2:ng
            ok &= norm(coords[n, i] - x1 - (ξ[n] - ξ[1]) ⋅ Jt) <= 1e-13 * h + 8eps() * norm(coords[n, i])
        end
        out[i] = ok
    end
    out
end

"""
    geometry_classes(coords, cols; maxclasses = 8) -> (class, reps)

Classes of the cells `cols` (columns of `coords`, ng × ncolumns) with the same shape: two columns are in
the same class if the offsets of their nodes from the first node agree to the round-off of the coordinates
(the tolerance of `affine_cells`), i.e. the cells are translates of each other, so their Jacobians, measures
and curvatures are equal at every point. `class[i]` is the class of column `cols[i]` and `reps[k]` the first
column of class `k`. Empty vectors if there are more than `maxclasses` classes (the scan stops at the first
extra class, so an unstructured mesh costs a few cells) or no cells.
"""
function geometry_classes(coords::Matrix{VectorValue{D,Float64}}, cols::AbstractVector{<:Integer}; maxclasses::Int=8) where {D}
    ng = size(coords, 1)
    class = zeros(Int32, length(cols))
    reps = Int32[]
    isempty(cols) && return (Int32[], Int32[])
    @inbounds for (i, c) in enumerate(cols)
        k = 0
        for (j, r) in enumerate(reps)
            same_shape(coords, c, r, ng) && (k = j; break)
        end
        if k == 0
            length(reps) == maxclasses && return (Int32[], Int32[])
            push!(reps, Int32(c))
            k = length(reps)
        end
        class[i] = k
    end
    (class, reps)
end
@inline function same_shape(coords::Matrix{VectorValue{D,Float64}}, c::Integer, r::Integer, ng::Int) where {D}
    xc, xr = coords[1, c], coords[1, r]
    h = 0.0
    @inbounds for n in 2:ng
        h = max(h, norm(coords[n, r] - xr))
    end
    @inbounds for n in 2:ng
        a, b = coords[n, c], coords[n, r]
        norm((a - xc) - (b - xr)) <= 1e-13 * h + 8eps() * (norm(a) + norm(b)) || return false
    end
    true
end

"Whether every cell of a geometry table is affine (`affine` table or all `cellaff`): the curvature is zero everywhere."
all_affine(geo::GeoTable) = geo.affine || all(geo.cellaff)

"A reference gradient (`VectorValue{dc}`) zero-padded to `D` components (manifold cells, `dc < D`)."
@inline pad_vector(v::VectorValue{D}, ::Val{D}) where {D} = VectorValue{D,Float64}(v.data)
@inline pad_vector(v::VectorValue{d}, ::Val{D}) where {d,D} = VectorValue{D,Float64}(ntuple(i -> i <= d ? Float64(v[i]) : 0.0, Val(D)))
"A reference Hessian (`TensorValue{dc,dc}`) zero-padded to `D × D` (manifold cells, `dc < D`)."
@inline pad_tensor(h::TensorValue{D,D}, ::Val{D}) where {D} = TensorValue{D,D,Float64,D * D}(h.data)
@inline pad_tensor(h::TensorValue{d,d}, ::Val{D}) where {d,D} =
    TensorValue{D,D,Float64,D * D}(ntuple(i -> ((a, b) = ((i - 1) % D + 1, (i - 1) ÷ D + 1); a <= d && b <= d ? Float64(h[a, b]) : 0.0), Val(D * D)))

"Scalar nodal shape functions of one field at the quadrature points and the local dof layout.
`T` is the value type of the field (`Float64`, `VectorValue{nc,Float64}` or `TensorValue{n₁,n₂,Float64}`)."
struct FieldTable{D,T,NN,NC,CONTIG} <: AbstractFieldTable{D,T,NN,NC,CONTIG}
    nn::Int                                   # nodes
    nc::Int                                   # components
    N::Matrix{Float64}                        # np × nn
    dN::Matrix{VectorValue{D,Float64}}        # np × nn, reference gradients
    ldof::Matrix{Int}                         # nn × nc → local dof
    Nt::Matrix{Float64}                       # nn × np (contiguous over nodes)
    dNt::Array{Float64,3}                     # nn × D × np, reference gradients (contiguous over nodes)
    ddNt::Array{Float64,3}                    # nn × nhess(D) × np, reference Hessians, unique entries (`hess_pairs`)
end
# CONTIG: the dofs of each component are consecutive (ldof[n, c] = ldof[1, c] + n - 1), which
# makes the node loops contiguous in memory (vectorisable on CPU, coalesced on GPU).

function FieldTable(space::SingleFieldFESpace, xq::AbstractVector, D::Int)
    is_piola(space) && error("HyperFEMKernels: Piola-mapped (H(div)) spaces are not supported on skeletons yet")
    fields = uniform_value(get_data(get_fe_basis(space)), "the FE basis")
    # reference dimension of the cells: < D on a manifold triangulation, where the reference
    # gradients are zero-padded to D components (see `GeoTable`)
    dc = length(first(xq))
    dc <= D || error("HyperFEMKernels: reference points of dimension $dc in a $D-D space")
    # extra points make node identification robust when quadrature points are few
    probe_pts = [Point(ntuple(i -> 0.1 + 0.07 * (k + i) % 0.6, dc)) for k in 1:7]
    pts = vcat(collect(xq), probe_pts)
    vals = evaluate(fields, pts)
    nd = size(vals, 2)
    T = eltype(vals)
    nc = ncomps(T)
    np = length(xq)
    comp = zeros(Int, nd)
    for j in 1:nd
        if nc == 1
            comp[j] = 1
        else
            comp[j] = findfirst(c -> any(q -> abs(vals[q, j][c]) > 0, axes(vals, 1)), 1:nc)
        end
    end
    scalar(q, j) = nc == 1 ? vals[q, j] : vals[q, j][comp[j]]
    keyof(j) = [scalar(q, j) for q in axes(vals, 1)]
    reps = Vector{Float64}[]          # one representative key per node (approximate matching:
    node = zeros(Int, nd)             # Gridap evaluates each component with its own round-off)
    for j in 1:nd
        k = keyof(j)
        n = findfirst(r -> isapprox(r, k; atol=1e-7, rtol=0.0), reps)   # Q3 values carry ~1e-9 round-off
        n === nothing && (push!(reps, k); n = length(reps))
        node[j] = n
    end
    nn = length(reps)
    nn * nc == nd || error("HyperFEMKernels: the FE space is not a nodal (Lagrangian) space")
    ldof = zeros(Int, nn, nc)
    first_dof = zeros(Int, nn)
    for j in 1:nd
        ldof[node[j], comp[j]] = j
        first_dof[node[j]] == 0 && (first_dof[node[j]] = j)
    end
    N = [scalar(q, first_dof[n]) for q in 1:np, n in 1:nn]
    # derivatives of the scalar function of each node only, not of every (vector) dof
    dS, ddS = node_derivatives(fields, pts[1:np], first_dof, comp[first_dof], dc)
    dN, dNt, ddNt = derivative_tables(Val(D), dS, ddS, dc)
    Nt = permutedims(N)
    contig = all(c -> ldof[:, c] == ldof[1, c] .+ (0:nn-1), 1:nc)
    FieldTable{D,T,nn,nc,contig}(nn, nc, N, dN, ldof, Nt, dNt, ddNt)
end

"""
    node_derivatives(fields, x, cols, comps, dc) -> (dS, ddS)

Reference gradient `dS[J, q, n]` and Hessian `ddS[a + dc(b - 1), q, n]` of component `comps[n]` of the basis
function `cols[n]` (the scalar function of node `n`) at the points `x`. Derivatives of component `c` by linear
(column-major) index: `[J, c]` of a vector field's gradient is also `[J, i, k]` of a tensor field's
(`c = i + n₁(k - 1)`), and likewise for the Hessian.

Gridap's nodal bases are a change of basis `C` of a polynomial basis `p`: `φ_j = Σ_k C[k, j] p_k`. Evaluating
`∇φ_j` for every dof costs `nd²` products of derivatives of `nc` components each (it grows as `nc³`) and the
tables keep one component of one dof per node. Here the derivatives of `p` are evaluated once and only the entries
kept are combined, with the same terms in the same order as Gridap (`LinearCombinationMap`): the tables are
bit-identical to the derivatives of the whole basis. Any other basis takes the derivatives of every dof.
"""
node_derivatives(fields, x, cols, comps, dc) = dof_derivatives(fields, x, cols, comps, dc)

"`node_derivatives` of any basis: the derivatives of every dof, then the entries kept."
function dof_derivatives(fields, x, cols, comps, dc)
    g = evaluate(Broadcasting(∇)(fields), x)
    h = evaluate(Broadcasting(∇∇)(fields), x)
    pick_components(g, cols, comps, dc), pick_components(h, cols, comps, dc * dc)
end

# This method relies on Gridap internals that are not exported: the `values` and `fields` of a
# `LinearCombinationFieldVector` and the summation order of `LinearCombinationMap` (read in Gridap 0.20.12; compat
# stays "0.20"). A renamed field is a clear error; a different summation order changes the tables at round-off
# only, and the bit-identity testset of test/test_tables.jl fails.
function node_derivatives(fields::LinearCombinationFieldVector{<:Matrix{Float64}}, x, cols, comps, dc)
    pre = fields.fields
    g = evaluate(Broadcasting(∇)(pre), x)
    h = evaluate(Broadcasting(∇∇)(pre), x)
    (float_entries(g) && float_entries(h)) || return dof_derivatives(fields, x, cols, comps, dc)
    combine_components(g, fields.values, cols, comps, dc), combine_components(h, fields.values, cols, comps, dc * dc)
end

"Whether a matrix of derivatives can be read as its `Float64` entries (an isbits `MultiValue` stored densely)."
float_entries(::AbstractMatrix{V}) where {V} =
    V <: MultiValue && isbitstype(V) && eltype(V) == Float64 && sizeof(V) == sizeof(Float64) * length(V)

"Entries `m(c - 1) + 1 : mc` of `a[q, cols[n]]` (component `c = comps[n]`) as `S[:, q, n]`."
function pick_components(a::AbstractMatrix, cols, comps, m::Int)
    np = size(a, 1)
    S = zeros(m, np, length(cols))
    for (n, j) in enumerate(cols), q in 1:np
        d = a[q, j].data
        off = m * (comps[n] - 1)
        for e in 1:m
            S[e, q, n] = Float64(d[e+off])
        end
    end
    S
end

"""
Entries `m(c - 1) + 1 : mc` (component `c = comps[n]`) of `Σ_k C[k, j] a[q, k]`, `j = cols[n]`, as `S[:, q, n]`.
Each entry is accumulated as Gridap does (`r = 0; r += a[q, k] * C[k, j]` for `k = 1, 2, …`): the terms with
`C[k, j] == 0` add `±0.0` to a sum that starts at `+0.0`, which never changes it (the sum cannot become `-0.0`), so
skipping them gives the same bits.
"""
combine_components(a::AbstractMatrix, C::Matrix{Float64}, cols, comps, m::Int) =
    combine_components(a, C, cols, comps, Val(m))

"`r[e] + A[b + e] * c` for every `e` (product, then sum: as Gridap's `r += outer(a, c)`)."
@inline add_scaled(r::NTuple{m,Float64}, A::Vector{Float64}, b::Int, c::Float64) where {m} =
    ntuple(e -> @inbounds(r[e] + A[b+e] * c), Val(m))

function combine_components(a::AbstractMatrix{V}, C::Matrix{Float64}, cols, comps, ::Val{m}) where {V,m}
    np, nk = size(a)
    L = length(V)                                         # entries of a derivative (`float_entries`)
    nc = L ÷ m                                            # components (the loop below reads entries off + 1 : off + m)
    (L == m * nc && size(C, 1) == nk && length(comps) == length(cols) && all(c -> 1 <= c <= nc, comps) &&
     all(j -> 1 <= j <= size(C, 2), cols)) ||
        throw(ArgumentError("combine_components: derivatives of $L entries, $m per component; components $comps, columns $cols"))
    ar = reinterpret(Float64, vec(a))
    A = Vector{Float64}(undef, L * nk * np)               # A[e + L(k - 1) + L nk (q - 1)] = a[q, k].data[e]
    @inbounds for q in 1:np, k in 1:nk, e in 1:L
        A[e+L*(k-1)+L*nk*(q-1)] = ar[e+L*(q-1)+L*np*(k-1)]
    end
    S = zeros(m, np, length(cols))
    ks = Vector{Int}(undef, nk)
    cs = Vector{Float64}(undef, nk)
    @inbounds for (n, j) in enumerate(cols)
        nz = 0
        for k in 1:nk
            c = C[k, j]
            c == 0 && continue
            nz += 1
            ks[nz] = k
            cs[nz] = c
        end
        off = m * (comps[n] - 1)
        for q in 1:np
            base = off + L * nk * (q - 1)
            r = ntuple(_ -> 0.0, Val(m))
            for i in 1:nz
                b = base + L * (ks[i] - 1)
                c = cs[i]
                r = add_scaled(r, A, b, c)
            end
            for e in 1:m
                S[e, q, n] = r[e]
            end
        end
    end
    S
end

"Reference gradients `dN` (np × nn), `dNt` (nn × D × np) and unique Hessian entries `ddNt` (nn × nhess(D) × np),
zero-padded to `D` on a manifold (`dc < D`)."
function derivative_tables(::Val{D}, dS::Array{Float64,3}, ddS::Array{Float64,3}, dc::Int) where {D}
    np, nn = size(dS, 2), size(dS, 3)
    dN = Matrix{VectorValue{D,Float64}}(undef, np, nn)
    dNt = zeros(nn, D, np)
    pairs = hess_pairs(D)
    ddNt = zeros(nn, nhess(D), np)
    for q in 1:np, n in 1:nn
        dN[q, n] = VectorValue{D,Float64}(ntuple(J -> J > dc ? 0.0 : dS[J, q, n], Val(D)))
        for K in 1:dc
            dNt[n, K, q] = dS[K, q, n]
        end
        for p in 1:nhess(D)
            a, b = pairs[p]
            (a > dc || b > dc) || (ddNt[n, p, q] = ddS[a+dc*(b-1), q, n])
        end
    end
    dN, dNt, ddNt
end

ndofs(t::AbstractFieldTable) = t.nn * t.nc

"Columns of the physical weight matrix W of a table (`point_weights!`): value, gradient, unique Hessian entries."
wcols(::FieldTable{D}) where {D} = 1 + D + nhess(D)

# ---------------------------------------------------------------------------------------------
# H(div) (Raviart–Thomas) spaces
#
# Gridap builds the cell basis of a div-conforming space as the contravariant Piola map of the
# reference shape functions with a sign flip on the dofs of the facets whose cell is the slave:
#   φ_j(x) = σ_j / |det Jt| · φ̂_j(ξ) ⋅ Jt,   ∇φ_j = Jt⁻¹ ⋅ (σ_j / |det Jt| · ∇̂φ̂_j ⋅ Jt)
# (Gridap takes the Jacobian as constant in the gradient; the formula above is reproduced
# exactly, also on non-affine cells, so that kernel and Gridap agree to round-off). The reference
# functions are the same in every cell; the signs are a dense ±1 per (dof, cell).
#
# The lazy array that holds this basis (Gridap ≥ 0.20) is
#   lazy_map(linear_combination, M, lazy_map(Broadcasting(Operation(ContraVariantPiolaMap())), φ̂, Jt))
# with the change of basis `M` a `Diagonal` of ±1 per cell (`NormalSignMap`).

"A lazy array of contravariant Piola maps of reference fields."
is_piola_map(a) = a isa LazyArray && a.maps isa Fill && a.maps.value isa Broadcasting{<:Operation{ContraVariantPiolaMap}}

"The cell basis of a div-conforming space (the signed lazy Piola-map array), or `nothing`."
function piola_basis(space::SingleFieldFESpace)
    a = get_data(get_fe_basis(space))
    (a isa LazyArray && a.maps isa Fill && a.maps.value === linear_combination &&
     length(a.args) == 2 && is_piola_map(a.args[2])) ? a : nothing
end
is_piola(space::SingleFieldFESpace) = piola_basis(space) !== nothing

"""
Reference vector shape functions of an H(div) field at the quadrature points, per dof: `Vt[n, K, q]`
= φ̂_n(ξ_q)[K] and `dVt[n, K, L, q]` = ∂φ̂_n[L]/∂ξ_K (Gridap convention). One pseudo-component (`nc = 1`,
`ldof[n, 1] = n`), always node-contiguous.
"""
struct PiolaTable{D,NN} <: AbstractFieldTable{D,VectorValue{D,Float64},NN,1,true}
    nn::Int                                   # dofs
    nc::Int                                   # 1
    Vt::Array{Float64,3}                      # nn × D × np
    dVt::Array{Float64,4}                     # nn × D × D × np
    ldof::Matrix{Int}                         # nn × 1
end

function PiolaTable(space::SingleFieldFESpace, xq::AbstractVector, D::Int)
    a = piola_basis(space)
    a === nothing && error("HyperFEMKernels: not a Piola-mapped space")
    length(first(xq)) == D ||
        error("HyperFEMKernels: H(div) spaces on a manifold triangulation (cells of lower dimension than the space) are not supported")
    ref = uniform_value(a.args[2].args[1], "the reference H(div) basis")
    vals = evaluate(ref, xq)                         # np × nd, VectorValue{D}
    grads = evaluate(Broadcasting(∇)(ref), xq)       # np × nd, TensorValue{D,D}
    np, nd = size(vals)
    eltype(vals) == VectorValue{D,Float64} || error("HyperFEMKernels: unexpected value type $(eltype(vals)) of the H(div) basis")
    Vt = [vals[q, n][K] for n in 1:nd, K in 1:D, q in 1:np]
    dVt = [grads[q, n][K, L] for n in 1:nd, K in 1:D, L in 1:D, q in 1:np]
    PiolaTable{D,nd}(nd, 1, Vt, dVt, reshape(collect(1:nd), nd, 1))
end

wcols(::PiolaTable{D}) where {D} = D + D * D   # values (D) then gradient [J,c] column-major (D²)

"Field table of a space: `PiolaTable` for H(div) spaces, `FieldTable` (nodal) otherwise."
field_table(space::SingleFieldFESpace, xq::AbstractVector, D::Int) =
    is_piola(space) ? PiolaTable(space, xq, D) : FieldTable(space, xq, D)

"""
    cell_signs(space, nd) -> Matrix{Int8} (nd × ncells)

Sign of every cell dof of an H(div) space (−1 on the facet dofs of the slave cell, read from the
sign changes of Gridap's cell basis); a 0 × 0 matrix for other spaces (no signs).
"""
function cell_signs(space::SingleFieldFESpace, nd::Int)
    a = piola_basis(space)
    a === nothing && return Matrix{Int8}(undef, 0, 0)
    changes = a.args[1]                              # Diagonal of ±1 per cell (lazy)
    nc = length(changes)
    s = Matrix{Int8}(undef, nd, nc)
    cache = array_cache(changes)
    for cell in 1:nc
        M = getindex!(cache, changes, cell)
        M isa Diagonal || error("HyperFEMKernels: unexpected change of basis $(typeof(M)) in an H(div) space")
        length(M.diag) == nd || error("HyperFEMKernels: cells with different numbers of dofs are not supported yet")
        for j in 1:nd
            abs(M.diag[j]) == 1 || error("HyperFEMKernels: H(div) spaces with scaled dofs (`scale_dof`) are not supported")
            s[j, cell] = Int8(M.diag[j])
        end
    end
    s
end

"Cell dof ids of a single-field space as a dense matrix (ndofs × ncells); negative = Dirichlet."
function cell_dof_matrix(space::SingleFieldFESpace, nd::Int)
    ids = get_cell_dof_ids(space)
    nc = length(ids)
    m = Matrix{Int32}(undef, nd, nc)
    cache = array_cache(ids)
    for cell in 1:nc
        c = getindex!(cache, ids, cell)
        length(c) == nd || error("HyperFEMKernels: cells with different numbers of dofs are not supported yet")
        for j in 1:nd
            m[j, cell] = c[j]
        end
    end
    m
end
