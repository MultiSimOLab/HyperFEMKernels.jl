# Skeleton integrals: interior facets with a cell on each side (plus, minus).
#
# A facet of a skeleton (a `SkeletonTriangulation`, or the skeleton of a sub-triangulation, which Gridap
# builds as a composite triangulation; both are recognised by their `SkeletonPair` glue) couples the dofs
# of its two cells. The quadrature points of
# the facet are mapped to the reference cell of each side through the glue of that side (the minus
# map includes the permutation of the face), so the shape functions of the plus and minus cells are
# tabulated at their own points. Facets with the same pair of mapped points form a class and share
# the tables (`skeleton_classes`). The element vector of a facet holds the dofs of the plus cell
# and then those of the minus cell (ndl⁺ + ndl⁻: with fields on different subdomains each side has the fields of its
# region, `regions.jl`); its matrix is scattered with positions precomputed per
# facet (`SkeletonData.nzpos`, the cross blocks are added to the sparsity pattern). The pointwise
# integrand sees the unknown of both sides (`FV = (plus fields..., minus fields...)`) and test/trial
# slots per side (`Leaf.side`); the measure is that of the plus face (`w · meas(Jf⁺ ⋅ Jt⁺)`).
# Second derivatives (∇∇, Δ) use the Hessian push-forward of the volume kernels on each side, with the
# Jt⁻¹ and the curvature Φ of that side's cell map at its mapped points (`point_curvature` of `geo` and
# `geom`; zero on affine cells), e.g. the C⁰ interior-penalty terms ⟦∇∇u⟧:⟦∇∇v⟧ or {Δu}⟦∇v⋅n⟧.

"FE-space cell of the plus and minus side of each facet (2 × nfacets)."
function skeleton_cells(trian::Triangulation, space_trian::Triangulation)
    D = num_cell_dims(space_trian)
    glue = Geometry.get_glue(trian, Val(D))
    glue isa Geometry.SkeletonPair || error("HyperFEMKernels: unexpected glue of the skeleton triangulation")
    s2m = Geometry.get_glue(space_trian, Val(D)).tface_to_mface
    m2s = Dict{Int,Int32}()
    for (sc, m) in enumerate(s2m)
        m2s[m] = sc
    end
    n = num_cells(trian)
    cells = Matrix{Int32}(undef, 2, n)
    for (side, g) in enumerate((glue.plus, glue.minus)), f in 1:n
        sc = get(m2s, g.tface_to_mface[f], Int32(0))
        sc > 0 || error("HyperFEMKernels: the skeleton has facets whose cells are outside the FE spaces")
        cells[side, f] = sc
    end
    cells
end

"Facet colouring: two facets of the same colour share no free (test) dof of their four cells."
color_facets(fields::Vector{FieldLayout}, cells::Matrix{Int32}, nrows::Int) = color_facets(fields, fields, cells, nrows)
"The same with the fields of the plus and of the minus cells (`fp`, `fm`); only the facets with cells (not 0) are coloured."
function color_facets(fp::Vector{FieldLayout}, fm::Vector{FieldLayout}, cells::Matrix{Int32}, nrows::Int)
    masks = zeros(UInt128, nrows)
    nf = size(cells, 2)
    color = zeros(Int, nf)
    for f in 1:nf
        cells[1, f] > 0 || continue
        used = UInt128(0)
        for (side, fields) in ((1, fp), (2, fm)), fl in fields, j in 1:fl.nd
            r = fl.test_ids[j, cells[side, f]]
            r > 0 && (used |= masks[fl.test_off+r])
        end
        c = trailing_ones(used)
        c < 128 || error("HyperFEMKernels: more than 128 colours needed for the skeleton facets")
        color[f] = c + 1
        bit = UInt128(1) << c
        for (side, fields) in ((1, fp), (2, fm)), fl in fields, j in 1:fl.nd
            r = fl.test_ids[j, cells[side, f]]
            r > 0 && (masks[fl.test_off+r] |= bit)
        end
    end
    ncol = maximum(color; init=0)
    groups = [Int32[] for _ in 1:ncol]
    for f in 1:nf
        color[f] > 0 && push!(groups[color[f]], f)
    end
    groups
end

"""
Data of a skeleton for the FE spaces on `space_trian`: cells per facet and facet colouring (positions come
with the pattern). `colored = false` (a reduction, `KernelFunctional`: no scatter, no races) puts every
facet in one colour.
"""
function skeleton_data(trian::Triangulation, space_trian::Triangulation, fields::Vector{FieldLayout}, nrows::Int; colored::Bool=true)
    cells = skeleton_cells(trian, space_trian)
    colors = colored ? color_facets(fields, cells, nrows) : [Int32.(1:size(cells, 2))]
    SkeletonData(trian, cells, colors, Matrix{Int32}(undef, 0, 0))
end

"""
Facets with the same quadrature points in the reference cells of both sides:
`(facets, xqp, xqm, Jf, key)` per class, with the Jacobian of the plus face map (measure).
"""
function skeleton_classes(trian::Triangulation, terms::Vector{Term}, D::Int)
    pts = get_data(_first_points(terms))
    glue = Geometry.get_glue(trian, Val(D))
    cp = lazy_map(evaluate, glue.plus.tface_to_mface_map, pts)
    cm = lazy_map(evaluate, glue.minus.tface_to_mface_map, pts)
    jf = lazy_map(∇, glue.plus.tface_to_mface_map)
    classes = Dict{Vector{Float64},Vector{Int32}}()
    data = Dict{Vector{Float64},Any}()
    pcache = array_cache(cp); mcache = array_cache(cm); jcache = array_cache(jf)
    flat(x) = reduce(vcat, [collect(p.data) for p in x])
    for facet in 1:num_cells(trian)
        xp = getindex!(pcache, cp, facet)
        xm = getindex!(mcache, cm, facet)
        key = round.(vcat(flat(xp), flat(xm)); digits=10)
        if !haskey(classes, key)
            classes[key] = Int32[]
            Jf = evaluate(getindex!(jcache, jf, facet), pts[facet])[1]
            data[key] = (xqp=collect(xp), xqm=collect(xm), Jf=Jf)
        end
        push!(classes[key], Int32(facet))
    end
    [(facets=classes[k], xqp=data[k].xqp, xqm=data[k].xqm, Jf=data[k].Jf, key=k) for k in sort!(collect(keys(classes)))]
end

"A compiled class of facets of a skeleton: same points on both sides."
mutable struct SkeletonGroup{NSV,NSU,PF,TT,AUX,SV,SU,D,NF2,LF,JF,UU,GW,NP} <: AbstractGroup   # mutable: passed by reference
    const pf::PF
    const lin::LF                        # LinearForm or nothing
    const locs::NTuple{NF2,Int}          # offset of each (side, field) in the facet element vector: the NP fields of the plus
                                         # region, then those of the minus region (+ ndl of the plus region)
    const tables::TT                     # FieldTable per (side, field): plus fields at xqp, then minus fields at xqm
    const use::UU                        # FieldUse per (side, field)
    const geo::GeoTable{D,JF}            # plus cells at xqp, with Jf (facet measure)
    const geom::GeoTable{D,Nothing}      # minus cells at xqm (only Jt⁻¹ is used)
    const aux::Tuple                     # auxiliary arrays on the skeleton (Gridap arrays, functions of x: `CoordArray`), materialised
                                   # per facet of the class (AUX: dense types)
    const smv::SV
    const smu::SU
    const trian::Triangulation
    const key::Vector{Float64}           # class key (points of both sides), for reuse in `update`
    const auxcache::Base.RefValue{Any}
    const facets::Vector{Int32}          # facets of the class (indices in the skeleton)
    const skel::SkeletonData
    const colors::Vector{Vector{Int32}}  # facets of the class per colour (local indices, 1:length(facets))
    const wkey::UInt                     # identity of the quadrature weights of its terms (`rebind`)
    const work::GW                       # element buffers per task (`GroupWork`, `task_buffers`), reused across assemblies
    const sidemap::Any                   # (plus, minus) local index of each field of the operator in the regions of the
                                         # facets and whether the spaces are complex (`side_terms`, applied again by
                                         # `rebind`), or nothing (one region)
end

SkeletonGroup(terms::Vector{Term}, trian::Triangulation, Uspaces, locs, D::Int, ndl::Int, skel::SkeletonData, cls,
              previous=Any[]; linear_maps::Bool=true) =
    SkeletonGroup(terms, trian, Uspaces, Uspaces, locs, locs, D, ndl, skel, cls, previous; linear_maps)

"""
A class of facets with the fields `Up` of the plus region and `Um` of the minus region (offsets `locp`, `locm` in each
region's element vector, `ndl` the size of the plus one); the terms are numbered by side (`side_terms`). `scells`:
the cells of the triangulation of the first field of each region for the cells of the facets (`nothing`: the cells
of the facets are already those, one region).
"""
function SkeletonGroup(terms::Vector{Term}, trian::Triangulation, Up, Um, locp, locm, D::Int, ndl::Int, skel::SkeletonData, cls,
                       previous=Any[]; linear_maps::Bool=true, scells=(nothing, nothing), sidemap=nothing)
    NP, NM = length(Up), length(Um)
    Tv = space_value_type(vcat(collect(Up), collect(Um)))
    pf = PointForm(terms; nf=NP)                 # the unknown of the minus side follows the NP fields of the plus side
    ls = vcat(pf.test.leaves, pf.trial.leaves, leaves(terms, :unknown))
    # (between regions the fields of a functional may all be absent on a pair of sides: the integrand at zero)
    isempty(ls) && sidemap === nothing && error("HyperFEMKernels: integral without unknown, test or trial functions")
    any(l -> l.side === :cell, ls) && error("HyperFEMKernels: a function is used on the skeleton without a side (use plus/minus, jump or mean)")
    w = uniform_value(terms[1].weights, "the quadrature weights")
    k = findfirst(g -> g isa SkeletonGroup && g.trian === trian && g.skel.pair == skel.pair && g.key == cls.key &&
                       g.geo.w == w && g.facets == cls.facets, previous)
    if k === nothing
        gc(side, sc) = sc === nothing ? skel.cells[side, cls.facets] : sc[skel.cells[side, cls.facets]]
        geo = GeoTable(get_triangulation(Up[1]), cls.xqp, w; cells=gc(1, scells[1]), Jf=cls.Jf)
        geom = GeoTable(get_triangulation(Um[1]), cls.xqm, w; cells=gc(2, scells[2]))
        tables = (Tuple(FieldTable(s, cls.xqp, D) for s in Up)..., Tuple(FieldTable(s, cls.xqm, D) for s in Um)...)
    else
        geo, geom, tables = previous[k].geo, previous[k].geom, previous[k].tables
    end
    NF2 = NP + NM
    locs2 = (Tuple(locp)..., Tuple(l + ndl for l in locm)...)
    sides = (ntuple(_ -> :plus, NP)..., ntuple(_ -> :minus, NM)...)
    fieldof = (ntuple(identity, NP)..., ntuple(identity, NM)...)
    smv = Tuple(SlotSpec(slot_map(pf.test, fieldof[i], tables[i].nc, D; side=sides[i]), D) for i in 1:NF2)
    smu = Tuple(SlotSpec(slot_map(pf.trial, fieldof[i], tables[i].nc, D; side=sides[i]), D) for i in 1:NF2)
    use = Tuple(field_use(terms, fieldof[i]; side=sides[i]) for i in 1:NF2)
    aux = Tuple(engine_aux(a.array, geo, () -> eachindex(cls.facets), cls.facets) for a in pf.aux)
    any(a -> a isa StateColumns, aux) && error("HyperFEMKernels: internal variables (KernelState) on a skeleton are not supported yet")
    AUX = Tuple{(Matrix{eltype(eltype(a))} for a in aux)...}
    lin = linear_maps ? linear_form(terms, pf, tables, aux, pf.trial.nslots == 0 ? :res : :jac, Tv) : nothing
    if lin === nothing && linear_maps && pf.trial.nslots > 0 && FACTORISE[]     # Jacobian not linear in its inputs
        lin = FactorForm(terms, pf, tables, aux, Tv)
    end
    # colours of the skeleton restricted to the class, in local indices
    pos = zeros(Int32, num_cells(trian))
    for (i, f) in enumerate(cls.facets)
        pos[f] = i
    end
    colors = [Int32[pos[f] for f in col if pos[f] > 0] for col in skel.colors]
    filter!(!isempty, colors)
    n2 = locs2[end] + ndofs(tables[end])         # ndl of the plus region + ndl of the minus region
    work = skeleton_work(tables, n2, Tv)
    SkeletonGroup{pf.test.nslots,pf.trial.nslots,typeof(pf),typeof(tables),AUX,typeof(smv),typeof(smu),D,NF2,typeof(lin),typeof(geo.Jf),typeof(use),typeof(work),NP}(
        pf, lin, NTuple{NF2,Int}(locs2), tables, use, geo, geom, aux, smv, smu, trian, cls.key, Ref{Any}(nothing), cls.facets, skel, colors,
        objectid(terms[1].weights), work, sidemap)
end

"Element buffers of a skeleton class (facet vector of `n2` dofs); on complex spaces those of `complex.jl`."
skeleton_work(tables, n2::Int, ::Type{Float64}) =
    GroupWork((xl=zeros(n2), re=zeros(n2), Wb=map(t -> zeros(t.nn, wcols(t)), tables)),
              (xl=zeros(n2), KeT=zeros(n2, n2), Wb=map(t -> zeros(t.nn, wcols(t)), tables)))

"""
    hess_use(g::SkeletonGroup) -> Val{true/false}

Whether any (side, field) of the class uses Hessians: the curvature of both cell maps is then
evaluated per point (see `hess_use(::Group)`).
"""
@generated function hess_use(::SkeletonGroup{NSV,NSU,PF,TT,AUX,SV,SU,D,NF2,LF,JF,UU}) where {NSV,NSU,PF,TT,AUX,SV,SU,D,NF2,LF,JF,UU}
    hs(T) = any(t -> t.parameters[5] === true, T.parameters)   # SlotSpec{NC,LV,HV,HG,HH,...}
    hu(T) = any(t -> t.parameters[3] === true, T.parameters)   # FieldUse{HV,HG,HH}
    :(Val{$(hs(SV) || hs(SU) || hu(UU))}())
end

"""
    side_geometry(g, cgs, q, lf, hu) -> (dS, iJs, Φs)

Geometry of point `q` of facet `lf` of a class: the facet measure (plus face), and per (side, field)
the inverse Jacobian and the curvature (`nothing` without Hessians) of that side's cell map.
"""
@inline function side_geometry(g::SkeletonGroup{NSV,NSU,PF,TT,AUX,SV,SU,D,NF2}, cgs, q::Int, lf::Integer, hu) where {NSV,NSU,PF,TT,AUX,SV,SU,D,NF2}
    cgp, cgm = cgs
    dS, iJp, Jp = point_geometry(g.geo, cgp, q, lf)
    _, iJm, Jm = point_geometry(g.geom, cgm, q, lf)
    Φp = point_curvature(g.geo, cgp, q, lf, hu)
    Φm = point_curvature(g.geom, cgm, q, lf, hu)
    (dS, side_tuple(iJp, iJm, Val(NF2), nplus(g)), side_tuple(Φp, Φm, Val(NF2), nplus(g)), (Jp, Jm), (Φp, Φm))
end

"Number of (side, field) entries of the plus side of a skeleton class (`Val`)."
@inline nplus(::SkeletonGroup{NSV,NSU,PF,TT,AUX,SV,SU,D,NF2,LF,JF,UU,GW,NP}) where {NSV,NSU,PF,TT,AUX,SV,SU,D,NF2,LF,JF,UU,GW,NP} = Val(NP)

"Cell geometries (`cell_geometry`) of the plus and the minus cell of facet `lf` of a class (`cgs` of `side_geometry`)."
@inline cell_geometries(g::SkeletonGroup, lf::Integer) = (cell_geometry(g.geo, lf), cell_geometry(g.geom, lf))

"The skeleton class `g` with its values read from `terms` (see `rebind(::Group, terms)`)."
function rebind(g::SkeletonGroup, terms::Vector{Term})
    g.sidemap === nothing || (terms = side_terms(terms, g.sidemap..., g.trian))   # no warning again
    pf = PointForm(terms, g.pf)
    aux = Tuple(engine_aux(a.array, g.geo, () -> eachindex(g.facets), g.facets) for a in pf.aux)
    lin = rebind_lin(g.lin, terms, pf, g.tables, aux)
    typeof(g)(pf, lin, g.locs, g.tables, g.use, g.geo, g.geom, aux, g.smv, g.smu, g.trian, g.key, g.auxcache, g.facets, g.skel, g.colors, g.wkey, g.work,
              g.sidemap)
end

# ---------------------------------------------------------------------------------------------
# Auxiliary data of a class: dense values (np × facets of the class)

function materialize_aux(g::SkeletonGroup{NSV,NSU,PF,TT,AUX}, nthreads::Int) where {NSV,NSU,PF,TT,AUX}
    np, n = g.geo.np, length(g.facets)
    vals = ntuple(k -> Matrix{eltype(eltype(g.aux[k]))}(undef, np, n), length(g.aux))
    materialize_aux!(AUX(vals)::AUX, g, nthreads)
end
function materialize_aux!(vals::AUX, g::SkeletonGroup{NSV,NSU,PF,TT,AUX}, nthreads::Int) where {NSV,NSU,PF,TT,AUX}
    for k in 1:length(g.aux)
        materialize_one!(vals[k], g.aux[k], g, max(1, nthreads), k)    # one dynamic call per array (heap arguments only)
    end
    vals
end
# one auxiliary array of a class: one task (no spawn, no allocation) or one per chunk of facets
function materialize_one!(M::Matrix, a::CoordArray, g::SkeletonGroup, nt::Int, k::Int)
    np, n = g.geo.np, length(g.facets)       # f at Gridap's points of the facets, stored with the plus side's geometry (`engine_aux`)
    if nt == 1 || n <= 1
        materialize_coord!(M, a, 1:n, np, g.geo)
    else
        @sync for ch in Iterators.partition(1:n, cld(n, nt))
            Threads.@spawn materialize_coord!(M, a, ch, np, g.geo)
        end
    end
    M
end
function materialize_one!(M::Matrix, a, g::SkeletonGroup, nt::Int, k::Int)
    np, n = g.geo.np, length(g.facets)
    if nt == 1 || n <= 1
        _materialize_facets!(M, a, g.facets, 1:n, np)
    else
        @sync for ch in Iterators.partition(1:n, cld(n, nt))
            Threads.@spawn _materialize_facets!(M, a, g.facets, ch, np)
        end
    end
    M
end
function _materialize_facets!(M::Matrix, a, facets, range, np::Int)
    cache = array_cache(a)
    for i in range
        v = getindex!(cache, a, facets[i])
        @inbounds for q in 1:np
            M[q, i] = v[q]
        end
    end
    M
end

function aux_data(op, g::SkeletonGroup{NSV,NSU,PF,TT,AUX}) where {NSV,NSU,PF,TT,AUX}   # op: KernelOperator or KernelFunctional
    if g.auxcache[] === nothing
        g.auxcache[] = materialize_aux(g, op.nthreads)
    elseif !op.cache_aux
        materialize_aux!(g.auxcache[]::AUX, g, op.nthreads)
    end
    g.auxcache[]::AUX
end

# ---------------------------------------------------------------------------------------------
# Element computations of a facet (local index `lf` in the class)

"Same value for the plus half of the tuple and for the minus half."
@inline side_tuple(a, b, ::Val{N}) where {N} = ntuple(i -> 2i <= N ? a : b, Val(N))
"The same with the first `NP` entries on the plus side."
@inline side_tuple(a, b, ::Val{N}, ::Val{NP}) where {N,NP} = ntuple(i -> i <= NP ? a : b, Val(N))

function element_residual!(re, g::SkeletonGroup{NSV,NSU,PF,TT,AUX,SV,SU,D,NF2,LF}, xl, auxd,
                           lf::Integer) where {NSV,NSU,PF,TT,AUX,SV,SU,D,NF2,LF}
    fill!(re, 0.0)
    tables, locs, pf = g.tables, g.locs, g.pf
    zsv = zero(SVector{NSV,Float64})
    hu = hess_use(g)
    cgs = cell_geometries(g, lf)
    for q in 1:g.geo.np
        dS, iJs, Φs = side_geometry(g, cgs, q, lf, hu)
        FV = field_values_sides(tables, locs, g.use, xl, q, iJs, Φs)
        Aq = map(a -> @inbounds(a[q, lf]), auxd)
        R = if LF === Nothing
            ForwardDiff.gradient(s -> pf.core(pf.ops, pf.coefs, FV, Aq, s, EMPTY_SLOTS), zsv)
        else
            apply_maps(g.lin, g.lin.state(g.lin.ops, FV, Aq), Val(NSV))
        end
        map((t, l, sm, iJ, Φ) -> contract_residual!(re, t, l, sm, R, q, iJ, nothing, Φ, dS), tables, locs, g.smv, iJs, Φs)
    end
    re
end

function element_jacobian!(KeT, g::SkeletonGroup{NSV,NSU,PF,TT,AUX,SV,SU,D,NF2,LF}, xl, auxd, lf::Integer,
                           Wb) where {NSV,NSU,PF,TT,AUX,SV,SU,D,NF2,LF}
    fill!(KeT, 0.0)
    tables, locs, pf = g.tables, g.locs, g.pf
    hu = hess_use(g)
    cgs = cell_geometries(g, lf)
    for q in 1:g.geo.np
        dS, iJs, Φs = side_geometry(g, cgs, q, lf, hu)
        map((t, W, iJ, Φ, sv, su) -> point_weights!(W, t, q, iJ, nothing, Φ, hess_weights(sv, su)), tables, Wb, iJs, Φs, g.smv, g.smu)
        FV = field_values_sides(tables, locs, g.use, xl, q, iJs, Φs)
        Aq = map(a -> @inbounds(a[q, lf]), auxd)
        T = point_tangent(g.lin, pf, FV, Aq, Val(NSV), Val(NSU))   # T[test slot, trial slot]
        map((tf, lf_, smf, bf) -> map((tg, lg, smg, bg) ->
                contract_jacobian!(KeT, tf, lf_, smf, bf, tg, lg, smg, bg, T, dS),
                tables, locs, g.smu, Wb),
            tables, locs, g.smv, Wb)
    end
    KeT
end

"Threaded driver of a class: gather both cells, facet element residual/Jacobian, scatter."
function cells!(::Val{K}, b, A, op::KernelOperator, g::SkeletonGroup{NSV,NSU,PF,TT,AUX,SV,SU,D},
                x, dvals, auxd, lfacets, buf) where {K,NSV,NSU,PF,TT,AUX,SV,SU,D}
    skel, facets = g.skel, g.facets
    rp, rm = op.regions[skel.pair[1]], op.regions[skel.pair[2]]   # the fields of each side (one region: both the same)
    fp, fm = rp.fields, rm.fields
    ndl = rp.ndl
    n2 = ndl + rm.ndl
    xl = buf.xl
    Wb = buf.Wb
    if K === :res
        re = buf.re
        for lf in lfacets
            f = facets[lf]
            cp, cm = skel.cells[1, f], skel.cells[2, f]
            gather_cell!(xl, fp, x, dvals, cp)
            gather_cell!(xl, fm, x, dvals, cm, ndl)
            element_residual!(re, g, xl, auxd, lf)
            scatter_residual!(b, fp, re, cp)
            scatter_residual!(b, fm, re, cm, ndl)
        end
    else
        K === :blocks && error("HyperFEMKernels: nodal block diagonals (`BlockJacobi`) of skeleton integrals are not supported")
        KeT = buf.KeT
        nzv = A                                    # the nonzeros of the matrix (`jacobian!`)
        size(skel.nzpos, 2) == (isempty(skel.slot) ? size(skel.cells, 2) : count(!iszero, skel.slot)) ||
            error("HyperFEMKernels: the facet positions of the skeleton were not computed")
        for lf in lfacets
            f = facets[lf]
            cp, cm = skel.cells[1, f], skel.cells[2, f]
            gather_cell!(xl, fp, x, dvals, cp)
            gather_cell!(xl, fm, x, dvals, cm, ndl)
            element_jacobian!(KeT, g, xl, auxd, lf, Wb)
            lift_facet!(b, KeT, fp, fm, dvals, cp, cm, ndl, skel.pair)   # b: `nothing` (`jacobian!`) or a `DirichletLift`
            scatter_jacobian!(nzv, skel.nzpos, KeT, n2, nzcol(skel, f))
        end
    end
    nothing
end

# ---------------------------------------------------------------------------------------------
# Sparsity: the cross blocks (plus rows × minus columns and the reverse) of every facet, and the
# positions of the whole facet matrix ((ndl⁺ + ndl⁻)²) in the nonzeros.

"""
Add the keys `(col << 32) | row` of the facets of `sd`: with `mask = nothing` the cross blocks (plus rows × minus
columns and the reverse; the blocks of each cell come with the volume pattern); with a `2nf × 2nf` mask over (side,
field) the blocks it marks, also those of one side with itself.
"""
skeleton_keys!(keys::Vector{UInt64}, sd::SkeletonData, grow::Matrix{Int32}, gcol::Matrix{Int32}, ndl::Int;
               fields::Vector{FieldLayout}=FieldLayout[], mask=nothing) =
    skeleton_keys!(keys, sd, grow, gcol, grow, gcol, ndl, ndl; fields_p=fields, fields_m=fields, mask)
"""
The same with the dofs of the plus region (`growp`, `gcolp`, `ndlp`, `fields_p`) and of the minus region; the mask is
over the fields of the plus region and then those of the minus region. Facets with cells 0 (another pair) are skipped.
"""
function skeleton_keys!(keys::Vector{UInt64}, sd::SkeletonData, growp::Matrix{Int32}, gcolp::Matrix{Int32},
                        growm::Matrix{Int32}, gcolm::Matrix{Int32}, ndlp::Int, ndlm::Int;
                        fields_p::Vector{FieldLayout}=FieldLayout[], fields_m::Vector{FieldLayout}=FieldLayout[], mask=nothing)
    G = ((growp, gcolp, ndlp), (growm, gcolm, ndlm))
    if mask === nothing
        for f in 1:size(sd.cells, 2)
            cp, cm = sd.cells[1, f], sd.cells[2, f]
            cp > 0 || continue
            for (sr, sc) in ((1, 2), (2, 1))
                grow, crow, nr = G[sr][1], sd.cells[sr, f], G[sr][3]
                gcol, ccol, nc = G[sc][2], sd.cells[sc, f], G[sc][3]
                for jj in 1:nc
                    c = gcol[jj, ccol]
                    c > 0 || continue
                    for ii in 1:nr
                        r = grow[ii, crow]
                        r > 0 && push!(keys, (UInt64(c) << 32) | UInt64(r))
                    end
                end
            end
        end
        return keys
    end
    np = length(fields_p)
    sidefield(i) = i <= np ? (1, fields_p[i]) : (2, fields_m[i-np])   # side (1 plus, 2 minus) and field of entry i
    for j in axes(mask, 2), i in axes(mask, 1)
        mask[i, j] || continue
        si, fli = sidefield(i)
        sj, flj = sidefield(j)
        grow, gcol = G[si][1], G[sj][2]
        rows = fli.loc+1:fli.loc+fli.nd
        cols = flj.loc+1:flj.loc+flj.nd
        for f in 1:size(sd.cells, 2)
            crow, ccol = sd.cells[si, f], sd.cells[sj, f]
            crow > 0 || continue
            for jj in cols
                c = gcol[jj, ccol]
                c > 0 || continue
                for ii in rows
                    r = grow[ii, crow]
                    r > 0 && push!(keys, (UInt64(c) << 32) | UInt64(r))
                end
            end
        end
    end
    keys
end

skeleton_positions!(sd::SkeletonData, grow::Matrix{Int32}, gcol::Matrix{Int32}, ndl::Int, colptr, rowval) =
    skeleton_positions!(sd, grow, gcol, grow, gcol, ndl, ndl, colptr, rowval)
"Positions in the nonzeros of the (ndl⁺ + ndl⁻)² entries of each facet matrix (0 = not stored; facets of another pair: 0)."
function skeleton_positions!(sd::SkeletonData, growp::Matrix{Int32}, gcolp::Matrix{Int32}, growm::Matrix{Int32},
                             gcolm::Matrix{Int32}, ndlp::Int, ndlm::Int, colptr, rowval)
    nf = size(sd.cells, 2)
    n2 = ndlp + ndlm
    nzpos = zeros(Int32, n2 * n2, isempty(sd.slot) ? nf : count(!iszero, sd.slot))   # only the facets of the pair
    Threads.@threads for f in 1:nf
        cells = (sd.cells[1, f], sd.cells[2, f])
        cells[1] > 0 || continue
        col = nzcol(sd, f)
        for jj in 1:n2
            gcol, cj, j = jj <= ndlp ? (gcolp, cells[1], jj) : (gcolm, cells[2], jj - ndlp)
            c = gcol[j, cj]
            c > 0 || continue
            lo, hi = colptr[c], colptr[c+1] - 1
            for ii in 1:n2
                grow, ci, i = ii <= ndlp ? (growp, cells[1], ii) : (growm, cells[2], ii - ndlp)
                r = grow[i, ci]
                r > 0 || continue
                nzpos[ii+(jj-1)*n2, col] = stored_position(rowval, lo, hi, r)   # 0: a block without a term
            end
        end
    end
    sd.nzpos = nzpos
    sd
end

"Element allocations of a skeleton group (first facet of the class), see `allocations`."
function _element_allocations(kind::Symbol, op::KernelOperator, g::SkeletonGroup{NSV,NSU,PF,TT,AUX,SV,SU,D}, x, dvals) where {NSV,NSU,PF,TT,AUX,SV,SU,D}
    auxd = materialize_aux(g, 1)
    rp, rm = op.regions[g.skel.pair[1]], op.regions[g.skel.pair[2]]
    ndl, n2 = rp.ndl, rp.ndl + rm.ndl
    xl = zeros(n2)
    f = g.facets[1]
    gather_cell!(xl, rp.fields, x, dvals, g.skel.cells[1, f])
    gather_cell!(xl, rm.fields, x, dvals, g.skel.cells[2, f], ndl)
    Wb = map(t -> zeros(t.nn, wcols(t)), g.tables)
    if kind === :residual
        re = zeros(n2)
        element_residual!(re, g, xl, auxd, 1)
        return @allocated element_residual!(re, g, xl, auxd, 1)
    else
        KeT = zeros(n2, n2)
        element_jacobian!(KeT, g, xl, auxd, 1, Wb)
        return @allocated element_jacobian!(KeT, g, xl, auxd, 1, Wb)
    end
end
