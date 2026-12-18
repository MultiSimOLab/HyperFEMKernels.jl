# Fields on different subdomains: the cells of the model are grouped into regions, the cells with the
# same set of fields. Each region has its own numbering (`Region`: a `FieldLayout` per field present, its element
# size, its nonzero positions in `Sparsity`), and each group of terms is compiled with the fields of its region only:
# an integral whose cells cross several regions is split into one group per region. With every field on every cell
# the operator has a single region, numbered and coloured exactly as a single set of fields.

"""
Whether the operator compiles by regions (`region_groups`): several regions, or one region without every field (a
field whose space has no cells, e.g. a space on a tag with no cells; in the future, a part of a distributed mesh without
that subdomain). A field without cells is in no region and keeps its place among the fields (its dofs, none, and its Dirichlet values).
"""
by_regions(regions::Vector{Region}, nf::Int) = length(regions) > 1 || (length(regions) == 1 && length(regions[1].fields) < nf)

"Global indices of the fields of a region."
region_fields(r::Region) = [fl.field for fl in r.fields]

"""
Reason why the spaces cannot be compiled, or `nothing`. The fields may live on different cells of the model (regions),
but the test and trial spaces of each field must be defined on the same cells in the same order, and all the fields on
cells of the same dimension. The cells are compared as cells of the background model (the glue of each
triangulation), so two triangulation objects over the same cells pass.
"""
function unsupported_spaces(Us, Vs)
    nf = length(Us)
    nf <= 64 || return "more than 64 fields"
    dc = num_cell_dims(get_triangulation(Us[1]))
    for (f, s) in enumerate(vcat(collect(Us), collect(Vs)))
        k = (f - 1) % nf + 1
        num_cell_dims(get_triangulation(s)) == dc ||
            return "$(f > nf ? "the test space of field $k" : "field $k") is defined on cells of another dimension than field 1"
    end
    for k in 1:nf
        c, r = model_cells(Vs[k]), model_cells(Us[k])
        length(c) == length(r) && c == r ||
            return "the test and trial spaces of field $k are defined on different cells ($(length(c)) and $(length(r)) cells)"
    end
    nothing
end

"""
Every space is defined on the same background model; Gridap refuses fields on different models, and the kernels would
read the geometry of the first one (#94).
"""
function check_same_model(spaces)
    m = Geometry.get_background_model(get_triangulation(first(spaces)))
    all(s -> Geometry.get_background_model(get_triangulation(s)) === m, spaces) ||
        throw(ArgumentError("HyperFEMKernels: the FE spaces are defined on different background models (not supported): " *
                            "build every field on the same model"))
    nothing
end

"Every integral of `forms` is on the background model of the spaces `Us` (a measure built on another model, #94)."
function check_form_models(forms, Us)
    m = Geometry.get_background_model(get_triangulation(first(Us)))
    for fm in forms
        Geometry.get_background_model(fm.trian) === m ||
            throw(ArgumentError("HyperFEMKernels: an integral is on a triangulation of another background model than the " *
                                "FE spaces (not supported): build the measures on the model of the spaces"))
    end
    nothing
end

"Whether every field is defined on the cells of the first one, in the same order (cells of the background model)."
function same_cells(Us)
    c1 = model_cells(Us[1])
    all(f -> (c = model_cells(Us[f]); length(c) == length(c1) && c == c1), 2:length(Us))
end

"""
    field_regions(Us, Vs) -> (regions, rmap, nrows)

The regions of the fields `Us` (trial) and `Vs` (test): the cells of the model with the same set of fields, numbered
in the order they are first met along the cells of field 1, then field 2, …; the cells of a region in the order of
the triangulation of its first field. `nrows`: number of free test dofs.
"""
function field_regions(Us, Vs)
    nf = length(Us)
    nd = [length(testitem(get_cell_dof_ids(Vs[f]))) for f in 1:nf]
    toff = cumsum([0; [num_free_dofs(v) for v in Vs]])
    uoff = cumsum([0; [num_free_dofs(u) for u in Us]])
    if !isempty(model_cells(Us[1])) && same_cells(Us)
        # every field on every cell, in the same order: one region, numbered as the fields (no map of the model)
        fls = FieldLayout[(t = cell_dof_matrix(Vs[f], nd[f]);
                           FieldLayout(t, Us[f] === Vs[f] ? t : cell_dof_matrix(Us[f], nd[f]), toff[f], uoff[f],
                                       sum(nd[1:f-1]; init=0), nd[f], cell_signs(Vs[f], nd[f]); field=f)) for f in 1:nf]
        return [Region(fls, sum(nd), Int32[], Int32[], 0)], RegionMap(), toff[end]
    end
    mc = Vector{Int32}[Vector{Int32}(model_cells(s)) for s in Us]   # typed: the loops below over every cell are inferred
    nm = Int(maximum((maximum(c; init=Int32(0)) for c in mc); init=Int32(0)))
    mask = zeros(UInt64, nm)
    for f in 1:nf, m in mc[f]
        mask[m] |= UInt64(1) << (f - 1)
    end
    keys = UInt64[]
    region = zeros(Int32, nm)
    for f in 1:nf, m in mc[f]
        region[m] == 0 || continue
        k = something(findfirst(==(mask[m]), keys), 0)
        k == 0 && (push!(keys, mask[m]); k = length(keys))
        region[m] = k
    end
    m2s = [zeros(Int32, nm) for _ in 1:nf]          # position of each model cell in the triangulation of each field
    for f in 1:nf, (s, m) in enumerate(mc[f])
        m2s[f][m] = s
    end
    tids = [cell_dof_matrix(Vs[f], nd[f]) for f in 1:nf]
    uids = [cell_dof_matrix(Us[f], nd[f]) for f in 1:nf]
    sgns = [cell_signs(Vs[f], nd[f]) for f in 1:nf]
    rcell = zeros(Int32, nm)
    regions = Region[]
    off = 0
    for (k, key) in enumerate(keys)
        F = [f for f in 1:nf if (key >> (f - 1)) & 1 == 1]
        cells = Int32[m for m in mc[F[1]] if region[m] == k]
        for (i, m) in enumerate(cells)
            rcell[m] = i
        end
        fls = FieldLayout[]
        loc = 0
        for f in F
            pos = m2s[f][cells]
            whole = length(pos) == length(mc[f]) && pos == 1:length(mc[f])   # all the cells of the field, in its order
            pick(a) = whole || isempty(a) ? a : a[:, pos]
            push!(fls, FieldLayout(pick(tids[f]), pick(uids[f]), toff[f], uoff[f], loc, nd[f], pick(sgns[f]); field=f))
            loc += nd[f]
        end
        push!(regions, Region(fls, loc, cells, m2s[F[1]][cells], off))
        off += length(cells)
    end
    regions, RegionMap(region, rcell), toff[end]
end

"""
Region and cell in the region of each cell of the integration triangulation `trian` (a volume or boundary
triangulation glued to cells of dimension `D` of the model).
"""
function integration_regions(trian::Triangulation, rmap::RegionMap, D::Int)
    glue = Geometry.get_glue(trian, Val(D))
    glue isa Geometry.FaceToFaceGlue ||
        error("HyperFEMKernels: integrals on this triangulation are not supported yet (no glue to the cells of the FE spaces)")
    t2m = glue.tface_to_mface
    reg = Vector{Int32}(undef, length(t2m))
    rc = Vector{Int32}(undef, length(t2m))
    for (i, m) in enumerate(t2m)
        r = m <= length(rmap.region) ? rmap.region[m] : Int32(0)
        r > 0 || error("HyperFEMKernels: the integration domain contains cells where the FE spaces are not defined")
        reg[i], rc[i] = r, rmap.rcell[m]
    end
    reg, rc
end

"""
The terms with the fields renumbered to the order of a region (`gl[f]`: local index of global field `f`, 0 if absent).
A field used where it is not defined raises `FieldNotDefined`.
"""
local_terms(terms::Vector{Term}, gl::Vector{Int}, trian) =
    Term[Term(t.coef, local_fields(t.expr, gl, trian), t.weights, t.jacobians) for t in terms]
function local_fields(n::Leaf, gl::Vector{Int}, trian)
    f = gl[n.field]
    f > 0 || throw(FieldNotDefined("HyperFEMKernels: field $(n.field) is used on cells where its FE space is not defined " *
                                   "($(nameof(typeof(trian))) with $(num_cells(trian)) cells)"))
    Leaf(n.role, f, n.deriv, n.T, n.points, n.side)
end
local_fields(n::Op, gl::Vector{Int}, trian) = Op(n.f, Node[local_fields(a, gl, trian) for a in n.args])
local_fields(n, gl::Vector{Int}, trian) = n

"Local index of each global field in region `r` (0 if absent)."
function field_map(r::Region, nf::Int)
    gl = zeros(Int, nf)
    for (i, fl) in enumerate(r.fields)
        gl[fl.field] = i
    end
    gl
end

"The only region of `op`, or a clear error naming `what` when its fields live on different subdomains."
function single_region(op, what::AbstractString)
    by_regions(op.regions, length(field_spaces(op.U))) || return op.regions[1]
    throw(ArgumentError("HyperFEMKernels: $what is not available yet for fields on different subdomains"))
end

# ---------------------------------------------------------------------------------------------
# Skeletons and interfaces between regions: the facets of a skeleton triangulation are grouped by the pair (region of
# the plus cell, region of the minus cell); the element vector of a facet holds the fields of the plus region and then
# those of the minus region, and each side of the integrand is renumbered to the fields of its region.

"""
The terms with the fields of each side renumbered to the order of its region (`glp`, `glm`: local index of each global
field in the plus and minus regions, 0 if absent). A field on a side where it is not defined is zero there, as in
Gridap (`jump(s)` on the boundary of the subdomain of `s` is `±s`, `mean(s)` is `s/2`); with `warn = true` this is
reported once per field and side. `cplx`: the spaces have complex values, and so has that zero (`sqrt ∘ (s.⁻ - 1.0)`
is then `sqrt(-1 + 0im)`, as in Gridap, instead of an error).
"""
function side_terms(terms::Vector{Term}, glp::Vector{Int}, glm::Vector{Int}, cplx::Bool, trian; warn::Bool=false)
    zeroed = Set{Tuple{Int,Symbol}}()
    out = Term[Term(t.coef, side_fields(t.expr, glp, glm, cplx, zeroed), t.weights, t.jacobians) for t in terms]
    if warn
        for (f, side) in sort!(collect(zeroed))
            msg = "HyperFEMKernels: field $f is not defined on the $side side of some facets of a $(nameof(typeof(trian))): " *
                  "it is taken as zero there, as Gridap does (e.g. jump and mean on the boundary of its subdomain)"
            @warn msg maxlog = 1 _id = hash(msg)
        end
    end
    out
end
function side_fields(n::Leaf, glp::Vector{Int}, glm::Vector{Int}, cplx::Bool, zeroed)
    f = (n.side === :minus ? glm : glp)[n.field]
    f > 0 && return Leaf(n.role, f, n.deriv, n.T, n.points, n.side)
    push!(zeroed, (n.field, n.side))
    Const(zero(cplx && n.role === :unknown ? complex_leaf_type(n.T) : n.T))    # test and trial functions are real
end
side_fields(n::Op, glp::Vector{Int}, glm::Vector{Int}, cplx::Bool, zeroed) = Op(n.f, Node[side_fields(a, glp, glm, cplx, zeroed) for a in n.args])
side_fields(n, glp::Vector{Int}, glm::Vector{Int}, cplx::Bool, zeroed) = n

"The block mask of a skeleton (`2nf × 2nf` over (side, global field)) restricted to the fields of the regions `pair`."
function region_skeleton_mask(mask::BitMatrix, regions::Vector{Region}, pair::NTuple{2,Int})
    nf = size(mask, 1) ÷ 2
    idx = vcat(region_fields(regions[pair[1]]), nf .+ region_fields(regions[pair[2]]))
    length(idx) == 2nf && idx == 1:2nf ? mask : mask[idx, idx]
end

"""
Groups of a skeleton form with fields on different subdomains: one `SkeletonData` per pair of regions of its facets
(reused from a previous operator, `update`) and one group per pair and class of facets, with the terms numbered by side.
"""
function region_skeleton_groups(form::Form, Us, regions::Vector{Region}, rmap::RegionMap, D::Int, Dc::Int,
                                skel::Vector{SkeletonData}, previous_skel::Vector{SkeletonData}, nrows::Int, previous;
                                linear_maps, facet_colors)
    trian = form.trian
    glue = Geometry.get_glue(trian, Val(Dc))
    n = num_cells(trian)
    side(g) = begin
        r, c = Vector{Int32}(undef, n), Vector{Int32}(undef, n)
        for (f, m) in enumerate(g.tface_to_mface)
            r[f] = m <= length(rmap.region) ? rmap.region[m] : Int32(0)
            r[f] > 0 || error("HyperFEMKernels: the skeleton has facets whose cells are outside the FE spaces")
            c[f] = rmap.rcell[m]
        end
        r, c
    end
    (rp, cp), (rm, cm) = side(glue.plus), side(glue.minus)
    bykey = Dict{UInt,Vector{Term}}()
    order = UInt[]
    for t in form.terms
        kk = objectid(t.weights)
        haskey(bykey, kk) || (push!(order, kk); bykey[kk] = Term[])
        push!(bykey[kk], t)
    end
    classes = Dict(kk => skeleton_classes(trian, bykey[kk], Dc) for kk in order)
    out = Any[]
    for pair in sort!(unique(collect(zip(Int.(rp), Int.(rm)))))
        a, b = pair
        Ra, Rb = regions[a], regions[b]
        k = findfirst(s -> s.trian === trian && s.pair == pair, skel)
        if k === nothing
            kp = findfirst(s -> s.trian === trian && s.pair == pair, previous_skel)
            if kp === nothing
                cells = zeros(Int32, 2, n)
                slot = zeros(Int32, n)
                m = 0
                for f in 1:n
                    (rp[f], rm[f]) == pair || continue
                    cells[1, f], cells[2, f] = cp[f], cm[f]
                    slot[f] = (m += 1)
                end
                colors = facet_colors ? color_facets(Ra.fields, Rb.fields, cells, nrows) : [Int32[f for f in 1:n if cells[1, f] > 0]]
                sd = SkeletonData(trian, cells, colors, Matrix{Int32}(undef, 0, 0), pair, slot)
            else
                p = previous_skel[kp]
                sd = SkeletonData(trian, p.cells, p.colors, p.nzpos, pair, p.slot)
            end
            push!(skel, sd)
        else
            sd = skel[k]
        end
        glp, glm = field_map(Ra, length(Us)), field_map(Rb, length(Us))
        cplx = space_value_type(Us) === ComplexF64
        Up, Um = Us[region_fields(Ra)], Us[region_fields(Rb)]
        locp, locm = Tuple(fl.loc for fl in Ra.fields), Tuple(fl.loc for fl in Rb.fields)
        for kk in order
            terms = side_terms(bykey[kk], glp, glm, cplx, trian; warn=true)
            # a side without the fields of a term contributes nothing there (zero extension): no group without test
            # functions, nor a Jacobian group without trial functions
            if !isempty(leaves(bykey[kk], :test))        # (a functional has no test functions: nothing is dropped)
                isempty(leaves(terms, :test)) && continue
                !isempty(leaves(bykey[kk], :trial)) && isempty(leaves(terms, :trial)) && continue
            end
            for cls in classes[kk]
                facets = filter(f -> (rp[f], rm[f]) == pair, cls.facets)
                isempty(facets) && continue
                push!(out, SkeletonGroup(terms, trian, Up, Um, locp, locm, D, Ra.ndl, sd, merge(cls, (facets=facets,)), previous;
                                         linear_maps, scells=(Ra.scells, Rb.scells), sidemap=(glp, glm, cplx)))
            end
        end
    end
    out
end
