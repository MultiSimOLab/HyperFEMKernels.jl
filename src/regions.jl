# Fields on different subdomains (issue #85): the cells of the model are grouped into regions, the cells with the
# same set of fields. Each region has its own numbering (`Region`: a `FieldLayout` per field present, its element
# size, its nonzero positions in `Sparsity`), and each group of terms is compiled with the fields of its region only:
# an integral whose cells cross several regions is split into one group per region. With every field on every cell
# the operator has a single region, numbered and coloured exactly as a single set of fields.

"""
Whether the operator compiles by regions (`region_groups`): several regions, or one region without every field (a
field whose space has no cells, e.g. a part of a distributed mesh without that subdomain). A field without cells is
in no region and keeps its place among the fields (its dofs, none, and its Dirichlet values).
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
    c1 = model_cells(Us[1])
    if !isempty(c1) && all(f -> (c = model_cells(Us[f]); length(c) == length(c1) && c == c1), 2:nf)
        # every field on every cell, in the same order: one region, numbered as the fields (no map of the model)
        fls = FieldLayout[FieldLayout(cell_dof_matrix(Vs[f], nd[f]), cell_dof_matrix(Us[f], nd[f]), toff[f], uoff[f],
                                      sum(nd[1:f-1]; init=0), nd[f], cell_signs(Vs[f], nd[f]); field=f) for f in 1:nf]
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
    error("HyperFEMKernels: $what is not available yet for fields on different subdomains (issue #85)")
end
