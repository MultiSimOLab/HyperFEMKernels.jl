# Scalar functionals of the unknown evaluated by fused, threaded kernels (no assembly): energies
# (`∫(Ψ ∘ …)dΩ`, summed) and pointwise extrema over the quadrature points (the injectivity step of
# a line search, `min_q α(∇u, ∇du)`). The functional is captured like a residual without test
# function: its terms are compiled into a pointwise function of the field values and the auxiliary
# data (FE functions in the form read their nodal values at every evaluation, so an increment
# stored in an FE function can change between calls without recompiling). Skeleton integrals
# (`jump`, `mean`, `plus`/`minus`, with gradients and Hessians of both sides) are evaluated per facet
# with the facet kernels of the operators.

"""
    KernelFunctional(f, U; reduce = :sum, nthreads = Threads.nthreads())

Scalar functional of the unknown `u ∈ U` evaluated by the kernels. `f(u)` returns a
`DomainContribution` as a residual does, but without test function: `u -> ∫(Ψ ∘ (F ∘ ∇(u)'))dΩ`
(an energy), `u -> ∫(g ∘ (∇(u)', ∇(duh)'))dΩ` with `duh` an FE function on `U` (a pointwise
quantity of the state and an increment). The functional is called on the free values:
`fun(x) -> Float64`.

- `reduce = :sum`: the integral, `Σ_cells Σ_q f(x_q) dV_q` (the energy of a Newton line search).
- `reduce = :min` / `:max`: the extremum of the integrand over the quadrature points of the
  measure, without weights (the injectivity step `min_q α(∇u_q, ∇du_q)` of `InjectivityLS`).

Cell, boundary and skeleton integrals (e.g. the energy `½ ∫ c ⟦∇u⟧:⟦∇u⟧ dΛ` of a jump penalty) are
evaluated by the kernels.

Contributions the kernels cannot read are summed by Gridap (`:sum` only; `:min`/`:max` need every
contribution in the kernels); so is a functional of fields on different subdomains. Complex-valued spaces are not
supported yet (clear error). [`update`](@ref) gives a functional with another `f` on the same space reusing the
tables.
"""
struct KernelFunctional{F,US}
    f::F
    U::US
    fields::Vector{FieldLayout}
    ndl::Int
    groups::Vector{Any}
    reduce::Symbol
    nthreads::Int
    cache_aux::Bool
    fallback::Vector{Any}     # triangulations whose contributions Gridap sums (`:sum`)
    skel::Vector{SkeletonData} # skeletons of the form (cells per facet, one colour), reused by `update`
    signed::Bool
    sig::Any                  # structural signature of the capture (`signature`; cheap `update`)
end

function KernelFunctional(f, U::FESpace; reduce::Symbol=:sum, nthreads::Int=Threads.nthreads())
    reduce in (:sum, :min, :max) || throw(ArgumentError("HyperFEMKernels: KernelFunctional: reduce must be :sum, :min or :max (got :$reduce)"))
    check_nthreads(nthreads)
    Us = field_spaces(U)
    space_value_type(Us) === Float64 ||
        throw(ArgumentError("HyperFEMKernels: KernelFunctional does not support complex-valued spaces yet"))
    if U isa MultiFieldFESpace
        MultiFieldStyle(U) isa ConsecutiveMultiFieldStyle ||
            error("HyperFEMKernels: only ConsecutiveMultiFieldStyle multi-field spaces are supported")
    end
    trian = get_triangulation(Us[1])
    D = num_point_dims(trian)
    ncells = num_cells(trian)
    why = different_cells(collect(Us), length(Us))
    if why !== nothing                              # summed entirely by Gridap (see `gridap_operator`)
        fb = Tuple{Any,String}[(:all, why)]
        _check_functional(Any[], fb, reduce)
        return KernelFunctional(f, U, FieldLayout[], 0, Any[], reduce, nthreads, false, Any[:all], SkeletonData[], false,
                                signature(Form[], fb))
    end
    fields = FieldLayout[]
    uoff, loc = 0, 0
    for su in Us
        nd = length(testitem(get_cell_dof_ids(su)))
        ids = cell_dof_matrix(su, nd)
        push!(fields, FieldLayout(ids, ids, uoff, uoff, loc, nd, cell_signs(su, nd); field=length(fields) + 1))
        uoff += num_free_dofs(su)
        loc += nd
    end
    forms, fb = capture(f, probes(U, :unknown))
    sig = signature(forms, fb)
    colors = [Int32.(1:ncells)]                     # a reduction has no races: one colour (cells and facets)
    skel = SkeletonData[]
    groups = compile_groups(forms, U, Tuple(fl.loc for fl in fields), D, colors; linear_maps=false, fallback=fb, skel, fields, ndl=loc,
                            facet_colors=false)
    _check_functional(groups, fb, reduce)
    KernelFunctional(f, U, fields, loc, groups, reduce, nthreads, false, Any[t for (t, _) in fb], skel, any(has_signs, fields), sig)
end

function _check_functional(groups, fb, reduce)
    for g in groups
        nslots(g) == (0, 0) || error("HyperFEMKernels: a KernelFunctional has no test or trial functions (got a form with them)")
    end
    if !isempty(fb)
        reduce === :sum || error("HyperFEMKernels: KernelFunctional with reduce = :$reduce needs every contribution in the kernels: " *
                                 join(("$(fallback_where(t, "the whole functional")): $(strip_prefix(why))" for (t, why) in fb), "; "))
        warn_fallback("functional", fb)
    end
end

"""
    update(fun::KernelFunctional, f) -> KernelFunctional

Functional with another `f` on the same space (e.g. a new load factor). With the structure of the
form `fun` was built from (see `signature`) the groups are rebound (compiled code, tables, auxiliary
buffers reused: `rebind`); otherwise they are compiled again reusing the tables and geometry.
"""
function update(fun::KernelFunctional, f)
    isempty(fun.fields) && return KernelFunctional(f, fun.U; reduce=fun.reduce, nthreads=fun.nthreads)   # summed by Gridap
    U = fun.U
    D = num_point_dims(get_triangulation(field_spaces(U)[1]))
    forms, fb = capture(f, probes(U, :unknown))
    sig = signature(forms, fb)
    colors = [Int32.(1:num_cells(get_triangulation(field_spaces(U)[1])))]
    locs = Tuple(fl.loc for fl in fun.fields)
    debug_update() && println("HyperFEMKernels: update of a KernelFunctional (", sig == fun.sig ? "fast path" : "full path; $(signature_diff(sig, fun.sig))", ")")
    if sig == fun.sig
        groups = rebind_groups(fun.groups, forms)
        check_rebind() && verify_rebind(groups, compile_groups(forms, U, locs, D, colors, fun.groups; linear_maps=false, fallback=copy(fb),
                                                               skel=SkeletonData[], previous_skel=fun.skel, fields=fun.fields, ndl=fun.ndl,
                                                               facet_colors=false), "functional")
        return KernelFunctional(f, U, fun.fields, fun.ndl, groups, fun.reduce, fun.nthreads, fun.cache_aux, fun.fallback, fun.skel, fun.signed, sig)
    end
    skel = SkeletonData[]
    groups = compile_groups(forms, U, locs, D, colors, fun.groups; linear_maps=false, fallback=fb, skel, previous_skel=fun.skel,
                            fields=fun.fields, ndl=fun.ndl, facet_colors=false)
    _check_functional(groups, fb, fun.reduce)
    KernelFunctional(f, U, fun.fields, fun.ndl, groups, fun.reduce, fun.nthreads, fun.cache_aux, Any[t for (t, _) in fb], skel, fun.signed, sig)
end

_init(::Val{:sum}) = 0.0
_init(::Val{:min}) = Inf
_init(::Val{:max}) = -Inf
@inline _combine(::Val{:sum}, a, b) = a + b
@inline _combine(::Val{:min}, a, b) = min(a, b)
@inline _combine(::Val{:max}, a, b) = max(a, b)

"Evaluate the functional at the free values `x`."
function (fun::KernelFunctional)(x::AbstractVector)
    fun.reduce === :sum ? _evaluate(Val(:sum), fun, x) : fun.reduce === :min ? _evaluate(Val(:min), fun, x) : _evaluate(Val(:max), fun, x)
end

function _evaluate(R::Val, fun::KernelFunctional, x::AbstractVector)
    dvals = [get_dirichlet_dof_values(s) for s in field_spaces(fun.U)]
    acc = _init(R)
    for g in fun.groups
        auxd = aux_data(fun, g)
        for cells in g.colors                 # a reduction has no races: the colours are only a partition
            isempty(cells) && continue
            work = length(cells) * g.geo.np * fun.ndl
            nchunks = clamp(work ÷ WORK_PER_TASK[], 1, min(fun.nthreads, length(cells)))
            if nchunks == 1
                acc = _combine(R, acc, functional_cells(R, fun, g, x, dvals, auxd, cells))
            else
                parts = Vector{Float64}(undef, nchunks)
                @sync for (i, ch) in enumerate(Iterators.partition(cells, cld(length(cells), nchunks)))
                    Threads.@spawn parts[i] = functional_cells(R, fun, g, x, dvals, auxd, ch)
                end
                for p in parts
                    acc = _combine(R, acc, p)
                end
            end
        end
    end
    if !isempty(fun.fallback)
        dc = fun.f(FEFunction(fun.U, x))
        any(t -> t === :all, fun.fallback) || (dc = restrict(dc, fun.fallback))
        acc = _combine(R, acc, sum(dc))
    end
    acc
end

function functional_cells(R::Val, fun::KernelFunctional, g::Group{NSV,NSU,PF,TT,AUX,SV,SU,D}, x, dvals, auxd,
                          cells) where {NSV,NSU,PF,TT,AUX,SV,SU,D}
    ndl = fun.ndl
    xl = zeros(ndl)
    sg = zeros(ndl)
    signed = fun.signed
    tables, locs, pf = g.tables, g.locs, g.pf
    acc = _init(R)
    for cell in cells
        sc = g.cellmap[cell]
        gather_cell!(xl, fun.fields, x, dvals, sc)
        signed && apply_signs!(xl, cell_signs!(sg, fun.fields, sc), ndl)
        hu = hess_use(g)
        cg = cell_geometry(g.geo, cell)
        for q in 1:g.geo.np
            dV, iJt, Jt = point_geometry(g.geo, cg, q, cell)
            Φ = point_curvature(g.geo, cg, q, cell, hu)
            FV = field_values(tables, locs, g.use, xl, q, iJt, Jt, Φ)
            Aq = map(a -> @inbounds(a[q, cell]), auxd)
            v = pf.core(pf.ops, pf.coefs, FV, Aq, EMPTY_SLOTS, EMPTY_SLOTS)::Float64
            acc = _combine(R, acc, R isa Val{:sum} ? v * dV : v)
        end
    end
    acc
end

"Facets `lfacets` (local indices of the class) of a skeleton class: both cells gathered, the integrand at the facet points."
function functional_cells(R::Val, fun::KernelFunctional, g::SkeletonGroup{NSV,NSU,PF,TT,AUX,SV,SU,D}, x, dvals, auxd,
                          lfacets) where {NSV,NSU,PF,TT,AUX,SV,SU,D}
    ndl = fun.ndl
    xl = zeros(2ndl)
    tables, locs, pf = g.tables, g.locs, g.pf
    skel, facets = g.skel, g.facets
    hu = hess_use(g)
    acc = _init(R)
    for lf in lfacets
        f = facets[lf]
        gather_cell!(xl, fun.fields, x, dvals, skel.cells[1, f])
        gather_cell!(xl, fun.fields, x, dvals, skel.cells[2, f], ndl)
        cgs = cell_geometries(g, lf)
        for q in 1:g.geo.np
            dS, iJs, Φs = side_geometry(g, cgs, q, lf, hu)
            FV = field_values_sides(tables, locs, g.use, xl, q, iJs, Φs)
            Aq = map(a -> @inbounds(a[q, lf]), auxd)
            v = pf.core(pf.ops, pf.coefs, FV, Aq, EMPTY_SLOTS, EMPTY_SLOTS)::Float64
            acc = _combine(R, acc, R isa Val{:sum} ? v * dS : v)
        end
    end
    acc
end
