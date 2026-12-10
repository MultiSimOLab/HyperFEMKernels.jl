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
quantity of the state and an increment). The functional is called on the free values: `fun(x)` returns the type
of the integrand, fixed when the functional is built: `Float64`, or `ComplexF64` for a complex integrand on
complex-valued spaces (`p -> ∫(p * (conj ∘ q))dΩ`; `abs2`, `real`, `imag` give real integrands). `x` has the value
type of the space.

- `reduce = :sum`: the integral, `Σ_cells Σ_q f(x_q) dV_q` (the energy of a Newton line search).
- `reduce = :min` / `:max`: the extremum of the integrand over the quadrature points of the
  measure, without weights (the injectivity step `min_q α(∇u_q, ∇du_q)` of `InjectivityLS`); real integrands only.

Cell, boundary and skeleton integrals (e.g. the energy `½ ∫ c ⟦∇u⟧:⟦∇u⟧ dΛ` of a jump penalty) are
evaluated by the kernels.

Contributions the kernels cannot read are summed by Gridap (`:sum` only; `:min`/`:max` need every
contribution in the kernels); so is a functional of fields on different subdomains. A complex integrand on real
spaces is an error. [`update`](@ref) gives a functional with another `f` on the same space reusing the tables.
"""
struct KernelFunctional{F,US,T}       # T: type of the integrand and of `fun(x)` (`Float64` or `ComplexF64`)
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
    Tv = space_value_type(Us)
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
        T = functional_type(Form[], f, U, fb, Tv)
        _check_functional(Any[], fb, reduce, T)
        return KernelFunctional{typeof(f),typeof(U),T}(f, U, FieldLayout[], 0, Any[], reduce, nthreads, false, Any[:all],
                                                       SkeletonData[], false, signature(Form[], fb))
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
    Tv === ComplexF64 && any(has_signs, fields) &&
        throw(ArgumentError("HyperFEMKernels: KernelFunctional does not support H(div) fields with complex values yet"))
    forms, fb = capture(f, probes(U, :unknown))
    sig = signature(forms, fb)
    T = functional_type(forms, f, U, fb, Tv)
    colors = [Int32.(1:ncells)]                     # a reduction has no races: one colour (cells and facets)
    skel = SkeletonData[]
    groups = compile_groups(forms, U, Tuple(fl.loc for fl in fields), D, colors; linear_maps=false, fallback=fb, skel, fields, ndl=loc,
                            facet_colors=false)
    _check_functional(groups, fb, reduce, T)
    KernelFunctional{typeof(f),typeof(U),T}(f, U, fields, loc, groups, reduce, nthreads, false, Any[t for (t, _) in fb], skel,
                                            any(has_signs, fields), sig)
end

function _check_functional(groups, fb, reduce, T)
    reduce === :sum || T === Float64 ||
        throw(ArgumentError("HyperFEMKernels: KernelFunctional with reduce = :$reduce needs a real integrand (got $T): " *
                            "take `real`, `imag` or `abs` of it"))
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
function update(fun::KernelFunctional{F0,US,T0}, f) where {F0,US,T0}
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
        # same structure: the compiled terms keep their type; the part Gridap sums may change it
        T = isempty(fb) ? T0 : functional_type(forms, f, U, fb, space_value_type(field_spaces(U)))
        isempty(fb) || _check_functional(Any[], Tuple{Any,String}[], fun.reduce, T)
        return KernelFunctional{typeof(f),US,T}(f, U, fun.fields, fun.ndl, groups, fun.reduce, fun.nthreads, fun.cache_aux, fun.fallback,
                                                fun.skel, fun.signed, sig)
    end
    T = functional_type(forms, f, U, fb, space_value_type(field_spaces(U)))
    skel = SkeletonData[]
    groups = compile_groups(forms, U, locs, D, colors, fun.groups; linear_maps=false, fallback=fb, skel, previous_skel=fun.skel,
                            fields=fun.fields, ndl=fun.ndl, facet_colors=false)
    _check_functional(groups, fb, fun.reduce, T)
    KernelFunctional{typeof(f),US,T}(f, U, fun.fields, fun.ndl, groups, fun.reduce, fun.nthreads, fun.cache_aux, Any[t for (t, _) in fb],
                                     skel, fun.signed, sig)
end

"""
Type of the integrand of a functional, `Float64` or `ComplexF64` (or a clear error): inferred from the terms the kernels
read (the unknown complex on complex spaces, `functional_node_type`) and from the contributions Gridap sums (`fb`).
"""
function functional_type(forms::Vector{Form}, f, U, fb, Tv)
    if Tv === Float64
        (has_complex_output(forms) || (!isempty(fb) && fallback_value_type(f, U, fb) !== Float64)) &&
            throw(ArgumentError("HyperFEMKernels: the integrand of the functional is complex: use FE spaces with complex values " *
                                "(`TestFESpace(...; vector_type = Vector{ComplexF64})`)"))
        return Float64
    end
    T = mapreduce(fm -> mapreduce(t -> functional_node_type(t.expr), promote_type, fm.terms; init=Float64), promote_type, forms;
                  init=Float64)
    isempty(fb) || (T = promote_type(T, fallback_value_type(f, U, fb)))
    T === Float64 || T === ComplexF64 ||
        error("HyperFEMKernels: the type of the integrand of the functional is not Float64 or ComplexF64 (inferred: $T)")
    T
end

"Type of the contributions of `f` that Gridap sums (`fb`: triangulations, or `:all`), read from Gridap's cell arrays at zero."
function fallback_value_type(f, U, fb)
    dc = f(FEFunction(U, zero_free_values(U)))
    any(p -> first(p) === :all, fb) || (dc = restrict(dc, Any[t for (t, _) in fb]))
    T = mapreduce(eltype, promote_type, values(dc.dict); init=Union{})
    isconcretetype(T) ? T : typeof(sum(dc))
end

_init(::Val{:sum}, ::Type{T}) where {T} = zero(T)
_init(::Val{:min}, ::Type) = Inf
_init(::Val{:max}, ::Type) = -Inf
@inline _combine(::Val{:sum}, a, b) = a + b
@inline _combine(::Val{:min}, a, b) = min(a, b)
@inline _combine(::Val{:max}, a, b) = max(a, b)

"Evaluate the functional at the free values `x` (of the value type of the space)."
function (fun::KernelFunctional)(x::AbstractVector)
    (eltype(x) <: Complex) == (eltype(get_vector_type(fun.U)) <: Complex) ||
        throw(ArgumentError("HyperFEMKernels: the free values of a KernelFunctional have the value type of its space " *
                            "($(eltype(get_vector_type(fun.U))); got $(eltype(x)))"))
    fun.reduce === :sum ? _evaluate(Val(:sum), fun, x) : fun.reduce === :min ? _evaluate(Val(:min), fun, x) : _evaluate(Val(:max), fun, x)
end

function _evaluate(R::Val, fun::KernelFunctional{F,US,T}, x::AbstractVector) where {F,US,T}
    dvals = [get_dirichlet_dof_values(s) for s in field_spaces(fun.U)]
    acc = _init(R, T)
    for g in fun.groups
        auxd = aux_data(fun, g)
        for cells in g.colors                 # a reduction has no races: the colours are only a partition
            isempty(cells) && continue
            work = length(cells) * g.geo.np * fun.ndl
            nchunks = clamp(work ÷ WORK_PER_TASK[], 1, min(fun.nthreads, length(cells)))
            if nchunks == 1
                acc = _combine(R, acc, functional_cells(R, fun, g, x, dvals, auxd, cells))
            else
                parts = fill(_init(R, T), nchunks)     # the partition may give fewer chunks than `nchunks`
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
    acc::T
end

function functional_cells(R::Val, fun::KernelFunctional{F,US,T}, g::Group{NSV,NSU,PF,TT,AUX,SV,SU,D}, x, dvals, auxd,
                          cells) where {F,US,T,NSV,NSU,PF,TT,AUX,SV,SU,D}
    ndl = fun.ndl
    xl = zeros(ndl)
    sg = zeros(ndl)
    signed = fun.signed
    tables, locs, pf = g.tables, g.locs, g.pf
    acc = _init(R, T)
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
            v = pf.core(pf.ops, pf.coefs, FV, Aq, EMPTY_SLOTS, EMPTY_SLOTS)::T
            acc = _combine(R, acc, R isa Val{:sum} ? v * dV : v)
        end
    end
    acc
end

"Facets `lfacets` (local indices of the class) of a skeleton class: both cells gathered, the integrand at the facet points."
function functional_cells(R::Val, fun::KernelFunctional{F,US,T}, g::SkeletonGroup{NSV,NSU,PF,TT,AUX,SV,SU,D}, x, dvals, auxd,
                          lfacets) where {F,US,T,NSV,NSU,PF,TT,AUX,SV,SU,D}
    ndl = fun.ndl
    xl = zeros(2ndl)
    tables, locs, pf = g.tables, g.locs, g.pf
    skel, facets = g.skel, g.facets
    hu = hess_use(g)
    acc = _init(R, T)
    for lf in lfacets
        f = facets[lf]
        gather_cell!(xl, fun.fields, x, dvals, skel.cells[1, f])
        gather_cell!(xl, fun.fields, x, dvals, skel.cells[2, f], ndl)
        cgs = cell_geometries(g, lf)
        for q in 1:g.geo.np
            dS, iJs, Φs = side_geometry(g, cgs, q, lf, hu)
            FV = field_values_sides(tables, locs, g.use, xl, q, iJs, Φs)
            Aq = map(a -> @inbounds(a[q, lf]), auxd)
            v = pf.core(pf.ops, pf.coefs, FV, Aq, EMPTY_SLOTS, EMPTY_SLOTS)::T
            acc = _combine(R, acc, R isa Val{:sum} ? v * dS : v)
        end
    end
    acc
end
