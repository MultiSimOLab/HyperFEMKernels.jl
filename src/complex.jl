# Complex-valued FE spaces (`vector_type = Vector{ComplexF64}`, real shape functions).
#
# The assembly splits real and imaginary parts and reuses the real element kernels untouched: the unknown,
# the residual coefficients and the tangent are complex, the tables (shape functions, geometry) are real, and
# every kernel is linear in the coefficients, so the complex result is the real kernel applied to each part.
# The integrand is evaluated once per point with complex field values and real dual slots; the residual
# coefficients and the tangent are the partials of its real and imaginary parts (exact: the integrand is
# linear over ℝ in each slot, whatever it does with the unknown). This is Gridap's bilinear convention:
# nothing is conjugated, and `conj` on a test or trial function has no effect (the shape functions are real).
# The real path is not touched: complex groups have their own buffers (`SplitWork`), and the methods below
# are selected by that type. The linear-map shortcut and the factorised Jacobian (`linearmaps.jl`,
# `factorforms.jl`) are built with complex values (`LinearForm{…,ComplexF64}`, `FactorForm{…,ComplexF64}`) and
# applied here (`cplx_gradient`, `cplx_tangent`); their real methods (`apply_maps`, `point_tangent`) are not used.

"Value type of the free values of a space or of the fields of a multi-field space: `Float64` or `ComplexF64`."
function space_value_type(spaces)
    Ts = unique(eltype(get_vector_type(s)) for s in spaces)
    length(Ts) == 1 || error("HyperFEMKernels: the FE spaces of the fields have different value types ($(join(Ts, ", ")))")
    T = Ts[1]
    T === Float64 || T === ComplexF64 ||
        error("HyperFEMKernels: FE spaces with values of type $T are not supported (Float64 or ComplexF64)")
    T
end

"Value type of the unknowns of `op` (`Float64` or `ComplexF64`)."
value_type(op::KernelOperator) = eltype(get_vector_type(op.U))

is_complex_type(::Type{T}) where {T} = T !== Union{} && (T <: Complex || (T <: MultiValue && eltype(T) <: Complex))

"""
Value type of a node of the integrand, inferred from the types of its leaves, constants and data (`Any` when it
cannot be inferred). With real spaces the test and trial functions are real, so a complex root means that the
integrand itself is complex; complex data reduced to real values inside it (`abs2 ∘ c`, `real ∘ wh`) is not.
"""
node_type(n::Leaf) = n.T
node_type(n::Const) = typeof(n.value)
node_type(n::Aux) = eltype(eltype(n.array))
node_type(n::Op) = Base.promote_op(n.f, map(node_type, n.args)...)
node_type(::Node) = Any
has_complex_output(forms::Vector{Form}) = any(f -> any(t -> is_complex_type(node_type(t.expr)), f.terms), forms)

"""
Checks the value types of an operator before compiling it: the same type in every trial and test space; a complex
integrand needs complex spaces (complex data reduced to real values inside a real integrand is fine); with complex spaces, no matrix-free Jacobian and no H(div)
fields yet.
"""
function check_value_types(Us, Vs, rforms, jforms, jacobian::Symbol, signed::Bool)
    Tv = space_value_type(vcat(collect(Us), collect(Vs)))
    if Tv === Float64
        (has_complex_output(rforms) || has_complex_output(jforms)) &&
            error("HyperFEMKernels: the integrand of the weak form is complex: use FE spaces with complex values " *
                  "(`TestFESpace(...; vector_type = Vector{ComplexF64})`)")
    else
        jacobian === :matrixfree && throw(ArgumentError("HyperFEMKernels: the matrix-free Jacobian does not support " *
                                                        "complex-valued spaces yet: use `jacobian = :assembled`"))
        signed && error("HyperFEMKernels: H(div) fields (dof signs) with complex values are not supported yet")
    end
    Tv
end

"Refuses vectors and matrices of a value type that does not match the operator's (a complex `x` for a real operator, a real `x`, `b` or `A` for a complex one)."
@inline function check_assembly_types(op::KernelOperator, out, x)
    Tv = value_type(op)
    if Tv === Float64
        eltype(x) <: Complex && throw(ArgumentError("HyperFEMKernels: complex values for an operator on real FE spaces"))
    else
        eltype(x) <: Complex || throw(ArgumentError("HyperFEMKernels: the unknowns of an operator on complex FE spaces are " *
                                                    "complex: use `zero_initial_guess(op)` or a `Vector{ComplexF64}`"))
        eltype(out) <: Complex || throw(ArgumentError("HyperFEMKernels: the residual and the Jacobian of an operator on " *
                                                      "complex FE spaces are complex: allocate them with `allocate_residual`/`allocate_jacobian`"))
    end
    nothing
end

# ---------------------------------------------------------------------------------------------
# Real dual slots, complex output

struct CplxTestTag end
struct CplxTrialTag end
# the trial slots are the inner duals of the tangent; a user function that differentiates internally with
# ForwardDiff nests its own tags inside both (ForwardDiff's order: inner ≺ outer)
ForwardDiff.:≺(::Type{CplxTrialTag}, ::Type{CplxTestTag}) = true
ForwardDiff.:≺(::Type{CplxTestTag}, ::Type{CplxTrialTag}) = false
ForwardDiff.:≺(::Type{CplxTestTag}, ::Type{<:ForwardDiff.Tag}) = true
ForwardDiff.:≺(::Type{<:ForwardDiff.Tag}, ::Type{CplxTestTag}) = false
ForwardDiff.:≺(::Type{CplxTrialTag}, ::Type{<:ForwardDiff.Tag}) = true
ForwardDiff.:≺(::Type{<:ForwardDiff.Tag}, ::Type{CplxTrialTag}) = false

@inline _re(x::Complex) = real(x)
@inline _re(x::Real) = x
@inline _im(x::Complex) = imag(x)
@inline _im(x::Real) = zero(x)

"Unit dual numbers of the `N` slots with tag `TAG`."
@generated function slot_seeds(::Val{N}, ::Type{TAG}) where {N,TAG}
    DT = ForwardDiff.Dual{TAG,Float64,N}
    comps = [:($DT(0.0, ForwardDiff.Partials{$N,Float64}($(ntuple(j -> j == i ? 1.0 : 0.0, N))))) for i in 1:N]
    :(SVector{$N,$DT}(($(comps...),)))
end
"Test slots of the tangent: unit duals whose values are trial duals (zero)."
@generated function nested_slot_seeds(::Val{NV}, ::Val{NU}) where {NV,NU}
    In = ForwardDiff.Dual{CplxTrialTag,Float64,NU}
    DT = ForwardDiff.Dual{CplxTestTag,In,NV}
    comps = [:($DT(zero($In), ForwardDiff.Partials{$NV,$In}(($([j == i ? :(one($In)) : :(zero($In)) for j in 1:NV]...),))))
             for i in 1:NV]
    :(SVector{$NV,$DT}(($(comps...),)))
end

"Residual coefficients at a point: real and imaginary parts of ∂(integrand)/∂(test slot)."
@inline function slot_gradient(pf, FV, Aq, ::Val{N}) where {N}
    y = pf.core(pf.ops, pf.coefs, FV, Aq, slot_seeds(Val(N), CplxTestTag), EMPTY_SLOTS)
    (SVector{N,Float64}(ForwardDiff.partials(_re(y)).values), SVector{N,Float64}(ForwardDiff.partials(_im(y)).values))
end

"Tangent at a point: real and imaginary parts of ∂²(integrand)/∂(test slot)∂(trial slot), `T[test, trial]`."
@inline function slot_tangent(pf, FV, Aq, ::Val{NV}, ::Val{NU}) where {NV,NU}
    y = pf.core(pf.ops, pf.coefs, FV, Aq, nested_slot_seeds(Val(NV), Val(NU)), slot_seeds(Val(NU), CplxTrialTag))
    yr, yi = _re(y), _im(y)
    part(z, m) = ForwardDiff.partials(ForwardDiff.partials(z, (m - 1) % NV + 1), (m - 1) ÷ NV + 1)
    (SMatrix{NV,NU,Float64,NV * NU}(ntuple(m -> part(yr, m), Val(NV * NU))),
     SMatrix{NV,NU,Float64,NV * NU}(ntuple(m -> part(yi, m), Val(NV * NU))))
end

"""
Slot coefficients of a linear part on complex spaces (`slot_coeffs` with `ComplexF64`): one evaluation with the real
dual slots, the partials of the real and imaginary parts; vector (`:res`) or vec of the matrix (`:jac`).
"""
function _cslot_coeffs(lin, lops, S, ::Val{NV}, ::Val{NU}, ::Val{K}) where {NV,NU,K}
    if K === :res
        y = lin(lops, S, slot_seeds(Val(NV), CplxTestTag), EMPTY_SLOTS)
        yr, yi = _re(y), _im(y)
        return ComplexF64[complex(ForwardDiff.partials(yr, i), ForwardDiff.partials(yi, i)) for i in 1:NV]
    end
    y = lin(lops, S, nested_slot_seeds(Val(NV), Val(NU)), slot_seeds(Val(NU), CplxTrialTag))
    yr, yi = _re(y), _im(y)
    p(z, i, j) = ForwardDiff.partials(ForwardDiff.partials(z, i), j)
    ComplexF64[complex(p(yr, i, j), p(yi, i, j)) for j in 1:NU for i in 1:NV]
end

"Linear-map shortcut of a group (`LinearForm`): as on real spaces, or with complex values (reproducible check)."
linear_form(terms, pf, tables, aux, kind, ::Type{Float64}) = LinearForm(terms, pf, tables, aux, kind)
linear_form(terms, pf, tables, aux, kind, ::Type{ComplexF64}) =
    with_check_rng(() -> LinearForm(terms, pf, tables, aux, kind, ComplexF64))

"Residual coefficients at a point on complex spaces by parts, whatever the path (dual slots or linear maps)."
@inline cplx_gradient(::Nothing, pf, FV, Aq, v::Val{N}) where {N} = slot_gradient(pf, FV, Aq, v)
@inline function cplx_gradient(lf::LinearForm, pf, FV, Aq, ::Val{N}) where {N}
    R = lf.apply(lf.vals, lf.state(lf.ops, FV, Aq))::SVector{N,ComplexF64}
    (map(real, R), map(imag, R))
end
"Tangent at a point on complex spaces by parts, whatever the path (nested dual slots, linear maps or factorised)."
@inline cplx_tangent(::Nothing, pf, FV, Aq, v::Val{NV}, u::Val{NU}) where {NV,NU} = slot_tangent(pf, FV, Aq, v, u)
@inline function cplx_tangent(lf::LinearForm, pf, FV, Aq, ::Val{NV}, ::Val{NU}) where {NV,NU}
    T = SMatrix{NV,NU,ComplexF64,NV * NU}(lf.apply(lf.vals, lf.state(lf.ops, FV, Aq))::SVector{NV * NU,ComplexF64})
    (map(real, T), map(imag, T))
end
@inline function cplx_tangent(ff::FactorForm, pf, FV, Aq, ::Val{NV}, ::Val{NU}) where {NV,NU}
    T = ff.fun(ff.ops, ff.coefs, FV, Aq)::SMatrix{NV,NU,ComplexF64,NV * NU}
    (map(real, T), map(imag, T))
end

@inline cplx(a::Real, b::Real) = complex(a, b)
@inline cplx(a::V, b::V) where {V<:MultiValue} = Gridap.TensorValues.change_eltype(V, ComplexF64)(map(complex, a.data, b.data))
@inline cplx(::Nothing, ::Nothing) = nothing
"Complex field values at a point from those of the real and imaginary parts of the local values."
@inline cplx_values(FVr, FVi) = map((fr, fi) -> map(cplx, fr, fi), FVr, FVi)

# ---------------------------------------------------------------------------------------------
# Buffers and element functions

"""
Element buffers of a group on complex spaces (one set per task): local values and their parts, element vectors and
matrices by part; for the Jacobian by matrix products (node-contiguous fields) the weights, the test weights `Bb`
and the trial blocks `G2` with real and imaginary parts interleaved by rows, and the element matrix `K2` (transposed:
rows `2j-1`, `2j` are the real and imaginary parts of trial dof `j`, the memory of a complex `ndl × ndl` matrix);
for the residual by matrix products the coefficients `C2 = [Cr | Ci]` per field (np·LR × 2nc, with the views `Cr`,
`Ci` that the real `residual_coefs!` writes) and the transposed reference weights `Bt` (np·LR × nn, read only).
"""
struct SplitWork{W,WB,BB,GB,CB,CR,BT}
    xl::Vector{ComplexF64}
    xr::Vector{Float64}
    xi::Vector{Float64}
    rer::Vector{Float64}
    rei::Vector{Float64}
    rec::Vector{ComplexF64}
    Kr::Matrix{Float64}
    Ki::Matrix{Float64}
    Kc::Matrix{ComplexF64}
    dNb::W
    Wb::WB
    Bb::BB
    G2::GB
    K2::Matrix{Float64}
    qb::Int
    C2::CB
    Cr::CR
    Ci::CR
    Bt::BT
end
function SplitWork(tables, smv, smu, np::Int, ndl::Int, kind::Symbol, rb)
    contig = all(t -> t isa AbstractFieldTable{<:Any,<:Any,<:Any,<:Any,true}, tables)
    jp, rp = contig && kind === :jac, contig && kind === :res
    Wb, Bb, G2 = if jp
        W, B, G = mm_buffers(tables, smv, smu, np)
        (W, B, map(Gf -> map(Gk -> zeros(2size(Gk, 1), size(Gk, 2), size(Gk, 3), size(Gk, 4)), Gf), G))
    else
        (nothing, nothing, nothing)
    end
    C2, Cr, Ci, Bt = if rp
        C = map((t, sm) -> zeros(np * lvref(t, sm), 2t.nc), tables, smv)
        (C, map((c, t) -> view(c, :, 1:t.nc), C, tables), map((c, t) -> view(c, :, t.nc+1:2t.nc), C, tables), map(permutedims, rb))
    else
        (nothing, nothing, nothing, nothing)
    end
    SplitWork(zeros(ComplexF64, ndl), zeros(ndl), zeros(ndl), zeros(ndl), zeros(ndl), zeros(ComplexF64, ndl),
              zeros(ndl, ndl), zeros(ndl, ndl), zeros(ComplexF64, ndl, ndl), map(t -> zeros(t.nn, wcols(t)), tables),
              Wb, Bb, G2, zeros(jp ? 2ndl : 0, jp ? ndl : 0), point_block(np), C2, Cr, Ci, Bt)
end

group_work(tables, smv, smu, np::Int, ndl::Int, ::Type{Float64}, rb) = group_work(tables, smv, smu, np, ndl)
group_work(tables, smv, smu, np::Int, ndl::Int, ::Type{ComplexF64}, rb) =
    GroupWork(SplitWork(tables, smv, smu, np, ndl, :res, rb), SplitWork(tables, smv, smu, np, ndl, :jac, rb))

"Local values of `cell` (complex) and their real and imaginary parts."
@inline function gather_split!(buf::SplitWork, fields::Vector{FieldLayout}, x, dvals, cell::Integer)
    gather_cell!(buf.xl, fields, x, dvals, cell)
    split_parts!(buf)
end

"Element residual of `cell` by parts (`rer`, `rei`), with the real kernels."
function element_residual_split!(rer, rei, g::Group{NSV,NSU}, xr, xi, auxd, cell::Integer) where {NSV,NSU}
    fill!(rer, 0.0)
    fill!(rei, 0.0)
    tables, locs, pf = g.tables, g.locs, g.pf
    hu = hess_use(g)
    cg = cell_geometry(g.geo, cell)
    for q in 1:g.geo.np
        dV, iJt, Jt = point_geometry(g.geo, cg, q, cell)
        Φ = point_curvature(g.geo, cg, q, cell, hu)
        FV = cplx_values(field_values(tables, locs, g.use, xr, q, iJt, Jt, Φ), field_values(tables, locs, g.use, xi, q, iJt, Jt, Φ))
        Aq = map(a -> @inbounds(a[q, cell]), auxd)
        Rr, Ri = cplx_gradient(g.lin, pf, FV, Aq, Val(NSV))
        map((t, l, sm) -> contract_residual!(rer, t, l, sm, Rr, q, iJt, Jt, Φ, dV), tables, locs, g.smv)
        map((t, l, sm) -> contract_residual!(rei, t, l, sm, Ri, q, iJt, Jt, Φ, dV), tables, locs, g.smv)
    end
    nothing
end

"Element Jacobian of `cell` by parts (`Kr`, `Ki`, transposed: `K[trial, test]`), with the real kernels."
function element_jacobian_split!(Kr, Ki, g::Group{NSV,NSU}, xr, xi, auxd, cell::Integer, dNb) where {NSV,NSU}
    fill!(Kr, 0.0)
    fill!(Ki, 0.0)
    tables, locs, pf = g.tables, g.locs, g.pf
    hu = hess_use(g)
    cg = cell_geometry(g.geo, cell)
    for q in 1:g.geo.np
        dV, iJt, Jt = point_geometry(g.geo, cg, q, cell)
        Φ = point_curvature(g.geo, cg, q, cell, hu)
        map((t, W, sv, su) -> point_weights!(W, t, q, iJt, Jt, Φ, hess_weights(sv, su)), tables, dNb, g.smv, g.smu)
        FV = cplx_values(field_values(tables, locs, g.use, xr, q, iJt, Jt, Φ), field_values(tables, locs, g.use, xi, q, iJt, Jt, Φ))
        Aq = map(a -> @inbounds(a[q, cell]), auxd)
        Tr, Ti = cplx_tangent(g.lin, pf, FV, Aq, Val(NSV), Val(NSU))
        map((tf, lf, smf, bf) -> map((tg, lg, smg, bg) -> contract_jacobian!(Kr, tf, lf, smf, bf, tg, lg, smg, bg, Tr, dV),
                                     tables, locs, g.smu, dNb), tables, locs, g.smv, dNb)
        map((tf, lf, smf, bf) -> map((tg, lg, smg, bg) -> contract_jacobian!(Ki, tf, lf, smf, bf, tg, lg, smg, bg, Ti, dV),
                                     tables, locs, g.smu, dNb), tables, locs, g.smv, dNb)
    end
    nothing
end

"""
Residual of one field by products on complex spaces: for each node, the sums over the points of the transposed
reference weights times the real and the imaginary coefficients, accumulated together (unit stride over the
points), added to the complex element vector.
"""
@inline function residual_products_ilt!(rec, t::AbstractFieldTable{D,T,NN,NC,true}, loc::Int, sp::SlotSpec{NC,LV}, Bt, C2,
                                        np::Int) where {D,T,NN,NC,LV}
    LV == 0 && return rec
    R = np * lvref(t, sp)
    @inbounds for c in 1:NC
        o = loc + t.ldof[1, c] - 1
        for n in 1:NN
            ar = 0.0
            ai = 0.0
            @simd for r in 1:R
                b = Bt[r, n]
                ar = muladd(b, C2[r, c], ar)
                ai = muladd(b, C2[r, NC+c], ai)
            end
            rec[o+n] += complex(ar, ai)
        end
    end
    rec
end
"`residual_products_ilt!` of every field; generated (no closures over the tuples, which would allocate)."
@inline @generated function residual_products_ilt_all!(rec, tables::NTuple{NF,Any}, locs, smv, Bt, C2, np) where {NF}
    calls = [:(residual_products_ilt!(rec, tables[$f], locs[$f], smv[$f], Bt[$f], C2[$f], np)) for f in 1:NF]
    quote
        $(calls...)
        rec
    end
end
"""
Element residual of `cell` on complex spaces by matrix products (node-contiguous fields): the point loop stores the
real and imaginary coefficients with the real `residual_coefs!`, then `residual_products_ilt!` per field.
"""
function element_residual_ilt!(rec, g::Group{NSV,NSU}, xr, xi, auxd, cell::Integer, Cr, Ci, C2, Bt) where {NSV,NSU}
    fill!(rec, 0.0)
    tables, locs, pf = g.tables, g.locs, g.pf
    np = g.geo.np
    hu = hess_use(g)
    cg = cell_geometry(g.geo, cell)
    for q in 1:np
        dV, iJt, Jt = point_geometry(g.geo, cg, q, cell)
        Φ = point_curvature(g.geo, cg, q, cell, hu)
        FV = cplx_values(field_values(tables, locs, g.use, xr, q, iJt, Jt, Φ), field_values(tables, locs, g.use, xi, q, iJt, Jt, Φ))
        Aq = map(a -> @inbounds(a[q, cell]), auxd)
        Rr, Ri = cplx_gradient(g.lin, pf, FV, Aq, Val(NSV))
        map((t, sm, C) -> residual_coefs!(C, t, sm, Rr, q, iJt, Jt, Φ, dV), tables, g.smv, Cr)
        map((t, sm, C) -> residual_coefs!(C, t, sm, Ri, q, iJt, Jt, Φ, dV), tables, g.smv, Ci)
    end
    residual_products_ilt_all!(rec, tables, locs, g.smv, Bt, C2, np)
    rec
end

"Complex element residual of `cell` into `buf.rec`: by matrix products when the buffers exist, else point by point."
@inline function element_residual_cplx!(buf::SplitWork, g::Group, auxd, cell::Integer)
    if MATRIX_PRODUCTS[] && buf.C2 !== nothing
        return element_residual_ilt!(buf.rec, g, buf.xr, buf.xi, auxd, cell, buf.Cr, buf.Ci, buf.C2, buf.Bt)
    end
    element_residual_split!(buf.rer, buf.rei, g, buf.xr, buf.xi, auxd, cell)
    join_parts!(buf.rec, buf.rer, buf.rei)
end

@inline function join_parts!(c::AbstractArray{ComplexF64}, r::AbstractArray{Float64}, i::AbstractArray{Float64})
    @inbounds @simd for k in eachindex(c)
        c[k] = complex(r[k], i[k])
    end
    c
end

"""
`G2[2m-1, r, k, c]`, `G2[2m, r, k, c]`: real and imaginary parts of the trial block of point `q` (`store_trial_block!`
with the two parts of the tangent). The product of the complex block by the real test weights is then the real
product with twice the rows.
"""
@inline function store_trial_block_il!(G2, spf::SlotSpec{NCf,LVf}, spg::SlotSpec{NCg,LVg}, Wg, Tr, Ti, q::Int, dV,
                                       NNg::Int) where {NCf,LVf,NCg,LVg}
    (LVf == 0 || LVg == 0) && return G2
    colsg = ntuple(ll -> wcol(spg, ll), Val(LVg))
    @inbounds for c in 1:NCf, k in 1:NCg, jj in 1:LVf
        zr = ntuple(ll -> dV * Tr[spf.sm[c, jj], spg.sm[k, ll]], Val(LVg))
        zi = ntuple(ll -> dV * Ti[spf.sm[c, jj], spg.sm[k, ll]], Val(LVg))
        r = (q - 1) * LVf + jj
        @simd for m in 1:NNg
            ar = 0.0
            ai = 0.0
            for ll in 1:LVg
                w = Wg[m, colsg[ll]]
                ar += zr[ll] * w
                ai += zi[ll] * w
            end
            G2[2m-1, r, k, c] = ar
            G2[2m, r, k, c] = ai
        end
    end
    G2
end

"Products of one block (f, g) into `K2` (rows of trial dof `j`: `2j-1`, `2j`), with the real `gemm_add!`."
@inline function block_products_il!(K2, tf::AbstractFieldTable{D,Tf,NNf,NCf,true}, locf::Int, spf::SlotSpec{NCf,LVf}, B,
                                    tg::AbstractFieldTable{D,Tg,NNg,NCg,true}, locg::Int, spg::SlotSpec{NCg,LVg}, G2,
                                    np::Int) where {D,Tf,NNf,NCf,LVf,Tg,NNg,NCg,LVg}
    (LVf == 0 || LVg == 0) && return K2
    R = np * LVf
    for c in 1:NCf, k in 1:NCg
        gemm_add!(K2, 2 * (locg + tg.ldof[1, k] - 1), locf + tf.ldof[1, c] - 1, G2, k, c, B, 2NNg, NNf, R)
    end
    K2
end

"""
Element Jacobian of `cell` on complex spaces as matrix products (node-contiguous fields): one real product per block
with the real and imaginary parts interleaved (`K2`, see `SplitWork`); the points in blocks of `qb` as in
`element_jacobian_mm!`.
"""
function element_jacobian_il!(K2, g::Group{NSV,NSU}, xr, xi, auxd, cell::Integer, Wb, Bb, G2, qb::Int) where {NSV,NSU}
    fill!(K2, 0.0)
    tables, locs, pf = g.tables, g.locs, g.pf
    np = g.geo.np
    hu = hess_use(g)
    cg = cell_geometry(g.geo, cell)
    for q0 in 1:qb:np
        nq = min(qb, np - q0 + 1)
        for ql in 1:nq
            q = q0 + ql - 1
            dV, iJt, Jt = point_geometry(g.geo, cg, q, cell)
            Φ = point_curvature(g.geo, cg, q, cell, hu)
            map((t, W, sv, su) -> point_weights!(W, t, q, iJt, Jt, Φ, hess_weights(sv, su)), tables, Wb, g.smv, g.smu)
            FV = cplx_values(field_values(tables, locs, g.use, xr, q, iJt, Jt, Φ), field_values(tables, locs, g.use, xi, q, iJt, Jt, Φ))
            Aq = map(a -> @inbounds(a[q, cell]), auxd)
            Tr, Ti = cplx_tangent(g.lin, pf, FV, Aq, Val(NSV), Val(NSU))
            map((t, sm, W, B) -> store_test_weights!(B, sm, W, ql, t.nn), tables, g.smv, Wb, Bb)
            map((smf, Gf) -> map((tg, smg, Wg, G) -> store_trial_block_il!(G, smf, smg, Wg, Tr, Ti, ql, dV, tg.nn),
                                 tables, g.smu, Wb, Gf), g.smv, G2)
        end
        map((tf, lf, smf, B, Gf) -> map((tg, lg, smg, G) -> block_products_il!(K2, tf, lf, smf, B, tg, lg, smg, G, nq),
                                        tables, locs, g.smu, Gf), tables, locs, g.smv, Bb, G2)
    end
    K2
end

"Add an interleaved element Jacobian (`K2`) to the nonzeros of the global matrix."
@inline function scatter_jacobian_il!(nzv, nzpos::Matrix{Int32}, K2, ndl::Int, cell::Integer)
    @inbounds for jj in 1:ndl, ii in 1:ndl
        p = nzpos[ii+(jj-1)*ndl, cell]
        p > 0 && (nzv[p] += complex(K2[2jj-1, ii], K2[2jj, ii]))
    end
    nzv
end

"Complex element Jacobian of `cell` into the buffers: `K2` by matrix products (returns `true`) or `Kr`, `Ki` point by point."
@inline function element_jacobian_cplx!(buf::SplitWork, g::Group, auxd, cell::Integer)
    if MATRIX_PRODUCTS[] && buf.Wb !== nothing
        element_jacobian_il!(buf.K2, g, buf.xr, buf.xi, auxd, cell, buf.Wb, buf.Bb, buf.G2, buf.qb)
        return true
    end
    element_jacobian_split!(buf.Kr, buf.Ki, g, buf.xr, buf.xi, auxd, cell, buf.dNb)
    false
end

"Cells of a group on complex spaces (the method of `cells!` selected by the buffers)."
function cells!(::Val{K}, b, A, op::KernelOperator, g::Group, x, dvals, auxd, cells, buf::SplitWork) where {K}
    reg = group_region(op, g)
    fields = reg.fields
    if K === :res
        for cell in cells
            sc = g.cellmap[cell]
            gather_split!(buf, fields, x, dvals, sc)
            scatter_residual!(b, fields, element_residual_cplx!(buf, g, auxd, cell), sc)
        end
    else
        K === :jac || error("HyperFEMKernels: block-diagonal assembly of complex-valued spaces is not supported yet")
        nzpos, ndl = op.pattern.nzpos[g.region], reg.ndl
        for cell in cells
            sc = g.cellmap[cell]
            gather_split!(buf, fields, x, dvals, sc)
            if element_jacobian_cplx!(buf, g, auxd, cell)
                lift_cell!(b, InterleavedEntries(buf.K2), fields, dvals, sc, g.region)   # b: `nothing` or a `DirichletLift`
                scatter_jacobian_il!(A, nzpos, buf.K2, ndl, sc)
            else
                Kc = join_parts!(buf.Kc, buf.Kr, buf.Ki)
                lift_cell!(b, Kc, fields, dvals, sc, g.region)
                scatter_jacobian!(A, nzpos, Kc, ndl, sc)
            end
        end
    end
    nothing
end

const SplitGroup = Group{<:Any,<:Any,<:Any,<:Any,<:Any,<:Any,<:Any,<:Any,<:Any,<:Any,<:Any,<:Any,<:Any,<:GroupWork{<:SplitWork,<:SplitWork}}

"""
Uniform Jacobian group on complex spaces: the element matrix of each class by parts, stored in `g.Ke` (real parts in
the first columns, imaginary parts in the next ones), and the complex sum at the positions of every cell; with a
Dirichlet lift, the complex class matrix applied to the Dirichlet values of the cells that have them (`lift_uniform!`).
"""
function uniform_jacobian!(nzv, op::KernelOperator, g::SplitGroup, x, dvals, lift=nothing)
    auxd = aux_data(op, g)
    buf = task_buffers(g, Val(:jac), op, 1)
    reg = group_region(op, g)
    ndl, Ke, nc = reg.ndl, g.Ke, length(g.reps)
    for (k, r) in enumerate(g.reps)
        gather_split!(buf, reg.fields, x, dvals, g.cellmap[r])
        if element_jacobian_cplx!(buf, g, auxd, r)
            K2 = buf.K2
            @inbounds for jj in 1:ndl, ii in 1:ndl
                Ke[ii+(jj-1)*ndl, k] = K2[2jj-1, ii]
                Ke[ii+(jj-1)*ndl, nc+k] = K2[2jj, ii]
            end
        else
            @inbounds for jj in 1:ndl, ii in 1:ndl
                Ke[ii+(jj-1)*ndl, k] = buf.Kr[jj, ii]
                Ke[ii+(jj-1)*ndl, nc+k] = buf.Ki[jj, ii]
            end
        end
    end
    nzpos, n2 = op.pattern.nzpos[g.region], ndl^2
    class, cells, cellmap = g.class, g.ucells, g.cellmap
    @inbounds for i in eachindex(cells)
        k, sc = class[i], cellmap[cells[i]]
        for e in 1:n2
            p = nzpos[e, sc]
            p > 0 && (nzv[p] += complex(Ke[e, k], Ke[e, nc+k]))
        end
    end
    lift_uniform!(lift, op, g, dvals)
    nothing
end

"Bytes allocated by one element residual or Jacobian of a group on complex spaces (`allocations`)."
function _element_allocations(kind::Symbol, op::KernelOperator, g::SplitGroup, x, dvals)
    auxd = materialize_aux(g, 1)
    reg = group_region(op, g)
    buf = SplitWork(g.tables, g.smv, g.smu, g.geo.np, reg.ndl, kind === :residual ? :res : :jac, g.rb)
    c1 = Int(first(first(g.colors)))
    gather_split!(buf, reg.fields, x, dvals, g.cellmap[c1])
    if kind === :residual
        element_residual_cplx!(buf, g, auxd, c1)
        return @allocated element_residual_cplx!(buf, g, auxd, c1)
    end
    element_jacobian_cplx!(buf, g, auxd, c1)
    @allocated element_jacobian_cplx!(buf, g, auxd, c1)
end

# ---------------------------------------------------------------------------------------------
# Skeleton and interface integrals on complex spaces: point by point, by parts, with the real facet kernels

"Point-by-point buffers of a facet vector of `n2` dofs (no matrix products on skeletons); the element matrices only for
the Jacobian (`kind = :jac`)."
function SplitWork(tables, n2::Int, kind::Symbol)
    m = kind === :jac ? n2 : 0
    SplitWork(zeros(ComplexF64, n2), zeros(n2), zeros(n2), zeros(n2), zeros(n2), zeros(ComplexF64, n2), zeros(m, m), zeros(m, m),
              zeros(ComplexF64, m, m), map(t -> zeros(t.nn, wcols(t)), tables), nothing, nothing, nothing, zeros(0, 0), 0,
              nothing, nothing, nothing, nothing)
end
skeleton_work(tables, n2::Int, ::Type{ComplexF64}) = GroupWork(SplitWork(tables, n2, :res), SplitWork(tables, n2, :jac))

"Real and imaginary parts of the local values `buf.xl`."
@inline split_parts!(buf::SplitWork) = (split_values!(buf.xr, buf.xi, buf.xl); buf)

"Facet residual of facet `lf` of a class by parts, with the real kernels."
function element_residual_split!(rer, rei, g::SkeletonGroup{NSV,NSU}, xr, xi, auxd, lf::Integer) where {NSV,NSU}
    fill!(rer, 0.0)
    fill!(rei, 0.0)
    tables, locs, pf = g.tables, g.locs, g.pf
    hu = hess_use(g)
    cgs = cell_geometries(g, lf)
    for q in 1:g.geo.np
        dS, iJs, Φs = side_geometry(g, cgs, q, lf, hu)
        FV = cplx_values(field_values_sides(tables, locs, g.use, xr, q, iJs, Φs), field_values_sides(tables, locs, g.use, xi, q, iJs, Φs))
        Aq = map(a -> @inbounds(a[q, lf]), auxd)
        Rr, Ri = cplx_gradient(g.lin, pf, FV, Aq, Val(NSV))
        map((t, l, sm, iJ, Φ) -> contract_residual!(rer, t, l, sm, Rr, q, iJ, nothing, Φ, dS), tables, locs, g.smv, iJs, Φs)
        map((t, l, sm, iJ, Φ) -> contract_residual!(rei, t, l, sm, Ri, q, iJ, nothing, Φ, dS), tables, locs, g.smv, iJs, Φs)
    end
    nothing
end

"Facet Jacobian of facet `lf` of a class by parts (transposed), with the real kernels."
function element_jacobian_split!(Kr, Ki, g::SkeletonGroup{NSV,NSU}, xr, xi, auxd, lf::Integer, Wb) where {NSV,NSU}
    fill!(Kr, 0.0)
    fill!(Ki, 0.0)
    tables, locs, pf = g.tables, g.locs, g.pf
    hu = hess_use(g)
    cgs = cell_geometries(g, lf)
    for q in 1:g.geo.np
        dS, iJs, Φs = side_geometry(g, cgs, q, lf, hu)
        map((t, W, iJ, Φ, sv, su) -> point_weights!(W, t, q, iJ, nothing, Φ, hess_weights(sv, su)), tables, Wb, iJs, Φs, g.smv, g.smu)
        FV = cplx_values(field_values_sides(tables, locs, g.use, xr, q, iJs, Φs), field_values_sides(tables, locs, g.use, xi, q, iJs, Φs))
        Aq = map(a -> @inbounds(a[q, lf]), auxd)
        Tr, Ti = cplx_tangent(g.lin, pf, FV, Aq, Val(NSV), Val(NSU))
        map((tf, lf_, smf, bf) -> map((tg, lg, smg, bg) -> contract_jacobian!(Kr, tf, lf_, smf, bf, tg, lg, smg, bg, Tr, dS),
                                      tables, locs, g.smu, Wb), tables, locs, g.smv, Wb)
        map((tf, lf_, smf, bf) -> map((tg, lg, smg, bg) -> contract_jacobian!(Ki, tf, lf_, smf, bf, tg, lg, smg, bg, Ti, dS),
                                      tables, locs, g.smu, Wb), tables, locs, g.smv, Wb)
    end
    nothing
end

"Facets of a class on complex spaces (the method of `cells!` selected by the buffers)."
function cells!(::Val{K}, b, A, op::KernelOperator, g::SkeletonGroup, x, dvals, auxd, lfacets, buf::SplitWork) where {K}
    skel, facets = g.skel, g.facets
    rp, rm = op.regions[skel.pair[1]], op.regions[skel.pair[2]]
    fp, fm = rp.fields, rm.fields
    ndl = rp.ndl
    n2 = ndl + rm.ndl
    K === :res || K === :jac || error("HyperFEMKernels: block-diagonal assembly of complex-valued spaces is not supported yet")
    K === :jac && size(skel.nzpos, 2) != (isempty(skel.slot) ? size(skel.cells, 2) : count(!iszero, skel.slot)) &&
        error("HyperFEMKernels: the facet positions of the skeleton were not computed")
    for lf in lfacets
        f = facets[lf]
        cp, cm = skel.cells[1, f], skel.cells[2, f]
        gather_cell!(buf.xl, fp, x, dvals, cp)
        gather_cell!(buf.xl, fm, x, dvals, cm, ndl)
        split_parts!(buf)
        if K === :res
            element_residual_split!(buf.rer, buf.rei, g, buf.xr, buf.xi, auxd, lf)
            join_parts!(buf.rec, buf.rer, buf.rei)
            scatter_residual!(b, fp, buf.rec, cp)
            scatter_residual!(b, fm, buf.rec, cm, ndl)
        else
            element_jacobian_split!(buf.Kr, buf.Ki, g, buf.xr, buf.xi, auxd, lf, buf.dNb)
            Kc = join_parts!(buf.Kc, buf.Kr, buf.Ki)
            lift_facet!(b, Kc, fp, fm, dvals, cp, cm, ndl, skel.pair)   # b: `nothing` or a `DirichletLift`
            scatter_jacobian!(A, skel.nzpos, Kc, n2, nzcol(skel, f))
        end
    end
    nothing
end

const SplitSkeletonGroup = SkeletonGroup{<:Any,<:Any,<:Any,<:Any,<:Any,<:Any,<:Any,<:Any,<:Any,<:Any,<:Any,<:Any,<:GroupWork{<:SplitWork,<:SplitWork}}

"Bytes allocated by one facet residual or Jacobian of a skeleton class on complex spaces (`allocations`)."
function _element_allocations(kind::Symbol, op::KernelOperator, g::SplitSkeletonGroup, x, dvals)
    auxd = materialize_aux(g, 1)
    rp, rm = op.regions[g.skel.pair[1]], op.regions[g.skel.pair[2]]
    buf = SplitWork(g.tables, rp.ndl + rm.ndl, :jac)
    f = g.facets[1]
    gather_cell!(buf.xl, rp.fields, x, dvals, g.skel.cells[1, f])
    gather_cell!(buf.xl, rm.fields, x, dvals, g.skel.cells[2, f], rp.ndl)
    split_parts!(buf)
    if kind === :residual
        element_residual_split!(buf.rer, buf.rei, g, buf.xr, buf.xi, auxd, 1)
        return @allocated element_residual_split!(buf.rer, buf.rei, g, buf.xr, buf.xi, auxd, 1)
    end
    element_jacobian_split!(buf.Kr, buf.Ki, g, buf.xr, buf.xi, auxd, 1, buf.dNb)
    @allocated element_jacobian_split!(buf.Kr, buf.Ki, g, buf.xr, buf.xi, auxd, 1, buf.dNb)
end

# ---------------------------------------------------------------------------------------------
# Functionals on complex spaces (`KernelFunctional`): no slots, the integrand evaluated with complex field values

"Value type of a node of a functional on complex spaces: the unknown is complex (`Leaf.T` is that of the real shape functions)."
functional_node_type(n::Leaf) = complex_leaf_type(n.T)
functional_node_type(n::Op) = Base.promote_op(n.f, map(functional_node_type, n.args)...)
functional_node_type(n::Node) = node_type(n)
complex_leaf_type(::Type{T}) where {T<:Real} = Complex{T}
complex_leaf_type(::Type{V}) where {V<:MultiValue} = Gridap.TensorValues.change_eltype(V, ComplexF64)
complex_leaf_type(::Type{T}) where {T} = T

"Cells of a group of a functional on complex spaces: values by parts with the real tables, the integrand in complex."
function functional_cells(R::Val, fun::KernelFunctional{F,US,T}, g::Group, x::AbstractVector{<:Complex}, dvals, auxd,
                          cells) where {F,US,T}
    reg = group_region(fun, g)
    fields, ndl = reg.fields, reg.ndl
    xl, xr, xi = zeros(ComplexF64, ndl), zeros(ndl), zeros(ndl)
    tables, locs, pf = g.tables, g.locs, g.pf
    hu = hess_use(g)
    acc = _init(R, T)
    for cell in cells
        gather_cell!(xl, fields, x, dvals, g.cellmap[cell])
        split_values!(xr, xi, xl)
        cg = cell_geometry(g.geo, cell)
        for q in 1:g.geo.np
            dV, iJt, Jt = point_geometry(g.geo, cg, q, cell)
            Φ = point_curvature(g.geo, cg, q, cell, hu)
            FV = cplx_values(field_values(tables, locs, g.use, xr, q, iJt, Jt, Φ), field_values(tables, locs, g.use, xi, q, iJt, Jt, Φ))
            Aq = map(a -> @inbounds(a[q, cell]), auxd)
            v = convert(T, pf.core(pf.ops, pf.coefs, FV, Aq, EMPTY_SLOTS, EMPTY_SLOTS))   # a real term of a complex functional
            acc = _combine(R, acc, R isa Val{:sum} ? v * dV : v)
        end
    end
    acc
end

"Facets of a skeleton class of a functional on complex spaces."
function functional_cells(R::Val, fun::KernelFunctional{F,US,T}, g::SkeletonGroup, x::AbstractVector{<:Complex}, dvals, auxd,
                          lfacets) where {F,US,T}
    skel, facets = g.skel, g.facets
    rp, rm = fun.regions[skel.pair[1]], fun.regions[skel.pair[2]]
    ndl, n2 = rp.ndl, rp.ndl + rm.ndl
    xl, xr, xi = zeros(ComplexF64, n2), zeros(n2), zeros(n2)
    tables, locs, pf = g.tables, g.locs, g.pf
    hu = hess_use(g)
    acc = _init(R, T)
    for lf in lfacets
        f = facets[lf]
        gather_cell!(xl, rp.fields, x, dvals, skel.cells[1, f])
        gather_cell!(xl, rm.fields, x, dvals, skel.cells[2, f], ndl)
        split_values!(xr, xi, xl)
        cgs = cell_geometries(g, lf)
        for q in 1:g.geo.np
            dS, iJs, Φs = side_geometry(g, cgs, q, lf, hu)
            FV = cplx_values(field_values_sides(tables, locs, g.use, xr, q, iJs, Φs), field_values_sides(tables, locs, g.use, xi, q, iJs, Φs))
            Aq = map(a -> @inbounds(a[q, lf]), auxd)
            v = convert(T, pf.core(pf.ops, pf.coefs, FV, Aq, EMPTY_SLOTS, EMPTY_SLOTS))   # a real term of a complex functional
            acc = _combine(R, acc, R isa Val{:sum} ? v * dS : v)
        end
    end
    acc
end

@inline function split_values!(xr, xi, xl)
    @inbounds @simd for i in eachindex(xl)
        xr[i] = real(xl[i])
        xi[i] = imag(xl[i])
    end
    nothing
end
