# Linear-map shortcut: residual coefficients and tangents without dual numbers.
#
# Each term of a residual is linear in the test slots, and each term of a Jacobian is bilinear in
# (test, trial) slots. The part of a term that touches the slots depends on the state through its
# "state inputs": the maximal subexpressions that do not contain test/trial functions (e.g.
# ∂Ψ∂FF(F, E) in ∇(v)' ⊙ (∂Ψ∂FF ∘ (...) ⊙ ∇(du)'), or u, uh⁻ and υh in (2/Δt²(u - uh⁻) - 2/Δt υh)⋅v).
# Numbers of the integrand are parameters, not inputs (see `emit!(::CodegenState, ::Const)`). When the
# slot coefficients are a linear
# function of the concatenated components of the inputs (the common case: the weak form is linear
# in stresses, tangents and states),
#
#     coeff[i] = Σ_term C_term Σ_(g,k) M_term[i, (g,k)] · s_g[k]
#
# M is computed when the operator is built (with dual numbers on unit inputs) and checked on random
# inputs; at run time only the inputs are evaluated (plain numbers) and M is applied. Terms that
# are not linear in their inputs make the whole group fall back to the dual-number path.
#
# M depends on the parameters, so its values are data of the LinearForm, and the generated `apply`
# depends only on the positions of the nonzeros. Positions and the linearity check also use random
# parameter values: neither the code nor the choice of path depend on the values (a parameter that is
# zero, e.g. a load factor at the first step, does not remove entries or hide a nonlinear term), so
# `update` with other parameter values reuses the compiled functions.

dependent(n::Leaf) = n.role !== :unknown
dependent(n::Aux) = false
dependent(n::Const) = false
dependent(n::Op) = any(dependent, n.args)

"Maximal non-dependent subexpressions of `n` (constants excluded)."
function state_inputs!(acc::Vector{Node}, n::Node)
    n isa Op || return acc
    for a in n.args
        if dependent(a)
            state_inputs!(acc, a)
        elseif !(a isa Const) && !any(b -> b === a, acc)
            push!(acc, a)
        end
    end
    acc
end

"Sparse linear map: target slot index (linear in R or T), global input index, component, value (`Float64`, or `ComplexF64` on complex spaces)."
const SparseMapT{T} = Vector{Tuple{Int32,Int32,Int32,T}}
const SparseMap = SparseMapT{Float64}
debug_linear() = env_flag("HFK_DEBUG_LINEAR", false)    # read at run time (when an operator is built)
_nolin(why, kind=nothing) = (debug_linear() && println("HyperFEMKernels: linear-map shortcut not used",
                                                        kind === nothing ? "" : kind === :res ? " (residual)" : " (Jacobian)", ": ", why); nothing)

"One additive term of a linear form: its generated slot function with the data to re-evaluate its map."
struct LinearTerm
    lin::Any                   # (ops, S, sv, su) -> slot-dependent value of the term
    lops::Tuple                # its operations (parameters at `consts`)
    consts::Vector{Int}
    types::Vector{DataType}    # types of its state inputs
    gidx::Vector{Int}          # global index of each state input
end

struct LinearForm{F,O,C,ST,AP,VT,T}
    state::F            # (ops, FV, A) -> tuple of all state inputs of the group
    ops::O
    coefs::C            # one coefficient per term
    maps::Vector{SparseMapT{T}}   # T: Float64, or ComplexF64 on complex spaces (`complex.jl`)
    apply::AP           # (V, S) -> SVector{N,T} of slot coefficients (generated from the positions of `maps`)
    vals::VT            # term coefficient × value of each entry of `maps`, in order (NTuple{N,T})
    expr::Expr
    terms::Vector{LinearTerm}   # per term, for `LinearForm(terms, pf, tables, aux, old)` (values of the maps with new parameters)
    kind::Symbol                # :res or :jac
end
# the value type from the maps (the form of the constructor before `T` was a parameter)
LinearForm{F,O,C,ST,AP,VT}(state, ops, coefs, maps::Vector{SparseMapT{T}}, apply, vals, expr, terms, kind) where {F,O,C,ST,AP,VT,T} =
    LinearForm{F,O,C,ST,AP,VT,T}(state, ops, coefs, maps, apply, vals, expr, terms, kind)

comp(x::Real, k) = x
comp(x::MultiValue, k) = x.data[k]
ncomp(::Type{<:Real}) = 1
# components of a state input in storage order (`x.data`): the independent ones, so a symmetric tensor
# (`SymTensorValue{D}`, D(D+1)/2 entries) is not taken as D² (that made the residual fall back to Gridap)
ncomp(::Type{T}) where {T<:MultiValue} = Gridap.TensorValues.num_indep_components(T)
unit_value(::Type{<:Real}, k) = 1.0
unit_value(::Type{T}, k) where {T<:MultiValue} = T(ntuple(i -> i == k ? 1.0 : 0.0, Val(ncomp(T))))
rand_value(::Type{<:Real}) = rand()
rand_value(::Type{T}) where {T<:MultiValue} = T(ntuple(_ -> rand(), ncomp(T)))
# complex inputs (complex spaces): random real and imaginary parts, so a map that is linear over the reals only
# (`conj`, `real`, `imag` of an input times a slot) fails the linearity check
comp(x::Complex, k) = x
ncomp(::Type{<:Complex}) = 1
unit_value(::Type{T}, k) where {T<:Complex} = one(T)
rand_value(::Type{T}) where {T<:Complex{<:AbstractFloat}} = T(rand(), rand())
rand_value(::Type{T}) where {S,T<:MultiValue{S,<:Complex{<:AbstractFloat}}} = T(ntuple(_ -> complex(rand(), rand()), ncomp(T)))
# random values with both signs (the linearity check): a branch on the sign of an input is taken both ways
rand_signed(::Type{<:Real}) = 2rand() - 1
rand_signed(::Type{T}) where {T<:MultiValue} = T(ntuple(_ -> 2rand() - 1, ncomp(T)))
rand_signed(::Type{T}) where {T<:Complex{<:AbstractFloat}} = T(2rand() - 1, 2rand() - 1)
rand_signed(::Type{T}) where {S,T<:MultiValue{S,<:Complex{<:AbstractFloat}}} = T(ntuple(_ -> complex(2rand() - 1, 2rand() - 1), ncomp(T)))

"Types of `FV[f]` (value, gradient and, for nodal fields, Hessian) of a field."
field_types(::FieldTable{D,Float64}) where {D} = (Float64, VectorValue{D,Float64}, TensorValue{D,D,Float64,D * D})
field_types(::FieldTable{D,T}) where {D,T<:MultiValue} = (T, grad_type(T, Val(D)), hess_type(T, Val(D)))   # vector or tensor
field_types(::PiolaTable{D}) where {D} = (VectorValue{D,Float64}, TensorValue{D,D,Float64,D * D})
"Types of the field values of sample states: those of `field_types`, complex on complex spaces."
sample_types(t, ::Type{Float64}) = field_types(t)
sample_types(t, ::Type{ComplexF64}) = map(ctype, field_types(t))
ctype(::Type{T}) where {T<:Real} = Complex{T}
ctype(::Type{T}) where {T<:MultiValue} = Gridap.TensorValues.change_eltype(T, ComplexF64)

# Split a slot-dependent expression into additive parts: [(expr, sign), ...].
function split_sum(n::Node, sgn::Float64=1.0)
    if n isa Op && all(dependent, n.args)
        n.f === (+) && return reduce(vcat, [split_sum(a, sgn) for a in n.args])
        n.f === (-) && length(n.args) == 1 && return split_sum(n.args[1], -sgn)
        n.f === (-) && length(n.args) == 2 && return vcat(split_sum(n.args[1], sgn), split_sum(n.args[2], -sgn))
    end
    [(n, sgn)]
end

"Additive terms of a group, their state inputs (shared when identical) and the expression and operations of the state function."
function linear_parts(terms0::Vector{Term}, pf::PointForm)
    terms = Term[]
    for t in terms0, (e, sg) in split_sum(t.expr)
        push!(terms, Term(t.coef * sg, e, t.weights, t.jacobians))
    end
    inputs = Node[]
    term_inputs = [Int[] for _ in terms]
    for (i, t) in enumerate(terms)
        for n in state_inputs!(Node[], t.expr)
            k = findfirst(m -> m === n, inputs)
            k === nothing && (push!(inputs, n); k = length(inputs))
            push!(term_inputs[i], k)
        end
    end
    st = CodegenState(pf.test, pf.trial, pf.aux, pf.nf)
    vals = Any[emit_node!(st, n) for n in inputs]
    ex = :((ops, FV, A) -> begin
        $(st.body...)
        return ($(vals...),)
    end)
    (terms, inputs, term_inputs, ex, Tuple(st.ops))
end

"The slot function of one term (expression and operations), with its state inputs substituted by `S[j]`."
function term_parts(t::Term, gidx::Vector{Int}, inputs::Vector{Node}, pf::PointForm)
    lst = CodegenState(pf.test, pf.trial, pf.aux, pf.nf)
    for (j, g) in enumerate(gidx)
        lst.subst[inputs[g]] = :(S[$j])
    end
    r = emit_node!(lst, t.expr)
    lex = :((ops, S, sv, su) -> begin
        $(lst.body...)
        return $r
    end)
    (lex, Tuple(lst.ops), lst.consts)
end

"""
    LinearForm(terms, pf, tables, aux, kind[, T]) -> LinearForm or nothing

Build the linear-map shortcut for a group, or `nothing` if some term does not qualify.
`kind` is `:res` (linear in test slots) or `:jac` (bilinear in test and trial slots). `T` is the value type of the
spaces: `Float64`, or `ComplexF64` (complex map values and inputs, linearity checked with complex random inputs).
"""
function LinearForm(terms0::Vector{Term}, pf::PointForm, tables, aux::Tuple, kind::Symbol, ::Type{T}=Float64) where {T}
    terms, inputs, term_inputs, ex, ops = linear_parts(terms0, pf)
    coefs = Tuple(t.coef for t in terms)
    all(t -> dependent(t.expr), terms) || return _nolin("a term does not depend on test/trial functions", kind)
    state = generated(ex)
    # concrete types of the inputs: evaluate once on sample data (small random state, first cell)
    FVs = map(t -> map(X -> 0.01 * rand_value(X), sample_types(t, T)), tables)
    As = map(a -> a[1][1], aux)
    ST = try
        typeof(state(ops, FVs, As))
    catch err
        return _nolin("state function failed on sample data: $(sprint(showerror, err))", kind)
    end
    supported(X) = T === Float64 ? (X <: Real || X <: MultiValue) :     # complex spaces: complex inputs of floats only
        (X <: Real || X <: Complex{<:AbstractFloat} || (X <: MultiValue && eltype(X) <: Union{Real,Complex{<:AbstractFloat}}))
    all(X -> isconcretetype(X) && supported(X), ST.parameters) ||
        return _nolin("state inputs have unsupported types: $ST", kind)
    nsv, nsu = pf.test.nslots, pf.trial.nslots
    maps = SparseMapT{T}[]
    lterms = LinearTerm[]
    for (i, t) in enumerate(terms)
        gidx = term_inputs[i]
        lex, lops, consts = term_parts(t, gidx, inputs, pf)
        lin = generated(lex)
        types = DataType[ST.parameters[g] for g in gidx]
        # the actual parameters, and random ones: positions and linearity must not depend on the values
        rops = random_params(lops, consts)
        coeffs(S, o) = slot_coeffs(lin, o, S, nsv, nsu, kind, T)
        m = try
            term_map(coeffs, rops === nothing ? Any[lops] : Any[lops, rops], types, gidx, T)
        catch err
            (rops === nothing || err isa InterruptException) && rethrow()
            # random parameters not admissible (e.g. outside the domain of a function): actual values only
            term_map(coeffs, Any[lops], types, gidx, T)
        end
        m isa String && return _nolin("term $i $m", kind)
        push!(maps, m)
        push!(lterms, LinearTerm(lin, lops, consts, types, gidx))
    end
    apply = generate_apply(maps, ST, kind === :res ? nsv : nsv * nsu)
    vals = map_values(maps, coefs)
    LinearForm{typeof(state),typeof(ops),typeof(coefs),ST,typeof(apply),typeof(vals),T}(state, ops, coefs, maps, apply, vals, ex, lterms, kind)
end

"""
    LinearForm(terms, pf, tables, aux, old::LinearForm) -> LinearForm

The linear form of `terms` reusing the generated functions and map positions of `old`, for terms of
the same structure (same signature): the operations of the state function and of every term are
re-read from the new tree (same types), and the values of the maps — which depend on the parameters —
are re-evaluated on unit inputs with the new parameters (no dual-number pass on random inputs: the
positions and the linearity were established with random parameters, so they hold for any values of
the same types).
"""
function LinearForm(terms0::Vector{Term}, pf::PointForm, tables, aux::Tuple, old::LinearForm{F,O,C,ST,AP,VT,T}) where {F,O,C,ST,AP,VT,T}
    terms, inputs, term_inputs, ex, ops = linear_parts(terms0, pf)
    ex == old.expr && typeof(ops) == typeof(old.ops) && length(terms) == length(old.terms) ||
        error("HyperFEMKernels: the weak form changed its structure (rebinding the linear maps of another structure)")
    coefs = Tuple(t.coef for t in terms)
    nsv, nsu = pf.test.nslots, pf.trial.nslots
    maps = SparseMapT{T}[]
    lterms = LinearTerm[]
    for (i, t) in enumerate(terms)
        ot = old.terms[i]
        gidx = term_inputs[i]
        _, lops, consts = term_parts(t, gidx, inputs, pf)
        typeof(lops) == typeof(ot.lops) && consts == ot.consts && gidx == ot.gidx ||
            error("HyperFEMKernels: the weak form changed its structure (rebinding the linear maps of another structure)")
        coeffs(S) = slot_coeffs(ot.lin, lops, S, nsv, nsu, old.kind, T)
        m = map_with_values(old.maps[i], coeffs, ot.types, gidx)
        check_map(m, coeffs, ot.types, gidx, i)
        push!(maps, m)
        push!(lterms, LinearTerm(ot.lin, lops, consts, ot.types, gidx))
    end
    vals = map_values(maps, coefs)
    LinearForm{F,O,C,ST,AP,typeof(vals),T}(old.state, ops, coefs, maps, old.apply, vals, ex, lterms, old.kind)
end

"The fast `update` cannot keep the compiled code of a group (`check_map`): `update` takes the full path."
struct StructureChanged <: Exception
    why::String
end

"""
Safety net of the fast `update`: the map `m` (compiled positions, new values) must reproduce the slot coefficients of
term `i` on a random input. New parameter values that move an entry out of the compiled positions (a user function
that branches on a parameter, `c > 0 ? a[1] : a[2]`) or make the term non-linear in its inputs fail with probability
one, and `update` takes the full path. One evaluation of the term; the random generator of the user is not touched.
"""
function check_map(m::SparseMapT{T}, coeffs, types, gidx, i) where {T}
    # a term without state inputs (constant entries only) is checked too: an entry outside the compiled positions
    Sr = with_check_rng(() -> Tuple(rand_value(X) for X in types))
    direct = coeffs(Sr)
    mapped = zeros(T, length(direct))
    for (idx, g, k, v) in m
        mapped[idx] += g == 0 ? v : v * comp(Sr[findfirst(==(Int(g)), gidx)], Int(k))
    end
    err = norm(direct - mapped) / max(norm(direct), 1.0)
    err <= 1e-12 || throw(StructureChanged("term $i: the linear map on the compiled positions does not reproduce the term (relative $err)"))
    nothing
end

"The map `m` (positions kept) with its values re-evaluated: constant entries from zero inputs, the others from unit inputs."
function map_with_values(m::SparseMapT{T}, coeffs, types, gidx) where {T}
    out = SparseMapT{T}()
    zS = Tuple(zero(X) for X in types)
    cz = coeffs(zS)
    cache = Dict{Tuple{Int32,Int32},Vector{T}}()
    for (idx, g, k, _) in m
        if g == 0
            push!(out, (idx, g, k, cz[idx]))
        else
            cu = get!(cache, (g, k)) do
                j = findfirst(==(Int(g)), gidx)
                S = Tuple(jj == j ? unit_value(types[j], Int(k)) : zero(types[jj]) for jj in eachindex(types))
                coeffs(S)
            end
            push!(out, (idx, g, k, cu[idx]))
        end
    end
    out
end

"""
    term_map(coeffs, opsets, types, gidx[, T]) -> SparseMapT{T} or String (reason it is not linear)

Linear map of one term: entries at the positions that are nonzero for any of the parameter sets
`opsets` (actual parameters first), with the values of the actual parameters; linearity in the
state inputs is checked with every parameter set on a random input with both signs, its opposite and both times
1000, so a piecewise-linear operation is not taken as linear (#90): a branch on the sign of an input or of a
combination of inputs always, one at another threshold `t` unless every input is below `|t|/1000` in absolute value.
A term that throws on those inputs (with the actual parameters) is not linear either.
"""
function term_map(coeffs, opsets, types, gidx, ::Type{T}=Float64) where {T}
    m = SparseMapT{T}()
    zS = Tuple(zero(X) for X in types)
    cz = [coeffs(zS, o) for o in opsets]
    if isempty(gidx)
        for idx in eachindex(cz[1])
            any(c -> c[idx] != 0, cz) && push!(m, (Int32(idx), Int32(0), Int32(0), cz[1][idx]))
        end
        return m
    end
    any(c -> any(!=(0), c), cz) && return "has a slot coefficient that does not vanish for zero state inputs"
    cols = Vector{Vector{T}}[Vector{T}[] for _ in opsets]   # coefficients for each unit input
    units = Tuple{Int32,Int32}[]
    for (j, g) in enumerate(gidx), k in 1:ncomp(types[j])
        S = Tuple(jj == j ? unit_value(types[j], k) : zero(types[jj]) for jj in eachindex(types))
        cu = [coeffs(S, o) for o in opsets]
        foreach((q, c) -> push!(cols[q], c), eachindex(opsets), cu)
        push!(units, (Int32(g), Int32(k)))
        for idx in eachindex(cu[1])
            any(c -> c[idx] != 0, cu) && push!(m, (Int32(idx), Int32(g), Int32(k), cu[1][idx]))
        end
    end
    # joint linearity check on random inputs with both signs (complex ones for complex inputs), their opposite and
    # the same inputs scaled up
    S1 = Tuple(rand_signed(X) for X in types)
    for (Sr, scale) in ((S1, 1.0), (map(-, S1), -1.0), (map(x -> 1e3 * x, S1), 1e3), (map(x -> -1e3 * x, S1), -1e3))
        sr = [scale * comp(S1[findfirst(==(g), gidx)], k) for (g, k) in units]
        for (q, o) in enumerate(opsets)
            direct = try
                coeffs(Sr, o)
            catch err
                (err isa InterruptException || q > 1) && rethrow()     # random parameters: `LinearForm` retries without them
                return "is not linear in its state inputs (it throws on some of them: $(first(split(sprint(showerror, err), '\n'))))"
            end
            mapped = reduce(+, (cols[q][u] .* sr[u] for u in eachindex(sr)))
            err = norm(direct - mapped) / max(norm(direct), abs(scale))
            err <= 1e-12 || return "is not linear in its state inputs (rel. error $err$(q > 1 ? ", random parameters" : ""))"
        end
    end
    m
end

"Term coefficient × value of the entries of the maps, in the order used by `generate_apply`."
map_values(maps::Vector{<:SparseMapT}, coefs) = Tuple(coefs[i] * v for (i, m) in enumerate(maps) for (_, _, _, v) in m)

"Copy of `ops` with the parameters at `consts` replaced by random values of the same type (nothing if none)."
function random_params(ops::Tuple, consts::Vector{Int})
    isempty(consts) && return nothing
    Tuple(i in consts ? random_param(o) : o for (i, o) in enumerate(ops))
end
random_param(x::AbstractFloat) = typeof(x)(0.5 + rand())
random_param(x::Complex{<:AbstractFloat}) = typeof(x)(0.5 + rand(), 0.5 + rand())
function random_param(x::MultiValue)
    E = eltype(x)
    E <: AbstractFloat && return typeof(x)(Tuple(0.5 + rand() for _ in 1:ncomp(typeof(x))))
    # complex tensors and vectors too: a zero component now must not hide a position that `update` fills later
    E <: Complex{<:AbstractFloat} && return typeof(x)(Tuple(complex(0.5 + rand(), 0.5 + rand()) for _ in 1:ncomp(typeof(x))))
    x
end
random_param(x) = x            # integers (exponents, indices), booleans: structure (`node_sig`), kept

"""
Generated function (V, S) -> SVector{N}: static application of the sparse maps, with the values of their
entries (times the term coefficients) read from `V` (see `map_values`), so the code depends only on the
positions.
"""
function generate_apply(maps::Vector{SparseMapT{T}}, ST, N::Int) where {T}
    sums = [Any[] for _ in 1:N]
    n = 0
    for (i, m) in enumerate(maps), (idx, g, k, _) in m
        n += 1
        if g == 0
            push!(sums[idx], :(V[$n]))
        else
            # `Union{Real,Complex}`: a `MultiValue` is a `Number` in Gridap
            sg = ST.parameters[Int(g)] <: Union{Real,Complex} ? :(S[$(Int(g))]) : :(S[$(Int(g))].data[$(Int(k))])
            push!(sums[idx], :(V[$n] * $sg))
        end
    end
    comps = [isempty(sm) ? 0.0 : Expr(:call, :+, sm...) for sm in sums]
    ex = :((V, S) -> SVector{$N,$(T === Float64 ? :Float64 : :ComplexF64)}(($(comps...),)))
    generated(ex)
end

"""
Slot coefficients (vector for :res, vec of the matrix for :jac) of a linear part for inputs `S`.

The slot counts and the kind go to a method specialised on them (function barrier): with plain `Int`s the
static vectors and the dual numbers had no inferable type and every evaluation dispatched dynamically,
which made the re-evaluation of the maps in `update` dominate small problems. Same operations, same values.
"""
slot_coeffs(lin, lops, S, nsv, nsu, kind, ::Type{Float64}=Float64) = _slot_coeffs(lin, lops, S, Val(nsv), Val(nsu), Val(kind))
# complex spaces: one evaluation with the real dual slots of `complex.jl` (ForwardDiff.gradient needs a real output)
slot_coeffs(lin, lops, S, nsv, nsu, kind, ::Type{ComplexF64}) = _cslot_coeffs(lin, lops, S, Val(nsv), Val(nsu), Val(kind))
function _slot_coeffs(lin, lops, S, ::Val{NV}, ::Val{NU}, ::Val{K}) where {NV,NU,K}
    zsv = zeros(SVector{NV,Float64})
    if K === :res
        return collect(ForwardDiff.gradient(v -> lin(lops, S, v, SVector{0,Float64}()), zsv))
    end
    zsu = zeros(SVector{NU,Float64})
    vec(collect(ForwardDiff.jacobian(w -> ForwardDiff.gradient(v -> lin(lops, S, v, w), zsv), zsu)))   # [test slot, trial slot]
end

"Apply the linear maps: coefficients (length nsv, or nsv*nsu) for the state inputs at a point."
@inline apply_maps(lf::LinearForm, svals::Tuple, ::Val{N}) where {N} = lf.apply(lf.vals, svals)::SVector{N,Float64}
