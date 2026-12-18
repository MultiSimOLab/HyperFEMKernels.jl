# Reading the captured lazy tree.
#
# A residual (or Jacobian) captured with probes is a `DomainContribution`: for each
# triangulation, a lazy array that combines integrals with `Broadcasting(+/-/*)`. Each integral is
# `lazy_map(IntegrationMap(), integrand_at_points, weights, Jt_at_points)` and the integrand is a
# tree of `BroadcastingFieldOpMap(op)` nodes over probe leaves and auxiliary Gridap arrays.

abstract type Node end

"""
Unknown/test/trial function of `field`: value (`deriv = 0`), gradient (`deriv = 1`) or Hessian
(`deriv = 2`). On a skeleton `side` is `:plus` or `:minus` (the cell the trace is taken from);
`:cell` elsewhere.
"""
struct Leaf <: Node
    role::Symbol
    field::Int
    deriv::Int
    T::DataType
    points::CellPoint
    side::Symbol
end
Leaf(role, field, deriv, T, points) = Leaf(role, field, deriv, T, points, :cell)
Base.:(==)(a::Leaf, b::Leaf) = a.role == b.role && a.field == b.field && a.deriv == b.deriv && a.side == b.side
Base.hash(a::Leaf, h::UInt) = hash((a.role, a.field, a.deriv, a.side), h)

"""
Data that does not depend on the unknown, test or trial functions, as a cell-wise array of its
values at the points: a Gridap array (evaluated by Gridap per cell), an `FEArray` (an FE
function evaluated by the engine from its nodal values, see `fefunctions.jl`) or a `CoordArray` (a
function of the coordinates evaluated by the engine at the physical points, see `coordfunctions.jl`).
"""
struct Aux <: Node
    array::AbstractArray
end

"Constant (a number or tensor the same at every point): folded into the generated code."
struct Const <: Node
    value::Any
end

"Pointwise operation `f(args...)`."
struct Op <: Node
    f::Any
    args::Vector{Node}
end

"One integral: `coef * ∫(expr)` with Gridap's quadrature `weights` and geometry `Jt`."
struct Term
    coef::Float64
    expr::Node
    weights::AbstractArray
    jacobians::AbstractArray
end

"Weak form captured on one triangulation: a sum of terms."
struct Form
    trian::Triangulation
    terms::Vector{Term}
end

const Fill = Arrays.Fill

"""
    capture(f, args...) -> (forms::Vector{Form}, fallback::Vector{Tuple{Any,String}}, skipped::Vector{Any})

Call `f(args...)` with probe arguments and read the resulting tree. Triangulations whose
contributions cannot be read are returned in `fallback` with the reason (they are assembled by
Gridap, see `assembly.jl`): also those where Gridap built its own arrays over the data of a probe
(a differential operator on an expression with probes, see `ProbeCellData`), so an untranslatable
integral on one measure does not send the integrals on the other measures to Gridap.
`(:all, reason)` when the weak form could not be evaluated at all. Integrals on triangulations without cells
are skipped: they add nothing, so they give neither a form nor a fallback; their triangulations are returned in
`skipped` (on complex spaces the type of a functional also counts them, `functional_type`).
"""
function capture(f, args...)
    forms = Form[]
    fallback = Tuple{Any,String}[]
    skipped = Any[]
    dc = try
        f(args...)
    catch err
        # the weak form itself failed on the probes: every contribution to Gridap (which raises the
        # same error if the form is wrong); a call of `f` itself with the wrong arguments is the
        # caller's error, not a fallback
        err isa InterruptException && rethrow()
        err isa MethodError && err.f === f && rethrow()
        push!(fallback, (:all, sprint(showerror, err)))
        return forms, fallback, skipped
    end
    dc isa DomainContribution || error("HyperFEMKernels: the weak form did not return integrals (got $(typeof(dc)))")
    for (trian, arr) in dc.dict
        # nothing to integrate (e.g. a measure on a tag with no faces; in the future, a part of a distributed mesh)
        num_cells(trian) == 0 && (push!(skipped, trian); continue)
        try
            push!(forms, Form(trian, Term[normalise_consts(t) for t in collect_terms(arr, 1.0)]))
        catch err
            err isa InterruptException && rethrow()
            push!(fallback, (trian, sprint(showerror, err)))
        end
    end
    forms, fallback, skipped
end

# --- constants: parameters and structure --------------------------------------------------------------------------
# A parameter is a floating-point number (real or complex) or a tensor of them: `update` changes it on the fast path.
# Complex integers (`3im`, `im`) are written for convenience and are always complex floats; an integer coefficient
# (an argument of `+ - * / ⋅ ⊙ ⊗` next to a certainly floating-point operand) is a real float: both are converted when
# the form is captured (the same value; Julia promotes them so anyway). Any other integer (an exponent, an index, an
# argument of a user function) and booleans stay as they are and are structure (`node_sig`).
const FloatLike = Union{AbstractFloat,Complex{<:AbstractFloat}}
is_parameter(x) = false
is_parameter(x::FloatLike) = true
is_parameter(x::MultiValue) = eltype(x) <: FloatLike
const ARITHMETIC = (+, -, *, /, LinearAlgebra.dot, Gridap.TensorValues.inner, Gridap.TensorValues.outer)
is_arithmetic(f) = any(g -> g === f, ARITHMETIC)
"Whether the value of `n` is certainly floating point (an integer next to it in an arithmetic operation is a coefficient)."
floating(n::Leaf) = true
floating(n::Const) = is_parameter(n.value)
floating(n::Aux) = (E = eltype(eltype(n.array)); E <: FloatLike || (E <: MultiValue && eltype(E) <: FloatLike))
floating(n::Op) = is_arithmetic(n.f) && any(floating, n.args)
floating(n::Node) = false
complex_float(v) = v
complex_float(v::Complex{<:Integer}) = ComplexF64(v)
complex_float(v::MultiValue{S,<:Complex{<:Integer}}) where {S} = Gridap.TensorValues.change_eltype(typeof(v), ComplexF64)(v.data)
real_float(v) = v
real_float(v::Union{Signed,Unsigned}) = Float64(v)
real_float(v::MultiValue{S,<:Union{Signed,Unsigned}}) where {S} = Gridap.TensorValues.change_eltype(typeof(v), Float64)(v.data)
"The tree with complex-integer constants as complex floats and integer coefficients as real floats."
normalise_consts(n::Node) = n
function normalise_consts(n::Const)
    v = complex_float(n.value)
    v === n.value ? n : Const(v)
end
function normalise_consts(n::Op)
    args = Node[normalise_consts(a) for a in n.args]
    if is_arithmetic(n.f) && any(floating, args)
        for (i, a) in enumerate(args)
            a isa Const || continue
            v = real_float(a.value)
            v === a.value || (args[i] = Const(v))
        end
    end
    all(((a, b),) -> a === b, zip(args, n.args)) ? n : Op(n.f, args)
end
normalise_consts(t::Term) = Term(t.coef, normalise_consts(t.expr), t.weights, t.jacobians)

function collect_terms(a::LazyArray, coef::Float64)
    k = first(a.maps)
    if k isa IntegrationMap
        length(a.args) == 3 || error("HyperFEMKernels: only integrals in the physical domain with a reference-domain integrand are supported")
        return [Term(coef, to_node(a.args[1]), a.args[2], a.args[3])]
    elseif k isa Broadcasting && k.f === (+)
        return reduce(vcat, [collect_terms(b, coef) for b in a.args])
    elseif k isa Broadcasting && k.f === (-)
        length(a.args) == 1 && return collect_terms(a.args[1], -coef)
        return vcat(collect_terms(a.args[1], coef), reduce(vcat, [collect_terms(b, -coef) for b in a.args[2:end]]))
    elseif k isa Broadcasting && k.f === (*)
        s, b = a.args
        if s isa Fill && s.value isa Real
            return collect_terms(b, coef * s.value)
        elseif b isa Fill && b.value isa Real
            return collect_terms(s, coef * b.value)
        elseif s isa Fill && s.value isa Complex
            return scale_terms(collect_terms(b, coef), s.value)
        elseif b isa Fill && b.value isa Complex
            return scale_terms(collect_terms(s, coef), b.value)
        end
    end
    error("HyperFEMKernels: unsupported combination of integrals ($(typeof(k)))")
end
collect_terms(a, coef) = error("HyperFEMKernels: unsupported contribution of type $(typeof(a))")

"""
Terms multiplied by a complex number `z` (`z * ∫(…)`): `z` enters the integrand as a parameter (a `Const`, so `update`
with another value reuses the compiled code), distributed over its top-level sums so that the blocks of a
multi-field form stay separate. The coefficient of a term stays real.
"""
scale_terms(terms::Vector{Term}, z::Complex) = [Term(t.coef, scale_node(t.expr, z), t.weights, t.jacobians) for t in terms]
scale_node(n::Op, z) = (n.f === (+) || n.f === (-)) ? Op(n.f, Node[scale_node(a, z) for a in n.args]) : Op(*, Node[Const(z), n])
scale_node(n::Node, z) = Op(*, Node[Const(z), n])

is_constant_value(v) = v isa Number || v isa MultiValue

"The value of a `FaceCompressedVector` that is the same at every point of every face, or `nothing`."
function constant_face_value(vals)
    c = nothing
    for a in vals, b in a, i in eachindex(b)
        isassigned(b, i) || continue          # local faces without points (not on the triangulation)
        v = b[i]
        (v isa AbstractVector && !isempty(v) && is_constant_value(v[1])) || return nothing
        c === nothing && (c = v[1])
        all(==(c), v) || return nothing
    end
    c
end

function to_node(a::AbstractArray)
    a isa ProbeArray && return Leaf(a.probe.role, a.probe.field, a.probe.deriv, probe_valtype(a.probe), a.points, a.probe.side)
    if a isa LazyArray && a.maps isa Fill && a.maps.value isa Fields.ConstantField && is_constant_value(a.maps.value.value)
        return Const(a.maps.value.value)          # a Number turned into a CellField by Gridap
    end
    if a isa Fill && a.value isa AbstractVector && !isempty(a.value) && is_constant_value(a.value[1]) &&
       all(v -> v == a.value[1], a.value)
        return Const(a.value[1])                   # the same value at every point of every cell
    end
    if a isa CompressedArray && length(a.values) == 1 && a.values[1] isa AbstractVector && !isempty(a.values[1]) &&
       is_constant_value(a.values[1][1]) && all(v -> v == a.values[1][1], a.values[1])
        return Const(a.values[1][1])               # the same, compressed (e.g. on a simplexified mesh)
    end
    if a isa Geometry.FaceCompressedVector         # a number in a boundary integral: Gridap stores it per face (#92)
        c = constant_face_value(a.ctype_lface_pindex_to_value)
        c === nothing || return Const(c)
    end
    if !contains_probe(a)
        # data that does not depend on the unknown/test/trial functions. An FE function (or its
        # gradient) is read as a leaf the engine evaluates from its nodal values (`fe_array`), a
        # function of the coordinates as a leaf the engine evaluates at the physical points
        # (`coord_array`), and the operations above such leaves are compiled with the integrand;
        # any other data, or a subtree the reader cannot translate, is one auxiliary array
        # evaluated by Gridap.
        fe = fe_array(a)
        fe === nothing || return Aux(fe)
        ca = coord_array(a)
        ca === nothing || return Aux(ca)
        contains_fe(a) || return Aux(a)
        return try
            to_ops(a)
        catch err
            err isa InterruptException && rethrow()
            Aux(a)
        end
    end
    to_ops(a)
end

"Pointwise operation node of a `BroadcastingFieldOpMap` array."
function to_ops(a)
    if a isa LazyArray
        k = first(a.maps)
        if k isa BroadcastingFieldOpMap
            return Op(k.op, Node[to_node(b) for b in a.args])
        end
        error("HyperFEMKernels: unsupported operation in the integrand: $(typeof(k))")
    end
    error("HyperFEMKernels: unsupported array in the integrand: $(typeof(a))")
end

"""
Whether a leaf the engine evaluates (an FE function, `fe_array`, or a function of the coordinates,
`coord_array`) appears below `a` through pointwise operations only.
"""
function contains_fe(a)
    a isa LazyArray || return false
    first(a.maps) isa BroadcastingFieldOpMap || return false
    any(b -> fe_array(b) !== nothing || coord_array(b) !== nothing || contains_fe(b), a.args)
end

"Leaves of each role appearing in a set of forms, in a stable order."
function leaves(terms::Vector{Term}, role::Symbol)
    found = Leaf[]
    for t in terms
        _walk_leaves!(found, role, t.expr)
    end
    sort!(found, by = l -> (l.field, l.deriv, l.side))
end
_walk_leaves!(found, role, n::Leaf) = (n.role === role && !(n in found)) && push!(found, n)
_walk_leaves!(found, role, n::Op) = foreach(c -> _walk_leaves!(found, role, c), n.args)
_walk_leaves!(found, role, n::Aux) = nothing
_walk_leaves!(found, role, n::Const) = nothing

"""
Whether two auxiliary arrays are the same data: the same array, or the same FE function (or
gradient) at the same points, which Gridap builds as a new lazy array at each use in the form
(method for `FEArray` in `fefunctions.jl`; a function of x, `CoordArray`, is only the same as
itself, see `coordfunctions.jl`). The generic method compares the boxed arrays
(`@nospecialize`): Gridap's lazy arrays are large nested immutable structs, and `===` on the
unboxed copies a specialised method would receive is not reliable (Julia 1.13: false for two
copies of the same array).
"""
same_aux(@nospecialize(a), @nospecialize(b)) = a === b

"Auxiliary nodes of a set of terms (the same data counted once, see `same_aux`)."
function aux_nodes(terms::Vector{Term})
    found = Aux[]
    for t in terms
        _walk_aux!(found, t.expr)
    end
    found
end
_walk_aux!(found, n::Aux) = any(a -> same_aux(a.array, n.array), found) || push!(found, n)
_walk_aux!(found, n::Op) = foreach(c -> _walk_aux!(found, c), n.args)
_walk_aux!(found, n::Leaf) = nothing
_walk_aux!(found, n::Const) = nothing

function show_tree(io::IO, n::Node, depth=0)
    pad = "  "^depth
    if n isa Leaf
        println(io, pad, n.role, "[", n.field, "]", n.deriv == 1 ? " ∇" : n.deriv == 2 ? " ∇∇" : "", n.side === :cell ? "" : " $(n.side)", " :: ", n.T)
    elseif n isa Aux
        kind = n.array isa FEArray ? "fe function" : n.array isa CoordArray ? "function of x" : "aux"
        println(io, pad, kind, " :: ", eltype(eltype(n.array)))
    elseif n isa Const
        println(io, pad, "const ", n.value)
    else
        println(io, pad, nameof_op(n.f))
        foreach(c -> show_tree(io, c, depth + 1), n.args)
    end
end
nameof_op(f::Function) = string(nameof(f))
nameof_op(f) = string(typeof(f))

function Base.show(io::IO, ::MIME"text/plain", f::Form)
    println(io, "Form on ", typeof(f.trian).name.name, " with ", length(f.terms), " term(s)")
    for t in f.terms
        println(io, "  coef = ", t.coef)
        show_tree(io, t.expr, 2)
    end
end

# ---------------------------------------------------------------------------------------------
# Structural signature of captured forms (cheap `update`, see `assembly.jl`)
#
# Two captures with the same signature produce the same compiled code, slot layouts, tables and
# linear-map positions: the signature holds the triangulation and quadrature of each term (by
# identity), the shape of its tree (node kinds; role/field/deriv/value type/side of the leaves; the
# types of the operations and constants; the types and, where it matters, the identity of the
# auxiliary data) — and none of the values: coefficients, numbers of the integrand, what the
# closures of the operations captured, nodal values of FE functions.

node_sig(n::Leaf) = (:leaf, n.role, n.field, n.deriv, n.T, n.side)
# the value of a constant that is not a floating-point parameter (an integer exponent or index, a boolean) is
# structure: `update` with another value takes the full path (the compiled kernels are reused: same code)
node_sig(n::Const) = is_parameter(n.value) ? (:const, typeof(n.value)) : (:const, typeof(n.value), n.value)
node_sig(n::Aux) = (:aux, typeof(n.array), aux_identity(n.array))
node_sig(n::Op) = (:op, typeof(n.f), map(node_sig, n.args)...)
node_sig(n::Node) = (:other, typeof(n))

"""
Identity of an auxiliary array across captures: Gridap builds a new lazy array per capture, so only
the data behind it can be compared — the cell dof values of an FE function (`FEArray`) and the matrix
of a `KernelState` (`StateColumns`); other arrays are compared by type only (their values are read
through the new array at every assembly). For a function of the coordinates (`CoordArray{T,F}`) the
type holds the type `F` of the function: another closure type is another structure, the same type
with other captured values is the same structure (as for operations, `node_sig(::Op)`).
"""
aux_identity(a) = nothing          # methods for FEArray (fefunctions.jl) and StateColumns (states.jl)

"Signature of one term: quadrature (weights and points, by identity) and tree shape; not the coefficient."
function term_sig(t::Term)
    l = _first_leaf(t.expr)
    pts = l === nothing ? UInt(0) : objectid(get_data(l.points))
    (objectid(t.weights), pts, node_sig(t.expr))
end

"""
    signature(forms, fallback) -> (form signatures, fallback triangulation ids)

Structural signature of a capture: per form its triangulation (by identity) and the signatures of its
terms in order, plus the triangulations whose contributions could not be read.
"""
signature(forms::Vector{Form}, fallback) =
    (Any[(objectid(f.trian), Any[term_sig(t) for t in f.terms], aux_patterns(f)) for f in forms], UInt[objectid(t) for (t, _) in fallback])

"""
    aux_patterns(form) -> Vector{Tuple{Vector{Int},Vector{Int}}}

Which auxiliary leaves and which operations share a slot, per group of terms with the same quadrature
weights (the terms a compiled group is built from): for each auxiliary leaf (operation) in walk order,
the position of the first one equal to it (`same_aux`; `===` for the functions of the operations, as in
`emit!`). Part of the signature because whether two of them are equal can depend on values (two closures
of the same type with equal captures are `===`, and so are the lazy arrays Gridap builds from them): the
same tree shape with another sharing is another slot layout, compiled again instead of rebound.
"""
function aux_patterns(f::Form)
    keys = unique(objectid(t.weights) for t in f.terms)
    map(keys) do k
        list = Aux[]
        fs = Any[]
        for t in f.terms
            objectid(t.weights) == k || continue
            _walk_all_aux!(list, t.expr)
            _walk_all_ops!(fs, t.expr)
        end
        (Int[findfirst(b -> same_aux(b.array, a.array), list) for a in list], Int[findfirst(g -> g === h, fs) for h in fs])
    end
end
_walk_all_ops!(fs, n::Op) = (foreach(c -> _walk_all_ops!(fs, c), n.args); push!(fs, n.f))
_walk_all_ops!(fs, n::Node) = nothing
_walk_all_aux!(list, n::Aux) = push!(list, n)
_walk_all_aux!(list, n::Op) = foreach(c -> _walk_all_aux!(list, c), n.args)
_walk_all_aux!(list, n::Node) = nothing

"First difference between two signatures, as a string (debugging `update`); `nothing` if equal."
function signature_diff(a, b)
    a == b && return nothing
    fa, fb = a[1], b[1]
    length(fa) == length(fb) || return "number of forms: $(length(fa)) vs $(length(fb))"
    for (i, (x, y)) in enumerate(zip(fa, fb))
        x[1] == y[1] || return "form $i: other triangulation"
        length(x[2]) == length(y[2]) || return "form $i: $(length(x[2])) vs $(length(y[2])) terms"
        for (j, (tx, ty)) in enumerate(zip(x[2], y[2]))
            tx[1] == ty[1] || return "form $i, term $j: other quadrature weights"
            tx[2] == ty[2] || return "form $i, term $j: other quadrature points"
            tx[3] == ty[3] || return "form $i, term $j: other tree: $(_tree_diff(tx[3], ty[3]))"
        end
        x[3] == y[3] || return "form $i: other sharing of auxiliary data or operations between terms ($(x[3]) vs $(y[3]))"
    end
    a[2] == b[2] ? "no difference found" : "fallback triangulations"
end
function _tree_diff(x, y)
    x == y && return ""
    (x isa Tuple && y isa Tuple && length(x) == length(y) && x[1] == y[1]) || return "$(x) vs $(y)"
    for (cx, cy) in zip(x, y)
        cx == cy || return _tree_diff(cx, cy)
    end
    ""
end
