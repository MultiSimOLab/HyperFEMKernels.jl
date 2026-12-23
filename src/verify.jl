# Verification against Gridap.

"""
    check(res, jac, U, V, x; op = KernelOperator(res, jac, U, V))

Assemble residual and Jacobian at the free values `x` with Gridap and with `op`, and return the
relative differences `(res = ‖b_k - b_g‖/‖b_g‖, jac = ‖A_k - A_g‖/‖A_g‖)`.
"""
function check(res, jac, U, V, x::AbstractVector; op=KernelOperator(res, jac, U, V))
    op.condensation === nothing ||
        throw(ArgumentError("HyperFEMKernels: check compares with Gridap on the spaces without constraints: give the operator without them"))
    op.pattern.target === nothing ||
        throw(ArgumentError("HyperFEMKernels: check compares with Gridap in the numbering of the spaces: give an operator without retarget!"))
    x = convert(Vector{eltype(get_vector_type(U))}, x)       # Gridap needs the value type of the spaces
    gop = get_algebraic_operator(FEOperator(res, jac, U, V))
    bg = Algebra.residual(gop, x)
    Ag = Algebra.jacobian(gop, x)
    bk = Algebra.residual(op, x)
    Ak = op.jacobian === :matrixfree ? jacobian!(copy(sparsity_pattern(op)), op, x) : Algebra.jacobian(op, x)
    rel(a, b) = norm(b) == 0 ? norm(a - b) : norm(a - b) / norm(b)
    (res=rel(bk, bg), jac=rel(Ak, Ag))
end

"""
    allocations(op, x) -> Vector{NamedTuple}

Bytes allocated by one call of the element residual and element Jacobian of each compiled group,
evaluated on the first cell at the free values `x` (after a warm-up call). Element kernels must
not allocate (requirement for GPU execution); a nonzero value points to the pointwise functions
of the weak form (e.g. a constitutive law that builds dense matrices). Only the compiled kernels are measured, not
the parts assembled by Gridap: an operator assembled entirely by Gridap gives an empty list.
"""
function allocations(op::KernelOperator, x::AbstractVector)
    op.condensation === nothing ||
        throw(ArgumentError("HyperFEMKernels: allocations measures the element kernels: give the operator without constraints"))
    value_type(op) === Float64 || eltype(x) <: Complex ||
        throw(ArgumentError("HyperFEMKernels: the unknowns of an operator on complex FE spaces are complex: use " *
                            "`zero_initial_guess(op)` or a `Vector{ComplexF64}`"))
    dvals = refresh_dirichlet_values!(op)
    out = NamedTuple{(:kind, :group, :bytes),Tuple{Symbol,Int,Int}}[]
    for (kind, groups) in ((:residual, op.rgroups), (:jacobian, op.jgroups)), (i, g) in enumerate(groups)
        push!(out, (kind=kind, group=i, bytes=_element_allocations(kind, op, g, x, dvals)))
    end
    out
end

function _element_allocations(kind::Symbol, op::KernelOperator, g::Group{NSV,NSU,PF,TT,AUX,SV,SU,D}, x, dvals) where {NSV,NSU,PF,TT,AUX,SV,SU,D}
    auxd = materialize_aux(g, 1)
    reg = group_region(op, g)
    ndl = reg.ndl
    xl = zeros(ndl)
    c1 = Int(first(first(g.colors)))
    gather_cell!(xl, reg.fields, x, dvals, g.cellmap[c1])
    dNb = map(t -> zeros(t.nn, wcols(t)), g.tables)
    if kind === :residual
        re = zeros(ndl)
        if MATRIX_PRODUCTS[] && contiguous(g)
            Cb, Mb = rm_buffers(g)
            element_residual_mm!(re, g, xl, auxd, c1, Cb, Mb)
            return @allocated element_residual_mm!(re, g, xl, auxd, c1, Cb, Mb)
        end
        element_residual!(re, g, xl, auxd, c1)
        return @allocated element_residual!(re, g, xl, auxd, c1)
    else
        KeT = zeros(ndl, ndl)
        element_jacobian!(KeT, g, xl, auxd, c1, dNb)
        return @allocated element_jacobian!(KeT, g, xl, auxd, c1, dNb)
    end
end
