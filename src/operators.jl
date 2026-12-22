# Abstract supertypes of the operators, so that code outside the package (HyperFEM, a distributed operator in an
# extension) dispatches on the family of the operator instead of the concrete serial types (#128).

"""
    HyperFEMKernels.AbstractKernelOperator <: NonlinearOperator

Supertype of [`KernelOperator`](@ref) and of the operators that behave as one (a distributed operator over the
`KernelOperator`s of its parts). Interface: `update`, `update_residual`, `same_pattern`, `matches_pattern`, `forms`,
`work_summary`, and Gridap's `zero_initial_guess`, `allocate_residual`, `allocate_jacobian`, `residual!`, `jacobian!`.
"""
abstract type AbstractKernelOperator <: NonlinearOperator end

"""
    HyperFEMKernels.AbstractAffineKernelOperator

Supertype of [`AffineKernelOperator`](@ref) and of the operators that behave as one. Interface: `update(op, a, l)`,
`update(op, l)`, `same_pattern`, `matches_pattern`, `forms`, `work_summary`, and `allocate_matrix_and_vector`,
`assemble_matrix_and_vector!`, `assemble_matrix!`, `assemble_vector!`.
"""
abstract type AbstractAffineKernelOperator end

"""
    HyperFEMKernels.matches_pattern(A, op) -> Bool

Whether `op` can assemble into `A`: a sparse matrix with the sparsity pattern of `op` (its structure is compared, as
before an assembly), or a [`MatrixFreeJacobian`](@ref), which is prepared and not assembled.
"""
function matches_pattern end
