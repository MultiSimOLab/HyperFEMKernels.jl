"""
    HyperFEMKernels

Fused, threaded evaluation and assembly of Gridap weak forms.

Gridap keeps ownership of the mesh, FE spaces, Dirichlet data, numbering, measures and
post-processing. The weak form is captured by calling the user's `res`/`jac` with probe leaves
and reading the lazy tree Gridap builds (`probes.jl`, `tree.jl`); it is translated into a
pointwise Julia function (`codegen.jl`) evaluated by fused kernels (`tables.jl`, `kernels.jl`)
and assembled in parallel with a precomputed sparsity pattern (`assembly.jl`, `coloring.jl`).
Integrals on a skeleton (interior facets, plus/minus/jump/mean) are assembled by facet kernels
that see both cells (`skeleton.jl`). Internal variables (`CellState`/`KernelState`) are updated by
the same kind of kernels (`states.jl`). `check` compares with Gridap (`verify.jl`). `MatrixFreeSolver` solves the tangent systems of a
Newton method on the matrix-free Jacobian with Krylov.jl and the preconditioner slots of
`preconditioners.jl` (`LaggedAssembled`, `BlockJacobi`), and a p-multigrid preconditioner (`transfers.jl`,
`pmultigrid.jl`). `KernelFunctional` evaluates scalar functionals (energies, pointwise extrema such as the injectivity
step) with the same kernels (`functionals.jl`). Complex-valued spaces split the real and imaginary parts over the real
kernels (`complex.jl`); fields on different subdomains are numbered by regions of cells (`regions.jl`).
`AffineKernelOperator` assembles the matrix and the vector of a linear problem in one pass, with the Dirichlet lift
of Gridap's `AffineFEOperator` (`affine.jl`). Linear constraints between dofs (hanging nodes) are condensed after
assembly (`constraints.jl`).
"""
module HyperFEMKernels

using LinearAlgebra
using LinearAlgebra: BLAS
using SparseArrays
using Random: Random
using StaticArrays
using ForwardDiff
using RuntimeGeneratedFunctions
using Krylov
using Gridap
using Gridap.Arrays
using Gridap.Fields
using Gridap.CellData
using Gridap.Geometry
using Gridap.ReferenceFEs
using Gridap.FESpaces
using Gridap.MultiField
using Gridap.TensorValues
using Gridap.Algebra

import Gridap.Arrays: CompressedArray, LazyArray, Broadcasting, testitem, array_cache, getindex!, evaluate
import Gridap.Fields: BroadcastingFieldOpMap, IntegrationMap, LinearCombinationFieldVector
import Gridap.CellData: CellField, CellPoint, DomainContribution, ReferenceDomain
import Gridap.TensorValues: MultiValue, ThirdOrderTensorValue, HighOrderTensorValue, meas, outer
import Gridap.MultiField: MultiFieldStyle, ConsecutiveMultiFieldStyle
import Gridap.FESpaces: get_vector_type, allocate_matrix_and_vector, assemble_matrix_and_vector!, assemble_matrix!, assemble_vector!
import Gridap.Algebra: NonlinearOperator
import Gridap.Helpers: first_and_tail

RuntimeGeneratedFunctions.init(@__MODULE__)

export KernelOperator, update, check, allocations, MatrixFreeJacobian, prepare!, sparsity_pattern, nonzero_positions
export MatrixFreeSolver, LaggedAssembled, BlockJacobi, eigenvalue_bounds
export Prolongation, prolongate!, restrict!, inject!, PLevels, Chebyshev, PMultigrid
export KernelFunctional
export KernelState, KernelUpdater, update_states!
# Gridap's algebraic interface, which `using Gridap` does not export: what a linear problem needs with a `KernelOperator`
export residual!, jacobian!, allocate_residual, allocate_jacobian
# linear problems: the affine operator and Gridap's assembly functions it adds methods to (the same functions as Gridap's)
export AffineKernelOperator, allocate_matrix_and_vector, assemble_matrix_and_vector!, assemble_matrix!, assemble_vector!

# Not exported, but part of the API (stable names): diagnostics, and the hooks of the matrix-free solver used by HyperFEM
public work_summary, counters, reset_counters!, read_env_settings!, same_pattern, forms, update_residual, retarget!
public DofConstraints, fill_slaves!, empty_caches!
public AbstractKernelOperator, AbstractAffineKernelOperator, matches_pattern
public MatrixFreeSolverNS, linear_converged, linear_iterations, linear_indefinite, set_tolerance!, tolerance,
       preconditioner_builds, numerical_setup_state, numerical_setup_state!

include("probes.jl")
include("tree.jl")
include("codegen.jl")
include("tables.jl")
include("fefunctions.jl")
include("coordfunctions.jl")
include("linearmaps.jl")
include("factorforms.jl")
include("kernels.jl")
include("constraints.jl")
include("operators.jl")
include("assembly.jl")
include("coloring.jl")
include("regions.jl")
include("skeleton.jl")
include("tensorproduct.jl")
include("matrixfree.jl")
include("transfers.jl")
include("solvers.jl")
include("preconditioners.jl")
include("smoothers.jl")
include("pmultigrid.jl")
include("functionals.jl")
include("states.jl")
include("complex.jl")
include("affine.jl")
include("verify.jl")
include("introspection.jl")

function __init__()
    read_env_settings!()          # HFK_* switches at load time, not frozen at precompilation
end

end # module
