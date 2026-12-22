# `retarget!`: the Jacobian assembled into matrices with another numbering and more entries (the local matrix of a
# distributed one), compared entry by entry with the matrix of the same forms before `retarget!`.

"""
A target for matrices of the structure of `A`: rows and columns shuffled into a larger matrix (3 more rows, 2 more
columns) that also stores a diagonal of its own. Returns its structure (with nonzero values, which must not be read)
and the row and the column of each dof.
"""
function shuffled_target(A)
    m, n = size(A) .+ (3, 2)
    rows, cols = randperm(m)[1:size(A, 1)], randperm(n)[1:size(A, 2)]
    I, J, _ = findnz(SparseMatrixCSC(size(A)..., A.colptr, A.rowval, ones(nnz(A))))
    d = 1:min(m, n)
    sparse([rows[I]; d], [cols[J]; d], fill(7.0, length(I) + length(d)), m, n), rows, cols
end
"`A` holds the entries of `ref` at `(rows, cols)` and nothing else."
moved(A, ref, rows, cols) = A[rows, cols] == ref && sum(abs, nonzeros(A)) ≈ sum(abs, nonzeros(ref))

"Residual and Jacobian of `op` before and after `retarget!`, on a matrix with arbitrary previous values. Returns the
Jacobian before."
function check_retarget(op, x)
    ref, r = jacobian(op, x), residual(op, x)
    A0, rows, cols = shuffled_target(HK.sparsity_pattern(op))
    HK.retarget!(op, A0, rows, cols)
    A = Algebra.allocate_jacobian(op, x)
    @test A.colptr == A0.colptr && A.rowval == A0.rowval && iszero(nonzeros(A))
    fill!(nonzeros(A), 3.0)
    @test moved(jacobian!(A, op, x), ref, rows, cols) && residual(op, x) == r
    ref
end

@testset "nonlinear volume and mean on the facets of a continuous space" begin
    p = poisson_2d()
    dΛ = Measure(SkeletonTriangulation(p.model), 2)
    res(u, v) = ∫(∇(v) ⋅ ((1 + u * u) * ∇(u)))p.dΩ + ∫(0.3 * mean(v) * mean(u))dΛ
    jac(u, du, v) = ∫(∇(v) ⋅ ((1 + u * u) * ∇(du) + 2 * u * du * ∇(u)))p.dΩ + ∫(0.3 * mean(v) * mean(du))dΛ
    check_retarget(KernelOperator(res, jac, p.U, p.V), randx(p.U; scale=0.5))
end

@testset "a part by Gridap: assembled, matrix-free and LaggedAssembled" begin
    s = product_gradient_problem()                                                      # volume by Gridap, skeleton compiled
    op, x = fallback_op(KernelOperator, s.res, s.jac, s.p.U, s.p.V), randx(s.p.U)
    ref = check_retarget(op, x)
    mf = MatrixFreeJacobian(op); prepare!(mf, x)                                        # its part by Gridap stays in the dof numbering
    dx = randn(size(ref, 2))
    @test reldiff(mf * dx, ref * dx) < 1e-10
    @test_throws ArgumentError HK.preconditioner_setup(LaggedAssembled(LUSolver()), mf)
end

@testset "two fields on different subdomains, with their interface" begin
    s = two_subdomains(; n=(4, 4))
    Va, Vb = (TestFESpace(Ω, ReferenceFE(lagrangian, Float64, 1)) for Ω in (s.Ωa, s.Ωb))
    V, U = MultiFieldFESpace([Va, Vb]), MultiFieldFESpace([TrialFESpace(Va), TrialFESpace(Vb)])
    dΩa, dΩb, dΓ = Measure(s.Ωa, 2), Measure(s.Ωb, 2), Measure(InterfaceTriangulation(s.Ωa, s.Ωb), 2)
    a((a, b), (v, w)) = ∫(∇(v) ⋅ ∇(a))dΩa + ∫(∇(w) ⋅ ∇(b))dΩb + ∫((v.⁺ - w.⁻) * (a.⁺ - b.⁻))dΓ
    op = KernelOperator(a, (u, du, v) -> a(du, v), U, V)
    check_retarget(op, randx(U))
end

@testset "affine operator: matrix, Dirichlet lift and a part by Gridap" begin
    p = poisson_2d()
    dΩ1 = Measure(Triangulation(p.model, 1:10), 2)
    k = CellField(x -> 1 + x[1], p.Ω)
    op = fallback_op(AffineKernelOperator, (u, v) -> ∫(∇(v) ⋅ ∇(u))p.dΩ + ∫(∇(v) ⋅ ∇(k * u))dΩ1, v -> ∫(2.0 * v)p.dΩ, p.U, p.V)
    A, b = allocate_matrix_and_vector(op)
    assemble_matrix_and_vector!(A, b, op)
    A0, rows, cols = shuffled_target(A)
    HK.retarget!(op, A0, rows, cols)
    A1, b1 = allocate_matrix_and_vector(op)
    assemble_matrix_and_vector!(A1, b1, op)
    @test moved(A1, A, rows, cols)
    @test b1 == b
end

@testset "update: the target is kept with the pattern and lost with it" begin
    s = ip_poisson()
    p, x = s.p, randx(s.p.U)
    volume(u, du, v) = ∫(∇(v) ⋅ ∇(du))p.dΩ
    op = KernelOperator(p.res, volume, p.U, p.V)
    ref = jacobian(op, x)
    op2 = HK.update(op, p.res, (u, du, v) -> ∫(2.0 * (∇(v) ⋅ ∇(du)))p.dΩ)
    A0, rows, cols = shuffled_target(ref)
    HK.retarget!(op2, A0, rows, cols)                                                   # also for `op`, which shares the pattern
    @test HK.same_pattern(op2, op) && moved(jacobian(op, x), ref, rows, cols)
    @test moved(jacobian(op2, x), 2.0 * ref, rows, cols)
    op3 = HK.update(op, p.res, s.jac)                                                   # the skeleton changes the pattern
    @test !HK.same_pattern(op3, op) && jacobian(op3, x) ≈ jacobian(KernelOperator(p.res, s.jac, p.U, p.V), x)
end

@testset "errors, without changing the operator" begin
    p = poisson_2d()
    x = randx(p.U)
    op = KernelOperator(p.res, p.jac, p.U, p.V)
    ref = jacobian(op, x)
    A0, rows, cols = shuffled_target(ref)
    @test_throws ArgumentError HK.retarget!(op, A0, [rows[2]; rows[2:end]], cols)       # a row twice
    @test_throws ArgumentError HK.retarget!(op, spdiagm(size(A0)..., 0 => ones(10)), rows, cols)   # entries missing
    @test jacobian(op, x) == ref
    HK.retarget!(op, A0, rows, cols)
    @test_throws ArgumentError HK.retarget!(op, A0, rows, cols)                         # once per pattern
    c = (slaves=[1], masters=[[2]], weights=[[1.0]])
    @test_throws ArgumentError HK.retarget!(KernelOperator(p.res, p.jac, p.U, p.V; constraints=c), A0, rows, cols)
end
