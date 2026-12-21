# `retarget!`: the Jacobian assembled into matrices with another numbering and more entries (the local matrix of a
# distributed one). Every case is compared, entry by entry, with the matrix of the same forms before `retarget!`: volume
# (uniform cells and general ones), boundary, skeleton, several fields, fields on different subdomains, complex spaces and
# the parts assembled by Gridap. Also the affine operator (matrix, load and Dirichlet lift), `update` and the errors.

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
same_index_arrays(A, B) = size(A) == size(B) && A.colptr == B.colptr && A.rowval == B.rowval
"`A` holds the entries of `ref` at `(rows, cols)` and nothing else."
moved(A, ref, rows, cols) = A[rows, cols] == ref && sum(abs, nonzeros(A)) ≈ sum(abs, nonzeros(ref))

"Residual and Jacobian of `op` before and after `retarget!`, on a matrix with arbitrary previous values."
function check_retarget(op, x)
    ref, r = jacobian(op, x), residual(op, x)
    A0, rows, cols = shuffled_target(HK.sparsity_pattern(op))
    @test HK.retarget!(op, A0, rows, cols) === op
    @test same_index_arrays(HK.sparsity_pattern(op), A0) && iszero(nonzeros(HK.sparsity_pattern(op)))
    A = Algebra.allocate_jacobian(op, x)
    @test same_index_arrays(A, A0) && iszero(nonzeros(A)) && eltype(A) == eltype(ref)
    fill!(nonzeros(A), 3.0)
    jacobian!(A, op, x)
    @test moved(A, ref, rows, cols)
    @test residual(op, x) == r
    @test_throws ErrorException jacobian!(ref, op, x)       # a matrix of the old structure is rejected
    A0, rows, cols
end

@testset "volume, boundary, skeleton and several fields" begin
    p = poisson_2d(; n=(6, 5), order=2)
    check_retarget(KernelOperator(p.res, p.jac, p.U, p.V), randx(p.U))                 # uniform cells
    e = elasticity_3d()
    check_retarget(KernelOperator(e.res, e.jac, e.U, e.V; nthreads=4), randx(e.U))     # general cells
    c = coupled_3d()
    check_retarget(KernelOperator(c.res, c.jac, c.U, c.V), randx(c.U))
    s = ip_poisson(; order=2)
    dΓ = Measure(BoundaryTriangulation(s.p.model), 4)
    jac(u, du, v) = s.jac(u, du, v) + ∫(v * du * u)dΓ
    op = KernelOperator((u, v) -> s.res(u, v) + ∫(0.5 * v * u * u)dΓ, jac, s.p.U, s.p.V)
    @test length(op.skel) == 1 && isempty(op.fallback.jtrians)
    check_retarget(op, randx(s.p.U))
end

@testset "fields on different subdomains, with their interface" begin
    s = two_subdomains()
    reffe = ReferenceFE(lagrangian, Float64, 1)
    Va, Vb = TestFESpace(s.Ωa, reffe), TestFESpace(s.Ωb, reffe)
    V = MultiFieldFESpace([Va, Vb]); U = MultiFieldFESpace([TrialFESpace(Va), TrialFESpace(Vb)])
    dΩa, dΩb = Measure(s.Ωa, 2), Measure(s.Ωb, 2)
    dΓ = Measure(InterfaceTriangulation(s.Ωa, s.Ωb), 2)
    res((a, b), (v, w)) = ∫(∇(v) ⋅ ∇(a) + v * a * a)dΩa + ∫(∇(w) ⋅ ∇(b) + w * b)dΩb + ∫((v.⁺ - w.⁻) * (a.⁺ - b.⁻))dΓ
    jac((a, b), (da, db), (v, w)) = ∫(∇(v) ⋅ ∇(da) + 2.0 * v * a * da)dΩa + ∫(∇(w) ⋅ ∇(db) + w * db)dΩb +
                                    ∫((v.⁺ - w.⁻) * (da.⁺ - db.⁻))dΓ
    op = KernelOperator(res, jac, U, V)
    @test length(op.regions) == 2 && !isempty(op.skel) && isempty(op.fallback.jtrians)
    check_retarget(op, randx(U))
end

@testset "complex spaces" begin
    p = poisson_2d()
    V = TestFESpace(p.model, ReferenceFE(lagrangian, Float64, 1); dirichlet_tags="boundary", vector_type=Vector{ComplexF64})
    U = TrialFESpace(V, 1.0 + 2.0im)
    op = KernelOperator((u, v) -> ∫(∇(v) ⋅ ∇(u) - (2.0 + 0.1im) * (v * u))p.dΩ,
                        (u, du, v) -> ∫(∇(v) ⋅ ∇(du) - (2.0 + 0.1im) * (v * du))p.dΩ, U, V)
    check_retarget(op, randn(ComplexF64, num_free_dofs(U)))
end

@testset "parts assembled by Gridap" begin
    s = product_gradient_problem(; order=2)                                             # volume by Gridap, skeleton compiled
    op = fallback_op(KernelOperator, s.res, s.jac, s.p.U, s.p.V)
    @test !isempty(op.fallback.jtrians) && !isempty(op.jgroups)
    check_retarget(op, randx(s.p.U))
    c = coupled_3d()                                                                    # everything by Gridap, two fields
    jac(u, du, v) = first(du) isa HK.ProbeField ? error("not on probes") : c.jac(u, du, v)
    op = fallback_op(KernelOperator, c.res, jac, c.U, c.V)
    @test !isempty(op.fallback.jtrians) && isempty(op.jgroups)
    check_retarget(op, randx(c.U))
end

@testset "affine operator: matrix, load and Dirichlet lift, compiled and by Gridap" begin
    p = poisson_2d(; n=(6, 5), order=2)
    Ω1 = Triangulation(p.model, 1:15); dΩ1 = Measure(Ω1, 4)
    k = CellField(x -> 1 + x[1], p.Ω)
    a(u, v) = ∫(∇(v) ⋅ ∇(u))p.dΩ
    a_fb(u, v) = a(u, v) + ∫(∇(v) ⋅ ∇(k * u))dΩ1
    l(v) = ∫(2.0 * v)p.dΩ
    for (form, make) in ((a, AffineKernelOperator), (a_fb, (args...) -> fallback_op(AffineKernelOperator, args...)))
        op = make(form, l, p.U, p.V)
        @test isempty(op.op.fallback.jtrians) == (form === a)
        A, b = allocate_matrix_and_vector(op)
        assemble_matrix_and_vector!(A, b, op)
        A0, rows, cols = shuffled_target(A)
        @test HK.retarget!(op, A0, rows, cols) === op
        A1, b1 = allocate_matrix_and_vector(op)
        assemble_matrix_and_vector!(A1, b1, op)
        @test moved(A1, A, rows, cols) && b1 == b
        A2 = similar(A1); assemble_matrix!(A2, op)
        @test A2 == A1
        op2 = HK.update(op, v -> ∫(3.0 * v)p.dΩ)                                        # a new load keeps the target
        assemble_matrix_and_vector!(A2, b1, op2)
        @test HK.same_pattern(op2, op) && A2 == A1 && b1 != b
    end
end

@testset "update: the target is kept with the pattern and lost with it" begin
    s = ip_poisson(; order=2)
    p, x = s.p, randx(s.p.U)
    form(c) = (u, du, v) -> ∫(c * (∇(v) ⋅ ∇(du)))p.dΩ + ∫(10.0 * jump(v) * jump(du))s.dΛ
    res(u, v) = ∫(∇(v) ⋅ ∇(u))p.dΩ
    volume(u, du, v) = ∫(∇(v) ⋅ ∇(du))p.dΩ
    ref(jac) = jacobian(KernelOperator(res, jac, p.U, p.V), x)
    op = KernelOperator(res, form(1.0), p.U, p.V)
    op3 = HK.update(op, res, (u, du, v) -> form(3.0)(u, du, v) + ∫(v * du)p.dΩ)     # other groups, the same pattern
    @test HK.same_pattern(op3, op) && op3.jgroups !== op.jgroups
    A0, rows, cols = shuffled_target(HK.sparsity_pattern(op))
    HK.retarget!(op3, A0, rows, cols)                       # every operator that shares the pattern, also the facets of `op`
    op2 = HK.update(op, res, form(2.0))
    A = Algebra.allocate_jacobian(op, x)
    for (o, jac) in ((op, form(1.0)), (op2, form(2.0)))
        @test HK.same_pattern(o, op3) && moved(jacobian!(A, o, x), ref(jac), rows, cols)
    end
    # another pattern: the numbering of the spaces again, until the next `retarget!`
    op0 = KernelOperator(res, volume, p.U, p.V)
    B0, rows, cols = shuffled_target(HK.sparsity_pattern(op0))
    HK.retarget!(op0, B0, rows, cols)
    op4 = HK.update(op0, res, form(1.0))
    @test !HK.same_pattern(op4, op0) && jacobian(op4, x) ≈ ref(form(1.0))
    check_retarget(op4, x)
end

@testset "errors, without changing the operator" begin
    p = poisson_2d()
    x = randx(p.U)
    op = KernelOperator(p.res, p.jac, p.U, p.V)
    ref = jacobian(op, x)
    A0, rows, cols = shuffled_target(ref)
    twice = copy(rows); twice[1] = twice[2]
    zeroed = copy(cols); zeroed[1] = 0
    missing_entry = dropzeros!((B = copy(A0); B[rows[1], cols[1]] = 0.0; B))
    @test_throws DimensionMismatch HK.retarget!(op, A0, rows[2:end], cols)
    @test_throws ArgumentError HK.retarget!(op, A0, twice, cols)
    @test_throws ArgumentError HK.retarget!(op, A0, rows .+ 100, cols)
    @test_throws ArgumentError HK.retarget!(op, A0, rows, zeroed)                       # a dof with entries
    @test_throws ArgumentError HK.retarget!(op, missing_entry, rows, cols)
    @test jacobian(op, x) == ref
    HK.retarget!(op, A0, rows, cols)
    @test_throws ArgumentError HK.retarget!(op, A0, rows, cols)                         # once per pattern
    @test_throws ArgumentError check(p.res, p.jac, p.U, p.V, x; op)
    @test_throws ArgumentError HK.retarget!(KernelOperator(p.res, p.jac, p.U, p.V; jacobian=:matrixfree), A0, rows, cols)
    @test_throws ArgumentError HK.retarget!(AffineKernelOperator(nothing, v -> ∫(v)p.dΩ, p.U, p.V), A0, rows, cols)
    c = (slaves=[1], masters=[[2]], weights=[[1.0]])
    @test_throws ArgumentError HK.retarget!(KernelOperator(p.res, p.jac, p.U, p.V; constraints=c), A0, rows, cols)
end
