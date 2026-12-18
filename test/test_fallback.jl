# Hybrid fallback: contributions the engine cannot translate are assembled by Gridap and added
# to the kernel's vector/matrix. Every case is checked against pure Gridap (tolerance TOL).

# A differential operator applied to a product with the unknown (∇(u*u)) makes Gridap ask for the
# cell-wise data of the probes: it gets the data of the real FE function/basis, wrapped so that the
# reader still sees the probe (`ProbeCellData`), builds its own arrays over it and the reader refuses
# them, so the integrals on that triangulation (not the whole weak form) go to Gridap: correct, with
# no speed-up on that triangulation. Skeleton integrals (jump/mean) are not a fallback case: see
# test_skeleton.jl.

@testset "differential operator on a product with the unknown: its triangulation to Gridap, the skeleton compiled" begin
    for order in (1, 2), simplex in (false, true)
        s = product_gradient_problem(; order, simplex)
        op = @test_logs (:warn, r"residual on a BodyFittedTriangulation of \d+ cells is assembled by Gridap") (:warn, r"Jacobian on a BodyFittedTriangulation of \d+ cells is assembled by Gridap") match_mode = :any KernelOperator(s.res, s.jac, s.p.U, s.p.V)
        @test !isempty(op.rgroups) && all(g -> g isa HK.SkeletonGroup, op.rgroups)   # the skeleton classes
        @test !isempty(op.jgroups) && all(g -> g isa HK.SkeletonGroup, op.jgroups)
        @test op.fallback.rtrians == [s.p.Ω] && op.fallback.jtrians == [s.p.Ω]
        c = check(s.res, s.jac, s.p.U, s.p.V, randx(s.p.U); op)
        @test c.res < TOL && c.jac < TOL
    end
end

@testset "fallback by triangulation: an untranslatable term on one measure leaves the other measures in the kernels" begin
    p = poisson_2d(; n=(6, 5), order=2)
    Γ = BoundaryTriangulation(p.model); dΓ = Measure(Γ, 4)
    Ω1 = Triangulation(p.model, 1:15); dΩ1 = Measure(Ω1, 4)
    # ∇(u*u) on the boundary (the probe data is moved to Γ through the glue) and on a part of Ω
    for (res, jac, fb) in (((u, v) -> ∫(∇(v) ⋅ ∇(u) - 2.0 * v)p.dΩ + ∫(v * (∇(u * u) ⋅ ∇(u)))dΓ,
                            (u, du, v) -> ∫(∇(v) ⋅ ∇(du))p.dΩ + ∫(v * (∇(du * u) ⋅ ∇(u) + ∇(u * u) ⋅ ∇(du)))dΓ, Γ),
                           ((u, v) -> ∫(∇(v) ⋅ ∇(u) - 2.0 * v)p.dΩ + ∫(∇(v) ⋅ ∇(u * u))dΩ1,
                            (u, du, v) -> ∫(∇(v) ⋅ ∇(du))p.dΩ + ∫(2.0 * (∇(v) ⋅ ∇(du * u)))dΩ1, Ω1))
        op = fallback_op(KernelOperator, res, jac, p.U, p.V)
        @test op.fallback.rtrians == [fb] && op.fallback.jtrians == [fb]
        @test length(op.rgroups) == 1 && op.rgroups[1].trian === p.Ω && length(op.jgroups) == 1
        c = check(res, jac, p.U, p.V, randx(p.U); op)
        @test c.res < TOL && c.jac < TOL
        # the same form again (update): groups and fallback triangulation kept, pattern reused
        op2 = fallback_op(update, op, res, jac)
        @test op2.fallback.rtrians == [fb] && op2.pattern === op.pattern
        c2 = check(res, jac, p.U, p.V, randx(p.U); op=op2)
        @test c2.res < TOL && c2.jac < TOL
    end
    # the whole form still goes to Gridap when the form itself cannot be evaluated on the probes
    @test_logs (:warn, r"whole residual is assembled by Gridap") match_mode = :any KernelOperator(
        (u, v) -> (u isa HK.ProbeField ? error("not on probes") : p.res(u, v)), p.jac, p.U, p.V)
end

@testset "fallback terms enlarge the sparsity pattern (the Gridap part couples neighbouring cells)" begin
    s = product_gradient_problem(; n=(6, 5), order=2)
    p = s.p
    op = fallback_op(KernelOperator, s.res, s.jac, p.U, p.V)
    op0 = KernelOperator(p.res, p.jac, p.U, p.V)
    x = randx(p.U)
    Ak = Algebra.jacobian(op, x)
    Ag = Algebra.jacobian(gridap_op((; s.res, s.jac, p.U, p.V)), x)
    @test nnz(Ak) > nnz(HK.sparsity_pattern(op0)) && reldiff(Ak, Ag) < TOL
    # the fallback part of the Jacobian (here the whole Jacobian) in a matrix with its own pattern
    Afb = HK.fallback_pattern(op.fallback, p.U, p.V, s.jac)
    HK.fallback_jacobian!(Afb, op, x)
    @test reldiff(Afb, Ag) < TOL
end

@testset "residual-only fallback (unsupported term in the residual, none in the Jacobian)" begin
    p = poisson_2d(; order=2)
    extra(u, v) = ∫(∇(v) ⋅ ∇(u * u))p.dΩ
    res(u, v) = p.res(u, v) + extra(u, v)
    jac = p.jac
    op = @test_logs (:warn, r"residual on a BodyFittedTriangulation of \d+ cells is assembled by Gridap") KernelOperator(res, jac, p.U, p.V)
    @test op.fallback.rtrians == [p.Ω] && isempty(op.fallback.jtrians)
    @test isempty(op.rgroups) && !isempty(op.jgroups)
    fb = only(HK.work_summary(op).fallback)                  # where and why, kept in the operator
    @test fb.kind === :residual && occursin("$(num_cells(p.Ω)) cells", fb.location) && !startswith(fb.why, "HyperFEMKernels")
    c = check(res, jac, p.U, p.V, randx(p.U); op)
    @test c.res < TOL && c.jac < TOL
    # residual without the fallback term and with: the difference is that term
    x = randx(p.U)
    b1 = Algebra.residual(op, x); b0 = Algebra.residual(KernelOperator(p.res, p.jac, p.U, p.V), x)
    bx = Algebra.residual(gridap_op((; res=extra, jac=p.jac, p.U, p.V)), x)
    @test reldiff(b1 - b0, bx) < TOL
end

@testset "matrix-free Jacobian includes the Gridap part" begin
    s = product_gradient_problem(; n=(6, 5), order=2)
    p = s.p; res = s.res; jac = s.jac
    op = fallback_op(KernelOperator, res, jac, p.U, p.V)
    x = randx(p.U); dx = randn(num_free_dofs(p.U))
    A = Algebra.jacobian(op, x)
    mf = MatrixFreeJacobian(op); prepare!(mf, x)
    @test reldiff(mf * dx, A * dx) < 1e-11
end

@testset "update keeps the pattern when the fallback triangulations do not change" begin
    p = poisson_2d(; order=2)
    mk(α) = ((u, v) -> ∫(∇(v) ⋅ ∇(u) + α * (∇(v) ⋅ ∇(u * u)))p.dΩ, (u, du, v) -> ∫(∇(v) ⋅ ∇(du) + 2α * (∇(v) ⋅ ∇(du * u)))p.dΩ)
    r1, j1 = mk(1.0); r2, j2 = mk(2.0)
    op1 = fallback_op(KernelOperator, r1, j1, p.U, p.V)
    op2 = fallback_op(update, op1, r2, j2)
    @test op2.pattern === op1.pattern
    c = check(r2, j2, p.U, p.V, randx(p.U); op=op2)
    @test c.res < TOL && c.jac < TOL
    # a fallback appearing in update: pattern recomputed
    op3 = fallback_op(update, KernelOperator(p.res, p.jac, p.U, p.V), r2, j2)
    @test op3.pattern !== op1.pattern
    c3 = check(r2, j2, p.U, p.V, randx(p.U); op=op3)
    @test c3.res < TOL && c3.jac < TOL
end

@testset "a field on cells of another dimension (a multiplier on the boundary): the whole form is assembled by Gridap" begin
    model = CartesianDiscreteModel((0, 1, 0, 1), (6, 4))
    Ω = Triangulation(model); dΩ = Measure(Ω, 2)
    Γ = BoundaryTriangulation(model; tags=[7]); dΓ = Measure(Γ, 2)
    V = TestFESpace(model, ReferenceFE(lagrangian, Float64, 1)); U = TrialFESpace(V)
    M = TestFESpace(Γ, ReferenceFE(lagrangian, Float64, 1)); L = TrialFESpace(M)
    X = MultiFieldFESpace([U, L]); Y = MultiFieldFESpace([V, M])
    mk(α) = (((u, λ), (v, μ)) -> ∫(∇(v) ⋅ ∇(u) - v)dΩ + ∫(μ * u + v * λ - α * μ)dΓ,
             ((u, λ), (du, dλ), (v, μ)) -> ∫(∇(v) ⋅ ∇(du))dΩ + ∫(μ * du + v * dλ)dΓ)
    op = fallback_op(KernelOperator, mk(1.0)..., X, Y)
    @test HK.work_summary(op).regions == 0 && length(HK.work_summary(op).fallback) == 2
    @test occursin("2 parts assembled by Gridap", sprint(show, op))
    x = randx(X)
    c = check(mk(1.0)..., X, Y, x; op)
    @test c.res < TOL && c.jac < TOL
    op2 = fallback_op(update, op, mk(2.0)...)
    c2 = check(mk(2.0)..., X, Y, x; op=op2)
    @test c2.res < TOL && c2.jac < TOL
    opm = fallback_op((a...) -> KernelOperator(a...; jacobian=:matrixfree), mk(1.0)..., X, Y)
    mf = MatrixFreeJacobian(opm); prepare!(mf, x); dx = randn(length(x))
    @test reldiff(mf * dx, Algebra.jacobian(op, x) * dx) < TOL
    fm(α) = ((u, λ),) -> ∫(u * u)dΩ + ∫(α * (λ * u))dΓ         # a functional of them: summed entirely by Gridap, also after `update`
    J = @test_logs (:warn, r"another dimension") KernelFunctional(fm(1.0), X)
    @test J.fallback == Any[:all] && J(x) ≈ sum(fm(1.0)(FEFunction(X, x)))
    J2 = @test_logs (:warn, r"another dimension") update(J, fm(2.0))
    @test J2(x) ≈ sum(fm(2.0)(FEFunction(X, x)))
end

@testset "fields on other cells, or on the same cells in another order: compiled by regions, also a functional of them" begin
    model = CartesianDiscreteModel((0, 1, 0, 1), (8, 6))
    # as many cells as the first field, but other cells or the same cells in another order (they gave a wrong matrix
    # without warning before the fields were numbered by regions)
    for (c1, c2, cc) in ((1:30, 10:39, 10:30), (1:48, reverse(1:48), 1:48))
        Ωa = Triangulation(model, collect(c1)); Ωb = Triangulation(model, collect(c2)); dΩc = Measure(Triangulation(model, collect(cc)), 4)
        W1 = TestFESpace(Ωa, ReferenceFE(lagrangian, Float64, 1)); W2 = TestFESpace(Ωb, ReferenceFE(lagrangian, Float64, 1))
        Xc = MultiFieldFESpace([TrialFESpace(W1), TrialFESpace(W2)]); Yc = MultiFieldFESpace([W1, W2])
        rc((u, p), (v, q)) = ∫(u * v + q * u + v * p + 2.0 * (q * p) - v)dΩc
        jc(_, (du, dp), (v, q)) = ∫(du * v + q * du + v * dp + 2.0 * (q * dp))dΩc
        opc = KernelOperator(rc, jc, Xc, Yc)
        @test isempty(opc.fallback.rtrians) && isempty(opc.fallback.jtrians)
        xc = randx(Xc)
        cc_ = check(rc, jc, Xc, Yc, xc; op=opc)
        @test cc_.res < TOL && cc_.jac < TOL
        fc(xh) = ∫(xh[1] * xh[2])dΩc                # a KernelFunctional on the same space: compiled by regions, no warning
        J = @test_logs KernelFunctional(fc, Xc)
        @test isempty(J.fallback) && isapprox(J(xc), sum(fc(FEFunction(Xc, xc))); rtol=TOL)
        if length(cc) < length(c2)                  # field 1 integrated on cells where its space is not defined: that
            dΩb = Measure(Ωb, 4)                    # integral is summed by Gridap, which takes the field as zero there
            fz(xh) = ∫(xh[1] * xh[1] + xh[2])dΩb + ∫(xh[2] * xh[2])dΩc
            Jz = @test_logs (:warn, r"^(?!.*work_summary).*takes the field as zero"s) match_mode = :any KernelFunctional(fz, Xc)
            @test length(Jz.fallback) == 1 && isapprox(Jz(xc), sum(fz(FEFunction(Xc, xc))); rtol=TOL)
        end
    end
    # fields on different subdomains that the kernels cannot number by regions (Raviart–Thomas with scaled dofs on
    # triangles): the whole functional is summed by Gridap
    tri = simplexify(CartesianDiscreteModel((0, 1, 0, 1), (6, 4)))
    Ωa = Triangulation(tri, collect(1:20)); Ωb = Triangulation(tri, collect(15:48)); dΩa, dΩb = Measure(Ωa, 2), Measure(Ωb, 2)
    Xr = MultiFieldFESpace([TrialFESpace(TestFESpace(Ωa, ReferenceFE(raviart_thomas, Float64, 0); conformity=:HDiv, scale_dof=true)),
                            TrialFESpace(TestFESpace(Ωb, ReferenceFE(lagrangian, Float64, 1)))])
    fr((u, p),) = ∫(u ⋅ u)dΩa + ∫(p * p)dΩb
    Jr = @test_logs (:warn, r"whole functional.*scaled dofs") KernelFunctional(fr, Xr)
    xr = randx(Xr)
    @test Jr.fallback == Any[:all] && isapprox(Jr(xr), sum(fr(FEFunction(Xr, xr))); rtol=TOL)
end

# A measure on a triangulation without cells (e.g. a tag with no faces; in the future, a part of a distributed mesh
# without those cells): its integrals add nothing, so they are skipped. They are not a fallback, they do not cost the
# operator its pattern by field blocks (a fallback anywhere in the Jacobian reserves every block), and they keep the
# type of a functional.
@testset "integrals on triangulations without cells: skipped, not a fallback" begin
    model = CartesianDiscreteModel((0, 1, 0, 1), (6, 5))
    Ω = Triangulation(model); dΩ = Measure(Ω, 2)
    Ωe = Triangulation(model, Int[]); dΩe = Measure(Ωe, 2)     # no cells
    dΓe = Measure(BoundaryTriangulation(model, Int[]), 2)      # no faces
    Vu = TestFESpace(model, ReferenceFE(lagrangian, VectorValue{2,Float64}, 1), dirichlet_tags="boundary")
    Vp = TestFESpace(model, ReferenceFE(lagrangian, Float64, 1)); Up = TrialFESpace(Vp)
    V = MultiFieldFESpace([Vu, Vp]); U = MultiFieldFESpace([TrialFESpace(Vu, VectorValue(0.1, 0.0)), Up])
    f = VectorValue(1.0, 2.0)
    # Stokes P1–P1: no pressure–pressure block, unless the empty integral reserved it
    res((u, p), (v, q)) = ∫(∇(v) ⊙ ∇(u) - (∇ ⋅ v) * p + q * (∇ ⋅ u) - v ⋅ f)dΩ + ∫(q * p)dΩe + ∫(v ⋅ f)dΓe
    jac(_, (du, dp), (v, q)) = ∫(∇(v) ⊙ ∇(du) - (∇ ⋅ v) * dp + q * (∇ ⋅ du))dΩ + ∫(q * dp)dΩe
    x = randx(U)
    op = @test_logs KernelOperator(res, jac, U, V)              # no warning
    @test isempty(HK.work_summary(op).fallback)
    uh = FEFunction(U, x)
    Ag = assemble_matrix((du, dv) -> jac(uh, du, dv), U, V)    # Gridap's pattern: no pressure–pressure block
    A = jacobian(op, x)
    @test A.colptr == Ag.colptr && A.rowval == Ag.rowval
    c = check(res, jac, U, V, x; op)
    @test c.res < TOL && c.jac < TOL
    # every integral empty: zero residual and an empty matrix
    ope = @test_logs KernelOperator((x, y) -> ∫(y[2] * x[2])dΩe, (_, d, y) -> ∫(y[2] * d[2])dΩe, U, V)
    @test iszero(residual(ope, x)) && nnz(jacobian(ope, x)) == 0
    # AffineKernelOperator: same matrix and vector as Gridap's AffineFEOperator
    a((u, p), (v, q)) = ∫(∇(v) ⊙ ∇(u) - (∇ ⋅ v) * p + q * (∇ ⋅ u))dΩ + ∫(q * p)dΩe
    l((v, q)) = ∫(v ⋅ f)dΩ + ∫(v ⋅ f)dΓe
    opa = @test_logs AffineKernelOperator(a, l, U, V)
    Aa, ba = allocate_matrix_and_vector(opa); assemble_matrix_and_vector!(Aa, ba, opa)
    ref = AffineFEOperator(a, l, U, V)
    @test reldiff(Aa, get_matrix(ref)) < TOL && reldiff(ba, get_vector(ref)) < TOL
    # a space without cells: `update` keeps the operator in the kernels (no regions is not a whole-form fallback)
    V0 = TestFESpace(Ωe, ReferenceFE(lagrangian, Float64, 1)); U0 = TrialFESpace(V0)
    r0(u, v) = ∫(∇(v) ⋅ ∇(u) - v)dΩe; j0(u, du, v) = ∫(∇(v) ⋅ ∇(du))dΩe
    op0 = @test_logs KernelOperator(r0, j0, U0, V0)
    op1 = @test_logs HK.update(op0, r0, j0)
    @test isempty(HK.work_summary(op1).fallback) && HK.same_pattern(op1, op0)
    for o in (op0, op1)     # no regions: empty residual and matrices
        @test (size(residual(o, Float64[])), size(jacobian(o, Float64[])), size(allocate_jacobian(o, Float64[]))) == ((0,), (0, 0), (0, 0))
    end
    # a functional keeps the type of an integral on a triangulation without cells, as Gridap
    Vc = TestFESpace(model, ReferenceFE(lagrangian, Float64, 1); vector_type=Vector{ComplexF64}); Uc = TrialFESpace(Vc)
    fc(u) = ∫(real ∘ (u * (conj ∘ u)))dΩ + ∫(u * u)dΩe
    xc = randn(ComplexF64, num_free_dofs(Uc))
    Jc = @test_logs KernelFunctional(fc, Uc)
    gc = sum(fc(FEFunction(Uc, xc)))
    @test gc isa ComplexF64
    @test Jc(xc) isa ComplexF64
    @test isapprox(Jc(xc), gc; rtol=TOL)
    # `update` keeps ComplexF64 with the empty integral and gives Float64 without it, as a new functional
    fc0(u) = ∫(real ∘ (u * (conj ∘ u)))dΩ
    @test HK.update(Jc, fc)(xc) isa ComplexF64
    @test HK.update(Jc, fc0)(xc) isa Float64
    # extrema: an empty integral adds no point; with every integral empty, the neutral element (Inf / -Inf)
    xp = randx(Up)
    @test KernelFunctional(u -> ∫(u)dΩe, Up; reduce=:min)(xp) == Inf && KernelFunctional(u -> ∫(u)dΩe, Up; reduce=:max)(xp) == -Inf
    @test KernelFunctional(u -> ∫(u)dΩ + ∫(u)dΩe, Up; reduce=:min)(xp) == KernelFunctional(u -> ∫(u)dΩ, Up; reduce=:min)(xp)
    # BlockJacobi on a matrix-free Jacobian with every integral empty: a clear error
    mf = HK.MatrixFreeJacobian(KernelOperator((u, v) -> ∫(∇(v) ⋅ ∇(u))dΩ, (u, du, v) -> ∫(v * du)dΩe, Up, Vp; jacobian=:matrixfree))
    HK.prepare!(mf, xp)
    @test_throws "integrals in the kernels" HK.preconditioner_setup(HK.BlockJacobi(), mf)
end
