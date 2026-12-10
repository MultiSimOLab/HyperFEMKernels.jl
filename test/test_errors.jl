@testset "clear errors for unsupported inputs" begin
    p = poisson_2d()
    # weak form that does not return integrals
    @test_throws ErrorException KernelOperator((u, v) -> 1.0, p.jac, p.U, p.V)
    # mismatched number of fields
    c = coupled_3d()
    @test_throws ErrorException KernelOperator(c.res, c.jac, c.U, p.V)
    # a term without test function (also inside a sum), or a Jacobian term without test or trial function
    @test_throws ArgumentError KernelOperator((u, v) -> ∫(u * v + u * u)p.dΩ, p.jac, p.U, p.V)
    @test_throws ArgumentError KernelOperator(p.res, (u, du, v) -> ∫(u * du)p.dΩ, p.U, p.V)
    @test_throws ArgumentError KernelOperator(p.res, (u, du, v) -> ∫(∇(du) ⋅ ∇(v) + u * v)p.dΩ, p.U, p.V)
    @test_throws ArgumentError update(KernelOperator(p.res, p.jac, p.U, p.V), (u, v) -> ∫(u * u)p.dΩ, p.jac)
    # fields on different background models (#94): Gridap refuses them; the kernels gave a wrong result
    mB = CartesianDiscreteModel((0, 2, 0, 2), (5, 4)); dB = Measure(Triangulation(mB), 2)
    VB = TestFESpace(mB, ReferenceFE(lagrangian, Float64, 1)); UB = TrialFESpace(VB)
    X = MultiFieldFESpace([p.U, UB]); Y = MultiFieldFESpace([p.V, VB])
    @test_throws ArgumentError KernelOperator(((u, q), (v, w)) -> ∫(∇(v) ⋅ ∇(u))p.dΩ + ∫(q * w)dB,
                                              ((u, q), (du, dq), (v, w)) -> ∫(∇(v) ⋅ ∇(du))p.dΩ + ∫(dq * w)dB, X, Y)
    @test_throws ArgumentError KernelFunctional(((u, q),) -> ∫(u * u)p.dΩ + ∫(q * q)dB, X)
    # a measure on mB: Gridap's check when the form is read (`check_form_models` if Gridap's checks are off)
    @test_throws Exception KernelOperator((u, v) -> ∫(∇(v) ⋅ ∇(u))dB, (u, du, v) -> ∫(∇(v) ⋅ ∇(du))dB, p.U, p.V)
end

@testset "check reports relative differences" begin
    p = poisson_2d()
    c = check(p.res, p.jac, p.U, p.V, randx(p.U))
    @test c.res < TOL && c.jac < TOL
    wrong(u, v) = ∫(2.0 * ∇(v) ⋅ ∇(u))p.dΩ
    c2 = check(wrong, p.jac, p.U, p.V, randx(p.U); op=KernelOperator(p.res, p.jac, p.U, p.V))
    @test c2.res > 0.1
end

@testset "clear errors: nthreads, an unprepared matrix-free Jacobian; what work_summary reports" begin
    p = poisson_2d()
    @test_throws ArgumentError KernelOperator(p.res, p.jac, p.U, p.V; nthreads=0)
    op = KernelOperator(p.res, p.jac, p.U, p.V; jacobian=:matrixfree)
    mf = allocate_jacobian(op, zeros(num_free_dofs(p.U)))     # reexported from Gridap.Algebra
    @test_throws ErrorException mf * ones(size(mf, 2))           # not prepared: an error, not zeros
    w = HK.work_summary(op)
    @test w.value_type === Float64 && w.regions == 1 && isempty(w.fallback) && all(g -> g.region == 1, w.groups)
    @test occursin("KernelOperator(1 field", sprint(show, op))
    @test all(n -> Base.isexported(HyperFEMKernels, n), (:residual!, :jacobian!, :allocate_residual, :allocate_jacobian))
    # boolean switches: the accepted spellings, and a warning for another value
    @test withenv(() -> HK.env_flag("HFK_TEST_FLAG", false), "HFK_TEST_FLAG" => "on")
    @test !withenv(() -> HK.env_flag("HFK_TEST_FLAG", true), "HFK_TEST_FLAG" => "False")
    @test (@test_logs (:warn, r"not a boolean") withenv(() -> HK.env_flag("HFK_TEST_FLAG", true), "HFK_TEST_FLAG" => "maybe"))
end
