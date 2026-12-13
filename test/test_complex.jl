# Complex-valued FE spaces (real shape functions, `vector_type = Vector{ComplexF64}`): the residual and the Jacobian
# split real and imaginary parts and reuse the real kernels (`complex.jl`). Checked against Gridap on a Helmholtz
# problem with a complex wavenumber, complex Robin and Dirichlet data (volume: uniform Jacobian groups; boundary:
# the general path), a complex number outside the integral, `conj` on the test function (Gridap's bilinear
# convention), `update` with another wavenumber, no allocations; a complex vector field on triangles (matrix
# products with interleaved parts, point by point, several cell shapes); complex data reduced to real values in a
# real form; the linear-map shortcut and the factorised Jacobian with complex values (data, a PML tensor, the
# linearity guard); skeleton integrals in one region (interior penalty) and interfaces between fields on different
# subdomains (a field absent on a side is a complex zero); the unknown captured with complex values; harmonic
# elastodynamics in 3D with a complex modulus; and the clear errors of what is not compiled for complex spaces yet.

jac_paths(op) = [g.path for g in HK.work_summary(op).groups if g.kind === :jacobian]

function helmholtz_complex(; n=4, order=2, k=(2π * 2) * (1 - 0.02im))
    model = CartesianDiscreteModel((0, 1, 0, 1), (n, n))
    labels = get_face_labeling(model)
    add_tag_from_tags!(labels, "dirichlet", [1, 3, 7])
    add_tag_from_tags!(labels, "robin", [2, 4, 5, 6, 8])
    Ω = Triangulation(model); dΩ = Measure(Ω, 2order + 2)
    Γ = BoundaryTriangulation(model; tags="robin"); dΓ = Measure(Γ, 2order + 2); nΓ = get_normal_vector(Γ)
    d = VectorValue(cos(π / 6), sin(π / 6))
    pex(x) = exp(-im * k * (d ⋅ x)); ∇pex(x) = (-im * k * exp(-im * k * (d ⋅ x))) * d
    V = TestFESpace(model, ReferenceFE(lagrangian, Float64, order); dirichlet_tags="dirichlet", vector_type=Vector{ComplexF64})
    U = TrialFESpace(V, pex)
    g = (CellField(∇pex, Γ) ⋅ nΓ) + (im * k) * CellField(pex, Γ)
    forms(k2, jk) = ((p, q) -> ∫(∇(q) ⋅ ∇(p) - k2 * (q * p))dΩ + ∫(jk * (q * p))dΓ - ∫(q * g)dΓ,
                     (p, dp, q) -> ∫(∇(q) ⋅ ∇(dp) - k2 * (q * dp))dΩ + ∫(jk * (q * dp))dΓ)
    # the Robin number outside the integral: Gridap gives a number inside a boundary integral as data per face (an
    # auxiliary array it evaluates, which allocates, also on real spaces); outside it is a parameter of the kernels
    forms_out(k2, jk) = ((p, q) -> ∫(∇(q) ⋅ ∇(p) - k2 * (q * p))dΩ + jk * ∫(q * p)dΓ - ∫(q * g)dΓ,
                         (p, dp, q) -> ∫(∇(q) ⋅ ∇(dp) - k2 * (q * dp))dΩ + jk * ∫(q * dp)dΓ)
    (; model, Ω, dΩ, Γ, dΓ, U, V, k, forms, forms_out)
end

@testset "Helmholtz with complex values equals Gridap" begin
    h = helmholtz_complex()
    res, jac = h.forms(h.k^2, im * h.k)
    op = KernelOperator(res, jac, h.U, h.V)
    @test any(HK.is_uniform, op.jgroups)                     # the volume Jacobian takes the uniform path
    @test eltype(zero_initial_guess(op)) == ComplexF64
    x = randn(ComplexF64, num_free_dofs(h.U))
    @test eltype(Algebra.allocate_residual(op, x)) == ComplexF64 && eltype(Algebra.allocate_jacobian(op, x)) == ComplexF64
    c = check(res, jac, h.U, h.V, x; op)
    @test c.res < TOL && c.jac < TOL
    HK.UNIFORM_CELLS[] = false                                # the general path of the same groups
    try
        c0 = check(res, jac, h.U, h.V, x; op)
        @test c0.res < TOL && c0.jac < TOL
    finally
        HK.UNIFORM_CELLS[] = true
    end
    # a complex number outside the integral, and `conj` on the test function (no effect: bilinear convention)
    k2, jk = h.k^2, im * h.k
    res2(p, q) = ∫(∇(q) ⋅ ∇(p))h.dΩ - k2 * ∫((conj ∘ q) * p)h.dΩ + jk * ∫(q * p)h.dΓ
    jac2(p, dp, q) = ∫(∇(q) ⋅ ∇(dp))h.dΩ - k2 * ∫((conj ∘ q) * dp)h.dΩ + jk * ∫(q * dp)h.dΓ
    c2 = check(res2, jac2, h.U, h.V, x)
    @test c2.res < TOL && c2.jac < TOL
end

@testset "complex: update with another wavenumber, no allocations" begin
    h = helmholtz_complex()
    op = KernelOperator(h.forms_out(h.k^2, im * h.k)..., h.U, h.V; nthreads=1)
    k = 1.3 * h.k
    @test all(==(:linear_maps), jac_paths(op))
    HK.reset_counters!()
    op2 = update(op, h.forms_out(k^2, im * k)...)
    @test HK.counters()[:update_fast] == 1                   # the same structure: compiled code reused
    @test HK.counters()[:codegen] == 0 && HK.counters()[:linear_maps_evaluated] > 0
    @test all(==(:linear_maps), jac_paths(op2))
    x = randn(ComplexF64, num_free_dofs(h.U))
    c = check(h.forms_out(k^2, im * k)..., h.U, h.V, x; op=op2)
    @test c.res < TOL && c.jac < TOL
    @test all(a -> a.bytes == 0, allocations(op2, x))
    A = Algebra.allocate_jacobian(op2, x); jacobian!(A, op2, x)
    @test (@allocated jacobian!(A, op2, x)) == 0
end

@testset "complex vector field on triangles: products, point by point, several cell shapes" begin
    model = simplexify(CartesianDiscreteModel((0, 1, 0, 1), (3, 3)))
    dΩ = Measure(Triangulation(model), 4)
    V = TestFESpace(model, ReferenceFE(lagrangian, VectorValue{2,Float64}, 2); dirichlet_tags="boundary",
                    vector_type=Vector{ComplexF64})
    U = TrialFESpace(V, VectorValue(0.0, 0.0))
    k2 = (6.0 - 0.3im)^2
    res(u, v) = ∫(∇(v) ⊙ ∇(u) - k2 * (v ⋅ u) - v ⋅ VectorValue(1.0 + 0.0im, 1.0im))dΩ
    jac(u, du, v) = ∫(∇(v) ⊙ ∇(du) - k2 * (v ⋅ du))dΩ
    op = KernelOperator(res, jac, U, V)
    @test any(g -> HK.is_uniform(g) && length(g.reps) > 1, op.jgroups)   # one element matrix per cell shape, several
    x = randn(ComplexF64, num_free_dofs(U))
    for (products, uniform) in ((true, true), (true, false), (false, false))
        HK.MATRIX_PRODUCTS[] = products; HK.UNIFORM_CELLS[] = uniform
        try
            c = check(res, jac, U, V, x; op)
            @test c.res < TOL && c.jac < TOL
        finally
            HK.MATRIX_PRODUCTS[] = true; HK.UNIFORM_CELLS[] = true
        end
    end
    @test all(a -> a.bytes == 0, allocations(op, x))
end

@testset "complex linear maps and factorised Jacobians equal Gridap" begin
    model = Gridap.Geometry.UnstructuredDiscreteModel(CartesianDiscreteModel((1, 2, 1, 2), (4, 4)))
    Ω = Triangulation(model); dΩ = Measure(Ω, 6)
    V = TestFESpace(model, ReferenceFE(lagrangian, Float64, 2); dirichlet_tags=[1, 2, 5], vector_type=Vector{ComplexF64})
    U = TrialFESpace(V, 0.0)
    x = randn(ComplexF64, num_free_dofs(U))
    # complex data and a complex anisotropic tensor (a PML): linear maps, by products and point by point
    k2 = CellField(x -> (20.0 - 0.4im) * (1 + 0.3 * x[1]), Ω)
    function A(x)
        γ = 1 + 0.5im * x[1]; er = x / norm(x); P = TensorValue(er[1]^2, er[2] * er[1], er[1] * er[2], er[2]^2)
        (1 / γ) * P + γ * (one(P) - P)
    end
    Ac = CellField(A, Ω)
    res(p, q) = ∫((Ac ⋅ ∇(p)) ⋅ ∇(q) - k2 * (q * p) - q)dΩ
    jac(p, dp, q) = ∫((Ac ⋅ ∇(dp)) ⋅ ∇(q) - k2 * (q * dp))dΩ
    op = KernelOperator(res, jac, U, V)
    @test all(==(:linear_maps), jac_paths(op))
    for products in (true, false)
        HK.MATRIX_PRODUCTS[] = products
        try
            c = check(res, jac, U, V, x; op)
            @test c.res < TOL && c.jac < TOL
        finally
            HK.MATRIX_PRODUCTS[] = true
        end
    end
    @test all(a -> a.bytes == 0, allocations(op, x))
    # linear over the reals only (conj of complex data times a test function): not taken as a linear map
    cd = CellField(x -> (1.0 + x[1]) + 2.0im, Ω)
    resc(p, q) = ∫(∇(q) ⋅ ∇(p) + (conj ∘ (cd * q)) * p - q)dΩ
    jacc(p, dp, q) = ∫(∇(q) ⋅ ∇(dp) + (conj ∘ (cd * q)) * dp)dΩ
    opc = KernelOperator(resc, jacc, U, V)
    @test !any(==(:linear_maps), jac_paths(opc))
    c = check(resc, jacc, U, V, x; op=opc)
    @test c.res < TOL && c.jac < TOL
    # complex data twice in a product of a test and a trial factor: factorised
    w = CellField(x -> VectorValue(1.0 + 0.5im, x[2]), Ω)
    resf(p, q) = ∫((∇(q) ⋅ w) * (∇(p) ⋅ w) + k2 * (q * p) - q)dΩ
    jacf(p, dp, q) = ∫((∇(q) ⋅ w) * (∇(dp) ⋅ w) + k2 * (q * dp))dΩ
    opf = KernelOperator(resf, jacf, U, V)
    @test all(==(:factorised), jac_paths(opf))
    c = check(resf, jacf, U, V, x; op=opf)
    @test c.res < TOL && c.jac < TOL
    @test all(a -> a.bytes == 0, allocations(opf, x))
    # a complex constant tensor with zeros when built, full after `update` (fast path): the positions of the maps
    # come from random values, so the new entries are not lost
    fA(A) = ((p, q) -> ∫((A ⋅ ∇(p)) ⋅ ∇(q) - q)dΩ, (p, dp, q) -> ∫((A ⋅ ∇(dp)) ⋅ ∇(q))dΩ)
    opA = KernelOperator(fA(TensorValue(1.0 + 1.0im, 0.0im, 0.0im, 2.0 + 0.0im))..., U, V)
    A2 = TensorValue(1.0 + 1.0im, 0.5 - 0.2im, 0.3im, 2.0 + 0.0im)
    c = check(fA(A2)..., U, V, x; op=update(opA, fA(A2)...))
    @test c.res < TOL && c.jac < TOL
    # likewise a complex integer that is 0 when built
    fs(s) = ((p, q) -> ∫(∇(q) ⋅ ∇(p) + s * (q * p) - q)dΩ, (p, dp, q) -> ∫(∇(q) ⋅ ∇(dp) + s * (q * dp))dΩ)
    c = check(fs(3im)..., U, V, x; op=update(KernelOperator(fs(0im)..., U, V), fs(3im)...))
    @test c.res < TOL && c.jac < TOL
    fw(w) = ((p, q) -> ∫((w ⋅ ∇(q)) * p - q)dΩ, (p, dp, q) -> ∫((w ⋅ ∇(q)) * dp)dΩ)
    w2 = VectorValue(1im, 2im)
    c = check(fw(w2)..., U, V, x; op=update(KernelOperator(fw(VectorValue(0im, 0im))..., U, V), fw(w2)...))
    @test c.res < TOL && c.jac < TOL
end

@testset "complex data reduced to real values in a real form equals Gridap" begin
    h = helmholtz_complex()
    Vr = TestFESpace(h.model, ReferenceFE(lagrangian, Float64, 2); dirichlet_tags="dirichlet"); Ur = TrialFESpace(Vr, 0.0)
    c = CellField(x -> exp(im * x[1]), h.Ω)
    wh = FEFunction(h.U, randn(ComplexF64, num_free_dofs(h.U)))
    res(u, v) = ∫((abs2 ∘ c) * (v * u) + (real ∘ wh) * (∇(v) ⋅ ∇(u)) - v * (imag ∘ (c * u)))h.dΩ
    jac(u, du, v) = ∫((abs2 ∘ c) * (v * du) + (real ∘ wh) * (∇(v) ⋅ ∇(du)) - v * (imag ∘ (c * du)))h.dΩ
    cr = check(res, jac, Ur, Vr, randn(num_free_dofs(Ur)))
    @test cr.res < TOL && cr.jac < TOL
    # integer-valued complex data in a factorisable Jacobian: the real path is kept (factorised)
    ci = CellField(x -> 2im, h.Ω)
    r1(u, v) = ∫(∇(v) ⋅ ∇(u) + (imag ∘ ci) * ((∇(v) ⋅ ∇(u)) * u))h.dΩ
    j1(u, du, v) = ∫(∇(v) ⋅ ∇(du) + (imag ∘ ci) * ((∇(v) ⋅ ∇(u)) * (∇(du) ⋅ ∇(u))))h.dΩ
    op1 = KernelOperator(r1, j1, Ur, Vr)
    @test all(==(:factorised), jac_paths(op1))
    c1 = check(r1, j1, Ur, Vr, randn(num_free_dofs(Ur)); op=op1)
    @test c1.res < TOL && c1.jac < TOL
end

@testset "complex: what is not compiled yet" begin
    h = helmholtz_complex()
    res, jac = h.forms(h.k^2, im * h.k)
    @test_throws ArgumentError KernelOperator(res, jac, h.U, h.V; jacobian=:matrixfree)
    op = KernelOperator(res, jac, h.U, h.V)
    x = randn(ComplexF64, num_free_dofs(h.U))
    @test_throws ArgumentError residual!(zeros(length(x)), op, x)                 # a real residual vector
    @test_throws ArgumentError residual!(Algebra.allocate_residual(op, x), op, real(x))   # a real unknown
    @test_throws ArgumentError allocations(op, real(x))
    mt = simplexify(CartesianDiscreteModel((0, 1, 0, 1), (2, 2))); dq = Measure(Triangulation(mt), 2)
    Vq = TestFESpace(mt, ReferenceFE(raviart_thomas, Float64, 0); conformity=:Hdiv, vector_type=Vector{ComplexF64})
    @test_throws ErrorException KernelOperator((u, v) -> ∫(v ⋅ u)dq, (u, du, v) -> ∫(v ⋅ du)dq, TrialFESpace(Vq), Vq)
    @test_throws ArgumentError KernelFunctional(u -> ∫(u ⋅ (conj ∘ u))dq, TrialFESpace(Vq))
    # a complex integrand with real spaces
    Vr = TestFESpace(h.model, ReferenceFE(lagrangian, Float64, 2); dirichlet_tags="dirichlet"); Ur = TrialFESpace(Vr, 0.0)
    @test_throws ErrorException KernelOperator(res, jac, Ur, Vr)
    @test_throws ArgumentError KernelFunctional(u -> ∫((1.0 + 2.0im) * u)h.dΩ, Ur)
end

@testset "complex KernelFunctional equals Gridap: the type of the integrand" begin
    h = helmholtz_complex()
    x = randn(ComplexF64, num_free_dofs(h.U)); uh = FEFunction(h.U, x)
    wh = FEFunction(h.U, randn(ComplexF64, num_free_dofs(h.U)))
    nΓ = get_normal_vector(h.Γ)
    Λ = SkeletonTriangulation(h.model); dΛ = Measure(Λ, 6); nΛ = get_normal_vector(Λ)
    cases = [(u -> ∫(abs2 ∘ u)h.dΩ, Float64),
             (u -> ∫(u * (conj ∘ wh))h.dΩ, ComplexF64),
             (u -> ∫(u * (conj ∘ (∇(u) ⋅ nΓ)))h.dΓ, ComplexF64),          # the unknown inside conj: a complex integrand
             (u -> ∫(u.⁺ * (conj ∘ (∇(u).⁺ ⋅ nΛ.⁺)))dΛ, ComplexF64),      # skeleton
             (u -> ∫(real ∘ (u * (conj ∘ wh)))h.dΩ + ∫(imag ∘ (∇(u) ⋅ (conj ∘ ∇(wh))))h.dΓ, Float64)]
    w0 = HK.WORK_PER_TASK[]
    try
        for (nt, wpt) in ((1, w0), (4, 1)), (f, T) in cases                  # 4 threads: a task per chunk of cells
            HK.WORK_PER_TASK[] = wpt
            fun = KernelFunctional(f, h.U; nthreads=nt)
            @test isempty(fun.fallback)
            v = fun(x)
            @test v isa T && isapprox(v, sum(f(uh)); rtol=1e-12)
        end
    finally
        HK.WORK_PER_TASK[] = w0
    end
    fr, fc = KernelFunctional(cases[1][1], h.U), KernelFunctional(cases[2][1], h.U)
    @inferred fr(x); @inferred fc(x)
    h8 = helmholtz_complex(; n=8); x8 = randn(ComplexF64, num_free_dofs(h8.U)); wh8 = FEFunction(h8.U, randn(ComplexF64, num_free_dofs(h8.U)))
    fc1 = KernelFunctional(cases[2][1], h.U; nthreads=1); fc8 = KernelFunctional(u -> ∫(u * (conj ∘ wh8))h8.dΩ, h8.U; nthreads=1)
    fc1(x); fc8(x8)
    @test (@allocated fc1(x)) == (@allocated fc8(x8))          # a fixed amount per call (buffers per task), nothing per cell
    # extrema: real integrands only
    @test KernelFunctional(u -> ∫(abs ∘ u)h.dΩ, h.U; reduce=:max)(x) isa Float64
    @test_throws ArgumentError KernelFunctional(cases[2][1], h.U; reduce=:min)
    # update: another complex coefficient (fast path), and from a real to a complex integrand (full path)
    g(c) = u -> ∫(c * (u * (conj ∘ wh)))h.dΩ
    f1 = KernelFunctional(g(1.0 + 1.0im), h.U)
    HK.reset_counters!()
    f2 = update(f1, g(2.0 - 0.5im))
    @test HK.counters().codegen == 0 && isapprox(f2(x), sum(g(2.0 - 0.5im)(uh)); rtol=1e-12)
    f3 = update(fr, cases[2][1])
    @test f3(x) isa ComplexF64 && isapprox(f3(x), sum(cases[2][1](uh)); rtol=1e-12)
    # the value type of x is that of the space; a multi-field functional with a complex vector field
    @test_throws ArgumentError fc(real(x))
    @test_throws ArgumentError KernelFunctional(u -> ∫(abs2 ∘ u)h.dΩ, TrialFESpace(TestFESpace(h.model, ReferenceFE(lagrangian, Float64, 2))))(x)
    Vu = TestFESpace(h.model, ReferenceFE(lagrangian, VectorValue{2,Float64}, 2); vector_type=Vector{ComplexF64})
    Xm = MultiFieldFESpace([h.U, TrialFESpace(Vu)])
    xm = randn(ComplexF64, num_free_dofs(Xm))
    fm((p, u)) = ∫(p * (conj ∘ (∇ ⋅ u)) + u ⋅ (conj ∘ ∇(p)))h.dΩ
    @test isapprox(KernelFunctional(fm, Xm)(xm), sum(fm(FEFunction(Xm, xm))); rtol=1e-12)
    # a complex contribution the kernels cannot read: summed by Gridap, with its type
    fg(u) = ∫(abs2 ∘ u)h.dΩ + ∫((∇(u * u) ⋅ nΓ) * (conj ∘ wh))h.dΓ
    fun = @test_logs (:warn, r"assembled by Gridap") match_mode = :any KernelFunctional(fg, h.U)
    @test !isempty(fun.fallback) && fun(x) isa ComplexF64 && isapprox(fun(x), sum(fg(uh)); rtol=1e-12)
    # the part Gridap sums changes type in an update of the same structure; on real spaces it is an error
    mk(c) = u -> ∫(abs2 ∘ u)h.dΩ + ∫(c * (abs2 ∘ (∇(u * u) ⋅ nΓ)))h.dΓ
    f4 = update(@test_logs((:warn,), match_mode = :any, KernelFunctional(mk(1.0), h.U)), mk(1.0im))
    @test f4(x) isa ComplexF64 && isapprox(f4(x), sum(mk(1.0im)(uh)); rtol=1e-12)
    Vr = TestFESpace(h.model, ReferenceFE(lagrangian, Float64, 2)); Ur = TrialFESpace(Vr)
    @test_throws ArgumentError KernelFunctional(u -> ∫(abs2 ∘ u)h.dΩ + ∫(1.0im * (∇(u * u) ⋅ nΓ))h.dΓ, Ur)
end

nofallback_c(op) = isempty(op.fallback.rtrians) && isempty(op.fallback.jtrians)
skel_paths(op, kind) = [g.path for g in HK.work_summary(op).groups if g.kind === kind && g.domain === :skeleton]

@testset "complex skeleton in one region (interior penalty) equals Gridap" begin
    model = CartesianDiscreteModel((0, 1, 0, 1), (4, 4)); dΩ = Measure(Triangulation(model), 4)
    Λ = SkeletonTriangulation(model); dΛ = Measure(Λ, 4); nΛ = get_normal_vector(Λ)
    V = TestFESpace(model, ReferenceFE(lagrangian, Float64, 2); conformity=:L2, vector_type=Vector{ComplexF64}); U = TrialFESpace(V)
    cΛ = CellField(x -> 1 + im * x[1], Λ)                               # complex data on the facets
    a(γ, u, v) = ∫(∇(v) ⋅ ∇(u) - (3.0 + 1im) * (v * u))dΩ +
        ∫(γ * (jump(v) * jump(u)) - cΛ * (jump(v * nΛ) ⋅ mean(∇(u))) - mean(∇(v)) ⋅ jump(u * nΛ))dΛ
    # a nonlinear facet term, mean(u)² jump(v) jump(u), and its tangent
    mk(γ) = ((u, v) -> a(γ, u, v) + ∫((mean(u) * mean(u)) * (jump(v) * jump(u)))dΛ - ∫(v)dΩ,
             (u, du, v) -> a(γ, du, v) + ∫((mean(u) * mean(u)) * (jump(v) * jump(du)) +
                                            2.0 * (mean(u) * mean(du)) * (jump(v) * jump(u)))dΛ)
    x = randn(ComplexF64, num_free_dofs(U))
    w0, wr0 = HK.WORK_PER_TASK[], HK.RES_WORK_PER_TASK[]
    try
        for (nt, wpt) in ((1, w0), (4, 1))                              # 4 threads: a task per facet chunk of every colour
            HK.WORK_PER_TASK[] = wpt; HK.RES_WORK_PER_TASK[] = nt == 1 ? wr0 : 1
            op = KernelOperator(mk(10.0 + 2.0im)..., U, V; nthreads=nt)
            @test nofallback_c(op)
            c = check(mk(10.0 + 2.0im)..., U, V, x; op)
            @test c.res < TOL && c.jac < TOL
            nt == 1 && @test all(a -> a.bytes == 0, HK.allocations(op, x))
        end
    finally
        HK.WORK_PER_TASK[] = w0; HK.RES_WORK_PER_TASK[] = wr0
    end
    # the whole assembly (split, join, scatter) allocates nothing with the facet data cached; the facet Jacobian takes
    # the factorised path
    op = KernelOperator(mk(10.0 + 2.0im)..., U, V; nthreads=1, cache_aux=true)
    @test :factorised in skel_paths(op, :jacobian)
    b = Algebra.allocate_residual(op, x); A = Algebra.allocate_jacobian(op, x)
    residual!(b, op, x); jacobian!(A, op, x)
    @test (@allocated residual!(b, op, x)) == 0 && (@allocated jacobian!(A, op, x)) == 0
    # a linear facet residual without numbers (a number inside a skeleton integral is data per facet): linear maps
    rl(u, v) = ∫(∇(v) ⋅ ∇(u))dΩ + ∫(jump(v) * jump(u) + mean(v) * mean(u))dΛ - ∫(v)dΩ
    jl(u, du, v) = ∫(∇(v) ⋅ ∇(du))dΩ + ∫(jump(v) * jump(du) + mean(v) * mean(du))dΛ
    opl = KernelOperator(rl, jl, U, V; nthreads=1)
    @test all(==(:linear_maps), skel_paths(opl, :residual))
    cl = check(rl, jl, U, V, x; op=opl)
    @test cl.res < TOL && cl.jac < TOL
end

@testset "complex interfaces between fields on different subdomains equal Gridap" begin
    model = simplexify(CartesianDiscreteModel((-1, 1, -1, 1), (12, 12)))
    Ω = Triangulation(model)
    r = map(c -> norm(sum(c) / length(c)), get_cell_coordinates(Ω))
    reg = map(x -> x < 0.3 ? 1 : x < 0.5 ? 2 : x < 0.7 ? 3 : 4, r)    # air, steel, coating, water
    Tr(ids) = Triangulation(model, [k in ids for k in reg])
    Ωa, Ωs, Ωc, Ωw, Ωp, Ωu = Tr((1,)), Tr((2,)), Tr((3,)), Tr((4,)), Tr((3, 4)), Tr((2, 3))
    dΩa, dΩs, dΩc, dΩw = Measure(Ωa, 4), Measure(Ωs, 4), Measure(Ωc, 4), Measure(Ωw, 4)
    vt = Vector{ComplexF64}
    Vp = TestFESpace(Ωp, ReferenceFE(lagrangian, Float64, 2); dirichlet_tags="boundary", vector_type=vt)
    Vu = TestFESpace(Ωu, ReferenceFE(lagrangian, VectorValue{2,Float64}, 2); vector_type=vt)
    Va = TestFESpace(Ωa, ReferenceFE(lagrangian, Float64, 2); vector_type=vt)
    Y = MultiFieldFESpace([Vp, Vu, Va]); X = MultiFieldFESpace([TrialFESpace(Vp, 0.0), TrialFESpace(Vu), TrialFESpace(Va)])
    Γw = InterfaceTriangulation(Ωw, Ωc); nw = get_normal_vector(Γw).⁺; dΓw = Measure(Γw, 4)
    Γa = InterfaceTriangulation(Ωa, Ωs); na = get_normal_vector(Γa).⁺; dΓa = Measure(Γa, 4)
    pin = CellField(x -> exp(im * 3.0 * x[1]), Γw)                     # complex data on an interface
    Bv(k, (p, u, pa), (q, v, qa)) = ∫(∇(q) ⋅ ∇(p) - k * (q * p))dΩw +
        ∫(∇(q) ⋅ ∇(p) - k * (q * p) + q * (∇ ⋅ u) + (∇ ⋅ v) * p + 0.5 * (ε(v) ⊙ ε(u)))dΩc +
        ∫(ε(v) ⊙ ε(u) - k * (v ⋅ u))dΩs + ∫(∇(qa) ⋅ ∇(pa) - k * (qa * pa))dΩa
    Bi(s1, (p, u, pa), (q, v, qa)) = ∫((-s1) * ((u.⁻ ⋅ nw) * q.⁺ + p.⁺ * (v.⁻ ⋅ nw)))dΓw +
        ∫((-s1) * ((u.⁻ ⋅ na) * qa.⁺ + pa.⁺ * (v.⁻ ⋅ na)))dΓa
    L(s1, (q, v, qa)) = ∫(s1 * (pin * (v.⁻ ⋅ nw)) - (0.3 + 0.2im) * (pin * q.⁺))dΓw + ∫(qa)dΩa
    mk(k, s1) = ((x, y) -> Bv(k, x, y) + Bi(s1, x, y) - L(s1, y), (x, dx, y) -> Bv(k, dx, y) + Bi(s1, dx, y))
    x = randn(ComplexF64, num_free_dofs(X))
    op = KernelOperator(mk(2.0 + 0.2im, 0.7 - 0.3im)..., X, Y; nthreads=1)
    @test nofallback_c(op) && length(op.regions) == 4
    @test all(==(:linear_maps), skel_paths(op, :jacobian))
    c = check(mk(2.0 + 0.2im, 0.7 - 0.3im)..., X, Y, x; op)
    @test c.res < TOL && c.jac < TOL
    @test nnz(Algebra.jacobian(op, x)) == nnz(Algebra.jacobian(get_algebraic_operator(FEOperator(mk(2.0 + 0.2im, 0.7 - 0.3im)..., X, Y)), x))
    @test all(a -> a.bytes == 0, HK.allocations(op, x))
    HK.reset_counters!()
    op2 = update(op, mk(2.5 + 0.1im, 1.3 + 0.4im)...)                 # another wavenumber and coupling: fast path
    @test HK.counters()[:update_fast] == 1 && HK.counters()[:codegen] == 0
    c2 = check(mk(2.5 + 0.1im, 1.3 + 0.4im)..., X, Y, x; op=op2)
    @test c2.res < TOL && c2.jac < TOL
    opd = KernelOperator(mk(2.0 + 0.2im, 0.7 - 0.3im)..., X, Y; nthreads=1, linear_maps=false)   # dual slots
    @test all(==(:duals), skel_paths(opd, :jacobian))
    cd = check(mk(2.0 + 0.2im, 0.7 - 0.3im)..., X, Y, x; op=opd)
    @test cd.res < TOL && cd.jac < TOL
    # a field absent on a side of a facet is a complex zero there (`sqrt(-1 + 0im)`, an error with a real zero), in
    # the operator (only the residual has the term) and in a functional
    Λ = SkeletonTriangulation(model); dΛ = Measure(Λ, 4); r0, j0 = mk(2.0 + 0.2im, 0.7 - 0.3im)
    rz(x, y) = r0(x, y) + ∫((sqrt ∘ (x[3].⁻ - 1.0)) * y[3].⁺)dΛ
    opz = @test_logs (:warn, r"taken as zero") match_mode = :any KernelOperator(rz, j0, X, Y; nthreads=1)
    @test nofallback_c(opz) && reldiff(Algebra.residual(opz, x), Algebra.residual(get_algebraic_operator(FEOperator(rz, j0, X, Y)), x)) < TOL
    HK.reset_counters!(); opz2 = update(opz, rz, j0)          # the fast path applies the complex zero again
    @test HK.counters()[:update_fast] == 1 && reldiff(Algebra.residual(opz2, x), Algebra.residual(opz, x)) < TOL
    fz((p, u, pa),) = ∫(abs2 ∘ (sqrt ∘ (pa.⁻ - 1.0)))dΛ
    Jz = @test_logs (:warn, r"taken as zero") match_mode = :any KernelFunctional(fz, X)
    @test isempty(Jz.fallback) && isapprox(Jz(x), sum(fz(FEFunction(X, x))); rtol=TOL)
end

@testset "complex: the unknown is captured with complex values (functions that fail or have no method for a real zero)" begin
    h = helmholtz_complex(); x = randn(ComplexF64, num_free_dofs(h.U))
    gz(z::Complex) = z * z + 1                               # no method for a real argument
    dsq(z) = 0.5 / sqrt(z - 1.0)
    r(p, q) = ∫(((sqrt ∘ (p - 1.0)) + (gz ∘ p)) * q)h.dΩ     # sqrt(0.0 - 1.0) is an error
    j(p, dp, q) = ∫(((dsq ∘ p) + 2.0 * p) * (dp * q))h.dΩ
    op = @test_logs KernelOperator(r, j, h.U, h.V)
    c = check(r, j, h.U, h.V, x; op)
    @test nofallback_c(op) && c.res < TOL && c.jac < TOL
    fs(p) = ∫(sqrt ∘ (p - 1.0))h.dΩ
    J = @test_logs KernelFunctional(fs, h.U)
    @test isempty(J.fallback) && isapprox(J(x), sum(fs(FEFunction(h.U, x))); rtol=TOL)
end

@testset "harmonic elastodynamics 3D with a complex modulus equals Gridap (hexahedra Q2, tetrahedra P2)" begin
    σ(E, e) = (E / 1.3) * e + (E * 0.3 / (1.3 * 0.4)) * tr(e) * one(e)       # Poisson ratio 0.3, Young modulus E
    for simplex in (false, true)
        model = CartesianDiscreteModel((0, 1, 0, 1, 0, 1), (3, 3, 3)); simplex && (model = simplexify(model))
        Ω = Triangulation(model); dΩ = Measure(Ω, 4)
        Γ = BoundaryTriangulation(model; tags=[22]); dΓ = Measure(Γ, 4); n = get_normal_vector(Γ)
        V = TestFESpace(model, ReferenceFE(lagrangian, VectorValue{3,Float64}, 2); dirichlet_tags=[21], vector_type=Vector{ComplexF64})
        U = TrialFESpace(V, VectorValue(0.0, 0.0, 0.0))
        Ex = CellField(x -> 100.0 * (1 + 0.05im * (1 + x[1])), Ω)            # a loss factor that depends on x, as data
        mk(ω, E) = ((u, v) -> ∫(ε(v) ⊙ ((e -> σ(E, e)) ∘ ε(u)) - ω^2 * (v ⋅ u) + ε(v) ⊙ (σ ∘ (Ex, ε(u))))dΩ - ∫(v ⋅ n)dΓ,
                    (u, du, v) -> ∫(ε(v) ⊙ ((e -> σ(E, e)) ∘ ε(du)) - ω^2 * (v ⋅ du) + ε(v) ⊙ (σ ∘ (Ex, ε(du))))dΩ)
        x = randn(ComplexF64, num_free_dofs(U))
        op = @test_logs KernelOperator(mk(3.0, 100.0 * (1 + 0.05im))..., U, V; nthreads=1)
        c = check(mk(3.0, 100.0 * (1 + 0.05im))..., U, V, x; op)
        @test nofallback_c(op) && c.res < TOL && c.jac < TOL
        @test all(==(:linear_maps), jac_paths(op)) && all(a -> a.bytes == 0, HK.allocations(op, x))
        HK.reset_counters!()
        op2 = update(op, mk(4.0, 100.0 * (1 + 0.08im))...)                    # another frequency and loss factor
        c2 = check(mk(4.0, 100.0 * (1 + 0.08im))..., U, V, x; op=op2)
        @test HK.counters()[:update_fast] == 1 && c2.res < TOL && c2.jac < TOL
        rc(u, v) = ∫(ε(v) ⊙ ((e -> σ(100.0 * (1 + 0.05im), e)) ∘ ε(u)) - 9.0 * (v ⋅ u))dΩ     # a constant modulus only:
        jc(u, du, v) = ∫(ε(v) ⊙ ((e -> σ(100.0 * (1 + 0.05im), e)) ∘ ε(du)) - 9.0 * (v ⋅ du))dΩ  # one element matrix per shape
        opc = KernelOperator(rc, jc, U, V; nthreads=1)
        @test any(HK.is_uniform, opc.jgroups) && check(rc, jc, U, V, x; op=opc).jac < TOL
    end
end
