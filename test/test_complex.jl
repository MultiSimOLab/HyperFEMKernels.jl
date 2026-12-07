# Complex-valued FE spaces (real shape functions, `vector_type = Vector{ComplexF64}`): the residual and the Jacobian
# split real and imaginary parts and reuse the real kernels (`complex.jl`). Checked against Gridap on a Helmholtz
# problem with a complex wavenumber, complex Robin and Dirichlet data (volume: uniform Jacobian groups; boundary:
# the general path), a complex number outside the integral, `conj` on the test function (Gridap's bilinear
# convention), `update` with another wavenumber, no allocations; a complex vector field on triangles (matrix
# products with interleaved parts, point by point, several cell shapes); complex data reduced to real values in a
# real form; the linear-map shortcut and the factorised Jacobian with complex values (data, a PML tensor, the
# linearity guard); and the clear errors and the Gridap fallback of what is not compiled for complex spaces yet.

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
    @test_throws ArgumentError KernelFunctional(u -> ∫(abs2 ∘ u)h.dΩ, h.U)
    mt = simplexify(CartesianDiscreteModel((0, 1, 0, 1), (2, 2))); dq = Measure(Triangulation(mt), 2)
    Vq = TestFESpace(mt, ReferenceFE(raviart_thomas, Float64, 0); conformity=:Hdiv, vector_type=Vector{ComplexF64})
    @test_throws ErrorException KernelOperator((u, v) -> ∫(v ⋅ u)dq, (u, du, v) -> ∫(v ⋅ du)dq, TrialFESpace(Vq), Vq)
    # a complex integrand with real spaces
    Vr = TestFESpace(h.model, ReferenceFE(lagrangian, Float64, 2); dirichlet_tags="dirichlet"); Ur = TrialFESpace(Vr, 0.0)
    @test_throws ErrorException KernelOperator(res, jac, Ur, Vr)
    # a skeleton term: assembled by Gridap (fallback with a warning), equal to Gridap
    Λ = SkeletonTriangulation(h.model); dΛ = Measure(Λ, 4)
    ress(p, q) = res(p, q) + ∫((2.0 + 1.0im) * jump(q) * jump(p))dΛ
    jacs(p, dp, q) = jac(p, dp, q) + ∫((2.0 + 1.0im) * jump(q) * jump(dp))dΛ
    ops = fallback_op(KernelOperator, ress, jacs, h.U, h.V)
    c = check(ress, jacs, h.U, h.V, x; op=ops)
    @test c.res < TOL && c.jac < TOL
end
