# Uniform Jacobian groups: when the cells are translates of a few shapes (`geometry_classes`) and the
# Jacobian integrand reads no unknown and no auxiliary data, one element matrix per class is computed
# and added at the positions of every cell (`uniform_jacobian!`). Checked: the detection, equality with
# Gridap and with the general path (volume, boundary, multi-field, simplices of order 3), `update` and no
# allocations. The scatter runs on one task, so the number of threads does not change the path.

uniform_groups(op) = [g for g in op.jgroups if HK.is_uniform(g)]
function general_jacobian(op, x)
    prev = HK.UNIFORM_CELLS[]
    HK.UNIFORM_CELLS[] = false
    try
        return Algebra.jacobian(op, x)
    finally
        HK.UNIFORM_CELLS[] = prev
    end
end

@testset "detection of geometry classes" begin
    function classes(model)
        c = HK.GeoTable(Triangulation(model), quad_points(Measure(Triangulation(model), 2)),
                        quad_weights(Measure(Triangulation(model), 2))).coords
        HK.geometry_classes(c, axes(c, 2))[2]
    end
    @test length(classes(cartesian_model(2, (6, 5)))) == 1
    @test length(classes(cartesian_model(3, (3, 2, 2); simplex=true))) == 6
    @test isempty(classes(cartesian_model(2, (6, 5); mapped=true)))
    # integrands that read something that changes from cell to cell are not uniform
    model = CartesianDiscreteModel((0, 1, 0, 1), (4, 4))
    Ω = Triangulation(model); dΩ = Measure(Ω, 4)
    V = TestFESpace(model, ReferenceFE(lagrangian, Float64, 2); dirichlet_tags="boundary"); U = TrialFESpace(V, 0.0)
    kx(x) = 1 + x[1]
    for jac in ((u, du, v) -> ∫(kx * (v * du))dΩ, (u, du, v) -> ∫((1 + u * u) * (v * du))dΩ)
        op = KernelOperator((u, v) -> ∫(v * u)dΩ, jac, U, V)
        @test isempty(uniform_groups(op))
    end
end

@testset "uniform Jacobian equals Gridap and the general path" begin
    k2 = 40.0
    cases = Any[]
    # scalar Q2 on a Cartesian grid with a Robin term on the whole boundary: one boundary group per face class,
    # each integrating only some of the faces of the triangulation (its columns are all of them)
    let model = CartesianDiscreteModel((0, 1, 0, 1), (8, 6))
        Ω = Triangulation(model); dΩ = Measure(Ω, 4); Γ = BoundaryTriangulation(model); dΓ = Measure(Γ, 4)
        V = TestFESpace(model, ReferenceFE(lagrangian, Float64, 2)); U = TrialFESpace(V)
        a(u, v) = ∫(∇(v) ⋅ ∇(u) - k2 * (v * u))dΩ + 3.0 * ∫(v * u)dΓ
        push!(cases, ("Q2 + Robin", U, V, (u, v) -> a(u, v) - ∫(v)dΩ, (u, du, v) -> a(du, v), 1))
    end
    # P3 on triangles (two classes; edge dofs with orientations)
    let model = simplexify(CartesianDiscreteModel((0, 1, 0, 1), (5, 4)))
        dΩ = Measure(Triangulation(model), 6)
        V = TestFESpace(model, ReferenceFE(lagrangian, Float64, 3); dirichlet_tags="boundary"); U = TrialFESpace(V, 0.0)
        a(u, v) = ∫(∇(v) ⋅ ∇(u) + v * u)dΩ
        push!(cases, ("P3 triangles", U, V, (u, v) -> a(u, v) - ∫(v)dΩ, (u, du, v) -> a(du, v), 2))
    end
    # Stokes Q2/Q1 (multi-field, vector field) on a 3D Cartesian grid
    let model = CartesianDiscreteModel((0, 1, 0, 1, 0, 1), (3, 2, 2))
        dΩ = Measure(Triangulation(model), 4)
        Vu = TestFESpace(model, ReferenceFE(lagrangian, VectorValue{3,Float64}, 2); dirichlet_tags="boundary")
        Vp = TestFESpace(model, ReferenceFE(lagrangian, Float64, 1))
        V = MultiFieldFESpace([Vu, Vp]); U = MultiFieldFESpace([TrialFESpace(Vu, VectorValue(0.0, 0.0, 0.0)), TrialFESpace(Vp)])
        a((u, p), (v, q)) = ∫(∇(v) ⊙ ∇(u) - (∇ ⋅ v) * p + q * (∇ ⋅ u))dΩ
        push!(cases, ("Stokes Q2/Q1", U, V, (x, y) -> a(x, y), (x, dx, y) -> a(dx, y), 1))
    end
    for (name, U, V, res, jac, nclasses) in cases
        op = KernelOperator(res, jac, U, V)
        @test !isempty(uniform_groups(op))
        @test all(g -> length(g.reps) == nclasses, uniform_groups(op))
        x = rand(num_free_dofs(U))
        A = Algebra.jacobian(op, x)
        Ag = Algebra.jacobian(get_algebraic_operator(FEOperator(res, jac, U, V)), x)
        @test norm(A - Ag) <= TOL * norm(Ag)
        @test norm(A - general_jacobian(op, x)) <= 1e-13 * norm(A)
        if name == "Q2 + Robin"           # the boundary groups are uniform and integrate a part of their columns
            gb = [g for g in uniform_groups(op) if num_cell_dims(g.trian) == 1]
            @test !isempty(gb) && all(g -> length(g.ucells) < size(g.geo.coords, 2), gb)
        end
    end
end

@testset "uniform Jacobian follows update and does not allocate" begin
    model = CartesianDiscreteModel((0, 1, 0, 1), (10, 10))
    dΩ = Measure(Triangulation(model), 4)
    V = TestFESpace(model, ReferenceFE(lagrangian, Float64, 2); dirichlet_tags="boundary"); U = TrialFESpace(V, 0.0)
    forms(k) = ((u, v) -> ∫(∇(v) ⋅ ∇(u) - k * (v * u))dΩ, (u, du, v) -> ∫(∇(v) ⋅ ∇(du) - k * (v * du))dΩ)
    op = KernelOperator(forms(10.0)..., U, V; nthreads=1)
    x = rand(num_free_dofs(U))
    op2 = update(op, forms(25.0)...)
    Ag = Algebra.jacobian(get_algebraic_operator(FEOperator(forms(25.0)..., U, V)), x)
    A = Algebra.jacobian(op2, x)
    @test norm(A - Ag) <= TOL * norm(Ag)
    jacobian!(A, op2, x)
    @test (@allocated jacobian!(A, op2, x)) == 0
end
