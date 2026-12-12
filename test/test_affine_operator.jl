# Affine operators (`AffineKernelOperator`, src/affine.jl): the matrix K of a(du, v) and the vector b = l − K_fD u_D
# of a linear problem in one pass, against Gridap's `AffineFEOperator`: real and complex spaces, Q1/Q2, uniform and
# general cells, linear maps on and off, matrix products and point by point, a multi-field problem with a field on a
# subdomain, volume and boundary integrals, a `∇(u)'` form with complex Dirichlet values (where −r(0) of the residual
# conjugates them and the lift must not), 1 and 4 threads (tasks forced), `update` on the fast path, Dirichlet values
# changed in place, `l = nothing`, a skeleton term in `l` and the clear errors. No allocations: test_perf_invariants.jl.

"Matrix and vector of Gridap's `AffineFEOperator` (`l = nothing`: a zero load)."
function gridap_affine(a, l, U, V, dΩ)
    opg = AffineFEOperator(a, l === nothing ? (v -> ∫(0.0 * v)dΩ) : l, U, V)
    get_matrix(opg), get_vector(opg)
end
"Assemble `op` and compare with Gridap; also `assemble_matrix!` (K) and `assemble_vector!` (l only, no lift)."
function affine_diffs(op, a, l, U, V, dΩ)
    A, b = allocate_matrix_and_vector(op)
    r = assemble_matrix_and_vector!(A, b, op)
    Ag, bg = gridap_affine(a, l, U, V, dΩ)
    A2 = similar(A); assemble_matrix!(A2, op)
    bl = similar(b); assemble_vector!(bl, op)
    blg = l === nothing ? zeros(eltype(bg), length(bg)) : assemble_vector(l, V)
    (A=reldiff(A, Ag), b=reldiff(b, bg), Am=reldiff(A2, Ag), l=l === nothing ? norm(bl) : reldiff(bl, blg), same=r[1] === A && r[2] === b)
end
"Run `f` with every assembly split into as many tasks as the operator has threads, with the switches given."
function with_switches(f; uniform=true, products=true, tasks=false)
    u, m, w = HK.UNIFORM_CELLS[], HK.MATRIX_PRODUCTS[], HK.WORK_PER_TASK[]
    HK.UNIFORM_CELLS[] = uniform; HK.MATRIX_PRODUCTS[] = products
    tasks && (HK.WORK_PER_TASK[] = 1)
    try
        return f()
    finally
        HK.UNIFORM_CELLS[] = u; HK.MATRIX_PRODUCTS[] = m; HK.WORK_PER_TASK[] = w
    end
end

"Linear elasticity 3D with non-zero Dirichlet values on two faces, a Robin term and a traction on a face next to them."
function affine_elasticity(order; n=order == 1 ? (4, 3, 3) : (3, 2, 2))
    model = CartesianDiscreteModel((0, 1, 0, 1, 0, 1), n)
    Ω = Triangulation(model); dΩ = Measure(Ω, 2order)
    Γ = BoundaryTriangulation(model; tags="tag_23"); dΓ = Measure(Γ, 2order)
    V = TestFESpace(model, ReferenceFE(lagrangian, VectorValue{3,Float64}, order); dirichlet_tags=["tag_25", "tag_26"])
    U = TrialFESpace(V, [x -> VectorValue(0.01 * x[2], 0.02, 0.03 * x[3]), VectorValue(0.05, 0.0, -0.01)])
    a(u, v) = ∫(2.0 * (∇(v)' ⊙ ∇(u)') + 3.0 * (tr(∇(u)) * tr(∇(v))))dΩ + ∫(0.5 * (v ⋅ u))dΓ
    l(v) = ∫(VectorValue(0.0, 0.0, -1.0) ⋅ v)dΩ + ∫(VectorValue(0.2, 0.0, 0.1) ⋅ v)dΓ
    (; model, Ω, dΩ, U, V, a, l)
end

@testset "real: Q1/Q2, uniform and general cells, linear maps on and off, 1 and 4 threads" begin
    for order in (1, 2), linear_maps in (true, false), nthreads in (1, 4)
        p = affine_elasticity(order)
        op = AffineKernelOperator(p.a, p.l, p.U, p.V; nthreads, linear_maps)
        @test any(HK.is_uniform, op.op.jgroups) && length(op.op.jgroups) == 2      # volume (uniform) and the Robin face
        @test all(g -> g.path === (linear_maps ? :linear_maps : :duals), HK.work_summary(op).groups)
        for uniform in (true, false), products in (true, false)
            d = with_switches(() -> affine_diffs(op, p.a, p.l, p.U, p.V, p.dΩ); uniform, products, tasks=nthreads > 1)
            @test d.A < TOL && d.b < TOL && d.Am < TOL && d.l < TOL && d.same
        end
    end
    # a mapped mesh (cells not translates of each other: never uniform) and no load (b = −K_fD u_D)
    model = cartesian_model(2, (5, 4); mapped=true)
    Ω = Triangulation(model); dΩ = Measure(Ω, 4)
    V = TestFESpace(model, ReferenceFE(lagrangian, Float64, 2); dirichlet_tags=[1, 2, 7]); U = TrialFESpace(V, x -> 1 + x[1] * x[2])
    a(u, v) = ∫(∇(v) ⋅ ∇(u) + 2.0 * (v * u))dΩ
    for l in (v -> ∫(v)dΩ, nothing)
        op = AffineKernelOperator(a, l, U, V)
        @test !any(HK.is_uniform, op.op.jgroups)
        d = affine_diffs(op, a, l, U, V, dΩ)
        @test d.A < TOL && d.b < TOL && d.l < TOL
    end
end

"Helmholtz Q2 2D with a complex wavenumber, complex Dirichlet values on three edges and a complex Robin term on the others."
function affine_helmholtz(; n=4, k=(2π * 2) * (1 - 0.02im))
    model = CartesianDiscreteModel((0, 1, 0, 1), (n, n))
    labels = get_face_labeling(model)
    add_tag_from_tags!(labels, "dirichlet", [1, 3, 7])
    add_tag_from_tags!(labels, "robin", [2, 4, 5, 6, 8])
    Ω = Triangulation(model); dΩ = Measure(Ω, 6)
    Γ = BoundaryTriangulation(model; tags="robin"); dΓ = Measure(Γ, 6)
    V = TestFESpace(model, ReferenceFE(lagrangian, Float64, 2); dirichlet_tags="dirichlet", vector_type=Vector{ComplexF64})
    U = TrialFESpace(V, x -> exp(-im * k * x[1]) + 0.5im * x[2])
    a(p, q) = ∫(∇(q) ⋅ ∇(p) - k^2 * (q * p))dΩ + ∫((im * k) * (q * p))dΓ
    l(q) = ∫((1.0 + 2.0im) * q)dΩ
    (; model, dΩ, U, V, a, l)
end

@testset "complex: Helmholtz with complex Dirichlet and Robin data, a vector form with ∇(u)' (not conjugated)" begin
    h = affine_helmholtz()
    for nthreads in (1, 4)
        op = AffineKernelOperator(h.a, h.l, h.U, h.V; nthreads)
        @test any(HK.is_uniform, op.op.jgroups) && eltype(op.x0) == ComplexF64
        for uniform in (true, false), products in (true, false)
            d = with_switches(() -> affine_diffs(op, h.a, h.l, h.U, h.V, h.dΩ); uniform, products, tasks=nthreads > 1)
            @test d.A < TOL && d.b < TOL && d.Am < TOL && d.l < TOL
        end
    end
    # the case that motivated the affine path: `∇(u)'` on the trial function with complex Dirichlet values. −r(0) of the
    # residual a(u, v) − l(v) evaluates `'` on the complex values (conjugated, as Gridap's `FEOperator`); the lift of
    # `AffineFEOperator` is bilinear
    model = CartesianDiscreteModel((0, 1, 0, 1), (5, 4))
    Ω = Triangulation(model); dΩ = Measure(Ω, 4)
    for order in (1, 2)
        V = TestFESpace(model, ReferenceFE(lagrangian, VectorValue{2,Float64}, order); dirichlet_tags=[1, 3, 7],
                        vector_type=Vector{ComplexF64})
        U = TrialFESpace(V, x -> VectorValue((1.0 + 2.0im) * x[2], 0.5im + x[1]))
        av(u, v) = ∫((2.0 - 0.1im) * (∇(v)' ⊙ ∇(u)') + 3.0 * (tr(∇(u)) * tr(∇(v))) + 4.0 * (v ⋅ u))dΩ
        lv(v) = ∫(VectorValue(1.0im, -1.0) ⋅ v)dΩ
        for nthreads in (1, 4), linear_maps in (true, false)
            op = AffineKernelOperator(av, lv, U, V; nthreads, linear_maps)
            for uniform in (true, false), products in (true, false)
                d = with_switches(() -> affine_diffs(op, av, lv, U, V, dΩ); uniform, products, tasks=nthreads > 1)
                @test d.A < TOL && d.b < TOL && d.l < TOL
            end
        end
        kop = KernelOperator((u, v) -> av(u, v) - lv(v), (u, du, v) -> av(du, v), U, V)
        x0 = zero_initial_guess(kop)
        b0 = -residual!(allocate_residual(kop, x0), kop, x0)
        @test reldiff(b0, gridap_affine(av, lv, U, V, dΩ)[2]) > 1e-3      # −r(0) conjugates: not Gridap's affine vector
    end
end

@testset "multi-field, a field on a subdomain (two regions), 1 and 4 threads" begin
    model = CartesianDiscreteModel((0, 1, 0, 1), (8, 6))
    Ω = Triangulation(model); dΩ = Measure(Ω, 4)
    Ω1 = Triangulation(model, findall([isodd(i) || i > 30 for i in 1:num_cells(Ω)])); dΩ1 = Measure(Ω1, 4)
    Γ = BoundaryTriangulation(model; tags=[5]); dΓ = Measure(Γ, 4)              # bottom edge, next to the Dirichlet edge
    V = TestFESpace(model, ReferenceFE(lagrangian, Float64, 2); dirichlet_tags=[7]); U = TrialFESpace(V, x -> 1.0 + x[2])
    V1 = TestFESpace(Ω1, ReferenceFE(lagrangian, Float64, 2)); U1 = TrialFESpace(V1)
    X = MultiFieldFESpace([U, U1]); Y = MultiFieldFESpace([V, V1])
    a((u, p), (v, q)) = ∫(∇(v) ⋅ ∇(u))dΩ + ∫(q * u + v * p + 0.1 * (q * p) + 2.0 * (∇(q) ⋅ ∇(u)))dΩ1 + ∫(3.0 * (v * u))dΓ
    l((v, q)) = ∫(v)dΩ + ∫(2.0 * q)dΩ1
    for nthreads in (1, 4)
        op = AffineKernelOperator(a, l, X, Y; nthreads)
        @test length(op.op.regions) == 2
        both = findfirst(r -> length(r.fields) == 2, op.op.regions)
        @test any(op.masks[both])                           # Dirichlet u dofs on cells with p: lifted into rows of p too
        for uniform in (true, false)
            d = with_switches(() -> affine_diffs(op, a, l, X, Y, dΩ); uniform, tasks=nthreads > 1)
            @test d.A < TOL && d.b < TOL && d.l < TOL
        end
    end
end

@testset "update (fast path), Dirichlet values changed in place, a skeleton term in the load" begin
    model = CartesianDiscreteModel((0, 1, 0, 1), (6, 5))
    Ω = Triangulation(model); dΩ = Measure(Ω, 4)
    V = TestFESpace(model, ReferenceFE(lagrangian, Float64, 2); dirichlet_tags="boundary")
    U = TrialFESpace(V, x -> x[1] + 2x[2])
    mk(α, f) = ((u, v) -> ∫(∇(v) ⋅ ∇(u) + α * (v * u))dΩ, v -> ∫(f * v)dΩ)
    op = AffineKernelOperator(mk(1.0, 2.0)..., U, V)
    A, b = allocate_matrix_and_vector(op)
    HK.reset_counters!()
    op2 = update(op, mk(3.0, -1.0)...)
    c = HK.counters()
    @test c.update_fast == 1 && c.update_full == 0 && c.codegen == 0 && c.patterns_built == 0
    @test op2 isa AffineKernelOperator && HK.same_pattern(op2, op) && HK.forms(op2)[1] !== HK.forms(op)[1]
    assemble_matrix_and_vector!(A, b, op2)                 # the matrices allocated for `op`
    Ag, bg = gridap_affine(mk(3.0, -1.0)..., U, V, dΩ)
    @test reldiff(A, Ag) < TOL && reldiff(b, bg) < TOL
    # new Dirichlet values written into U: read at the next assembly, no update
    TrialFESpace!(U, x -> 1.0 - x[1] * x[2])
    assemble_matrix_and_vector!(A, b, op2)
    @test reldiff(b, gridap_affine(mk(3.0, -1.0)..., U, V, dΩ)[2]) < TOL
    # another structure (no load): the full path
    HK.reset_counters!()
    op3 = update(op2, mk(3.0, -1.0)[1], nothing)
    @test HK.counters().update_full == 1
    assemble_matrix_and_vector!(A, b, op3)
    @test reldiff(b, gridap_affine(mk(3.0, -1.0)[1], nothing, U, V, dΩ)[2]) < TOL
    # a skeleton term in the load (assembled by the residual path; only `a` is lifted)
    Λ = SkeletonTriangulation(model); dΛ = Measure(Λ, 4)
    ls(v) = ∫(v)dΩ + ∫(0.3 * mean(v))dΛ
    ops = AffineKernelOperator(mk(1.0, 2.0)[1], ls, U, V)
    d = affine_diffs(ops, mk(1.0, 2.0)[1], ls, U, V, dΩ)
    @test d.A < TOL && d.b < TOL && d.l < TOL
end

"The message of the `ArgumentError` that `f()` throws (the fallback warnings of the construction silenced)."
function affine_error(f)
    err = try
        Base.CoreLogging.with_logger(f, Base.CoreLogging.NullLogger())
        nothing
    catch e
        e
    end
    err isa ArgumentError ? err.msg : "no ArgumentError: $(repr(err))"
end

@testset "clear errors" begin
    # what is not lifted yet: skeleton integrals in `a`, parts assembled by Gridap, matrix-free, H(div)
    s = ip_poisson()
    @test occursin("skeleton", affine_error(() -> AffineKernelOperator((u, v) -> s.jac(u, u, v), v -> ∫(v)s.p.dΩ, s.p.U, s.p.V)))
    pp = poisson_2d()
    @test occursin("matrix-free", affine_error(() -> AffineKernelOperator((u, v) -> ∫(∇(v) ⋅ ∇(u))pp.dΩ, v -> ∫(v)pp.dΩ, pp.U, pp.V;
                                                                         jacobian=:matrixfree)))
    afb(u, v) = u isa HK.ProbeField ? error("not on probes") : ∫(∇(v) ⋅ ∇(u))pp.dΩ
    @test occursin("hybrid fallback", affine_error(() -> AffineKernelOperator(afb, v -> ∫(v)pp.dΩ, pp.U, pp.V)))
    model = Gridap.Geometry.UnstructuredDiscreteModel(CartesianDiscreteModel((0, 1, 0, 1), (3, 3)))
    dΩr = Measure(Triangulation(model), 2)
    Vq = TestFESpace(model, ReferenceFE(raviart_thomas, Float64, 0); conformity=:Hdiv, dirichlet_tags=[5])
    Uq = TrialFESpace(Vq, VectorValue(0.0, 1.0))
    @test occursin("H(div)", affine_error(() -> AffineKernelOperator((u, v) -> ∫(u ⋅ v)dΩr, v -> ∫(VectorValue(1.0, 0.0) ⋅ v)dΩr, Uq, Vq)))
end
