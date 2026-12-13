# Deterministic performance checks (no timings): which path each compiled group takes, allocations of the
# assemblies, type stability of the element kernels and the work done by `update`. A change of path or a new
# allocation shows up here as a test failure (and in the diff of the expected tables), before any timing.
# Introspection: `HyperFEMKernels.work_summary(op)`, `HyperFEMKernels.counters()` (src/introspection.jl).
# Uses the shared problems of common.jl: `oseen_channel`, `product_gradient_problem` and `fallback_op`.

paths(op) = [(g.kind, g.domain, g.path) for g in HK.work_summary(op).groups]

@testset "paths of the compiled groups" begin
    p = poisson_2d()
    @test paths(KernelOperator(p.res, p.jac, p.U, p.V)) == [(:residual, :volume, :linear_maps), (:jacobian, :volume, :linear_maps)]
    for p in (elasticity_3d(), coupled_3d())        # St Venant–Kirchhoff tangent: not linear in its state inputs, factorised
        @test paths(KernelOperator(p.res, p.jac, p.U, p.V)) == [(:residual, :volume, :linear_maps), (:jacobian, :volume, :factorised)]
    end
    # Oseen step (SUPG/PSPG/LSIC, backflow, Robin outlet): the stabilised volume terms and the backflow term are
    # factorised (products of state inputs: not linear maps), the Robin term goes by linear maps; the residuals by
    # dual numbers (one level)
    s = oseen_channel()
    op = KernelOperator(s.res, s.jac, s.U, s.V)
    @test paths(op) == [(:residual, :volume, :duals), (:residual, :boundary, :duals), (:residual, :boundary, :duals),
                        (:jacobian, :volume, :factorised), (:jacobian, :boundary, :linear_maps), (:jacobian, :boundary, :factorised)]
    w = HK.work_summary(op)
    @test w.fallback_residual == 0 && w.fallback_jacobian == 0 && w.jacobian === :assembled
    @test w.nnz == nnz(HK.sparsity_pattern(op)) && w.pattern_bytes > 0
    @test all(g -> g.cells > 0 && g.points > 0, w.groups)
    mf = KernelOperator(s.res, s.jac, s.U, s.V; jacobian=:matrixfree)
    @test HK.work_summary(mf).nnz == -1 && HK.work_summary(mf).jacobian === :matrixfree
end

@testset "allocations of repeated assemblies (1 thread): none, or a fixed budget" begin
    s = oseen_channel()
    # budgets (bytes per call, residual and Jacobian): 0 when every auxiliary array is filled by the engine; the
    # Oseen step reads data evaluated by Gridap at every assembly (the elementwise Laplacian of uⁿ, through the
    # discontinuous space, and τ(uⁿ, h)): 167 424 and 142 368 B measured (Julia 1.13, macOS, 2026-11-21); the budget
    # (+50 %) leaves room for other Julia versions and systems in CI and still catches a change of order
    cases = [((p.res, p.jac, p.U, p.V), (0, 0)) for p in (poisson_2d(), elasticity_3d(), coupled_3d())]
    push!(cases, ((s.res, s.jac, s.U, s.V), (250_000, 215_000)))
    for ((res, jac, U, V), (rb, jb)) in cases
        op = KernelOperator(res, jac, U, V; nthreads=1)
        x = randx(U)
        b = allocate_residual(op, x); A = allocate_jacobian(op, x)
        residual!(b, op, x); jacobian!(A, op, x)
        @test (@allocated residual!(b, op, x)) <= rb
        @test (@allocated jacobian!(A, op, x)) <= jb
        @test all(a -> a.bytes == 0, allocations(op, x))      # the element kernels themselves never allocate
    end
end

@testset "affine operators: no allocations in assemble_matrix_and_vector! (1 thread), uniform and general cells, skeletons" begin
    p2, p3, pc = poisson_2d(; order=2), elasticity_3d(), coupled_3d()
    mc = CartesianDiscreteModel((0, 1, 0, 1), (4, 4))
    dΩc = Measure(Triangulation(mc), 4); dΓc = Measure(BoundaryTriangulation(mc; tags=[2, 4, 6, 8]), 4)
    Vc = TestFESpace(mc, ReferenceFE(lagrangian, Float64, 2); dirichlet_tags=[1, 3, 7], vector_type=Vector{ComplexF64})
    Uc = TrialFESpace(Vc, x -> (1.0 + 0.5im) * x[2])
    dΛ2 = Measure(SkeletonTriangulation(p2.model), 4); dΛc = Measure(SkeletonTriangulation(mc), 4)
    cases = [((u, v) -> ∫(∇(v) ⋅ ∇(u))p2.dΩ + ∫(0.5 * (jump(∇(v)) ⋅ jump(∇(u))) + 0.2 * mean(v) * jump(u))dΛ2,   # skeleton in a
              v -> ∫(2.0 * v)p2.dΩ, p2.U, p2.V),
             ((u, v) -> ∫(∇(v) ⋅ ∇(u) - (30.0 - 1.0im) * (v * u))dΩc + ∫((0.5 - 0.1im) * (jump(∇(v)) ⋅ jump(∇(u))))dΛc,
              v -> ∫(1.0im * v)dΩc, Uc, Vc),((u, v) -> ∫(∇(v) ⋅ ∇(u))p2.dΩ, v -> ∫(2.0 * v)p2.dΩ, p2.U, p2.V),
             ((u, v) -> ∫(∇(v) ⊙ ∇(u) + 2.0 * (tr(∇(u)) * tr(∇(v))))p3.dΩ, v -> ∫(VectorValue(0.0, 0.0, -1.0) ⋅ v)p3.dΩ, p3.U, p3.V),
             (((u, φ), (v, vφ)) -> ∫(∇(v) ⊙ ∇(u) + 0.3 * φ * tr(∇(v)) + ∇(vφ) ⋅ ∇(φ) + 0.3 * vφ * tr(∇(u)))pc.dΩ,
              ((v, vφ),) -> ∫(vφ)pc.dΩ, pc.U, pc.V),
             ((u, v) -> ∫(∇(v) ⋅ ∇(u) - (30.0 - 1.0im) * (v * u))dΩc + ∫(2.0im * (v * u))dΓc, v -> ∫(1.0im * v)dΩc, Uc, Vc)]
    for (a, l, U, V) in cases
        op = AffineKernelOperator(a, l, U, V; nthreads=1)
        @test any(HK.is_uniform, op.op.jgroups)
        A, b = allocate_matrix_and_vector(op)
        u0 = HK.UNIFORM_CELLS[]
        try
            for uniform in (true, false)
                HK.UNIFORM_CELLS[] = uniform
                @inferred assemble_matrix_and_vector!(A, b, op)
                @test (@allocated assemble_matrix_and_vector!(A, b, op)) == 0
            end
        finally
            HK.UNIFORM_CELLS[] = u0
        end
    end
end

@testset "affine operators: no allocations with an interface between regions and with H(div) fields (1 thread)" begin
    mi = CartesianDiscreteModel((0, 1, 0, 1), (6, 5))
    Ω1 = Triangulation(mi, collect(1:12)); Ω2 = Triangulation(mi, collect(13:30))
    dΩ1 = Measure(Ω1, 4); dΩ2 = Measure(Ω2, 4); dΓi = Measure(InterfaceTriangulation(Ω1, Ω2), 4)
    V1 = TestFESpace(Ω1, ReferenceFE(lagrangian, Float64, 2); dirichlet_tags=[7]); V2 = TestFESpace(Ω2, ReferenceFE(lagrangian, Float64, 2); dirichlet_tags=[8])
    Xi = MultiFieldFESpace([TrialFESpace(V1, x -> 1.0 + x[2]), TrialFESpace(V2, 2.0)]); Yi = MultiFieldFESpace([V1, V2])
    ai((u, p), (v, q)) = ∫(∇(v) ⋅ ∇(u))dΩ1 + ∫(∇(q) ⋅ ∇(p))dΩ2 + ∫(v.⁺ * p.⁻ + 0.5 * (q.⁻ * u.⁺))dΓi
    md = simplexify(CartesianDiscreteModel((0, 1, 0, 1), (4, 4))); dΩd = Measure(Triangulation(md), 4)
    Vq = TestFESpace(md, ReferenceFE(raviart_thomas, Float64, 1); conformity=:Hdiv, dirichlet_tags=[5, 6])
    Vp = TestFESpace(md, ReferenceFE(lagrangian, Float64, 1); conformity=:L2)
    Xd = MultiFieldFESpace([TrialFESpace(Vq, x -> VectorValue(0.3 + x[1], 1.0)), TrialFESpace(Vp)]); Yd = MultiFieldFESpace([Vq, Vp])
    ad((q, p), (v, w)) = ∫(1.7 * (v ⋅ q) - (∇ ⋅ v) * p + w * (∇ ⋅ q))dΩd
    for (a, l, X, Y) in ((ai, ((v, q),) -> ∫(v)dΩ1 + ∫(q)dΩ2, Xi, Yi), (ad, ((v, w),) -> ∫(0.4 * w)dΩd, Xd, Yd))
        op = AffineKernelOperator(a, l, X, Y; nthreads=1)
        A, b = allocate_matrix_and_vector(op)
        assemble_matrix_and_vector!(A, b, op)
        @test (@allocated assemble_matrix_and_vector!(A, b, op)) == 0
    end
end

@testset "type-stable element kernels" begin
    for p in (poisson_2d(), elasticity_3d())
        op = KernelOperator(p.res, p.jac, p.U, p.V)
        x = randx(p.U)
        dvals = HK.refresh_dirichlet_values!(op)
        for g in op.rgroups
            auxd = HK.materialize_aux(g, 1); xl = zeros(op.ndl)
            HK.gather_cell!(xl, op.fields, x, dvals, g.cellmap[1])
            @test (@inferred HK.element_residual!(zeros(op.ndl), g, xl, auxd, 1)) isa Vector{Float64}
        end
        for g in op.jgroups
            auxd = HK.materialize_aux(g, 1); xl = zeros(op.ndl)
            HK.gather_cell!(xl, op.fields, x, dvals, g.cellmap[1])
            dNb = map(t -> zeros(t.nn, HK.wcols(t)), g.tables)
            @test (@inferred HK.element_jacobian!(zeros(op.ndl, op.ndl), g, xl, auxd, 1, dNb)) isa Matrix{Float64}
        end
    end
end

@testset "update: same structure takes the fast path (no code generated, no pattern built)" begin
    s = oseen_channel()
    op = KernelOperator(s.res, s.jac, s.U, s.V)
    nlin = count(g -> g.lin isa HK.LinearForm, vcat(op.rgroups, op.jgroups))   # factorised groups evaluate no maps
    HK.reset_counters!()
    op2 = update(op, s.res, s.jac)
    c = HK.counters()
    @test c.update_fast == 1 && c.update_full == 0 && c.codegen == 0 && c.patterns_built == 0
    @test c.linear_maps_evaluated == nlin              # the values of the maps are evaluated again, exactly
    @test op2.pattern === op.pattern
    HK.reset_counters!(); s.Pc[] = 0.9                  # a number of the form: still the fast path
    op3 = update(op2, s.res, s.jac)
    c = HK.counters()
    @test c.update_fast == 1 && c.codegen == 0 && c.patterns_built == 0
    HK.reset_counters!(); s.bdf2[] = true               # another advecting velocity (a new operation): full path
    op4 = update(op3, s.res, s.jac)
    c = HK.counters()
    @test c.update_full == 1 && c.update_fast == 0 && c.codegen > 0 && c.patterns_built == 0   # same blocks: pattern kept
    @test op4.pattern === op.pattern
end

@testset "counters: construction, matrix-free operators, Gridap-assembled part" begin
    p = elasticity_3d()
    HK.reset_counters!()
    op = KernelOperator(p.res, p.jac, p.U, p.V)
    c = HK.counters()
    @test c.patterns_built == 1 && c.codegen > 0 && c.update_fast == 0 && c.update_full == 0
    HK.reset_counters!()
    mf = KernelOperator(p.res, p.jac, p.U, p.V; jacobian=:matrixfree)
    @test HK.counters().patterns_built == 0
    x = randx(p.U); b = allocate_residual(op, x); A = allocate_jacobian(op, x)
    HK.reset_counters!()
    residual!(b, op, x); jacobian!(A, op, x)
    @test HK.counters() == (update_fast=0, update_full=0, patterns_built=0, codegen=0, linear_maps_evaluated=0, fallback_assemblies=0,
                            factorise_errors=0)
    # a weak form with a Gridap-assembled part: one fallback assembly per residual and per Jacobian
    s = product_gradient_problem(; order=1)
    fop = fallback_op(KernelOperator, s.res, s.jac, s.p.U, s.p.V)
    xs = randx(s.p.U); bs = allocate_residual(fop, xs); As = allocate_jacobian(fop, xs)
    HK.reset_counters!()
    residual!(bs, fop, xs); jacobian!(As, fop, xs)
    @test HK.counters().fallback_assemblies == 2
end
