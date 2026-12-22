# Affine operators (`AffineKernelOperator`, src/affine.jl): the matrix K of a(du, v) and the vector b = l − K_fD u_D
# of a linear problem in one pass, against Gridap's `AffineFEOperator`: real and complex spaces, Q1/Q2, uniform and
# general cells, linear maps on and off, matrix products and point by point, a multi-field problem with a field on a
# subdomain, volume and boundary integrals, a `∇(u)'` form with complex Dirichlet values (where −r(0) of the residual
# conjugates them and the lift must not), 1 and 4 threads (tasks forced), `update` on the fast path, Dirichlet values
# changed in place, `l = nothing`, a skeleton term in `l`, a factorised Jacobian, Dirichlet values on the second
# field with absent blocks, a vector that is a `view`; skeleton and interface terms in `a` (real and complex), H(div)
# fields, parts assembled by Gridap, `update(op, l)` (bit-identical to `update(op, a, l)`), `a = nothing`, and the
# matrix-free error; the abstract supertypes and `matches_pattern`. No allocations: test_perf_invariants.jl.

"Matrix and vector of Gridap's `AffineFEOperator` (`l = nothing`: a zero load)."
function gridap_affine(a, l, U, V, dΩ)
    opg = AffineFEOperator(a, l === nothing ? (v -> ∫(0.0 * v)dΩ) : l, U, V)
    get_matrix(opg), get_vector(opg)
end
"Gridap's reference of a problem, computed once: matrix, vector and load alone (`assemble_vector(l, V)`)."
function affine_ref(a, l, U, V, dΩ)
    Ag, bg = gridap_affine(a, l, U, V, dΩ)
    (A=Ag, b=bg, l=l === nothing ? zeros(eltype(bg), length(bg)) : assemble_vector(l, V))
end
"""
Assemble `op` and compare with the reference `ref` (`affine_ref`); also `assemble_matrix!` (K, and bit-identical to
the matrix of `assemble_matrix_and_vector!`), `assemble_vector!` (l only, no lift) and a vector that is a `view`.
"""
function affine_diffs(op, ref)
    A, b = allocate_matrix_and_vector(op)
    r = assemble_matrix_and_vector!(A, b, op)
    A2 = similar(A); assemble_matrix!(A2, op)
    bl = similar(b); assemble_vector!(bl, op)
    w = zeros(eltype(b), length(b) + 3); bv = view(w, 2:length(b)+1)
    assemble_matrix_and_vector!(A2, bv, op)
    (A=reldiff(A, ref.A), b=reldiff(b, ref.b), Am=reldiff(A2, ref.A), l=norm(ref.l) == 0 ? norm(bl) : reldiff(bl, ref.l),
     same=r[1] === A && r[2] === b, nz=nonzeros(A2) == nonzeros(A), view=bv == b && w[1] == 0 && w[end] == 0)
end
"All the comparisons of `affine_diffs` within the tolerance."
affine_ok(d) = d.A < TOL && d.b < TOL && d.Am < TOL && d.l < TOL && d.same && d.nz && d.view
"Run `f` with every assembly split into as many tasks as the operator has threads, with the switches given."
function with_switches(f; uniform=true, products=true, tasks=false)
    u, m, w, wr = HK.UNIFORM_CELLS[], HK.MATRIX_PRODUCTS[], HK.WORK_PER_TASK[], HK.RES_WORK_PER_TASK[]
    HK.UNIFORM_CELLS[] = uniform; HK.MATRIX_PRODUCTS[] = products
    tasks && (HK.WORK_PER_TASK[] = 1; HK.RES_WORK_PER_TASK[] = 1)
    try
        return f()
    finally
        HK.UNIFORM_CELLS[] = u; HK.MATRIX_PRODUCTS[] = m; HK.WORK_PER_TASK[] = w; HK.RES_WORK_PER_TASK[] = wr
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
    for order in (1, 2)
        p = affine_elasticity(order)
        ref = affine_ref(p.a, p.l, p.U, p.V, p.dΩ)
        for linear_maps in (true, false), nthreads in (1, 4)
        op = AffineKernelOperator(p.a, p.l, p.U, p.V; nthreads, linear_maps)
        @test any(HK.is_uniform, op.op.jgroups) && length(op.op.jgroups) == 2      # volume (uniform) and the Robin face
        @test all(g -> g.path === (linear_maps ? :linear_maps : :duals), HK.work_summary(op).groups)
        for uniform in (true, false), products in (true, false)
            @test affine_ok(with_switches(() -> affine_diffs(op, ref); uniform, products, tasks=nthreads > 1))
        end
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
        @test affine_ok(affine_diffs(op, affine_ref(a, l, U, V, dΩ)))
    end
    # a factorised Jacobian (products of a test and a trial factor through an FE function, not linear maps)
    w = interpolate_everywhere(x -> VectorValue(1 + x[2], x[1]), TestFESpace(model, ReferenceFE(lagrangian, VectorValue{2,Float64}, 1)))
    af(u, v) = ∫((∇(v) ⋅ w) * (∇(u) ⋅ w) + ∇(v) ⋅ ∇(u))dΩ
    lf(v) = ∫(v)dΩ
    reff = affine_ref(af, lf, U, V, dΩ)
    for nthreads in (1, 4)
        op = AffineKernelOperator(af, lf, U, V; nthreads)
        @test [g.path for g in HK.work_summary(op).groups if g.kind === :jacobian] == [:factorised]
        @test affine_ok(with_switches(() -> affine_diffs(op, reff); tasks=nthreads > 1))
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
    href = affine_ref(h.a, h.l, h.U, h.V, h.dΩ)
    for nthreads in (1, 4)
        op = AffineKernelOperator(h.a, h.l, h.U, h.V; nthreads)
        @test any(HK.is_uniform, op.op.jgroups) && eltype(op.x0) == ComplexF64
        for uniform in (true, false), products in (true, false)
            @test affine_ok(with_switches(() -> affine_diffs(op, href); uniform, products, tasks=nthreads > 1))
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
        ref = affine_ref(av, lv, U, V, dΩ)
        for nthreads in (1, 4), linear_maps in (true, false)
            op = AffineKernelOperator(av, lv, U, V; nthreads, linear_maps)
            @test all(g -> g.path === (linear_maps ? :linear_maps : :duals), HK.work_summary(op).groups)
            for uniform in (true, false), products in (true, false)
                @test affine_ok(with_switches(() -> affine_diffs(op, ref); uniform, products, tasks=nthreads > 1))
            end
        end
        kop = KernelOperator((u, v) -> av(u, v) - lv(v), (u, du, v) -> av(du, v), U, V)
        x0 = zero_initial_guess(kop)
        b0 = -residual!(allocate_residual(kop, x0), kop, x0)
        @test reldiff(b0, ref.b) > 1e-3      # −r(0) conjugates: not Gridap's affine vector
    end
end

@testset "multi-field: a field on a subdomain (two regions), Dirichlet on the second field and absent blocks, 1 and 4 threads" begin
    model = CartesianDiscreteModel((0, 1, 0, 1), (8, 6))
    Ω = Triangulation(model); dΩ = Measure(Ω, 4)
    Ω1 = Triangulation(model, findall([isodd(i) || i > 30 for i in 1:num_cells(Ω)])); dΩ1 = Measure(Ω1, 4)
    Γ = BoundaryTriangulation(model; tags=[5]); dΓ = Measure(Γ, 4)              # bottom edge, next to the Dirichlet edge
    V = TestFESpace(model, ReferenceFE(lagrangian, Float64, 2); dirichlet_tags=[7]); U = TrialFESpace(V, x -> 1.0 + x[2])
    V1 = TestFESpace(Ω1, ReferenceFE(lagrangian, Float64, 2)); U1 = TrialFESpace(V1)
    X = MultiFieldFESpace([U, U1]); Y = MultiFieldFESpace([V, V1])
    a((u, p), (v, q)) = ∫(∇(v) ⋅ ∇(u))dΩ + ∫(q * u + v * p + 0.1 * (q * p) + 2.0 * (∇(q) ⋅ ∇(u)))dΩ1 + ∫(3.0 * (v * u))dΓ
    l((v, q)) = ∫(v)dΩ + ∫(2.0 * q)dΩ1
    ref = affine_ref(a, l, X, Y, dΩ)
    for nthreads in (1, 4)
        op = AffineKernelOperator(a, l, X, Y; nthreads)
        @test length(op.op.regions) == 2
        both = findfirst(r -> length(r.fields) == 2, op.op.regions)
        @test any(op.masks[both])                           # Dirichlet u dofs on cells with p: lifted into rows of p too
        for uniform in (true, false)
            @test affine_ok(with_switches(() -> affine_diffs(op, ref); uniform, tasks=nthreads > 1))
        end
    end
    # Dirichlet values only on the second field (φ), real and complex; the block (v, φ) only on the bottom edge and
    # (v, φ)/(q, ... ) absent in the volume: φ is lifted into the rows of u through the boundary only
    for T in (Float64, ComplexF64)
        c = T === Float64 ? 1.0 : 1.0 - 0.3im
        Vu = TestFESpace(model, ReferenceFE(lagrangian, Float64, 2); vector_type=Vector{T})
        Vφ = TestFESpace(model, ReferenceFE(lagrangian, Float64, 1); dirichlet_tags=[7, 1, 3], vector_type=Vector{T})
        X2 = MultiFieldFESpace([TrialFESpace(Vu), TrialFESpace(Vφ, x -> c * (1.0 + x[2]))]); Y2 = MultiFieldFESpace([Vu, Vφ])
        # every block with the value type of the spaces (Gridap's multi-field assembly mixes no real and complex blocks)
        a2((u, φ), (v, q)) = ∫(c * (∇(v) ⋅ ∇(u)) + c * (v * u) + c * (q * u) + c * (∇(q) ⋅ ∇(φ)))dΩ + ∫((3c) * (v * φ))dΓ
        l2((v, q)) = ∫(c * v + c * q)dΩ
        ref2 = affine_ref(a2, l2, X2, Y2, dΩ)
        for nthreads in (1, 4)
            op = AffineKernelOperator(a2, l2, X2, Y2; nthreads)
            for uniform in (true, false), products in (true, false)
                @test affine_ok(with_switches(() -> affine_diffs(op, ref2); uniform, products, tasks=nthreads > 1))
            end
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
    @test affine_ok(affine_diffs(ops, affine_ref(mk(1.0, 2.0)[1], ls, U, V, dΩ)))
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
"`f()` with the warnings of the hybrid fallback silenced."
quietly(f) = Base.CoreLogging.with_logger(f, Base.CoreLogging.NullLogger())
nskel(op) = count(g -> g isa HK.SkeletonGroup, op.op.jgroups)

@testset "skeleton terms in a: CG with jumps, a non-symmetric term, P1/P2, quadrilaterals and triangles, 1 and 4 threads" begin
    for order in (1, 2), simplex in (false, true)
        model = CartesianDiscreteModel((0, 1, 0, 1), (7, 6)); simplex && (model = simplexify(model))
        Ω = Triangulation(model); dΩ = Measure(Ω, 2order); dΛ = Measure(SkeletonTriangulation(model), 2order)
        V = TestFESpace(model, ReferenceFE(lagrangian, Float64, order); dirichlet_tags="boundary")
        U = TrialFESpace(V, x -> x[1] + 2x[2]^2)
        a(u, v) = ∫(∇(v) ⋅ ∇(u))dΩ + ∫(0.7 * (jump(∇(v)) ⋅ jump(∇(u))) + 0.2 * mean(v) * (jump(∇(u)) ⋅ VectorValue(1.0, 2.0)))dΛ
        l(v) = ∫(2.0 * v)dΩ
        ref = affine_ref(a, l, U, V, dΩ)
        for nthreads in (1, 4)
            op = AffineKernelOperator(a, l, U, V; nthreads)
            @test nskel(op) > 0
            for uniform in (true, false)
                @test affine_ok(with_switches(() -> affine_diffs(op, ref); uniform, tasks=nthreads > 1))
            end
        end
    end
    # the symmetric interior-penalty form of common.jl, and `update` towards a skeleton term in `a` (an error before)
    s = ip_poisson(; order=2)
    ai(u, v) = s.jac(u, u, v); li(v) = ∫(v)s.p.dΩ
    opu = AffineKernelOperator((u, v) -> ∫(∇(v) ⋅ ∇(u))s.p.dΩ, li, s.p.U, s.p.V)
    op = update(opu, ai, li)
    @test nskel(op) > 0 && affine_ok(affine_diffs(op, affine_ref(ai, li, s.p.U, s.p.V, s.p.dΩ)))
    # complex: Helmholtz with a complex jump penalty and complex Dirichlet values
    h = affine_helmholtz()
    dΛc = Measure(SkeletonTriangulation(h.model), 6)
    ac(p, q) = h.a(p, q) + ∫((0.3 - 0.2im) * (jump(∇(q)) ⋅ jump(∇(p))) + 0.1im * mean(q) * (jump(∇(p)) ⋅ VectorValue(1.0, 0.5)))dΛc
    refc = affine_ref(ac, h.l, h.U, h.V, h.dΩ)
    for nthreads in (1, 4)
        op = AffineKernelOperator(ac, h.l, h.U, h.V; nthreads)
        @test nskel(op) > 0 && eltype(op.x0) == ComplexF64
        @test affine_ok(with_switches(() -> affine_diffs(op, refc); tasks=nthreads > 1))
    end
end

@testset "interface between two regions in a: Dirichlet values on both sides, real and complex, 1 and 4 threads" begin
    model = CartesianDiscreteModel((0, 1, 0, 1), (6, 5))
    Ω1 = Triangulation(model, collect(1:12)); Ω2 = Triangulation(model, collect(13:30))   # bottom two rows, the rest
    dΩ1 = Measure(Ω1, 4); dΩ2 = Measure(Ω2, 4)
    # one interface object per kind of block: Gridap cannot add multi-field skeleton contributions of the plus-plus,
    # minus-minus and cross blocks on the same triangulation
    dΓi, dΓp, dΓm = (Measure(InterfaceTriangulation(Ω1, Ω2), 4) for _ in 1:3)
    for T in (Float64, ComplexF64)
        c = T === Float64 ? 1.0 : 1.0 - 0.4im
        V1 = TestFESpace(Ω1, ReferenceFE(lagrangian, Float64, 2); dirichlet_tags=[7], vector_type=Vector{T})   # left edge
        V2 = TestFESpace(Ω2, ReferenceFE(lagrangian, Float64, 2); dirichlet_tags=[8], vector_type=Vector{T})   # right edge
        X = MultiFieldFESpace([TrialFESpace(V1, x -> c * (1.0 + x[2])), TrialFESpace(V2, x -> c * (2.0 - x[2]^2))])
        Y = MultiFieldFESpace([V1, V2])
        a((u, p), (v, q)) = ∫(c * (∇(v) ⋅ ∇(u)))dΩ1 + ∫(c * (∇(q) ⋅ ∇(p)) + c * (q * p))dΩ2 +
                            ∫(c * (v.⁺ * p.⁻) + (0.5c) * (q.⁻ * u.⁺))dΓi + ∫((2c) * (v.⁺ * u.⁺))dΓp + ∫(c * (q.⁻ * p.⁻))dΓm
        l((v, q)) = ∫(c * v)dΩ1 + ∫((2c) * q)dΩ2
        ref = affine_ref(a, l, X, Y, dΩ1)
        for nthreads in (1, 4)
            op = AffineKernelOperator(a, l, X, Y; nthreads)
            @test length(op.op.regions) == 2 && nskel(op) > 0
            @test affine_ok(with_switches(() -> affine_diffs(op, ref); tasks=nthreads > 1))
        end
    end
end

@testset "H(div): Darcy RT0/RT1 with a non-zero normal flux, RT with a Lagrangian field, Dirichlet values on both" begin
    for order in (0, 1)
        model = simplexify(CartesianDiscreteModel((0, 1, 0, 1), (6, 5)))
        Ω = Triangulation(model); dΩ = Measure(Ω, 2order + 2)
        Vq = TestFESpace(model, ReferenceFE(raviart_thomas, Float64, order); conformity=:Hdiv, dirichlet_tags=[5, 6])
        Vp = TestFESpace(model, ReferenceFE(lagrangian, Float64, order); conformity=:L2)
        Y = MultiFieldFESpace([Vq, Vp])
        X = MultiFieldFESpace([TrialFESpace(Vq, x -> VectorValue(0.3 + x[1], 1.0 - 2x[2])), TrialFESpace(Vp)])
        a((q, p), (v, w)) = ∫(1.7 * (v ⋅ q) - (∇ ⋅ v) * p + w * (∇ ⋅ q))dΩ
        l((v, w)) = ∫(0.4 * w)dΩ
        ref = affine_ref(a, l, X, Y, dΩ)
        for nthreads in (1, 4)
            op = AffineKernelOperator(a, l, X, Y; nthreads)
            @test op.op.signed && isempty(op.op.fallback.jtrians)
            @test affine_ok(with_switches(() -> affine_diffs(op, ref); tasks=nthreads > 1))
        end
        # a Lagrangian field u with Dirichlet values coupled to the flux through its divergence
        Vu = TestFESpace(model, ReferenceFE(lagrangian, Float64, order + 1); dirichlet_tags=[7, 8])
        Y2 = MultiFieldFESpace([Vu, Vq])
        X2 = MultiFieldFESpace([TrialFESpace(Vu, x -> 1.0 + x[1] * x[2]), TrialFESpace(Vq, x -> VectorValue(0.3 + x[1], 1.0 - 2x[2]))])
        a2((u, q), (v, w)) = ∫(∇(v) ⋅ ∇(u) + w ⋅ q + (∇ ⋅ w) * u + 0.5 * (v * (∇ ⋅ q)))dΩ
        l2((v, w)) = ∫(v)dΩ
        ref2 = affine_ref(a2, l2, X2, Y2, dΩ)
        op = AffineKernelOperator(a2, l2, X2, Y2)
        @test op.op.signed && affine_ok(affine_diffs(op, ref2))
    end
end

@testset "parts assembled by Gridap: part of a, the whole a, the load only, unsupported spaces" begin
    model = CartesianDiscreteModel((0, 1, 0, 1), (6, 5))
    Ω = Triangulation(model); dΩ = Measure(Ω, 4); Ω1 = Triangulation(model, collect(1:15)); dΩ1 = Measure(Ω1, 4)
    Γ = BoundaryTriangulation(model); dΓ = Measure(Γ, 4)
    V = TestFESpace(model, ReferenceFE(lagrangian, Float64, 2); dirichlet_tags=[1, 2, 5, 7])
    U = TrialFESpace(V, x -> x[1] + 2x[2]^2)
    kh = interpolate(x -> 1 + x[1], V)
    a1(u, v) = ∫(∇(v) ⋅ ∇(u))dΩ + ∫(∇(v) ⋅ ∇(u * kh))dΩ1            # ∇ of a product: assembled by Gridap
    l1(v) = ∫(2.0 * v)dΩ + ∫(0.5 * v)dΓ
    l2(v) = ∫(2.0 * v)dΩ + ∫(0.5 * v)dΩ1                             # a compiled load on the fallback triangulation of `a`
    a3(u, v) = u isa HK.ProbeField ? error("not on probes") : ∫(∇(v) ⋅ ∇(u))dΩ
    l4(v) = v isa HK.ProbeField ? error("not on probes") : ∫(2.0 * v)dΩ
    a4(u, v) = ∫(∇(v) ⋅ ∇(u))dΩ
    for (a, l, nj, nr) in ((a1, l1, 1, 0), (a1, l2, 1, 0), (a3, l1, 1, 0), (a4, l4, 0, 1), (a3, nothing, 1, 0))
        ref = affine_ref(a, l, U, V, dΩ)
        for nthreads in (1, 4)
            op = quietly(() -> AffineKernelOperator(a, l, U, V; nthreads))
            @test length(op.op.fallback.jtrians) == nj && length(op.op.fallback.rtrians) == nr
            @test affine_ok(with_switches(() -> affine_diffs(op, ref); tasks=nthreads > 1))
        end
    end
    # spaces the engine does not compile (RT on Cartesian quadrilaterals): the whole operator by Gridap
    Vq = TestFESpace(model, ReferenceFE(raviart_thomas, Float64, 0); conformity=:Hdiv, dirichlet_tags=[5, 6])
    Vp = TestFESpace(model, ReferenceFE(lagrangian, Float64, 0); conformity=:L2)
    Y = MultiFieldFESpace([Vq, Vp]); X = MultiFieldFESpace([TrialFESpace(Vq, x -> VectorValue(0.3 + x[1], 1.0 - 2x[2])), TrialFESpace(Vp)])
    ad((q, p), (v, w)) = ∫(1.7 * (v ⋅ q) - (∇ ⋅ v) * p + w * (∇ ⋅ q))dΩ
    ld((v, w)) = ∫(0.4 * w)dΩ
    op = quietly(() -> AffineKernelOperator(ad, ld, X, Y))
    @test !isempty(op.op.fallback.jtrians) && affine_ok(affine_diffs(op, affine_ref(ad, ld, X, Y, dΩ)))
    @test affine_ok(affine_diffs(quietly(() -> update(op, ad, ld)), affine_ref(ad, ld, X, Y, dΩ)))
end

"Bytes of `update(op, args...)` (after a first call)."
update_bytes(op, args...) = (update(op, args...); @allocated update(op, args...))
"Bytes of `assemble_vector!(b, op)` (after a first call)."
vector_bytes(b, op) = (assemble_vector!(b, op); @allocated assemble_vector!(b, op))
"Matrix and vector of `op` assembled into new arrays."
assembled(op) = assemble_matrix_and_vector!(allocate_matrix_and_vector(op)..., op)

@testset "update(op, l): a new load, a not read again, bit-identical to update(op, a, l); data changed in place; a = nothing" begin
    model = CartesianDiscreteModel((0, 1, 0, 1), (8, 7))
    Ω = Triangulation(model); dΩ = Measure(Ω, 4); Λ = SkeletonTriangulation(model); dΛ = Measure(Λ, 4)
    Γ = BoundaryTriangulation(model; tags=[6]); dΓ = Measure(Γ, 4)
    V = TestFESpace(model, ReferenceFE(lagrangian, Float64, 2); dirichlet_tags=[5, 7, 8])
    U = TrialFESpace(V, x -> x[1] + 2x[2])
    fh = interpolate(x -> sin(x[1]) * x[2], V)
    calls = Ref(0)
    a(u, v) = (calls[] += 1; ∫(∇(v) ⋅ ∇(u))dΩ + ∫(0.5 * (jump(∇(v)) ⋅ jump(∇(u))))dΛ)
    mkl(c) = v -> ∫(c * fh * v)dΩ
    op = AffineKernelOperator(a, mkl(1.0), U, V; nthreads=1)
    A, b = allocate_matrix_and_vector(op)
    for (l, path) in ((mkl(2.0), :update_fast),                                   # the same structure
                      (v -> ∫(2.0 * v)dΩ + ∫(0.3 * v)dΓ, :update_full),           # another structure, a new boundary
                      (v -> ∫(v)dΩ + ∫(0.3 * mean(v))dΛ, :update_full))           # a skeleton the Jacobian already has
        calls[] = 0
        HK.reset_counters!()
        op1 = update(op, l)
        c = HK.counters()
        @test calls[] == 0 && getfield(c, path) == 1 && c.patterns_built == 0
        @test op1.op.jgroups === op.op.jgroups && op1.op.pattern === op.op.pattern && nskel(op1) == nskel(op)
        @test all(sd -> any(t -> t === sd, op1.op.skel), HK.jacobian_skeletons(op.op.skel, op.op.jgroups))
        op2 = update(op, a, l)
        A1, b1 = assembled(op1); A2, b2 = assembled(op2)
        @test nonzeros(A1) == nonzeros(A2) && b1 == b2                       # bit for bit
        bl1, bl2 = similar(b), similar(b)
        @test assemble_vector!(bl1, op1) == assemble_vector!(bl2, op2)
        assemble_matrix_and_vector!(A, b, op1)                               # the matrices allocated for `op`
        Ag, bg = gridap_affine(a, l, U, V, dΩ)
        @test reldiff(A, Ag) < TOL && reldiff(b, bg) < TOL
        @test update_bytes(op, l) < update_bytes(op, a, l)
    end
    # data changed in place (the values of fh, the Dirichlet values of U): read by the next assembly, no update
    op1 = update(op, mkl(2.0))
    get_free_dof_values(fh) .*= 3.0
    TrialFESpace!(U, x -> 1.0 - x[1] * x[2])
    @test reldiff(assemble_vector!(similar(b), op1), assemble_vector(mkl(2.0), V)) < TOL
    @test reldiff(assemble_matrix_and_vector!(A, b, op1)[2], gridap_affine(a, mkl(2.0), U, V, dΩ)[2]) < TOL
    @test vector_bytes(b, op1) == 0
    # a = nothing: a load-only operator (no matrix)
    for l in (mkl(1.0), v -> ∫(v)dΩ + ∫(0.3 * mean(v))dΛ)
        ol = AffineKernelOperator(nothing, l, V, V; nthreads=1)
        @test isempty(ol.op.jgroups) && ol.op.pattern.A0 === nothing          # no pattern built
        bl = zeros(num_free_dofs(V))
        @test reldiff(assemble_vector!(bl, ol), assemble_vector(l, V)) < TOL
        o2 = update(ol, mkl(4.0))
        @test reldiff(assemble_vector!(bl, o2), assemble_vector(mkl(4.0), V)) < TOL
        @test vector_bytes(bl, o2) == 0
        @test occursin("no bilinear form", affine_error(() -> allocate_matrix_and_vector(ol)))
        @test occursin("no bilinear form", affine_error(() -> assemble_matrix!(A, ol)))
        @test occursin("no bilinear form", affine_error(() -> assemble_matrix_and_vector!(A, b, ol)))
    end
end

@testset "a = nothing: no pattern, the memory of a matrix-free operator, its vector bit for bit; a Gridap operator" begin
    # what HyperFEM's projector used before: a matrix-free operator with a mass it never assembles. A tensor field
    # (9 components, ndl 72) makes the positions of a pattern (ndl² per cell) dominate the memory if it were built
    model = CartesianDiscreteModel((0, 1, 0, 1, 0, 1), (4, 4, 4)); dΩ = Measure(Triangulation(model), 2)
    T = TensorValue{3,3,Float64,9}
    W = TestFESpace(model, ReferenceFE(lagrangian, T, 1))
    xh = interpolate(x -> T(ntuple(i -> i * x[1] + x[2], 9)), W)
    l(v) = ∫(v ⊙ xh)dΩ
    for nthreads in (1, 4)
        ol = AffineKernelOperator(nothing, l, W, W; nthreads)
        mf = KernelOperator((u, v) -> l(v), (u, du, v) -> ∫(du ⊙ v)dΩ, W, W; jacobian=:matrixfree, nthreads)
        @test ol.op.pattern.A0 === nothing && Base.summarysize(ol.op) < 1.25 * Base.summarysize(mf)
        x0 = zero_initial_guess(mf)
        @test with_switches(() -> assemble_vector!(zeros(num_free_dofs(W)), ol) == residual!(allocate_residual(mf, x0), mf, x0); tasks=nthreads > 1)
        @test ol.op.pattern.A0 === nothing
    end
    # an operator assembled entirely by Gridap (a multiplier on a boundary: a field on cells of another dimension):
    # update(op, l) does not call `a` nor build another pattern
    model2 = CartesianDiscreteModel((0, 1, 0, 1), (6, 4))
    Ω = Triangulation(model2); dΩ2 = Measure(Ω, 2); Γ = BoundaryTriangulation(model2; tags=[7]); dΓ = Measure(Γ, 2)
    V = TestFESpace(model2, ReferenceFE(lagrangian, Float64, 1); dirichlet_tags=[8]); U = TrialFESpace(V, x -> 1 + x[2])
    M = TestFESpace(Γ, ReferenceFE(lagrangian, Float64, 1))
    X = MultiFieldFESpace([U, TrialFESpace(M)]); Y = MultiFieldFESpace([V, M])
    calls = Ref(0)
    a((u, λ), (v, μ)) = (calls[] += 1; ∫(∇(v) ⋅ ∇(u))dΩ2 + ∫(μ * u + v * λ)dΓ)
    mkl(α) = ((v, μ),) -> ∫(v)dΩ2 + ∫(α * μ)dΓ
    op = quietly(() -> AffineKernelOperator(a, mkl(1.0), X, Y; nthreads=1))
    @test isempty(op.op.regions)
    calls[] = 0; HK.reset_counters!()
    op2 = quietly(() -> update(op, mkl(2.0)))
    @test calls[] == 0 && HK.counters().patterns_built == 0 && op2.op.pattern === op.op.pattern
    @test affine_ok(affine_diffs(op2, affine_ref(a, mkl(2.0), X, Y, dΩ2)))
end

@testset "update(op, l): 4 threads, several regions, a skeleton the Jacobian lacks, interleaved with update(op, a, l)" begin
    model = CartesianDiscreteModel((0, 1, 0, 1), (6, 5))
    Ω1 = Triangulation(model, collect(1:12)); Ω2 = Triangulation(model, collect(13:30))
    dΩ1 = Measure(Ω1, 4); dΩ2 = Measure(Ω2, 4); dΓi = Measure(InterfaceTriangulation(Ω1, Ω2), 4)
    dΓn = Measure(InterfaceTriangulation(Ω1, Ω2), 4)                     # a new interface object: not in the Jacobian
    dΛ2 = Measure(SkeletonTriangulation(Ω2), 4)                           # facets inside Ω2: not in the Jacobian
    V1 = TestFESpace(Ω1, ReferenceFE(lagrangian, Float64, 2); dirichlet_tags=[7])
    V2 = TestFESpace(Ω2, ReferenceFE(lagrangian, Float64, 2); dirichlet_tags=[8])
    X = MultiFieldFESpace([TrialFESpace(V1, x -> 1.0 + x[2]), TrialFESpace(V2, x -> 2.0 - x[2]^2)]); Y = MultiFieldFESpace([V1, V2])
    mka(c) = ((u, p), (v, q)) -> ∫(c * (∇(v) ⋅ ∇(u)))dΩ1 + ∫(∇(q) ⋅ ∇(p) + q * p)dΩ2 + ∫(v.⁺ * p.⁻ + 0.5 * (q.⁻ * u.⁺))dΓi
    mkl(s) = ((v, q),) -> ∫(s * v)dΩ1 + ∫(q)dΩ2
    ln((v, q)) = ∫(v)dΩ1 + ∫(0.3 * v.⁺)dΓn                               # a load on the new interface object
    ls((v, q)) = ∫(q)dΩ2 + ∫(0.4 * mean(q))dΛ2                            # a load on a skeleton of a region
    for nthreads in (1, 4)
        op = AffineKernelOperator(mka(1.0), mkl(1.0), X, Y; nthreads)
        @test length(op.op.regions) == 2
        a = mka(1.0)
        for (step, f) in enumerate((o -> update(o, mkl(2.0)), o -> update(o, ln), o -> update(o, mka(3.0), ln), o -> update(o, ls),
                                    o -> update(o, mkl(0.5))))
            op = f(op)
            step == 3 && (a = mka(3.0))
            l = HK.forms(op)[2]
            @test isempty(op.op.fallback.rtrians) && isempty(op.op.fallback.jtrians)
            @test affine_ok(with_switches(() -> affine_diffs(op, affine_ref(a, l, X, Y, dΩ1)); tasks=nthreads > 1))
            if step != 3                                                  # update(op, l) as update(op, a, l), bit for bit
                A1, b1 = with_switches(() -> assembled(op); tasks=nthreads > 1)
                A2, b2 = with_switches(() -> assembled(update(op, a, l)); tasks=nthreads > 1)
                @test nonzeros(A1) == nonzeros(A2) && b1 == b2
            end
        end
    end
end

@testset "clear errors" begin
    # a form with the wrong arity: at once, not a part assembled by Gridap that fails later
    pe = poisson_2d()
    ae(u, v) = ∫(∇(v) ⋅ ∇(u))pe.dΩ; le(v) = ∫(v)pe.dΩ
    @test occursin("l(v)", affine_error(() -> AffineKernelOperator(ae, ae, pe.U, pe.V)))
    @test occursin("a(u, v)", affine_error(() -> AffineKernelOperator(le, le, pe.U, pe.V)))
    ope = AffineKernelOperator(ae, le, pe.U, pe.V)
    @test occursin("l(v)", affine_error(() -> update(ope, ae, ae)))
    @test occursin("l(v)", affine_error(() -> update(ope, ae)))
    @test occursin("update(op, a, l)", affine_error(() -> allocate_matrix_and_vector(AffineKernelOperator(nothing, le, pe.V, pe.V))))
    # matrix-free: the lift needs the matrix; the message points to a KernelOperator of a − l
    pp = poisson_2d()
    msg = affine_error(() -> AffineKernelOperator((u, v) -> ∫(∇(v) ⋅ ∇(u))pp.dΩ, v -> ∫(v)pp.dΩ, pp.U, pp.V; jacobian=:matrixfree))
    @test occursin("matrix-free", msg) && occursin("KernelOperator", msg)
end

@testset "abstract supertypes and matches_pattern" begin
    @test KernelOperator <: HK.AbstractKernelOperator <: Gridap.Algebra.NonlinearOperator
    @test AffineKernelOperator <: HK.AbstractAffineKernelOperator
    @test all(s -> Base.ispublic(HK, s) && !Base.isexported(HK, s), (:AbstractKernelOperator, :AbstractAffineKernelOperator, :matches_pattern))
    p = poisson_2d()
    op = KernelOperator(p.res, p.jac, p.U, p.V); x = zero_initial_guess(op)
    A = allocate_jacobian(op, x); n = size(A, 1)
    q = circshift(1:n, 1); B = A[q, q]                    # same size and number of nonzeros, other structure
    @test HK.matches_pattern(A, op) && HK.matches_pattern(copy(A), op) && !HK.matches_pattern(B, op)
    @test_throws ErrorException jacobian!(B, op, x)      # `check_matrix` still refuses it
    mf = KernelOperator(p.res, p.jac, p.U, p.V; jacobian=:matrixfree)
    @test HK.matches_pattern(allocate_jacobian(mf, x), mf) && HK.matches_pattern(A, mf)
    a(u, v) = ∫(∇(v) ⋅ ∇(u))p.dΩ; l(v) = ∫(v)p.dΩ
    aop = AffineKernelOperator(a, l, p.U, p.V); K, _ = allocate_matrix_and_vector(aop)
    @test HK.matches_pattern(K, aop) && !HK.matches_pattern(B, aop) && !HK.matches_pattern(K, AffineKernelOperator(nothing, l, p.U, p.V))
end
