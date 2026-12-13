# Affine operators (`AffineKernelOperator`, src/affine.jl): the matrix K of a(du, v) and the vector b = l − K_fD u_D
# of a linear problem in one pass, against Gridap's `AffineFEOperator`: real and complex spaces, Q1/Q2, uniform and
# general cells, linear maps on and off, matrix products and point by point, a multi-field problem with a field on a
# subdomain, volume and boundary integrals, a `∇(u)'` form with complex Dirichlet values (where −r(0) of the residual
# conjugates them and the lift must not), 1 and 4 threads (tasks forced), `update` on the fast path, Dirichlet values
# changed in place, `l = nothing`, a skeleton term in `l`, a factorised Jacobian, Dirichlet values on the second
# field with absent blocks, a vector that is a `view`, and the clear errors. No allocations: test_perf_invariants.jl.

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

@testset "clear errors" begin
    # what is not lifted yet: skeleton integrals in `a`, parts assembled by Gridap, matrix-free, H(div)
    s = ip_poisson()
    @test occursin("skeleton", affine_error(() -> AffineKernelOperator((u, v) -> s.jac(u, u, v), v -> ∫(v)s.p.dΩ, s.p.U, s.p.V)))
    pp = poisson_2d()
    @test occursin("matrix-free", affine_error(() -> AffineKernelOperator((u, v) -> ∫(∇(v) ⋅ ∇(u))pp.dΩ, v -> ∫(v)pp.dΩ, pp.U, pp.V;
                                                                         jacobian=:matrixfree)))
    afb(u, v) = u isa HK.ProbeField ? error("not on probes") : ∫(∇(v) ⋅ ∇(u))pp.dΩ
    @test occursin("hybrid fallback", affine_error(() -> AffineKernelOperator(afb, v -> ∫(v)pp.dΩ, pp.U, pp.V)))
    lfb(v) = v isa HK.ProbeField ? error("not on probes") : ∫(v)pp.dΩ          # a fallback in the load only
    @test occursin("hybrid fallback", affine_error(() -> AffineKernelOperator((u, v) -> ∫(∇(v) ⋅ ∇(u))pp.dΩ, lfb, pp.U, pp.V)))
    # `update` towards a form with a skeleton term in `a`
    opu = AffineKernelOperator((u, v) -> ∫(∇(v) ⋅ ∇(u))s.p.dΩ, v -> ∫(v)s.p.dΩ, s.p.U, s.p.V)
    @test occursin("skeleton", affine_error(() -> update(opu, (u, v) -> s.jac(u, u, v), v -> ∫(v)s.p.dΩ)))
    # an interface integral between two regions (fields on different subdomains) in `a`
    mi = CartesianDiscreteModel((0, 1, 0, 1), (6, 5))
    Ω1 = Triangulation(mi, collect(1:12)); Ω2 = Triangulation(mi, collect(13:30))
    dΩ1 = Measure(Ω1, 2); dΩ2 = Measure(Ω2, 2); dΓi = Measure(InterfaceTriangulation(Ω1, Ω2), 2)
    V1 = TestFESpace(Ω1, ReferenceFE(lagrangian, Float64, 1); dirichlet_tags=[5]); V2 = TestFESpace(Ω2, ReferenceFE(lagrangian, Float64, 1))
    Xi = MultiFieldFESpace([TrialFESpace(V1, 1.0), TrialFESpace(V2)]); Yi = MultiFieldFESpace([V1, V2])
    ai((u, p), (v, q)) = ∫(∇(v) ⋅ ∇(u))dΩ1 + ∫(∇(q) ⋅ ∇(p))dΩ2 + ∫(v.⁺ * p.⁻ + q.⁻ * u.⁺)dΓi
    @test occursin("interface", affine_error(() -> AffineKernelOperator(ai, ((v, q),) -> ∫(v)dΩ1, Xi, Yi)))
    model = Gridap.Geometry.UnstructuredDiscreteModel(CartesianDiscreteModel((0, 1, 0, 1), (3, 3)))
    dΩr = Measure(Triangulation(model), 2)
    Vq = TestFESpace(model, ReferenceFE(raviart_thomas, Float64, 0); conformity=:Hdiv, dirichlet_tags=[5])
    Uq = TrialFESpace(Vq, VectorValue(0.0, 1.0))
    @test occursin("H(div)", affine_error(() -> AffineKernelOperator((u, v) -> ∫(u ⋅ v)dΩr, v -> ∫(VectorValue(1.0, 0.0) ⋅ v)dΩr, Uq, Vq)))
end
