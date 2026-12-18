# Configuration of the hMRE + vacuum example (examples/hmre_vacuum_2d): FE spaces on a sub-triangulation of
# the model, integrals on parts of it with different integrands, the boundary of a subdomain as an internal
# interface (faces interior to the model), and an auxiliary field that is an FE function of a space defined on
# that interface. Every case against pure Gridap (tolerance TOL), without hybrid fallback.

nofallback_sub(op) = isempty(op.fallback.rtrians) && isempty(op.fallback.jtrians)

κa(g) = (1 + g ⋅ g) * g                    # nonlinear "solid" law on Ωa
dκa(g, dg) = (1 + g ⋅ g) * dg + 2 * (g ⋅ dg) * g

@testset "space on a sub-triangulation, integrals on its parts with different laws" begin
    s = two_subdomains()
    for order in (1, 2)
        dΩa = Measure(s.Ωa, 2order); dΩb = Measure(s.Ωb, 2order)
        V = TestFESpace(s.Ωd, ReferenceFE(lagrangian, Float64, order); dirichlet_tags=[7])   # left edge
        U = TrialFESpace(V, x -> x[2])
        res(φ, v) = ∫(∇(v) ⋅ (κa ∘ ∇(φ)))dΩa + ∫(2.0 * (∇(v) ⋅ ∇(φ)))dΩb
        jac(φ, dφ, v) = ∫(∇(v) ⋅ (dκa ∘ (∇(φ), ∇(dφ))))dΩa + ∫(2.0 * (∇(v) ⋅ ∇(dφ)))dΩb
        op = KernelOperator(res, jac, U, V)
        @test nofallback_sub(op)
        @test length(op.jgroups) == 2 && sort([length(g.cellmap) for g in op.jgroups]) == sort([num_cells(s.Ωa), num_cells(s.Ωb)])
        c = check(res, jac, U, V, randx(U; scale=0.5); op)
        @test c.res < TOL && c.jac < TOL
        # update: the cell maps and colourings of the sub-triangulations are reused, not recomputed
        res2(φ, v) = ∫(∇(v) ⋅ (κa ∘ ∇(φ)))dΩa + ∫(3.0 * (∇(v) ⋅ ∇(φ)))dΩb
        jac2(φ, dφ, v) = ∫(∇(v) ⋅ (dκa ∘ (∇(φ), ∇(dφ))))dΩa + ∫(3.0 * (∇(v) ⋅ ∇(dφ)))dΩb
        op2 = HK.update(op, res2, jac2)
        for g2 in vcat(op2.rgroups, op2.jgroups)
            g = vcat(op.rgroups, op.jgroups)[findfirst(g -> g.trian === g2.trian, vcat(op.rgroups, op.jgroups))]
            @test g2.cellmap === g.cellmap && g2.colors === g.colors
        end
        c = check(res2, jac2, U, V, randx(U; scale=0.5); op=op2)
        @test c.res < TOL && c.jac < TOL
    end
end

@testset "boundary of a subdomain as interface: traction from an FE function on the interface" begin
    s = two_subdomains()
    Γ = BoundaryTriangulation(s.Ωa, tags="interior")       # faces of Ωa interior to the model: x = 1 and y = 0.75
    @test num_cells(Γ) > 0
    dΩa = Measure(s.Ωa, 2); dΓ = Measure(Γ, 4)
    reffe = ReferenceFE(lagrangian, VectorValue{2,Float64}, 1)
    # auxiliary field living on an FE space over the interface itself (as the Maxwell traction tmaxw)
    t = interpolate_everywhere(x -> VectorValue(0.1 * x[2], -0.2 + x[1]), FESpace(Γ, reffe))
    n = get_normal_vector(Γ)
    V = TestFESpace(s.Ωa, reffe; dirichlet_tags=[7], dirichlet_masks=[(true, true)])
    U = TrialFESpace(V, x -> VectorValue(0.0, 0.0))
    α = 3.0
    res(u, v) = ∫(∇(v)' ⊙ (P_svk ∘ (Fk ∘ (∇(u)'))))dΩa + ∫(v ⋅ t)dΓ + ∫(α * (u ⋅ n) * (v ⋅ n))dΓ
    jac(u, du, v) = ∫(∇(v)' ⊙ (dP_svk ∘ (Fk ∘ (∇(u)'), ∇(du)')))dΩa + ∫(α * (du ⋅ n) * (v ⋅ n))dΓ
    x = randx(U; scale=0.05)
    for nthreads in (1, Threads.nthreads())
        op = KernelOperator(res, jac, U, V; nthreads)
        @test nofallback_sub(op)
        @test any(g -> g.trian === Γ, op.rgroups)
        c = check(res, jac, U, V, x; op)
        @test c.res < TOL && c.jac < TOL
        @test all(a -> a.bytes == 0, allocations(op, x))
    end
    # the interface field is read at every assembly (updated in place, as in the staggered loop)
    op = KernelOperator(res, jac, U, V)
    b1 = copy(Algebra.residual(op, x))
    get_free_dof_values(t) .*= 2.0
    @test reldiff(Algebra.residual(op, x), Algebra.residual(gridap_op((; res, jac, U, V)), x)) < TOL
    @test !(Algebra.residual(op, x) ≈ b1)
end

@testset "field on the other subdomain driven by Dirichlet values on the interface" begin
    s = two_subdomains()
    dΩb = Measure(s.Ωb, 2)
    reffe = ReferenceFE(lagrangian, VectorValue{2,Float64}, 1)
    V = TestFESpace(s.Ωb, reffe; dirichlet_tags=["interior", "tag_8"])    # interface (and top) + right edge
    U = TrialFESpace(V, [x -> VectorValue(0.01 * x[2], 0.0), x -> VectorValue(0.0, 0.0)])
    res(u, v) = ∫(∇(v)' ⊙ (P_svk ∘ (Fk ∘ (∇(u)'))))dΩb
    jac(u, du, v) = ∫(∇(v)' ⊙ (dP_svk ∘ (Fk ∘ (∇(u)'), ∇(du)')))dΩb
    op = KernelOperator(res, jac, U, V)
    x = randx(U; scale=0.01)
    c = check(res, jac, U, V, x; op)
    @test c.res < TOL && c.jac < TOL
    # new interface displacement (as the staggered coupling): Dirichlet values changed in place, same operator
    TrialFESpace!(U, [x -> VectorValue(0.03 * x[2], -0.01), x -> VectorValue(0.0, 0.0)])
    @test reldiff(Algebra.residual(op, x), Algebra.residual(gridap_op((; res, jac, U, V)), x)) < TOL
    @test reldiff(Algebra.jacobian(op, x), Algebra.jacobian(gridap_op((; res, jac, U, V)), x)) < TOL
end

@testset "fields on different subdomains: regions, an integral across two of them, update and errors" begin
    model = CartesianDiscreteModel((0, 1, 0, 1), (8, 6))
    Ω = Triangulation(model); dΩ = Measure(Ω, 4)
    Ω1 = Triangulation(model, findall([isodd(i) || i > 30 for i in 1:num_cells(Ω)])); dΩ1 = Measure(Ω1, 4)
    V = TestFESpace(model, ReferenceFE(lagrangian, Float64, 2); dirichlet_tags=[7]); U = TrialFESpace(V, 1.0)
    V1 = TestFESpace(Ω1, ReferenceFE(lagrangian, Float64, 2)); U1 = TrialFESpace(V1)
    X = MultiFieldFESpace([U, U1]); Y = MultiFieldFESpace([V, V1])
    mk(α) = (((u, p), (v, q)) -> ∫(∇(v) ⋅ ∇(u) - v)dΩ + ∫(q * u + v * p + α * (q * p))dΩ1,
             ((u, p), (du, dp), (v, q)) -> ∫(∇(v) ⋅ ∇(du))dΩ + ∫(q * du + v * dp + α * (q * dp))dΩ1)
    x = randx(X; scale=1.0)
    for nt in (1, 4)
        op = KernelOperator(mk(0.1)..., X, Y; nthreads=nt)
        @test nofallback_sub(op) && length(op.regions) == 2
        c = check(mk(0.1)..., X, Y, x; op)
        @test c.res < TOL && c.jac < TOL
        if nt == 1
            b = allocate_residual(op, x); A = allocate_jacobian(op, x)
            residual!(b, op, x); jacobian!(A, op, x)
            @test (@allocated residual!(b, op, x)) == 0 && (@allocated jacobian!(A, op, x)) == 0
        end
    end
    op = KernelOperator(mk(0.1)..., X, Y)
    HK.reset_counters!()
    op2 = HK.update(op, mk(0.3)...)                 # another coefficient: fast path, same pattern
    @test HK.counters().update_fast == 1 && op2.pattern === op.pattern
    c = check(mk(0.3)..., X, Y, x; op=op2)
    @test c.res < TOL && c.jac < TOL
    @test_throws HK.FieldNotDefined KernelOperator(((u, p), (v, q)) -> ∫(p * q)dΩ, ((u, p), (du, dp), (v, q)) -> ∫(dp * q)dΩ, X, Y)
    @test_throws ArgumentError KernelOperator(mk(0.1)..., X, Y; jacobian=:matrixfree)
    @test_throws ArgumentError HK.nonzero_positions(op)
    @test all(a -> a.bytes == 0, HK.allocations(op, x))          # the sample cell of each group is one of its region
    # data across the two regions, filled only on the cells of each group: an FE function (value and gradient) in the
    # volume and the normal on a boundary crossing both regions; one task and several tasks per array
    uh0 = FEFunction(U, randn(num_free_dofs(U)))
    Γb = BoundaryTriangulation(model; tags=[5, 6]); dΓb = Measure(Γb, 4); nb = get_normal_vector(Γb)
    ad((u, p), (v, q)) = ∫((1 + uh0 * uh0) * (∇(v) ⋅ ∇(u)) + (∇(uh0) ⋅ ∇(v)) * u)dΩ + ∫(q * u + v * p + q * p)dΩ1 +
                         ∫((nb ⋅ ∇(u)) * v)dΓb
    w0 = HK.AUX_WORK_PER_TASK[]
    try
        HK.AUX_WORK_PER_TASK[] = 1
        for nt in (1, 4)
            opd = KernelOperator((x, y) -> ad(x, y) - ∫(y[1])dΩ, (x, dx, y) -> ad(dx, y), X, Y; nthreads=nt)
            @test nofallback_sub(opd)
            cd = check((x, y) -> ad(x, y) - ∫(y[1])dΩ, (x, dx, y) -> ad(dx, y), X, Y, x; op=opd)
            @test cd.res < TOL && cd.jac < TOL
        end
    finally
        HK.AUX_WORK_PER_TASK[] = w0
    end
    # a field whose space has no cells (a space on a tag with no cells; in the future, a part of a distributed mesh
    # without that subdomain): in no region, the other fields compiled; using it where it has no cells is an error
    Ω0 = Triangulation(model, Int[])
    V0 = TestFESpace(Ω0, ReferenceFE(lagrangian, Float64, 1)); U0 = TrialFESpace(V0)
    r0(u, v) = ∫(∇(v) ⋅ ∇(u) - v)dΩ
    j0(u, du, v) = ∫(∇(v) ⋅ ∇(du))dΩ
    for (Xe, Ye, re, je) in ((MultiFieldFESpace([U, U0]), MultiFieldFESpace([V, V0]), ((u, p), (v, q)) -> r0(u, v), ((u, p), (du, dp), (v, q)) -> j0(u, du, v)),
                             (MultiFieldFESpace([U0, U]), MultiFieldFESpace([V0, V]), ((p, u), (q, v)) -> r0(u, v), ((p, u), (dp, du), (q, v)) -> j0(u, du, v)))
        ope = KernelOperator(re, je, Xe, Ye)
        @test nofallback_sub(ope)
        ce = check(re, je, Xe, Ye, randx(Xe; scale=1.0); op=ope)
        @test ce.res < TOL && ce.jac < TOL
    end
    # that field integrated on its own subdomain, which has no cells: the integral is skipped, not a fallback
    dΩ0 = Measure(Ω0, 2)
    rz((u, p), (v, q)) = r0(u, v) + ∫(q * p + ∇(q) ⋅ ∇(p))dΩ0
    jz((u, p), (du, dp), (v, q)) = j0(u, du, v) + ∫(q * dp + ∇(q) ⋅ ∇(dp))dΩ0
    Xz, Yz = MultiFieldFESpace([U, U0]), MultiFieldFESpace([V, V0])
    opz = @test_logs KernelOperator(rz, jz, Xz, Yz)
    @test nofallback_sub(opz)
    cz = check(rz, jz, Xz, Yz, randx(Xz; scale=1.0); op=opz)
    @test cz.res < TOL && cz.jac < TOL
    @test_throws HK.FieldNotDefined KernelOperator(((u, p), (v, q)) -> ∫(∇(v) ⋅ ∇(u) + p * q)dΩ, ((u, p), (du, dp), (v, q)) -> ∫(∇(v) ⋅ ∇(du) + dp * q)dΩ,
                                                   MultiFieldFESpace([U, U0]), MultiFieldFESpace([V, V0]))
end

@testset "three fields on four regions, volume and boundary integrals and a functional, real and complex" begin
    model = simplexify(CartesianDiscreteModel((-1, 1, -1, 1), (8, 8)))
    Ω = Triangulation(model)
    r = map(c -> norm(sum(c) / length(c)), get_cell_coordinates(Ω))
    reg = map(x -> x < 0.35 ? 1 : x < 0.55 ? 2 : x < 0.7 ? 3 : 4, r)          # air, solid, coating, water
    Tr(ids) = Triangulation(model, [k in ids for k in reg])
    Ωa, Ωs, Ωc, Ωw, Ωp, Ωu = Tr((1,)), Tr((2,)), Tr((3,)), Tr((4,)), Tr((3, 4)), Tr((2, 3))
    Γ = BoundaryTriangulation(model; tags="boundary")                       # in the water
    dΩa, dΩs, dΩc, dΩw, dΩp, dΓ = Measure(Ωa, 4), Measure(Ωs, 4), Measure(Ωc, 4), Measure(Ωw, 4), Measure(Ωp, 4), Measure(Γ, 4)
    g(x) = 1 + x[1]^2
    for Tv in (Float64, ComplexF64)
        vt = Vector{Tv}
        Vp = TestFESpace(Ωp, ReferenceFE(lagrangian, Float64, 2); vector_type=vt)
        Vu = TestFESpace(Ωu, ReferenceFE(lagrangian, VectorValue{2,Float64}, 2); vector_type=vt)
        Va = TestFESpace(Ωa, ReferenceFE(lagrangian, Float64, 1); vector_type=vt)
        Y = MultiFieldFESpace([Vp, Vu, Va]); X = MultiFieldFESpace([TrialFESpace(Vp), TrialFESpace(Vu), TrialFESpace(Va)])
        B(k, (p, u, pa), (q, v, qa)) = ∫(∇(q) ⋅ ∇(p) - k * (q * p))dΩw + ∫(0.5 * (q * p))dΩp +
            ∫(∇(q) ⋅ ∇(p) + q * (∇ ⋅ u) + (∇ ⋅ v) * p + ε(v) ⊙ ε(u))dΩc + ∫(ε(v) ⊙ ε(u) - k * (v ⋅ u))dΩs +
            ∫(∇(qa) ⋅ ∇(pa) - k * (qa * pa))dΩa + ∫(g * (q * p))dΓ
        mk(k) = ((x, y) -> B(k, x, y) - ∫(y[3])dΩa, (x, dx, y) -> B(k, dx, y))
        k1, k2 = Tv === Float64 ? (1.5, 2.5) : (1.5 + 0.2im, 2.5 - 0.1im)
        x = Tv.(randx(X; scale=1.0)) .+ (Tv === Float64 ? 0 : im) .* randx(X; scale=1.0)
        op = KernelOperator(mk(k1)..., X, Y)
        @test nofallback_sub(op) && length(op.regions) == 4
        c = check(mk(k1)..., X, Y, x; op)
        @test c.res < TOL && c.jac < TOL
        gop = get_algebraic_operator(FEOperator(mk(k1)..., X, Y))
        @test nnz(Algebra.jacobian(op, x)) == nnz(Algebra.jacobian(gop, x))
        HK.reset_counters!()
        op2 = HK.update(op, mk(k2)...)
        @test HK.counters().update_fast == 1
        c2 = check(mk(k2)..., X, Y, x; op=op2)
        @test c2.res < TOL && c2.jac < TOL
        # a functional of the three fields, compiled by regions: an integral across two regions, a Biot-like one, the
        # boundary and a fluid–structure interface; no warning and nothing summed by Gridap
        Γw = InterfaceTriangulation(Ωw, Ωc); nw = get_normal_vector(Γw).⁺; dΓw = Measure(Γw, 4)
        sqv(v) = sum(abs2, v.data)
        fJ(k) = ((p, u, pa),) -> ∫(k * (abs2 ∘ p) + (sqv ∘ ∇(p)))dΩp + ∫(p * (conj ∘ (∇ ⋅ u)) + sqv ∘ u)dΩc +
                                 ∫(g * (abs2 ∘ p))dΓ + ∫(p.⁺ * (conj ∘ (u.⁻ ⋅ nw)))dΓw + ∫(abs2 ∘ pa)dΩa
        xh = FEFunction(X, x)
        J = @test_logs KernelFunctional(fJ(k1), X; nthreads=1)
        @test isempty(J.fallback) && length(J.regions) == 4
        v = J(x)
        @test v isa Tv && isapprox(v, sum(fJ(k1)(xh)); rtol=TOL)
        @test isapprox(update(J, fJ(k2))(x), sum(fJ(k2)(xh)); rtol=TOL)
        Γa = InterfaceTriangulation(Ωa, Ωs); na = get_normal_vector(Γa).⁺; dΓa = Measure(Γa, 4)
        fJ3(xx) = fJ(k2)(xx) + ∫(sqv ∘ xx[2])dΩs + ∫(abs2 ∘ (xx[3].⁺ - (xx[2].⁻ ⋅ na)))dΓa     # another form: the full path of `update`,
        @test isapprox(update(J, fJ3)(x), sum(fJ3(xh)); rtol=TOL)                                # a volume term and an interface more
        w0 = HK.WORK_PER_TASK[]; HK.WORK_PER_TASK[] = 1          # a task per chunk of cells of every group
        try
            @test isapprox(KernelFunctional(fJ(k1), X; nthreads=4)(x), v; rtol=TOL)
        finally
            HK.WORK_PER_TASK[] = w0
        end
        gJ = J.groups[1]; dv = [get_dirichlet_dof_values(s) for s in HK.field_spaces(X)]; ax = HK.aux_data(J, gJ)
        call, c1 = gJ.colors[1], gJ.colors[1][1:1]
        HK.functional_cells(Val(:sum), J, gJ, x, dv, ax, call)
        @test (@allocated HK.functional_cells(Val(:sum), J, gJ, x, dv, ax, c1)) == (@allocated HK.functional_cells(Val(:sum), J, gJ, x, dv, ax, call))
        Jmax = KernelFunctional(((p, u, pa),) -> ∫(abs2 ∘ p)dΩp, X; reduce=:max)      # an extremum across two regions
        @test Jmax(x) ≈ maximum(maximum, (abs2 ∘ xh[1])(get_cell_points(dΩp.quad))) rtol = TOL
    end
end
