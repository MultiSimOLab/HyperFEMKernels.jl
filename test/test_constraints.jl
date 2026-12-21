# Linear constraints between dofs (`constraints = c`): the condensed residual, Jacobian and affine system against
# Cᵀ r, Cᵀ J C and Cᵀ (b − K x⁰) built with SparseArrays, and solutions against Gridap's FESpaceWithLinearConstraints.
# The constraints are written by hand (any constraint is exact for the algebra): every 11th free dof is a slave of two
# free dofs and, when the field has Dirichlet dofs, of one Dirichlet dof; its masters are not its neighbours on the
# mesh in general, so the condensation adds entries to the pattern.

function handmade_constraints(U; every=11)
    nfree, ndir = num_free_dofs(U), num_dirichlet_dofs(U)
    slaves = Int32.(every:every:nfree-3)
    masters = [ndir > 0 ? Int32[s - 1, s + 3, -1] : Int32[s - 1, s + 3] for s in slaves]
    weights = [ndir > 0 ? [0.5, 0.25, 0.25] : [0.6, 0.4] for s in slaves]
    (slaves=slaves, masters=Table(masters), weights=Table(weights))     # any object with these fields is accepted
end

"`C` (identity on the other dofs, the free weights on the slave rows), `x⁰` (the Dirichlet part) and the slaves."
function reference_condensation(cs, U)
    Us = U isa MultiFieldFESpace ? U.spaces : [U]
    offsets = cumsum([0; num_free_dofs.(Us)])
    n = offsets[end]
    T = eltype(get_vector_type(U))
    slave = falses(n)
    for (f, c) in enumerate(cs), s in (c === nothing ? Int32[] : c.slaves)
        slave[offsets[f]+s] = true
    end
    I, J, W, x0 = Int[], Int[], Float64[], zeros(T, n)
    for i in 1:n
        slave[i] || (push!(I, i); push!(J, i); push!(W, 1.0))
    end
    for (f, c) in enumerate(cs)
        c === nothing && continue
        g = get_dirichlet_dof_values(Us[f])
        for (k, s) in enumerate(c.slaves), (m, w) in zip(c.masters[k], c.weights[k])
            m > 0 ? (push!(I, offsets[f] + s); push!(J, offsets[f] + m); push!(W, w)) : (x0[offsets[f]+s] += w * g[-m])
        end
    end
    sparse(I, J, W, n, n), x0, findall(slave)
end

"Expected condensed residual and Jacobian at `x` (the default slave diagonal: mean of |J[s,s]| of each field)."
function expected_condensed(op0, cs, U, x; diag=nothing)
    C, x0, slaves = reference_condensation(cs, U)
    xf = C * x + x0
    J, r = jacobian(op0, xf), residual(op0, xf)
    d = diag === nothing ? sum(abs, J[s, s] for s in slaves) / length(slaves) : diag
    C' * r, C' * J * C + sparse(slaves, slaves, fill(d, length(slaves)), length(x), length(x)), slaves
end

l2(e, dΩ) = sqrt(abs(sum(∫(e ⋅ e)dΩ)))
bytes_of(f!, args...) = (f!(args...); @allocated f!(args...))

@testset "constraints between dofs" begin
    f(x) = sin(3x[1]) + x[2]
    @testset "condensed system: $name" for (name, simplex, order, vec) in
                                           (("Q1 scalar", false, 1, false), ("Q2 vector", false, 2, true),
                                            ("P2 scalar", true, 2, false), ("P1 vector", true, 1, true))
        model = CartesianDiscreteModel((0, 1, 0, 1), (6, 5))
        simplex && (model = simplexify(model))
        dΩ = Measure(Triangulation(model), 2order + 2)
        if vec
            V = TestFESpace(model, ReferenceFE(lagrangian, VectorValue{2,Float64}, order); dirichlet_tags="boundary")
            U = TrialFESpace(V, x -> VectorValue(x[1], 1 - x[2]))
            res = (u, v) -> ∫(∇(v) ⊙ ∇(u) - VectorValue(1.0, 0.5) ⋅ v)dΩ
            jac = (u, du, v) -> ∫(∇(v) ⊙ ∇(du))dΩ
        else
            V = TestFESpace(model, ReferenceFE(lagrangian, Float64, order); dirichlet_tags="boundary")
            U = TrialFESpace(V, x -> x[1] + 2x[2])
            res = (u, v) -> ∫(∇(v) ⋅ ((1 + u * u) * ∇(u)) - f * v)dΩ
            jac = (u, du, v) -> ∫(∇(v) ⋅ ((1 + u * u) * ∇(du)) + ∇(v) ⋅ ((2 * u * du) * ∇(u)))dΩ
        end
        c = handmade_constraints(U)
        op0 = KernelOperator(res, jac, U, V; nthreads=1)
        op = KernelOperator(res, jac, U, V; nthreads=1, constraints=c)
        x = randx(U; scale=0.3)
        b, A = residual(op, x), jacobian(op, x)
        rref, Aref, slaves = expected_condensed(op0, [c], U, x)
        @test reldiff(b, rref) < TOL && reldiff(Matrix(A), Matrix(Aref)) < TOL
        x[slaves] .= 7.0                                          # the slaves of the state are not read
        @test residual(op, x) == b && jacobian(op, x) == A
        vec || continue
        @test norm(A - A') <= TOL * norm(A)                       # a symmetric form keeps a symmetric matrix
    end

    @testset "affine system, solution, two fields, complex" begin
        model = CartesianDiscreteModel((0, 1, 0, 1), (8, 7))
        dΩ = Measure(Triangulation(model), 4)
        V = TestFESpace(model, ReferenceFE(lagrangian, Float64, 2); dirichlet_tags="boundary")
        U = TrialFESpace(V, x -> x[1] * x[2] + 1)
        a(u, v) = ∫(∇(v) ⋅ ∇(u) + u * v)dΩ
        l(v) = ∫((x -> x[1]^2) * v)dΩ
        c = handmade_constraints(U)
        aop0, aop = AffineKernelOperator(a, l, U, V), AffineKernelOperator(a, l, U, V; constraints=c)
        K, b = assemble_matrix_and_vector!(allocate_matrix_and_vector(aop0)..., aop0)
        A, bc = assemble_matrix_and_vector!(allocate_matrix_and_vector(aop)..., aop)
        C, x0, slaves = reference_condensation([c], U)
        d = sum(abs, K[s, s] for s in slaves) / length(slaves)
        D = sparse(slaves, slaves, fill(d, length(slaves)), size(K)...)
        @test reldiff(bc, C' * (b - K * x0)) < TOL && reldiff(Matrix(A), Matrix(C' * K * C + D)) < TOL
        @test assemble_matrix!(similar(A), aop) == A
        @test reldiff(assemble_vector!(similar(bc), aop), C' * assemble_vector!(similar(b), aop0)) < TOL
        x = HK.fill_slaves!(A \ bc, aop)
        Vc = FESpaceWithLinearConstraints(c.slaves, c.masters, c.weights, V)
        uc = solve(AffineFEOperator(a, l, TrialFESpace(Vc, x -> x[1] * x[2] + 1), Vc))
        @test l2(FEFunction(U, x) - uc, dΩ) < 1e-10

        # two fields, the second without constraints: the default diagonal and one number for every field; a new load
        W = TestFESpace(model, ReferenceFE(lagrangian, Float64, 1); dirichlet_tags="tag_1")
        Y, X = MultiFieldFESpace([V, W]), MultiFieldFESpace([U, TrialFESpace(W, 0.5)])
        a2((u, φ), (v, w)) = ∫(∇(v) ⋅ ∇(u) + ∇(w) ⋅ ∇(φ) + 0.3 * (w * u) + φ * v)dΩ
        l2f(s) = ((v, w),) -> ∫(s * v + w)dΩ
        K2, bb2 = assemble_matrix_and_vector!(allocate_matrix_and_vector(AffineKernelOperator(a2, l2f(1.0), X, Y))...,
                                              AffineKernelOperator(a2, l2f(1.0), X, Y))
        C2, x02, s2 = reference_condensation([c, nothing], X)
        for diag in (nothing, 2.5)
            op2 = AffineKernelOperator(a2, l2f(1.0), X, Y; constraints=(c, nothing), slave_diagonal=diag)
            A2, b2 = assemble_matrix_and_vector!(allocate_matrix_and_vector(op2)..., op2)
            d = diag === nothing ? sum(abs, K2[s, s] for s in s2) / length(s2) : diag
            D2 = sparse(s2, s2, fill(d, length(s2)), size(K2)...)
            @test reldiff(Matrix(A2), Matrix(C2' * K2 * C2 + D2)) < TOL && reldiff(b2, C2' * (bb2 - K2 * x02)) < TOL
            op2b = HK.update(op2, l2f(2.0))
            @test assemble_matrix_and_vector!(similar(A2), similar(b2), op2b)[1] == A2
        end

        # complex Helmholtz: real weights on complex values
        Vz = TestFESpace(model, ReferenceFE(lagrangian, Float64, 1); dirichlet_tags="boundary", vector_type=Vector{ComplexF64})
        Uz = TrialFESpace(Vz, x -> (1 + 0.5im) * x[1])
        az(u, v) = ∫(∇(v) ⋅ ∇(u) - (9.0 + 1.0im) * (v * u))dΩ
        lz(v) = ∫((1.0 - 2.0im) * v)dΩ
        cz = handmade_constraints(Uz; every=7)
        Kz, bz = assemble_matrix_and_vector!(allocate_matrix_and_vector(AffineKernelOperator(az, lz, Uz, Vz))...,
                                             AffineKernelOperator(az, lz, Uz, Vz))
        opz = AffineKernelOperator(az, lz, Uz, Vz; constraints=cz)
        Az, bcz = assemble_matrix_and_vector!(allocate_matrix_and_vector(opz)..., opz)
        Cz, x0z, sz = reference_condensation([cz], Uz)
        dz = sum(abs, Kz[s, s] for s in sz) / length(sz)
        @test reldiff(Matrix(Az), Matrix(Cz' * Kz * Cz + sparse(sz, sz, fill(dz, length(sz)), size(Kz)...))) < TOL &&
              reldiff(bcz, Cz' * (bz - Kz * x0z)) < TOL
    end

    # The matrix-free operator: the columns of the condensed Jacobian, the slaves of the state and of the increment not
    # read, the same bits with one or four threads; a Newton loop with GMRES and the lagged condensed matrix gives the
    # solution of the assembled operator; BlockJacobi (and so Chebyshev) and PMultigrid refuse them
    @testset "matrix-free: $name" for (name, order, vec) in (("Q1 scalar", 1, false), ("Q2 vector", 2, true))
        model = CartesianDiscreteModel((0, 1, 0, 1), (6, 5))
        dΩ = Measure(Triangulation(model), 2order + 2)
        if vec
            V = TestFESpace(model, ReferenceFE(lagrangian, VectorValue{2,Float64}, order); dirichlet_tags="boundary")
            U = TrialFESpace(V, x -> VectorValue(x[1], 1 - x[2]))
            res = (u, v) -> ∫(∇(v) ⊙ ∇(u) - VectorValue(1.0, 0.5) ⋅ v)dΩ
            jac = (u, du, v) -> ∫(∇(v) ⊙ ∇(du))dΩ
        else
            V = TestFESpace(model, ReferenceFE(lagrangian, Float64, order); dirichlet_tags="boundary")
            U = TrialFESpace(V, x -> x[1] + 2x[2])
            res = (u, v) -> ∫(∇(v) ⋅ ((1 + u * u) * ∇(u)) - f * v)dΩ
            jac = (u, du, v) -> ∫(∇(v) ⋅ ((1 + u * u) * ∇(du)) + ∇(v) ⋅ ((2 * u * du) * ∇(u)))dΩ
        end
        c = handmade_constraints(U)
        _, _, slaves = reference_condensation([c], U)
        x = randx(U; scale=0.3)
        op = KernelOperator(res, jac, U, V; nthreads=1, constraints=c, slave_diagonal=3.0)
        A = jacobian(op, x)
        mf = allocate_jacobian(KernelOperator(res, jac, U, V; nthreads=1, constraints=c, slave_diagonal=3.0,
                                              jacobian=:matrixfree), x)
        jacobian!(mf, mf.op, x)
        n = length(x)
        M = reduce(hcat, (mf * (1:n .== j) for j in 1:n))
        @test reldiff(M, Matrix(A)) < 1e-10                       # matrix-free vs assembled: ~1e-12
        dx = randn(n)
        y = mf * dx
        x2, dx2 = copy(x), copy(dx)
        x2[slaves] .= 7.0; dx2[slaves] .= 7.0
        jacobian!(mf, mf.op, x2)
        @test (mf * dx2)[setdiff(1:n, slaves)] == y[setdiff(1:n, slaves)]
        mfd = allocate_jacobian(KernelOperator(res, jac, U, V; constraints=c, jacobian=:matrixfree), x)
        jacobian!(mfd, mfd.op, x)
        @test (mfd * dx)[slaves] == dx[slaves]                    # default slave diagonal: 1
        mf4 = allocate_jacobian(KernelOperator(res, jac, U, V; nthreads=4, constraints=c, slave_diagonal=3.0,
                                               jacobian=:matrixfree), x)
        jacobian!(mf4, mf4.op, x)
        @test mf4 * dx == y

        opa = KernelOperator(res, jac, U, V; constraints=c)
        opm = KernelOperator(res, jac, U, V; constraints=c, jacobian=:matrixfree)
        xa, xm = zeros(n), zeros(n)
        mfm = allocate_jacobian(opm, xm)
        ls = MatrixFreeSolver(; krylov=:gmres, rtol=1e-12, maxiter=500, preconditioner=LaggedAssembled(LUSolver(); every=2))
        for _ in 1:8
            xa .-= jacobian(opa, xa) \ residual(opa, xa)
            b = residual(opm, xm)
            jacobian!(mfm, opm, xm)
            dx = zeros(n)                                         # (this file runs without the solvers' test helpers)
            solve!(dx, numerical_setup(symbolic_setup(ls, mfm), mfm), b)
            xm .-= dx
        end
        @test norm(residual(opa, xa)) < 1e-9 && reldiff(xm, xa) < 1e-8
        @test_throws ArgumentError HK.preconditioner_setup(BlockJacobi(), mfm)
        @test_throws ArgumentError HK.preconditioner_setup(PMultigrid([(U, V), (U, V)]), mfm)
    end

    @testset "matrix-free: two fields, the second without constraints" begin
        model = CartesianDiscreteModel((0, 1, 0, 1), (6, 5))
        dΩ = Measure(Triangulation(model), 4)
        V = TestFESpace(model, ReferenceFE(lagrangian, Float64, 2); dirichlet_tags="boundary")
        W = TestFESpace(model, ReferenceFE(lagrangian, Float64, 1); dirichlet_tags="tag_1")
        U = TrialFESpace(V, x -> x[1] * x[2] + 1)
        Y, X = MultiFieldFESpace([V, W]), MultiFieldFESpace([U, TrialFESpace(W, 0.5)])
        res((u, φ), (v, w)) = ∫(∇(v) ⋅ ((1 + u * u) * ∇(u)) + ∇(w) ⋅ ∇(φ) + 0.3 * (w * u) + φ * v - v)dΩ
        jac((u, φ), (du, dφ), (v, w)) = ∫(∇(v) ⋅ ((1 + u * u) * ∇(du)) + ∇(v) ⋅ ((2 * u * du) * ∇(u)) +
                                          ∇(w) ⋅ ∇(dφ) + 0.3 * (w * du) + dφ * v)dΩ
        cs = (handmade_constraints(U), nothing)
        x = randx(X; scale=0.3)
        A = jacobian(KernelOperator(res, jac, X, Y; constraints=cs, slave_diagonal=2.0), x)
        mf = allocate_jacobian(KernelOperator(res, jac, X, Y; constraints=cs, slave_diagonal=2.0, jacobian=:matrixfree), x)
        jacobian!(mf, mf.op, x)
        n = length(x)
        @test reldiff(reduce(hcat, (mf * (1:n .== j) for j in 1:n)), Matrix(A)) < 1e-10   # matrix-free vs assembled: ~1e-12
    end

    @testset "empty_caches!" begin
        t = Triangulation(CartesianDiscreteModel((0, 1, 0, 1), (4, 4)))
        g = HK.geo_table(t, [Point(0.5, 0.5)])
        @test HK.geo_table(t, [Point(0.5, 0.5)]) === g
        HK.empty_caches!()
        @test isempty(HK.GEO_CACHE)
        @test HK.geo_table(t, [Point(0.5, 0.5)]).coords == g.coords
    end

    @testset "skeleton term" begin
        model = CartesianDiscreteModel((0, 1, 0, 1), (6, 6))
        dΩ, dΛ = Measure(Triangulation(model), 4), Measure(SkeletonTriangulation(model), 4)
        V = TestFESpace(model, ReferenceFE(lagrangian, Float64, 2); dirichlet_tags="boundary")
        U = TrialFESpace(V, x -> x[1] + x[2]^2)
        res(u, v) = ∫(∇(v) ⋅ ((1 + u * u) * ∇(u)) - v)dΩ + ∫(0.01 * (jump(∇(v)) ⋅ jump(∇(u))))dΛ
        jac(u, du, v) = ∫(∇(v) ⋅ ((1 + u * u) * ∇(du)) + ∇(v) ⋅ ((2 * u * du) * ∇(u)))dΩ + ∫(0.01 * (jump(∇(v)) ⋅ jump(∇(du))))dΛ
        c = handmade_constraints(U)
        op = KernelOperator(res, jac, U, V; constraints=c)
        @test any(g -> g isa HK.SkeletonGroup, op.jgroups)
        x = randx(U; scale=0.3)
        rref, Aref, _ = expected_condensed(KernelOperator(res, jac, U, V), [c], U, x)
        @test reldiff(residual(op, x), rref) < TOL && reldiff(Matrix(jacobian(op, x)), Matrix(Aref)) < TOL
    end

    @testset "Newton with Gridap's solver, update" begin
        model = CartesianDiscreteModel((0, 1, 0, 1), (7, 7))
        dΩ = Measure(Triangulation(model), 6)
        V = TestFESpace(model, ReferenceFE(lagrangian, Float64, 2); dirichlet_tags="boundary")
        g(x) = x[1] - x[2]
        U = TrialFESpace(V, g)
        mk(s) = (u, v) -> ∫(∇(v) ⋅ ((1 + u * u) * ∇(u)) - s * v)dΩ
        jac(u, du, v) = ∫(∇(v) ⋅ ((1 + u * u) * ∇(du)) + ∇(v) ⋅ ((2 * u * du) * ∇(u)))dΩ
        c = handmade_constraints(U)
        op = KernelOperator(mk(4.0), jac, U, V; constraints=c)
        nls = NewtonRaphsonSolver(LUSolver(), 1e-12, 30)
        x = zero_initial_guess(op)
        solve!(x, nls, op)
        HK.fill_slaves!(x, op)
        Vc = FESpaceWithLinearConstraints(c.slaves, c.masters, c.weights, V)
        Uc = TrialFESpace(Vc, g)
        uc = solve(nls, FEOperator(mk(4.0), jac, Uc, Vc))
        @test l2(FEFunction(U, x) - uc, dΩ) < 1e-10
        op2 = HK.update(op, mk(5.0), jac)                         # a new load: the constraints and the pattern stay
        @test op2.condensation === op.condensation && sparsity_pattern(op2) === sparsity_pattern(op)
        @test jacobian(op2, x) == jacobian(op, x)
    end

    @testset "no constraints, allocations, threads" begin
        p = poisson_2d(; n=(20, 20), order=2)
        c = handmade_constraints(p.U)
        empty = (slaves=Int32[], masters=Table(Vector{Int32}[]), weights=Table(Vector{Float64}[]))
        op0 = KernelOperator(p.res, p.jac, p.U, p.V; nthreads=1)
        x = randx(p.U)
        for o in (KernelOperator(p.res, p.jac, p.U, p.V; nthreads=1, constraints=nothing),
                  KernelOperator(p.res, p.jac, p.U, p.V; nthreads=1, constraints=empty))
            @test o.condensation === nothing && sparsity_pattern(o) == sparsity_pattern(op0)
            @test residual(o, x) == residual(op0, x) && jacobian(o, x) == jacobian(op0, x)
        end
        op1 = KernelOperator(p.res, p.jac, p.U, p.V; nthreads=1, constraints=c)
        b, A = residual(op1, x), jacobian(op1, x)
        @test bytes_of(residual!, b, op1, x) == 0 && bytes_of(jacobian!, A, op1, x) == 0
        @test all(s -> A[s, s] > 0, c.slaves)
        A0 = jacobian(KernelOperator(p.res, p.jac, p.U, p.V; constraints=c, slave_diagonal=0), x)
        @test all(s -> iszero(A0[s, s]), c.slaves)
        w = HK.WORK_PER_TASK[]
        try
            HK.WORK_PER_TASK[] = 50                               # several tasks for the condensation
            op4 = KernelOperator(p.res, p.jac, p.U, p.V; nthreads=4, constraints=c)
            @test length(op4.pattern.plan.bounds) > 2
            @test jacobian(op4, x) == A && residual(op4, x) == b
            A4 = jacobian(op4, x)
            Threads.@threads :static for _ in 1:1                 # from inside a threaded region
                jacobian!(A4, op4, x)
            end
            @test A4 == A
        finally
            HK.WORK_PER_TASK[] = w
        end
    end

    @testset "errors" begin
        p = poisson_2d()
        n = num_free_dofs(p.U)
        bad(slaves, masters) = (slaves=Int32.(slaves), masters=Table(masters), weights=Table([fill(0.5, length(m)) for m in masters]))
        for c in (bad([3, 2], [Int32[1], Int32[4]]),          # not increasing
                  bad([2, 3], [Int32[3], Int32[4]]),          # a master is a slave
                  bad([2], [Int32[n + 1]]),                   # not a dof
                  bad([n + 1], [Int32[1]]))
            @test_throws ArgumentError KernelOperator(p.res, p.jac, p.U, p.V; constraints=c)
        end
        complex_weights = (slaves=Int32[2], masters=[Int32[3]], weights=[[0.5im]])
        @test_throws ArgumentError KernelOperator(p.res, p.jac, p.U, p.V; constraints=complex_weights)
        c = (slaves=Int32[2], masters=[Int32[3]], weights=[[0.5]])          # vectors of vectors are accepted
        @test_throws ArgumentError KernelOperator(p.res, p.jac, p.U, p.V; constraints=c, slave_diagonal=-1.0)
        op = KernelOperator(p.res, p.jac, p.U, p.V; constraints=c)
        @test_throws ArgumentError residual(op, complex.(randx(p.U)))      # the value type of the state is checked
        @test_throws ArgumentError check(p.res, p.jac, p.U, p.V, randx(p.U); op)
    end
end
