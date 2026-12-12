Random.seed!(1)

function tables_for(prob, order)
    xq = quad_points(prob.dΩ)
    w = quad_weights(prob.dΩ)
    D = num_cell_dims(prob.Ω)
    HK.GeoTable(prob.Ω, xq, w), HK.FieldTable(prob.U, xq, D), xq, w
end

@testset "geometry table: Jacobian and volume of a Cartesian mesh" begin
    p = poisson_2d(; n=(4, 2))
    geo, _, xq, w = tables_for(p, 1)
    @test geo.np == length(xq) && geo.ng == 4
    vol = 0.0
    for cell in 1:num_cells(p.Ω), q in 1:geo.np
        dV, iJt = HK.point_geometry(geo, q, cell)
        vol += dV
        @test iJt ≈ inv(TensorValue(0.25, 0.0, 0.0, 0.5))   # cell size 1/4 × 1/2
    end
    @test vol ≈ 1.0
end

@testset "field table: nodes, components, local dof layout, values and gradients" begin
    for (prob, order, nn, nc) in ((poisson_2d(), 1, 4, 1), (poisson_2d(; order=2), 2, 9, 1),
                                  (elasticity_3d(), 1, 8, 3), (elasticity_3d(; order=2), 2, 27, 3),
                                  (elasticity_3d(; n=(1, 1, 1), order=3), 3, 64, 3))
        geo, t, xq, w = tables_for(prob, order)
        @test t.nn == nn && t.nc == nc
        @test sort(vec(t.ldof)) == 1:nn*nc
        @test size(t.N) == (length(xq), nn) && size(t.dN) == (length(xq), nn)
        @test t.Nt == permutedims(t.N)
        @test all(sum(t.N[q, :]) ≈ 1.0 for q in 1:length(xq))          # partition of unity
        tol = order >= 3 ? 1e-8 : 1e-12     # Gridap's Q3 basis carries ~1e-9 round-off (Vandermonde)
        @test all(norm(sum(t.dN[q, :])) < tol for q in 1:length(xq))
        # against Gridap's basis values and gradients
        fields = HK.uniform_value(get_data(get_fe_basis(prob.U)), "basis")
        vals = evaluate(fields, xq)
        for n in 1:nn, c in 1:nc, q in 1:length(xq)
            j = t.ldof[n, c]
            vg = nc == 1 ? vals[q, j] : vals[q, j][c]
            @test isapprox(vg, t.N[q, n]; atol=tol)
        end
    end
end

@testset "field table: derivatives per node bit-identical to Gridap's derivatives of the whole basis" begin
    # the tables combine the polynomial basis only for the scalar function of each node (`node_derivatives`);
    # Gridap's evaluation of every dof (`dof_derivatives`, the path for any other basis) must give the same bits
    m3 = CartesianDiscreteModel((0, 1, 0, 1, 0, 1), (1, 1, 1)); m2 = CartesianDiscreteModel((0, 1, 0, 1), (1, 1))
    V3 = VectorValue{3,Float64}
    spaces = Any[(m3, Float64, 1), (m3, Float64, 2), (m2, Float64, 3), (simplexify(m2), Float64, 3),
                 (simplexify(m3), Float64, 2), (simplexify(m2), VectorValue{2,Float64}, 2), (m3, V3, 1), (m3, V3, 2),
                 (simplexify(m3), V3, 2), (m3, VectorValue{9,Float64}, 1), (m3, TensorValue{3,3,Float64,9}, 1),
                 (m2, TensorValue{2,2,Float64,4}, 2), (CartesianDiscreteModel((0, 1), (1,)), Float64, 2)]
    quad(m, o) = collect(Gridap.ReferenceFEs.get_coordinates(Gridap.ReferenceFEs.Quadrature(first(Gridap.Geometry.get_polytopes(m)), 2o)))
    cases = Any[(FESpace(m, ReferenceFE(lagrangian, T, o)), quad(m, o), num_cell_dims(m)) for (m, T, o) in spaces]
    # a manifold: vector space on a curve in 2D (reference gradients zero-padded)
    model = CartesianDiscreteModel((0, 2, 0, 1), (2, 1))
    Γ = BoundaryTriangulation(Triangulation(model, [1]), tags="interior")
    xs = collect(Gridap.ReferenceFEs.get_coordinates(Gridap.ReferenceFEs.Quadrature(SEGMENT, 4)))
    push!(cases, (FESpace(Γ, ReferenceFE(lagrangian, VectorValue{2,Float64}, 2)), xs, 2))
    # serendipity (a denser change of basis), and points on a face of the cell as boundary and skeleton tables see
    # them (coordinates exactly 1)
    push!(cases, (FESpace(m2, ReferenceFE(lagrangian, VectorValue{2,Float64}, 2; space=:S)), quad(m2, 2), 2))
    xf = [Point(1.0, p[1], p[2]) for p in Gridap.ReferenceFEs.get_coordinates(Gridap.ReferenceFEs.Quadrature(QUAD, 4))]
    push!(cases, (FESpace(m3, ReferenceFE(lagrangian, V3, 2)), xf, 3))
    for (V, xq, D) in cases
        t = HK.FieldTable(V, xq, D)
        fields = HK.uniform_value(get_data(get_fe_basis(V)), "basis")
        dc = length(first(xq))
        cols = [minimum(t.ldof[n, :]) for n in 1:t.nn]            # the dof of each node the table reads
        comps = [findfirst(==(j), t.ldof[n, :]) for (n, j) in enumerate(cols)]
        # the fast path is taken (else both sides below are the same evaluation and the comparison is empty):
        # the specialised method is dispatched and the derivatives of the polynomial basis are read as Float64 entries
        @test which(HK.node_derivatives, typeof.((fields, xq, cols, comps, dc))) !==
              which(HK.node_derivatives, Tuple{Any,Any,Any,Any,Any})
        @test HK.float_entries(evaluate(Broadcasting(∇)(fields.fields), xq)) &&
              HK.float_entries(evaluate(Broadcasting(∇∇)(fields.fields), xq))
        dS, ddS = HK.node_derivatives(fields, xq, cols, comps, dc)
        gS, gdS = HK.dof_derivatives(fields, xq, cols, comps, dc)
        @test isequal(dS, gS) && isequal(ddS, gdS)
        # and the tables against Gridap's evaluation of the whole basis, entry by entry
        grads = evaluate(Broadcasting(∇)(fields), xq)
        hess = evaluate(Broadcasting(∇∇)(fields), xq)
        pairs = HK.hess_pairs(D)
        ok = true
        for n in 1:t.nn, q in 1:length(xq)
            j, c = cols[n], comps[n]
            for K in 1:D
                g = K > dc ? 0.0 : grads[q, j].data[K+dc*(c-1)]
                ok &= isequal(t.dNt[n, K, q], g) && isequal(t.dN[q, n][K], g)
            end
            for (p, (a, b)) in enumerate(pairs)
                h = (a > dc || b > dc) ? 0.0 : hess[q, j].data[a+dc*(b-1)+dc*dc*(c-1)]
                ok &= isequal(t.ddNt[n, p, q], h)
            end
        end
        @test ok
    end
end

@testset "field table derivatives: other bases take Gridap's evaluation of every dof" begin
    m3 = CartesianDiscreteModel((0, 1, 0, 1, 0, 1), (1, 1, 1))
    V = FESpace(m3, ReferenceFE(lagrangian, VectorValue{3,Float64}, 2))
    xq = collect(Gridap.ReferenceFEs.get_coordinates(Gridap.ReferenceFEs.Quadrature(HEX, 4)))
    t = HK.FieldTable(V, xq, 3)
    fields = HK.uniform_value(get_data(get_fe_basis(V)), "basis")
    cols = [minimum(t.ldof[n, :]) for n in 1:t.nn]
    comps = [findfirst(==(j), t.ldof[n, :]) for (n, j) in enumerate(cols)]
    generic = which(HK.node_derivatives, Tuple{Any,Any,Any,Any,Any})
    C = fields.values
    dS0, ddS0 = HK.node_derivatives(fields, xq, cols, comps, 3)
    for f in (Gridap.Fields.linear_combination(Float32.(C), fields.fields),
              Gridap.Fields.linear_combination(view(C, :, :), fields.fields))
        @test which(HK.node_derivatives, typeof.((f, xq, cols, comps, 3))) === generic
        dS, ddS = HK.node_derivatives(f, xq, cols, comps, 3)
        # Gridap's derivatives of every dof (the evaluation of main), then the entry of each node
        g = evaluate(Broadcasting(∇)(f), xq)
        h = evaluate(Broadcasting(∇∇)(f), xq)
        @test isequal(dS, [Float64(g[q, cols[n]].data[e+3(comps[n]-1)]) for e in 1:3, q in axes(g, 1), n in eachindex(cols)])
        @test isequal(ddS, [Float64(h[q, cols[n]].data[e+9(comps[n]-1)]) for e in 1:9, q in axes(h, 1), n in eachindex(cols)])
        f.values isa SubArray && @test(isequal(dS, dS0) && isequal(ddS, ddS0))   # same coefficients
    end
    # derivatives not stored as Float64 entries make the fast method fall back as well
    @test !HK.float_entries(fill(VectorValue{3,Float32}(1, 2, 3), 2, 2))
    @test HK.float_entries(fill(VectorValue(1.0, 2.0, 3.0), 2, 2))
    # the argument check of `combine_components`
    g = evaluate(Broadcasting(∇)(fields.fields), xq)
    @test_throws ArgumentError HK.combine_components(g, C, cols, fill(4, length(cols)), 3)
    @test_throws ArgumentError HK.combine_components(g, C, cols, comps, 2)
end

@testset "contiguity of component dofs (Gridap Lagrangian spaces)" begin
    _, t = tables_for(elasticity_3d(), 1)
    @test t isa HK.FieldTable{3,VectorValue{3,Float64},8,3,true}
    _, t2 = tables_for(poisson_2d(), 1)
    @test t2 isa HK.FieldTable{2,Float64,4,1,true}
end

@testset "cell dof matrix with Dirichlet ids" begin
    p = poisson_2d(; n=(3, 3))
    m = HK.cell_dof_matrix(p.U, 4)
    @test size(m) == (4, 9)
    @test any(<(0), m) && any(>(0), m)
    @test maximum(m) == num_free_dofs(p.U)
    @test -minimum(m) == num_dirichlet_dofs(p.U)
end

@testset "uniform_value accepts Fill and single-value CompressedArray" begin
    @test HK.uniform_value(HK.Fill(3, 5), "x") == 3
    ca = CompressedArray([7.0], fill(1, 4))
    @test HK.uniform_value(ca, "x") == 7.0
end
