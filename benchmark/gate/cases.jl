# Cases of the performance gate (benchmark/gate/README.md), loaded by worker.jl in each measuring process.
#
# A case is one call measured with both backends when it has a Gridap counterpart: `gridap` (lazy evaluation, the
# backend HyperFEM uses without compilation) and `kernel` (HyperFEMKernels). Groups of cases share their problem
# and are built together; `build_group!(name)` registers the cases of one group in `CASES`.
# Both processes of a comparison (origin/main and the branch) load this file from the branch, so that they solve
# the same problems; a case must therefore only use the public API, or check with `isdefined` what it reads.
#
# kind: :call (one assembly-level call: residual!, jacobian!, a pattern build...) or :simulation (a whole run).
# exact_bytes: the bytes of a call are deterministic (assemblies, products): the branch may allocate at most 256 B
# more; otherwise (builds, updates, simulations) a relative margin applies (stats.jl).
# value: a number of the result (a norm), compared between main and the branch: the optimisations under test must
# not change results beyond rounding.
using HyperFEMKernels, HyperFEM, Gridap, GridapGmsh, LinearAlgebra, SparseArrays, Printf, Random
using Gridap.FESpaces, Gridap.Algebra, Gridap.CellData
const HK = HyperFEMKernels
const ROOT = normpath(joinpath(@__DIR__, "..", ".."))

struct Case
    id::String
    kind::Symbol
    exact_bytes::Bool
    gridap::Union{Nothing,Function}
    kernel::Function
    value::Function            # () -> Float64 after a call of `kernel` (NaN: not compared)
    info::Dict{String,Any}     # deterministic facts (nnz, sizes, paths), reported side by side
end
const CASES = Dict{String,Case}()
const ORDER = String[]
function add!(id, kind, gridap, kernel; value=() -> NaN, info=Dict{String,Any}(), exact=false)
    CASES[id] = Case(id, kind, exact, gridap, kernel, value, info)
    push!(ORDER, id)
end
"Deterministic facts of a kernel operator (what `HyperFEMKernels.work_summary` reports, when this version has it)."
function op_info(op)
    d = Dict{String,Any}("bytes" => Base.summarysize(op))
    if isdefined(HK, :work_summary)
        w = HK.work_summary(op)
        d["nnz"] = w.nnz
        d["paths"] = join(("$(g.kind == :residual ? 'r' : 'j')$(g.group):$(g.domain):$(g.path)" for g in w.groups), " ")
        d["fallback"] = w.fallback_residual + w.fallback_jacobian
    elseif op.jacobian === :assembled
        d["nnz"] = nnz(HK.sparsity_pattern(op))
    end
    d
end
nrm(x) = norm(x)
"A global of module `m` defined after this code was compiled (an included file, a script): read in the newest world."
latest(m::Module, s::Symbol) = Base.invokelatest(getglobal, m, s)

# --- HyperFEM's simulation tests ----------------------------------------------------------------------------
const SIMDIR = joinpath(pkgdir(HyperFEM), "test", "SimulationsTests")
const SIMS = [("ViscoElastic", :visco_elastic_simulation, r -> r[2][end]),
              ("StaticMechanicalDirichlet", :static_mechanical_dirichlet_simulation, r -> norm(r)),
              ("StaticMechanicalNeumann", :static_mechanical_neumann_simulation, r -> norm(r[1])),
              ("StaggeredElectroMechanical", :staggered_electro_mechanical_simulation, r -> norm(r[2][1])),
              ("StaggeredViscoElectric", :staggered_visco_electric_simulation, r -> norm(r[2])),
              ("Stokes", :stokes_simulation, r -> norm(r)),
              ("MeshMovement", :mesh_movement_simulation, r -> norm(r)),
              ("TurekNavierStokes", :turek_navier_stokes_simulation, r -> r.cD),
              ("HMREVacuum", :hmre_vacuum_simulation, r -> norm(r.u_solid))]
function group_sims()
    for (name, fname, val) in SIMS
        if !isdefined(Main, fname)
            Base.include(Main, joinpath(SIMDIR, name * "Simulation.jl"))
        end
        sim = latest(Main, fname)
        last = Ref{Any}(nothing)
        add!("sims/$name", :simulation, () -> sim(backend=:lazy), () -> (last[] = sim(backend=:compiled));
             value=() -> Float64(val(last[])))
    end
end

# --- EM monolithic Q2 box and P1 plate (benchmark/bench_cases.jl) --------------------------------------------
function em_problem(model, order)
    physmodel = ElectroMechModel(IdealDielectric(ε=1.0), NeoHookean3D(λ=10.0, μ=1.0))
    k = (Kinematics(Mechano, Solid), Kinematics(Electro, Solid))
    Ω = Triangulation(model); dΩ = Measure(Ω, 2order)
    Du = BoundaryConditions(BoundaryCondition("fixedup", [0.0, 0.0, 0.0]))
    Dφ = BoundaryConditions(BoundaryCondition("midsuf", 0.0, Λ -> Λ), BoundaryCondition("topsuf", 0.1, Λ -> Λ))
    Vu = TestFESpace(model, ReferenceFE(lagrangian, VectorValue{3,Float64}, order), Du, conformity=:H1)
    Vφ = TestFESpace(model, ReferenceFE(lagrangian, Float64, order), Dφ, conformity=:H1)
    V = MultiFieldFESpace([Vu, Vφ])
    U = MultiFieldFESpace([TrialFESpace(Vu, Du, 1.0), TrialFESpace(Vφ, Dφ, 1.0)])
    res((u, φ), (v, vφ)) = HyperFEM.residual(physmodel, k, (u, φ), (v, vφ), dΩ)
    jac((u, φ), (du, dφ), (v, vφ)) = HyperFEM.jacobian(physmodel, k, (u, φ), (du, dφ), (v, vφ), dΩ)
    res, jac, U, V
end
"Residual and Jacobian cases of a weak form at a random state, Gridap and kernel; the kernel operator."
function assembly_cases!(prefix, res, jac, U, V, x)
    gop = get_algebraic_operator(FEOperator(res, jac, U, V))
    kop = KernelOperator(res, jac, U, V)
    bg = allocate_residual(gop, x); Ag = allocate_jacobian(gop, x)
    bk = allocate_residual(kop, x); Ak = allocate_jacobian(kop, x)
    info = op_info(kop)
    add!("$prefix/residual", :call, () -> residual!(bg, gop, x), () -> residual!(bk, kop, x); value=() -> nrm(bk), info, exact=true)
    add!("$prefix/jacobian", :call, () -> jacobian!(Ag, gop, x), () -> jacobian!(Ak, kop, x); value=() -> nrm(nonzeros(Ak)), info, exact=true)
    kop, Ak
end
function em_box_model(nx, ny, nz)
    m = CartesianDiscreteModel((0.0, 0.1, 0.0, 0.01, 0.0, 0.002), (nx, ny, nz))
    labels = get_face_labeling(m)
    add_tag_from_tags!(labels, "fixedup", CartesianTags.face0YZ⁺)
    add_tag_from_tags!(labels, "topsuf", CartesianTags.faceXY1⁺)
    add_tag_from_vertex_filter!(labels, "midsuf", m, x -> abs(x[3] - 0.001) < 1e-9)
    m
end
function group_em()
    res, jac, U, V = em_problem(em_box_model(20, 4, 4), 2)
    x = 0.01 .* randn(MersenneTwister(1), num_free_dofs(U))
    kop, Ak = assembly_cases!("em_box_q2", res, jac, U, V, x)
    holder = Ref{Any}(kop)
    add!("em_box_q2/build", :call, nothing, () -> (holder[] = KernelOperator(res, jac, U, V)))
    add!("em_box_q2/update", :call, nothing, () -> update(kop, res, jac))
    # matrix-free product (prepare at the state, then apply)
    mf = MatrixFreeJacobian(kop); prepare!(mf, x); dx = randn(MersenneTwister(2), length(x)); y = mf * dx
    add!("em_box_q2/matrixfree_prepare", :call, nothing, () -> prepare!(mf, x); exact=true)
    add!("em_box_q2/matrixfree_apply", :call, nothing, () -> mul!(y, mf, dx); value=() -> nrm(y), exact=true)
    add!("em_box_q2/spmv", :call, nothing, () -> mul!(y, Ak, dx); exact=true)
    # a real energy functional of the displacement (`KernelFunctional`, built at the first call; no logarithm: the random
    # state inverts cells)
    dΩe = Measure(get_triangulation(U[1]), 4)
    Ψe(∇u) = (F = one(∇u) + ∇u'; J = det(F); 0.5 * (tr(F' ⋅ F) - 3) + 5.0 * (J - 1)^2)
    fe((u, φ)) = ∫(Ψe ∘ ∇(u) + 0.5 * (∇(φ) ⋅ ∇(φ)))dΩe
    efun = Ref{Any}(nothing); eg = Ref(0.0); ek = Ref(0.0)
    add!("em_box_q2/energy", :call, () -> (eg[] = sum(fe(FEFunction(U, x)))),
         () -> (efun[] === nothing && (efun[] = KernelFunctional(fe, U)); ek[] = efun[](x)); value=() -> ek[])
    file = joinpath(ROOT, "benchmark", "meshes", "em_plate_n2.msh")
    isfile(file) || run(`$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) $(joinpath(ROOT, "benchmark", "meshes", "generate.jl")) em 2`)
    rp, jp, Up, Vp = em_problem(GmshDiscreteModel(file), 1)     # other names: the closures above capture res, jac
    assembly_cases!("em_plate_p1", rp, jp, Up, Vp, 0.01 .* randn(MersenneTwister(1), num_free_dofs(Up)))
end

# --- visco-hyperelastic dynamic weak form with internal variables (benchmark/bench_visco.jl, bench_states.jl) --
function visco_problem()
    width, thick, xdiv, order = 0.2, 0.001, 7, 2
    geometry = CartesianDiscreteModel((-0.5width, 0.5width, -0.5width, 0.5width, 0.0, thick), (xdiv, xdiv, 1))
    model = GeneralizedMaxwell(NeoHookean3D(μ=13446.1, λ=0.0) + VolumetricEnergy(λ=2.5e6),
                               ViscousPolyconvex(μ=11053.7, τ=151.68), ViscousPolyconvex(μ=30480.1, τ=7.0731))
    F, _, _ = get_Kinematics(Kinematics(Mechano, Solid))
    Δt = 0.2 * thick / (order * 0.1)
    Ω = Triangulation(geometry); dΩ = Measure(Ω, 2order)
    Vu = TestFESpace(geometry, ReferenceFE(lagrangian, VectorValue{3,Float64}, order), conformity=:H1)
    Uu = TrialFESpace(Vu)
    rng = MersenneTwister(1)
    uh⁺ = FEFunction(Uu, 1e-5 .* randn(rng, num_free_dofs(Uu))); uh⁻ = FEFunction(TrialFESpace(Vu), 1e-5 .* randn(rng, num_free_dofs(Uu)))
    υh = FEFunction(TrialFESpace(Vu), 1e-3 .* randn(rng, num_free_dofs(Uu)))
    update_time_step!(model, Δt)
    (; model, F, Δt, dΩ, Uu, Vu, uh⁺, uh⁻, υh, rng)
end
function group_visco()
    p = visco_problem()
    (; model, F, Δt, dΩ, Uu, Vu, uh⁻, υh) = p
    Fh = F ∘ ∇(p.uh⁺)'; Fh⁻ = F ∘ ∇(uh⁻)'
    Ah = CellState(model, dΩ); Ph⁻ = CellState(zero(TensorValue{3,3,Float64}), dΩ)
    Ψ, ∂Ψ∂F, ∂∂Ψ∂FF = model()
    P_updater(P, F, Fn, A...) = (true, ∂Ψ∂F(F, Fn, A...))
    update_state!(P_updater, Ph⁻, Fh, Fh⁻, Ah...); update_state!(model, Ah, Fh, Fh⁻)
    ρ₀ = 960.0
    res(u, v) = ∫(ρ₀ * (2 / Δt^2 * (u - uh⁻) - 2 / Δt * υh) ⋅ v + ∇(v)' ⊙ (1 / 2 * (∂Ψ∂F ∘ (F ∘ ∇(u)', Fh⁻, Ah...) + Ph⁻)))dΩ
    jac(u, du, v) = ∫(ρ₀ * (2 / Δt^2 * du) ⋅ v + ∇(v)' ⊙ (1 / 2 * (∂∂Ψ∂FF ∘ (F ∘ ∇(u)', Fh⁻, Ah...)) ⊙ ∇(du)'))dΩ
    assembly_cases!("visco", res, jac, Uu, Vu, 1e-5 .* randn(p.rng, num_free_dofs(Uu)))
    # internal variables updated by Gridap (CellState) and by the engine (KernelState)
    T33 = TensorValue{3,3,Float64,9}
    branches = model.branches.branches
    branch_updater(b) = (A, F, Fn) -> (true, HyperFEM.return_mapping(b, F, Fn, A))
    Ahg = CellState(model, dΩ); Pg = CellState(zero(T33), dΩ)
    xq = get_cell_points(dΩ)
    Ak = Tuple(KernelState(one(T33), xq) for _ in branches); Pk = KernelState(zero(T33), xq)
    kernel!() = (update_states!(P_updater, Pk, Fh, Fh⁻, Ak...); foreach((b, A) -> update_states!(branch_updater(b), A, Fh, Fh⁻), branches, Ak))
    # the states advance at every call (return mapping from the previous state): no value compared (the number of
    # calls differs between processes)
    add!("visco/update_states", :call, () -> (update_state!(P_updater, Pg, Fh, Fh⁻, Ahg...); update_state!(model, Ahg, Fh, Fh⁻)), kernel!;
         exact=true)
end

# --- micro weak forms on 40³ hexahedra (residual only) ----------------------------------------------------------
form_H(r) = (tanh(1.5) + tanh(3(r - 0.5))) / (2tanh(1.5))
function group_forms()
    n = 40
    model = CartesianDiscreteModel((0, 1, 0, 1, 0, 1), (n, n, n)); Ω = Triangulation(model); dΩ = Measure(Ω, 2)
    V0 = TestFESpace(model, ReferenceFE(lagrangian, Float64, 0); conformity=:L2); U0 = TrialFESpace(V0)
    V1 = TestFESpace(model, ReferenceFE(lagrangian, Float64, 1); conformity=:H1)
    uf = FEFunction(V1, rand(MersenneTwister(1), num_free_dofs(V1)))
    cfun = CellField(x -> 1 + x[1], Ω); cfe = interpolate(x -> 1 + x[1], V1); ρH = Operation(form_H)(uf)
    forms = [("uf_v", v -> ∫(uf * v)dΩ), ("cfe_uf_v", v -> ∫(2 * cfe * uf * v)dΩ), ("cfun_uf_v", v -> ∫(2 * cfun * uf * v)dΩ),
             ("cfe_H_v", v -> ∫(2 * cfe * ρH * v)dΩ), ("cfun_H_v", v -> ∫(2 * cfun * ρH * v)dΩ)]
    x0 = zeros(num_free_dofs(U0)); assem = SparseMatrixAssembler(U0, V0)
    for (name, L) in forms
        op = KernelOperator((u, v) -> L(v), (u, du, v) -> ∫(0.0 * du * v)dΩ, U0, V0; jacobian=:matrixfree)
        bk = zeros(num_free_dofs(V0)); bg = zeros(num_free_dofs(V0))
        add!("forms/$name", :call, () -> assemble_vector!(L, bg, assem, V0), () -> residual!(bk, op, x0); value=() -> nrm(bk), exact=true)
    end
end

# --- sparsity pattern build (elasticity Q1 40³, u–p Q1–Q1 30³) --------------------------------------------------
function rebuild_pattern!(op)
    op.pattern.A0 = nothing
    HK.build_pattern!(op)
end
function group_pattern()
    m = CartesianDiscreteModel((0, 1, 0, 1, 0, 1), (40, 40, 40)); Ω = Triangulation(m); dΩ = Measure(Ω, 2)
    V = TestFESpace(m, ReferenceFE(lagrangian, VectorValue{3,Float64}, 1); dirichlet_tags=[1]); U = TrialFESpace(V, VectorValue(0.0, 0.0, 0.0))
    op = KernelOperator((u, v) -> ∫(∇(v) ⊙ ∇(u))dΩ, (u, du, v) -> ∫(∇(v) ⊙ ∇(du))dΩ, U, V)
    add!("pattern/elasticity_q1_40", :call, nothing, () -> rebuild_pattern!(op); info=op_info(op))
    m2 = CartesianDiscreteModel((0, 1, 0, 1, 0, 1), (30, 30, 30)); Ω2 = Triangulation(m2); dΩ2 = Measure(Ω2, 2)
    Vu = TestFESpace(m2, ReferenceFE(lagrangian, VectorValue{3,Float64}, 1); dirichlet_tags="boundary"); Vp = TestFESpace(m2, ReferenceFE(lagrangian, Float64, 1))
    X = MultiFieldFESpace([TrialFESpace(Vu, VectorValue(0.0, 0.0, 0.0)), TrialFESpace(Vp)]); Y = MultiFieldFESpace([Vu, Vp])
    op2 = KernelOperator(((u, p), (v, q)) -> ∫(∇(v) ⊙ ∇(u) - (∇ ⋅ v) * p + q * (∇ ⋅ u))dΩ2,
                         (_, (du, dp), (v, q)) -> ∫(∇(v) ⊙ ∇(du) - (∇ ⋅ v) * dp + q * (∇ ⋅ du))dΩ2, X, Y)
    add!("pattern/stokes_q1q1_30", :call, nothing, () -> rebuild_pattern!(op2); info=op_info(op2))
end

# --- examples: aorta P2–P1 (examples/aorta_cfd/aorta_flow.jl), hMRE + vacuum 2D (examples/hmre_vacuum_2d) -------
"""
Include the script `file` with `args` as its command-line arguments into a new module (with its own `include`, for
the files the script includes); returns the module.
"""
function include_script(name::Symbol, file, args)
    saved = copy(ARGS)
    empty!(ARGS); append!(ARGS, args)
    m = Module(name)
    Core.eval(m, :(include(x) = Base.include($m, x)))
    try
        Base.include(m, file)
    finally
        empty!(ARGS); append!(ARGS, saved)
    end
    m
end
function group_aorta_p2p1()
    # a copy of the example in a temporary folder (it writes results/ next to itself), with a link to its mesh; three
    # steps, so that the form is the BDF2 one of every later step for Gridap and for the operator
    src = joinpath(ROOT, "examples", "aorta_cfd")
    tmp = mktempdir()
    cp(joinpath(src, "aorta_flow.jl"), joinpath(tmp, "aorta_flow.jl"))
    for f in readdir(src)
        endswith(f, ".msh") && symlink(joinpath(src, f), joinpath(tmp, f))
    end
    M = include_script(:AortaP2P1, joinpath(tmp, "aorta_flow.jl"), ["mode=compare", "steps=3", "threads1=off"])
    g(s) = latest(M, s)
    Ag, bg, assem, gdata, kres, kjac = g(:Ag), g(:bg), g(:assem), g(:gridap_data), g(:kres), g(:kjac)
    op, rk, Ak, x0 = g(:op), g(:rk), g(:Ak), g(:x0)
    add!("aorta_p2p1/assembly", :call, () -> assemble_matrix_and_vector!(Ag, bg, assem, Base.invokelatest(gdata)),
         () -> (residual!(rk, op, x0); jacobian!(Ak, op, x0)); value=() -> nrm(nonzeros(Ak)), info=op_info(op), exact=true)
    add!("aorta_p2p1/update", :call, nothing, () -> HK.update(op, kres, kjac))      # same structure: the fast path
end
function group_hmre2d()
    M = include_script(:HMREVacuum2D, joinpath(ROOT, "examples", "hmre_vacuum_2d", "hmre_vacuum_2d.jl"), ["mode=none"])
    last = Ref{Any}(nothing)
    sim = latest(M, :simulate)
    add!("hmre_vacuum_2d/run", :simulation, () -> Base.invokelatest(sim, :lazy; nsteps=2, nsubsteps=1, quiet=true),
         () -> (last[] = Base.invokelatest(sim, :compiled; nsteps=2, nsubsteps=1, quiet=true)[1]);
         value=() -> norm(get_free_dof_values(last[].problems[2].xh)))
end

# --- aorta P1–P1 through HyperFEM's TransientModel (phases of a step) ---------------------------------------------
include(joinpath(@__DIR__, "aorta_transient.jl"))
function group_aorta_p1p1()
    g, k = aorta_p1p1_operator(:lazy), aorta_p1p1_operator(:compiled)
    add!("aorta_p1p1/jacobian", :call, () -> jacobian!(g.A, g.op, g.y), () -> jacobian!(k.A, k.op, k.y); value=() -> nrm(nonzeros(k.A)),
         info=k.info, exact=true)
    add!("aorta_p1p1/residual", :call, () -> residual!(g.b, g.op, g.y), () -> residual!(k.b, k.op, k.y); value=() -> nrm(k.b), exact=true)
    # LU of the kernel's matrix (its pattern decides the fill): against main only, Gridap's LU is the same code
    add!("aorta_p1p1/lu", :call, nothing, () -> lu(k.A))
end

# --- complex-valued spaces: Helmholtz 3D Q2 with a complex wavenumber that depends on x, unstructured copy of 12³ ----
function group_complex()
    model = Gridap.Geometry.UnstructuredDiscreteModel(CartesianDiscreteModel((0, 1, 0, 1, 0, 1), (12, 12, 12)))
    Ω = Triangulation(model); dΩ = Measure(Ω, 6)
    V = TestFESpace(model, ReferenceFE(lagrangian, Float64, 2); dirichlet_tags="boundary", vector_type=Vector{ComplexF64})
    U = TrialFESpace(V, 0.0)
    k2 = CellField(x -> (400.0 - 8.0im) * (1 + 0.3 * x[1]), Ω)
    res(p, q) = ∫(∇(q) ⋅ ∇(p) - k2 * (q * p) - q)dΩ
    jac(p, dp, q) = ∫(∇(q) ⋅ ∇(dp) - k2 * (q * dp))dΩ
    rng = MersenneTwister(1)
    assembly_cases!("helmholtz_c", res, jac, U, V, complex.(randn(rng, num_free_dofs(U)), randn(rng, num_free_dofs(U))))
    # a complex functional (`KernelFunctional`, built at the first call; a base without complex functionals sums it with
    # Gridap, as a base without a feature assembles with Gridap)
    xf = complex.(randn(rng, num_free_dofs(U)), randn(rng, num_free_dofs(U)))
    wh = FEFunction(U, complex.(randn(rng, num_free_dofs(U)), randn(rng, num_free_dofs(U))))
    ff(p) = ∫(p * (conj ∘ wh) + k2 * (abs2 ∘ p))dΩ
    gsum() = sum(ff(FEFunction(U, xf)))
    cfun = Ref{Any}(nothing); cg = Ref(0.0im); ck = Ref(0.0im)
    function cfun_call()
        if cfun[] === nothing
            cfun[] = try KernelFunctional(ff, U) catch err; err isa ArgumentError ? gsum : rethrow() end
        end
        ck[] = cfun[] === gsum ? gsum() : cfun[](xf)
    end
    add!("helmholtz_c/functional", :call, () -> (cg[] = gsum()), cfun_call; value=() -> abs(ck[]))
    # harmonic elastodynamics 3D Q2 (8³), a complex Young modulus with a loss factor that depends on x
    me = Gridap.Geometry.UnstructuredDiscreteModel(CartesianDiscreteModel((0, 1, 0, 1, 0, 1), (8, 8, 8)))
    Ωe = Triangulation(me); dΩe = Measure(Ωe, 4)
    Ve = TestFESpace(me, ReferenceFE(lagrangian, VectorValue{3,Float64}, 2); dirichlet_tags=[21], vector_type=Vector{ComplexF64})
    Ue = TrialFESpace(Ve, VectorValue(0.0, 0.0, 0.0))
    Ee = CellField(x -> 100.0 * (1 + 0.05im * (1 + x[1])), Ωe)
    σe(E, e) = (E / 1.3) * e + (E * 0.3 / (1.3 * 0.4)) * tr(e) * one(e)
    ez = VectorValue(0.0, 0.0, 1.0)
    rese(u, v) = ∫(ε(v) ⊙ (σe ∘ (Ee, ε(u))) - 9.0 * (v ⋅ u) - v ⋅ ez)dΩe
    jace(u, du, v) = ∫(ε(v) ⊙ (σe ∘ (Ee, ε(du))) - 9.0 * (v ⋅ du))dΩe
    assembly_cases!("elastodyn_c", rese, jace, Ue, Ve, complex.(randn(rng, num_free_dofs(Ue)), randn(rng, num_free_dofs(Ue))))
end

# --- fields on different subdomains (issue #85): submarine-like 2D on P2 triangles, three fields on four regions ------
# (p on water + coating, u on steel + coating, pa on air; rings by the radius of the cell centroid), volume integrals and
# an anisotropic tensor of x on the water; real and complex. The mesh is a mapped grid (cells that are not translates
# of each other, as on a mesh from Gmsh). `subdomains_aux`: an integral across two regions with an FE function as
# data and a boundary integral with the normal (auxiliary data filled per group). A base without regions assembles
# them with Gridap.
function group_subdomains()
    warp(x) = VectorValue(x[1] + 0.04 * sin(π * x[2]), x[2] + 0.04 * sin(π * x[1]))
    model = simplexify(CartesianDiscreteModel((-1, 1, -1, 1), (64, 64); map=warp))
    Ω = Triangulation(model)
    r = map(c -> norm(sum(c) / length(c)), get_cell_coordinates(Ω))
    reg = map(x -> x < 0.35 ? 1 : x < 0.45 ? 2 : x < 0.55 ? 3 : 4, r)           # air, steel, coating, water
    Tr(ids) = Triangulation(model, [k in ids for k in reg])
    Ωa, Ωs, Ωc, Ωw, Ωp, Ωu = Tr((1,)), Tr((2,)), Tr((3,)), Tr((4,)), Tr((3, 4)), Tr((2, 3))
    dΩa, dΩs, dΩc, dΩw, dΩp = Measure(Ωa, 4), Measure(Ωs, 4), Measure(Ωc, 4), Measure(Ωw, 6), Measure(Ωp, 4)
    Γ = BoundaryTriangulation(model; tags="boundary"); dΓ = Measure(Γ, 4); n = get_normal_vector(Γ)
    for (prefix, Tv, s) in (("subdomains_r", Float64, 1.0), ("subdomains_c", ComplexF64, 1.0 + 0.1im))
        A = CellField(x -> (er = x / norm(x); P = er ⊗ er; g = 1 + s * norm(x); (1 / g) * P + g * (one(P) - P)), Ωw)
        vt = Vector{Tv}
        Vp = TestFESpace(Ωp, ReferenceFE(lagrangian, Float64, 2); dirichlet_tags="boundary", vector_type=vt)
        Vu = TestFESpace(Ωu, ReferenceFE(lagrangian, VectorValue{2,Float64}, 2); vector_type=vt)
        Va = TestFESpace(Ωa, ReferenceFE(lagrangian, Float64, 2); vector_type=vt)
        Y = MultiFieldFESpace([Vp, Vu, Va]); X = MultiFieldFESpace([TrialFESpace(Vp, 0.0), TrialFESpace(Vu), TrialFESpace(Va)])
        k = 2.0 * s
        B((p, u, pa), (q, v, qa)) = ∫((A ⋅ ∇(p)) ⋅ ∇(q) - k * (q * p))dΩw +
            ∫(∇(q) ⋅ ∇(p) - k * (q * p) + q * (∇ ⋅ u) + (∇ ⋅ v) * p + 0.5 * (ε(v) ⊙ ε(u)))dΩc +
            ∫(2.0 * ((∇ ⋅ v) * (∇ ⋅ u)) + ε(v) ⊙ ε(u) - k * (v ⋅ u))dΩs + ∫(∇(qa) ⋅ ∇(pa) - k * (qa * pa))dΩa
        res(x, y) = B(x, y) - ∫(y[3])dΩa
        jac(x, dx, y) = B(dx, y)
        rng = MersenneTwister(1)
        x = Tv === Float64 ? randn(rng, num_free_dofs(X)) : complex.(randn(rng, num_free_dofs(X)), randn(rng, num_free_dofs(X)))
        assembly_cases!(prefix, res, jac, X, Y, x)
        # fluid–structure interfaces water|coating and air|steel, real and complex
        Γw = InterfaceTriangulation(Ωw, Ωc); nw = get_normal_vector(Γw).⁺; dΓw = Measure(Γw, 4)
        Γa = InterfaceTriangulation(Ωa, Ωs); na = get_normal_vector(Γa).⁺; dΓa = Measure(Γa, 4)
        Bi((p, u, pa), (q, v, qa)) = B((p, u, pa), (q, v, qa)) +
            ∫((u.⁻ ⋅ nw) * q.⁺ + p.⁺ * (v.⁻ ⋅ nw))dΓw + ∫((u.⁻ ⋅ na) * qa.⁺ + pa.⁺ * (v.⁻ ⋅ na))dΓa
        assembly_cases!(Tv === Float64 ? "subdomains_if" : "subdomains_cif", (x, y) -> Bi(x, y) - ∫(y[3])dΩa,
                        (x, dx, y) -> Bi(dx, y), X, Y, x)
        if Tv === ComplexF64
            # a power-like functional of the three fields (`KernelFunctional` by regions, built at the first call): an
            # integral across two regions, a Biot-like one and the two interfaces. A base that does not compile it sums it
            # with Gridap (entirely, or after the error of a base without complex functionals)
            sqv(v) = sum(abs2, v.data)
            fpow((p, u, pa)) = ∫(k * (abs2 ∘ p) + (sqv ∘ ∇(p)))dΩp + ∫(p * (conj ∘ (∇ ⋅ u)) + (∇(p) ⋅ (conj ∘ u)) + sqv ∘ u)dΩc +
                               ∫(p.⁺ * (conj ∘ (u.⁻ ⋅ nw)))dΓw + ∫(pa.⁺ * (conj ∘ (u.⁻ ⋅ na)))dΓa
            gpow() = sum(fpow(FEFunction(X, x)))
            pfun = Ref{Any}(nothing); pg = Ref(0.0im); pk = Ref(0.0im)
            function pfun_call()
                if pfun[] === nothing
                    pfun[] = try KernelFunctional(fpow, X) catch err; err isa ArgumentError ? gpow : rethrow() end
                end
                pk[] = pfun[] === gpow ? gpow() : pfun[](x)
            end
            add!("subdomains_cif/functional", :call, () -> (pg[] = gpow()), pfun_call; value=() -> abs(pk[]))
        end
        if Tv === Float64
            # frequency sweep with the interfaces: a new wavenumber (`update`, fast path) and the Jacobian, against a new
            # Gridap operator
            Bk(k2, (p, u, pa), (q, v, qa)) = ∫((A ⋅ ∇(p)) ⋅ ∇(q) - k2 * (q * p))dΩw +
                ∫(∇(q) ⋅ ∇(p) - k2 * (q * p) + q * (∇ ⋅ u) + (∇ ⋅ v) * p + 0.5 * (ε(v) ⊙ ε(u)))dΩc +
                ∫(2.0 * ((∇ ⋅ v) * (∇ ⋅ u)) + ε(v) ⊙ ε(u) - k2 * (v ⋅ u))dΩs + ∫(∇(qa) ⋅ ∇(pa) - k2 * (qa * pa))dΩa
            Bki(k2, (p, u, pa), (q, v, qa)) = Bk(k2, (p, u, pa), (q, v, qa)) +
                ∫((u.⁻ ⋅ nw) * q.⁺ + p.⁺ * (v.⁻ ⋅ nw))dΓw + ∫((u.⁻ ⋅ na) * qa.⁺ + pa.⁺ * (v.⁻ ⋅ na))dΓa
            fk(k2) = ((x, y) -> Bki(k2, x, y) - ∫(y[3])dΩa, (x, dx, y) -> Bki(k2, dx, y))
            sop = Ref(KernelOperator(fk(2.0)..., X, Y)); As = allocate_jacobian(sop[], x); kk = Ref(2.0); kg = Ref(2.0)
            gA = allocate_jacobian(get_algebraic_operator(FEOperator(fk(2.0)..., X, Y)), x)
            other(k) = k == 2.0 ? 2.5 : 2.0      # alternate between two wavenumbers (values not compared)
            add!("subdomains_sweep/update_jacobian", :call,
                 () -> (kg[] = other(kg[]); jacobian!(gA, get_algebraic_operator(FEOperator(fk(kg[])..., X, Y)), x)),
                 () -> (kk[] = other(kk[]); sop[] = HyperFEMKernels.update(sop[], fk(kk[])...); jacobian!(As, sop[], x));
                 info=op_info(sop[]))
        end
        if Tv === Float64                          # p free on the boundary: the boundary integral reaches its dofs
            Vp2 = TestFESpace(Ωp, ReferenceFE(lagrangian, Float64, 2))
            Y2 = MultiFieldFESpace([Vp2, Vu, Va]); X2 = MultiFieldFESpace([TrialFESpace(Vp2), TrialFESpace(Vu), TrialFESpace(Va)])
            ph = FEFunction(TrialFESpace(Vp2), randn(rng, num_free_dofs(Vp2)))       # a previous pressure, as data
            Baux(x, y) = B(x, y) + ∫((1 + ph * ph) * (y[1] * x[1]))dΩp + ∫((n ⋅ ∇(x[1])) * y[1])dΓ
            assembly_cases!("subdomains_aux", (x, y) -> Baux(x, y) - ∫(y[3])dΩa, (x, dx, y) -> Baux(dx, y), X2, Y2,
                            randn(rng, num_free_dofs(X2)))
        end
    end
end

# --- linear systems (`AffineKernelOperator`): K and b = l − K_fD u_D, against Gridap's affine assembly ----------------
# A base without `AffineKernelOperator` assembles the same system with a `KernelOperator` of a − l (b = −r(0), equal up to
# rounding for these forms, which have no `'` on a complex trial function); Gridap: `collect_cell_matrix_and_vector`
# with the Dirichlet values (`zero(U)`) and `assemble_matrix_and_vector!`, what `AffineFEOperator` does.
"Whether this version's `AffineKernelOperator` compiles skeleton terms in `a` (the version that added `update(op, l)`)."
affine_skeletons() = isdefined(HK, :AffineKernelOperator) && hasmethod(HK.update, Tuple{HK.AffineKernelOperator,Any})
function affine_system_case!(id, a, l, U, V; affine=isdefined(HK, :AffineKernelOperator), skeleton=false)
    du, dv, uhd = get_trial_fe_basis(U), get_fe_basis(V), zero(U)
    assem = SparseMatrixAssembler(U, V)
    data = collect_cell_matrix_and_vector(U, V, a(du, dv), l(dv), uhd)
    Ag, bg = allocate_matrix_and_vector(assem, data)
    gridap() = assemble_matrix_and_vector!(Ag, bg, assem, collect_cell_matrix_and_vector(U, V, a(du, dv), l(dv), uhd))
    if affine
        op = HK.AffineKernelOperator(a, l, U, V)
        skeleton && (any(g -> g isa HK.SkeletonGroup, op.op.jgroups) ||
                     error("$id: the skeleton terms of `a` are not compiled ($(HK.work_summary(op).fallback))"))
        Ak, bk = allocate_matrix_and_vector(op)
        kernel = () -> assemble_matrix_and_vector!(Ak, bk, op)
    else
        op = KernelOperator((u, v) -> a(u, v) - l(v), (u, du, v) -> a(du, v), U, V)
        x0 = zero_initial_guess(op)
        Ak, bk = allocate_jacobian(op, x0), allocate_residual(op, x0)
        kernel = () -> (residual!(bk, op, x0); bk .*= -1; jacobian!(Ak, op, x0))
    end
    add!(id, :call, gridap, kernel; value=() -> nrm(bk), info=op_info(affine ? op.op : op), exact=true)
end
"""
A new load with the same bilinear form and its vector: `update(op, l)` + `assemble_vector!` (a base without it:
`update(op, a, l)`, which reads `a` again), against Gridap's `assemble_vector!` of the load. Each call builds the load
again (a new closure of the same structure: the fast path).
"""
function affine_load_case!(id, a, mkl, U, V)
    assem = SparseMatrixAssembler(U, V)
    bg = assemble_vector(mkl(2.0), V)
    gridap() = assemble_vector!(mkl(2.0), bg, assem, V)
    op = HK.AffineKernelOperator(a, mkl(1.0), U, V)
    bk = similar(bg)
    if hasmethod(HK.update, Tuple{typeof(op),Any})
        kernel = () -> assemble_vector!(bk, HK.update(op, mkl(2.0)))
    else
        kernel = () -> assemble_vector!(bk, HK.update(op, a, mkl(2.0)))
    end
    add!(id, :call, gridap, kernel; value=() -> nrm(bk), info=op_info(op.op))
end
function group_affine()
    # real linear elasticity Q1 40³, non-zero Dirichlet values on two faces (the problem of the design measurements)
    m = CartesianDiscreteModel((0, 1, 0, 1, 0, 1), (40, 40, 40)); dΩ = Measure(Triangulation(m), 2)
    V = TestFESpace(m, ReferenceFE(lagrangian, VectorValue{3,Float64}, 1); dirichlet_tags=["tag_25", "tag_26"])
    U = TrialFESpace(V, [x -> VectorValue(0.01 * x[2], 0.02, 0.03 * x[3]), VectorValue(0.05, 0.0, -0.01)])
    a(u, v) = ∫(2.0 * (∇(v)' ⊙ ∇(u)') + 3.0 * (tr(∇(u)) * tr(∇(v))))dΩ
    l(v) = ∫(VectorValue(0.0, 0.0, -1.0) ⋅ v)dΩ
    affine_system_case!("affine/elasticity_q1_40", a, l, U, V)
    # complex harmonic Q2 3D (Helmholtz 16³), complex Dirichlet values on one face, a complex Robin term on the opposite one
    mc = CartesianDiscreteModel((0, 1, 0, 1, 0, 1), (16, 16, 16)); dΩc = Measure(Triangulation(mc), 4)
    dΓc = Measure(BoundaryTriangulation(mc; tags="tag_26"), 4)
    k = 12.0 * (1 - 0.02im)
    Vc = TestFESpace(mc, ReferenceFE(lagrangian, Float64, 2); dirichlet_tags=["tag_25"], vector_type=Vector{ComplexF64})
    Uc = TrialFESpace(Vc, x -> exp(-im * k * x[2]) * (1 + x[3]))
    ac(p, q) = ∫(∇(q) ⋅ ∇(p) - k^2 * (q * p))dΩc + ∫((im * k) * (q * p))dΓc
    lc(q) = ∫((1.0 + 0.5im) * q)dΩc
    affine_system_case!("affine/harmonic_c_q2_16", ac, lc, Uc, Vc)
    # a skeleton term in `a` (CG with a jump penalty of the gradient), Q2 2D 120², non-zero Dirichlet values on the
    # boundary; a base whose `AffineKernelOperator` refuses it (before `update(op, l)`) assembles a `KernelOperator` of
    # a − l (b = −r(0)); a version that should compile it and does not is an error
    ms = CartesianDiscreteModel((0, 1, 0, 1), (120, 120)); dΩs = Measure(Triangulation(ms), 4)
    dΛs = Measure(SkeletonTriangulation(ms), 4)
    Vs = TestFESpace(ms, ReferenceFE(lagrangian, Float64, 2); dirichlet_tags="boundary"); Us = TrialFESpace(Vs, x -> x[1] + 2x[2]^2)
    as(u, v) = ∫(∇(v) ⋅ ∇(u))dΩs + ∫(0.01 * (jump(∇(v)) ⋅ jump(∇(u))))dΛs
    ls(v) = ∫(2.0 * v)dΩs
    affine_system_case!("affine/skeleton", as, ls, Us, Vs; affine=affine_skeletons(), skeleton=affine_skeletons())
    # a new load (an FE function times a coefficient) with the same bilinear form: elasticity Q1 40³ of the first case
    fh = interpolate(x -> VectorValue(sin(x[1]), x[2], -1.0), V)
    mkl(s) = v -> ∫(s * (fh ⋅ v))dΩ
    isdefined(HK, :AffineKernelOperator) && affine_load_case!("affine/load", a, mkl, U, V)
end

# --- constraints between dofs (hanging nodes): the condensed residual and Jacobian against Gridap's
# FESpaceWithLinearConstraints. A base without constraints assembles the same forms without them, another problem: the
# case is marked as new there (info `new_feature`), and the gate judges it only against Gridap, not against main.
# The linear case uses a mesh with real hanging nodes (HyperFEM's MeshAdaptation); the nonlinear one, constraints
# written by hand on a Cartesian mesh, shaped as hanging nodes: every `every`-th free dof is a slave of two dofs of the
# same component in a cell that contains it and of a Dirichlet dof.
has_constraints() = isdefined(HK, :fill_slaves!)
function handmade_constraints(U, every)
    cells = get_cell_dof_ids(U)
    comp = Gridap.Arrays.testitem(Gridap.CellData.get_data(get_fe_dof_basis(U))).dof_to_comp   # component of each local dof
    n = num_free_dofs(U)
    cell_of, local_of = zeros(Int, n), zeros(Int, n)
    for (c, ids) in enumerate(cells), (l, d) in enumerate(ids)
        d > 0 && cell_of[d] == 0 && (cell_of[d] = c; local_of[d] = l)
    end
    slaves, masters = Int32[], Vector{Int32}[]
    for s in every:every:n
        ids, l = cells[cell_of[s]], local_of[s]
        same = [ids[k] for k in eachindex(ids) if comp[k] == comp[l] && ids[k] > 0 && ids[k] != s && ids[k] % every != 0]
        length(same) >= 2 || continue
        push!(slaves, s); push!(masters, Int32[same[1], same[2], -1])
    end
    (slaves=slaves, masters=Gridap.Arrays.Table(masters), weights=Gridap.Arrays.Table([[0.5, 0.25, 0.25] for _ in slaves]))
end
function constrained_cases!(prefix, res, jac, U, V, g, every_or_constraints)
    c = every_or_constraints isa Integer ? handmade_constraints(U, every_or_constraints) : every_or_constraints
    Vc = FESpaceWithLinearConstraints(c.slaves, c.masters, c.weights, V)
    gop = get_algebraic_operator(FEOperator(res, jac, TrialFESpace(Vc, g), Vc))
    xg = zeros(num_free_dofs(Vc))
    kop = has_constraints() ? KernelOperator(res, jac, U, V; constraints=c) : KernelOperator(res, jac, U, V)
    x = copy(get_free_dof_values(interpolate(g, U)))
    bg = allocate_residual(gop, xg); Ag = allocate_jacobian(gop, xg)
    bk = allocate_residual(kop, x); Ak = allocate_jacobian(kop, x)
    info = op_info(kop)
    has_constraints() || (info["new_feature"] = "constraints")   # the base cannot solve this problem: no branch/main verdict
    add!("$prefix/residual", :call, () -> residual!(bg, gop, xg), () -> residual!(bk, kop, x); info, exact=true)
    add!("$prefix/jacobian", :call, () -> jacobian!(Ag, gop, xg), () -> jacobian!(Ak, kop, x); info, exact=true)
end
function group_constraints()
    # neo-Hookean Q1 2D, 1 % slaves (a refinement front)
    m = CartesianDiscreteModel((0, 1, 0, 1), (256, 256)); dΩ = Measure(Triangulation(m), 2)
    V = TestFESpace(m, ReferenceFE(lagrangian, VectorValue{2,Float64}, 1); dirichlet_tags="boundary")
    g(x) = VectorValue(1e-4x[1], 2e-4x[2] * x[1]); U = TrialFESpace(V, g)   # small: the hand-written slaves move nodes
    I2 = one(TensorValue{2,2,Float64})
    P(H) = (F = I2 + H; Fi = inv(F)'; (F - Fi) + 2.0 * log(det(F)) * Fi)
    dP(H, dH) = (F = I2 + H; Fi = inv(F); dH + Fi' ⋅ dH' ⋅ Fi' + 2.0 * tr(Fi ⋅ dH) * Fi' - 2.0 * log(det(F)) * (Fi' ⋅ dH' ⋅ Fi'))
    res(u, v) = ∫(∇(v) ⊙ (P ∘ ∇(u)))dΩ
    jac(u, du, v) = ∫(∇(v) ⊙ (dP ∘ (∇(u), ∇(du))))dΩ
    constrained_cases!("constraints/neohookean_q1", res, jac, U, V, g, 97)
    # linear vector Laplacian Q2 2D on a mesh with real hanging nodes (HyperFEM's MeshAdaptation, HyperFEM ≥ 0.4.3):
    # 96² base cells refined twice in blobs, 5 % slaves; the Jacobian is a scatter of class matrices (an accepted exception)
    isdefined(HyperFEM, :MeshAdaptation) || error("group constraints: needs HyperFEM ≥ 0.4.3 (MeshAdaptation)")
    MA = HyperFEM.MeshAdaptation
    forest = MA.MeshForest(CartesianDiscreteModel((0, 1, 0, 1), (96, 96)))
    for l in 1:2
        centres = map(x -> sum(x) / length(x), get_cell_coordinates(MA.discrete_model(forest)))
        MA.adapt_mesh!(forest; refine=findall(x -> sin(8π * x[1] / l) * sin(8π * x[2] / l) > 0.3, centres))
    end
    ml = MA.discrete_model(forest); dΩl = Measure(Triangulation(ml), 4)
    Vl = TestFESpace(ml, ReferenceFE(lagrangian, VectorValue{2,Float64}, 2); dirichlet_tags="boundary")
    gl(x) = VectorValue(x[1], 1 - x[2]); Ul = TrialFESpace(Vl, gl)
    resl(u, v) = ∫(∇(v) ⊙ ∇(u) - VectorValue(1.0, 0.0) ⋅ v)dΩl
    jacl(u, du, v) = ∫(∇(v) ⊙ ∇(du))dΩl
    constrained_cases!("constraints/vlaplace_q2", resl, jacl, Ul, Vl, gl, MA.hanging_constraints(forest, Vl))
end

include(joinpath(@__DIR__, "groups.jl"))
const GROUPS = [("sims", group_sims), ("em", group_em), ("visco", group_visco), ("forms", group_forms),
                ("pattern", group_pattern), ("aorta_p1p1", group_aorta_p1p1), ("aorta_p2p1", group_aorta_p2p1),
                ("hmre_vacuum_2d", group_hmre2d), ("complex", group_complex), ("subdomains", group_subdomains),
                ("affine", group_affine), ("constraints", group_constraints)]
@assert [g for (g, _) in GROUPS] == GROUP_NAMES
