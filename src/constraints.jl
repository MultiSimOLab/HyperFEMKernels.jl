# Linear constraints between dofs (hanging nodes): algebraic condensation after assembly.
#
# Every dof of the space is an ordinary dof of the vector; a slave dof is tied to its masters by
# x[s] = Σ w x[m] (free masters) + Σ w g[m] (Dirichlet masters). With x = C x̄ + x⁰, the operator assembles the
# full matrix and vector as without constraints, at the state with the slaves filled, and condenses them in place:
# Ā = Cᵀ A C on the master rows and columns, b̄ = Cᵀ b. The slave rows and columns hold only a positive diagonal and
# b̄[s] = 0, so a solve on the full vector gives x[s] = 0 and `fill_slaves!` gives the slaves. The pattern holds the
# master–master entries the condensation adds (fill) and the slave diagonals. Without constraints nothing changes.

"""
    DofConstraints(slaves, masters, weights)

Linear constraints between the dofs of one field: `x[slaves[k]] = Σⱼ weights[k][j] * x[masters[k][j]]`.
`slaves` are free dofs of the field in increasing order; `masters` and `weights` are Gridap `Table`s (or vectors of
vectors) with one row per slave, the masters with Gridap's sign convention (positive: free dof, negative: Dirichlet dof
of the same field), none of them a slave; the weights are real. Any object with the properties `slaves`, `masters` and
`weights` (such as the constraints of hanging nodes built by HyperFEM) is accepted where a `DofConstraints` is; arrays
of type `Int32` (`Float64` for the weights) are read without copying.
"""
struct DofConstraints{T}
    slaves::Vector{Int32}
    masters::Table{Int32,Vector{Int32},Vector{Int32}}
    weights::Table{T,Vector{T},Vector{Int32}}
end

DofConstraints(c) = DofConstraints(convert(Vector{Int32}, c.slaves), as_table(c.masters, Int32), as_table(c.weights, Float64))
DofConstraints(c::DofConstraints) = c
"A `Table` with values of type `T` and `Int32` pointers, from a `Table` (shared when it has those types) or a vector of vectors."
as_table(t::Table, ::Type{T}) where {T} = Table(convert(Vector{T}, real_values(t.data)), convert(Vector{Int32}, t.ptrs))
as_table(v::AbstractVector{<:AbstractVector}, ::Type{T}) where {T} = as_table(Table(v), T)
as_table(x, ::Type) = throw(ArgumentError("HyperFEMKernels: the masters and weights of constraints are Gridap Tables or vectors of vectors (got $(typeof(x)))"))
real_values(v::AbstractVector{<:Real}) = v
real_values(v::AbstractVector) = all(isreal, v) ? real.(v) :
    throw(ArgumentError("HyperFEMKernels: the weights of constraints must be real (hanging nodes give real weights)"))

Base.isempty(c::DofConstraints) = isempty(c.slaves)
Base.show(io::IO, c::DofConstraints) = print(io, "DofConstraints(", length(c.slaves), " slave dofs)")

"""
The constraints of an operator in its global free numbering (fields one after the other): free masters and
Dirichlet masters apart, the field of each slave, the diagonal of the slave rows and the state with the slaves
filled. Built once per operator and shared by the operators `update` derives (not reentrant, as the operator).
"""
mutable struct Condensation{T}           # mutable: passed by reference to the calls with dynamic dispatch (no boxing)
    const slaves::Vector{Int32}                  # increasing
    const slave_of::Vector{Int32}                # dof -> index of its constraint (0: not a slave)
    const field::Vector{Int32}                   # field of each slave
    const fptrs::Vector{Int32}                   # free masters (global numbering) and their weights
    const fmasters::Vector{Int32}
    const fweights::Vector{Float64}
    const dptrs::Vector{Int32}                   # Dirichlet masters (index in the Dirichlet values of the field) and weights
    const dmasters::Vector{Int32}
    const dweights::Vector{Float64}
    const diagonal::Vector{Float64}              # per field: the diagonal of the slave rows (NaN: automatic)
    const scale::Vector{Float64}                 # per field: the diagonal used at the last assembly
    const count::Vector{Int}
    const xf::Vector{T}                          # the state with the slaves filled
end

"""
The constraints of the operator on `U` (`nothing` when there are none), checked against the spaces. `constraints`:
`nothing`, one object (one field) or one per field (`nothing` for a field without constraints); `slave_diagonal`:
`nothing` (automatic), a number, or one per field.
"""
function condensation(constraints, slave_diagonal, U::FESpace, V::FESpace, ::Type{T}) where {T}
    constraints === nothing && return nothing
    Us, Vs = field_spaces(U), field_spaces(V)
    nf = length(Us)
    cs = per_field(constraints, nf, "constraints")
    ds = slave_diagonal isa Union{Tuple,AbstractVector} ? per_field(slave_diagonal, nf, "slave_diagonal") :
         fill(slave_diagonal, nf)                       # `nothing` or one number: the same for every field
    all(c -> c === nothing || isempty(c.slaves), cs) && return nothing
    T in (Float64, ComplexF64) ||
        throw(ArgumentError("HyperFEMKernels: constraints need spaces with Float64 or ComplexF64 values (got $T)"))
    all(f -> num_free_dofs(Us[f]) == num_free_dofs(Vs[f]), 1:nf) ||
        throw(ArgumentError("HyperFEMKernels: constraints need test and trial spaces with the same free dofs in each field"))
    n = sum(num_free_dofs, Us)
    slaves, field, slave_of = Int32[], Int32[], zeros(Int32, n)
    fptrs, fmasters, fweights, dptrs, dmasters, dweights = Int32[1], Int32[], Float64[], Int32[1], Int32[], Float64[]
    offset = 0
    for f in 1:nf
        c = cs[f]
        if c !== nothing && !isempty(c.slaves)
            c = DofConstraints(c)
            check_constraints(c, num_free_dofs(Us[f]), num_dirichlet_dofs(Us[f]), f)
            for (k, s) in enumerate(c.slaves)
                push!(slaves, offset + s); push!(field, f)
                slave_of[offset+s] = length(slaves)
                for (m, w) in zip(c.masters[k], c.weights[k])
                    m > 0 ? (push!(fmasters, offset + m); push!(fweights, w)) : (push!(dmasters, -m); push!(dweights, w))
                end
                push!(fptrs, length(fmasters) + 1); push!(dptrs, length(dmasters) + 1)
            end
        end
        offset += num_free_dofs(Us[f])
    end
    any(m -> slave_of[m] != 0, fmasters) &&
        throw(ArgumentError("HyperFEMKernels: a master dof is also a slave (chained constraints): resolve the chains before"))
    diagonal = Float64[d === nothing ? NaN : check_diagonal(d) for d in ds]
    Condensation{T}(slaves, slave_of, field, fptrs, fmasters, fweights, dptrs, dmasters, dweights, diagonal,
                    zeros(nf), zeros(Int, nf), zeros(T, n))
end

function per_field(x, nf::Int, name::String)
    x isa Union{Tuple,AbstractVector} || return nf == 1 ? Any[x] :
        throw(ArgumentError("HyperFEMKernels: $name of a space with $nf fields: give one per field (a tuple, `nothing` for none)"))
    length(x) == nf || throw(ArgumentError("HyperFEMKernels: $name: $(length(x)) given for $nf fields"))
    Any[x...]
end

check_diagonal(d::Real) = d >= 0 && isfinite(d) ? Float64(d) :
    throw(ArgumentError("HyperFEMKernels: slave_diagonal must be a finite number ≥ 0 (got $d)"))
check_diagonal(d) = throw(ArgumentError("HyperFEMKernels: slave_diagonal must be a number, `nothing` or one per field (got $(typeof(d)))"))

function check_constraints(c::DofConstraints, nfree::Int, ndir::Int, f::Int)
    bad(msg) = throw(ArgumentError("HyperFEMKernels: constraints of field $f: $msg"))
    s = c.slaves
    all(i -> 1 <= s[i] <= nfree, eachindex(s)) || bad("a slave is not a free dof (1:$nfree)")
    all(i -> s[i] < s[i+1], 1:length(s)-1) || bad("the slaves must be strictly increasing")
    c.masters.ptrs == c.weights.ptrs && length(c.masters.ptrs) == length(s) + 1 ||
        bad("masters and weights must be tables with one row per slave and the same pointers")
    all(m -> m != 0 && -ndir <= m <= nfree, c.masters.data) ||
        bad("a master is not a dof of the field (free 1:$nfree, Dirichlet -1:-$ndir)")
    all(isfinite, c.weights.data) || bad("a weight is not finite")
    nothing
end

# ---------------------------------------------------------------------------------------------
# Sparsity pattern and condensation plan

"""
Add to the sorted, unique keys `(col << 32) | row` of a pattern the entries the condensation writes: for every key in
a slave row or column, the pairs of the free masters of the row (or the row) and of the column (or the column); and
the diagonal of every slave. The keys are sorted and made unique again.
"""
function add_fill_keys!(keys::Vector{UInt64}, c::Condensation)
    n = length(keys)
    for k in 1:n
        key = keys[k]
        j, i = Int(key >> 32), Int(key & 0xffffffff)
        ki, kj = c.slave_of[i], c.slave_of[j]
        ki == 0 && kj == 0 && continue
        for nn in masters_or_self(c, j, kj), m in masters_or_self(c, i, ki)
            push!(keys, (UInt64(nn) << 32) | UInt64(m))
        end
    end
    for s in c.slaves
        push!(keys, (UInt64(s) << 32) | UInt64(s))
    end
    new = unique!(sort!(keys[n+1:end]))                 # merge the new keys into the sorted ones
    merged = Vector{UInt64}(undef, n + length(new))
    i, j, m = 1, 1, 0
    @inbounds while i <= n || j <= length(new)
        if j > length(new) || (i <= n && keys[i] < new[j])
            v = keys[i]; i += 1
        elseif i > n || new[j] < keys[i]
            v = new[j]; j += 1
        else
            v = keys[i]; i += 1; j += 1
        end
        merged[m += 1] = v
    end
    resize!(keys, m)
    copyto!(keys, 1, merged, 1, m)
end
masters_or_self(c::Condensation, i, k) = k == 0 ? (Int32(i):Int32(i)) : view(c.fmasters, c.fptrs[k]:c.fptrs[k+1]-1)

"""
Condensation plan on a pattern with the fill: the terms `nz[tgt] += w * nz[src]` sorted by target (each target is
summed by one task, in a fixed order: the result does not depend on the number of threads), the bounds of the tasks
(cut between targets), the positions in slave rows or columns (zeroed after the sums) and the diagonal positions of
the slaves. Sources and targets are disjoint (no master is a slave), so the sums run in place.
"""
mutable struct CondensationPlan          # mutable: passed by reference
    const tgt::Vector{Int32}
    const src::Vector{Int32}
    const w::Vector{Float64}
    const bounds::Vector{Int}
    const sources::Vector{Int32}
    const diag::Vector{Int32}
end

function condensation_plan(A::SparseMatrixCSC, c::Condensation, nthreads::Int)
    rv, cp = rowvals(A), SparseArrays.getcolptr(A)
    position(i, j) = (lo = cp[j]; p = searchsortedfirst(view(rv, lo:cp[j+1]-1), i) + lo - 1; Int32(p))
    tgt, src, w, sources = Int32[], Int32[], Float64[], Int32[]
    for j in 1:size(A, 2), q in cp[j]:cp[j+1]-1
        i = rv[q]
        ki, kj = c.slave_of[i], c.slave_of[j]
        ki == 0 && kj == 0 && continue
        push!(sources, q)
        for (qj, nn) in weighted(c, j, kj), (qi, m) in weighted(c, i, ki)
            push!(tgt, position(m, nn)); push!(src, q); push!(w, qi * qj)
        end
    end
    order = sortperm(tgt; alg=Base.Sort.DEFAULT_STABLE)
    tgt, src, w = tgt[order], src[order], w[order]
    CondensationPlan(tgt, src, w, task_bounds(tgt, nthreads), sources, Int32[position(s, s) for s in c.slaves])
end
weighted(c::Condensation, i, k) = k == 0 ? ((1.0, Int32(i)),) :
    ((c.fweights[q], c.fmasters[q]) for q in c.fptrs[k]:c.fptrs[k+1]-1)

"Bounds of the tasks over the sorted terms: one task per `WORK_PER_TASK` terms (at most `nthreads`), cut between targets."
function task_bounds(tgt::Vector{Int32}, nthreads::Int)
    n = length(tgt)
    nt = clamp(n ÷ max(1, WORK_PER_TASK[]), 1, max(1, nthreads))
    b = [1]
    for t in 1:nt-1
        k = max(b[end], (n * t) ÷ nt + 1)
        while 1 < k <= n && tgt[k] == tgt[k-1]
            k += 1
        end
        push!(b, k)
    end
    push!(b, n + 1)
    b
end

# ---------------------------------------------------------------------------------------------
# Condensation, filled state and slave filling

"""
Condense the assembled nonzeros in place: the slave diagonal of each field (`slave_diagonal`, or the mean of `|A[s,s]|`
over the slaves of the field before condensing; over all the slaves when that is zero, and 1 when both are), then
`Cᵀ A C` on the master entries, the slave rows and columns zeroed and the slave diagonals set.
"""
function condense_matrix!(nz::AbstractVector, plan::CondensationPlan, c::Condensation)
    slave_scales!(c, nz, plan.diag)
    b = plan.bounds
    if length(b) == 2
        sum_terms!(nz, plan, 1, length(plan.tgt))
    else
        @sync for t in 1:length(b)-1                 # tasks (not `@threads`): callable from inside a threaded region
            Threads.@spawn sum_terms!(nz, plan, b[t], b[t+1] - 1)
        end
    end
    @inbounds for q in plan.sources
        nz[q] = zero(eltype(nz))
    end
    @inbounds for k in eachindex(plan.diag)
        nz[plan.diag[k]] = c.scale[c.field[k]]
    end
    nz
end

function sum_terms!(nz, plan::CondensationPlan, lo::Int, hi::Int)
    tgt, src, w = plan.tgt, plan.src, plan.w
    @inbounds for k in lo:hi
        nz[tgt[k]] += w[k] * nz[src[k]]
    end
    nothing
end

function slave_scales!(c::Condensation, nz, diag::Vector{Int32})
    fill!(c.scale, 0.0); fill!(c.count, 0)
    total = 0.0
    @inbounds for k in eachindex(diag)
        a = abs(nz[diag[k]])
        c.scale[c.field[k]] += a; c.count[c.field[k]] += 1
        total += a
    end
    total = total > 0 ? total / length(diag) : 1.0
    @inbounds for f in eachindex(c.scale)
        given = c.diagonal[f]
        mean = c.count[f] > 0 ? c.scale[f] / c.count[f] : 0.0
        c.scale[f] = !isnan(given) ? given : mean > 0 ? mean : total
    end
    nothing
end

"An error for the preconditioners that read the diagonal or the levels of an operator without its constraints."
no_constraints(op, what::String) = op.condensation === nothing ||
    throw(ArgumentError("HyperFEMKernels: $what does not take constraints between dofs (hanging nodes) yet: use " *
                        "LaggedAssembled, which assembles the condensed matrix"))

"`b ← Cᵀ b`, zero on the slaves."
function condense_vector!(b::AbstractVector, c::Condensation)
    @inbounds for k in eachindex(c.slaves)
        s = c.slaves[k]
        bs = b[s]
        for q in c.fptrs[k]:c.fptrs[k+1]-1
            b[c.fmasters[q]] += c.fweights[q] * bs
        end
        b[s] = zero(eltype(b))
    end
    b
end

"The slaves of `x` from its masters (and the Dirichlet values `dvals` of each field, unless `homogeneous`)."
function fill_slaves!(x::AbstractVector, c::Condensation, dvals, homogeneous::Bool)
    @inbounds for k in eachindex(c.slaves)
        v = zero(eltype(x))
        for q in c.fptrs[k]:c.fptrs[k+1]-1
            v += c.fweights[q] * x[c.fmasters[q]]
        end
        if !homogeneous
            g = dvals[c.field[k]]
            for q in c.dptrs[k]:c.dptrs[k+1]-1
                v += c.dweights[q] * g[c.dmasters[q]]
            end
        end
        x[c.slaves[k]] = v
    end
    x
end

"The state at which a constrained operator is evaluated: `x` with its slaves filled (a buffer of the operator)."
function filled_state!(c::Condensation, op, x::AbstractVector)
    length(x) == length(c.xf) ||
        throw(DimensionMismatch("HyperFEMKernels: the state has $(length(x)) entries, the operator $(length(c.xf)) free dofs"))
    check_assembly_types(op, c.xf, x)                 # before the copy: a complex `x` for a real operator is an error
    copyto!(c.xf, x)
    fill_slaves!(c.xf, c, refresh_dirichlet_values!(op), false)
end

"Residual of a constrained operator: `Cᵀ r(x_f)` at the filled state `x_f`, zero on the slaves."
function constrained_residual!(b, op, x, c::Condensation)
    assemble_residual!(b, op, filled_state!(c, op, x))
    condense_vector!(b, c)
end

"Jacobian of a constrained operator: `Cᵀ J(x_f) C` and the slave diagonals."
function constrained_jacobian!(A::SparseMatrixCSC, op, x, c::Condensation)
    assemble_jacobian!(A, op, filled_state!(c, op, x))
    condense_matrix!(nonzeros(A), op.pattern.plan::CondensationPlan, c)
    A
end
