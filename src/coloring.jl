# Cell colouring for race-free threaded assembly: two cells of the same colour never share a
# free (test) dof, so they can write to the residual and to the matrix concurrently.

color_cells(fields::Vector{FieldLayout}, ncells::Int, nrows::Int) = color_cells([(fields, ncells)], nrows)
"""
Colours of the cells of all the regions, numbered one after the other (the cells of region `k` from its `offset`):
cells of different regions that share a free test dof (a field present in both) get different colours.
"""
color_cells(regions::Vector{Region}, nrows::Int) = color_cells([(r.fields, region_ncells(r)) for r in regions], nrows)

function color_cells(sets::Vector{<:Tuple{Vector{FieldLayout},Int}}, nrows::Int)
    masks = zeros(UInt128, nrows)
    total = sum(last, sets; init=0)
    color = zeros(Int, total)
    off = 0
    for (fields, ncells) in sets
        for cell in 1:ncells
            used = UInt128(0)
            for fl in fields, j in 1:fl.nd
                r = fl.test_ids[j, cell]
                r > 0 && (used |= masks[fl.test_off+r])
            end
            c = trailing_ones(used)
            c < 128 || error("HyperFEMKernels: more than 128 colours needed")
            color[off+cell] = c + 1
            bit = UInt128(1) << c
            for fl in fields, j in 1:fl.nd
                r = fl.test_ids[j, cell]
                r > 0 && (masks[fl.test_off+r] |= bit)
            end
        end
        off += ncells
    end
    ncol = maximum(color; init=0)
    groups = [Int32[] for _ in 1:ncol]
    for cell in 1:total
        push!(groups[color[cell]], cell)
    end
    groups
end
