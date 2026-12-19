# S5: Exact JuMP + HiGHS containment-cut MIP oracle and LP relaxation dual exporter.
# 100% offline, deterministic, zero network calls.

module WitnessOracle

using JuMP
using HiGHS
using JSON

export build_dual_edges, solve_oracle_mip, solve_oracle_lp_duals

const FEAS_EPS = 1e-6

struct DualEdge
    edge_id::Int
    u::Tuple{Int,Int}
    v::Tuple{Int,Int}
    primal_a::Union{Nothing,Tuple{Int,Int}} # 0-based (r, c)
    primal_b::Union{Nothing,Tuple{Int,Int}}
    cost_s::Float64
    p20_s::Union{Nothing,Float64}
    is_anchor::Bool
end

@inline cell_idx0(r::Int, c::Int, cols::Int) = r * cols + c + 1 # 1-based Julia index

function _eff_p20(p20_vec, idx1::Int)::Float64
    val = p20_vec[idx1]
    if val === nothing || !isfinite(Float64(val))
        return Inf
    end
    return Float64(val)
end

function _validate_instance(inst)
    rows = Int(inst["rows"])
    cols = Int(inst["cols"])
    if rows <= 0 || cols <= 0
        error("grid dimensions must be >= 1, got $(rows)x$(cols)")
    end
    n = rows * cols
    build = inst["cell_build_time_s"]
    p20_vec = inst["p20_s"]
    if length(build) != n
        error("cell_build_time_s length $(length(build)) != rows*cols ($(n))")
    end
    if length(p20_vec) != n
        error("p20_s length $(length(p20_vec)) != rows*cols ($(n))")
    end
    for i in 1:n
        c = Float64(build[i])
        if !isfinite(c) || c < 0.0
            error("cell_build_time_s[$(i)] must be finite and >= 0, got $(c)")
        end
        p = p20_vec[i]
        if p !== nothing
            pv = Float64(p)
            if !isfinite(pv) || pv < 0.0
                error("p20_s[$(i)] must be finite and >= 0 (or nothing), got $(pv)")
            end
        end
    end
    travel_s = Float64(get(inst, "travel_s", 0.0))
    egress_s = Float64(get(inst, "egress_s", 0.0))
    margin = Float64(get(inst, "safety_margin_fraction", 0.0))
    if !isfinite(travel_s) || travel_s < 0.0
        error("travel_s must be finite and >= 0, got $(travel_s)")
    end
    if !isfinite(egress_s) || egress_s < 0.0
        error("egress_s must be finite and >= 0, got $(egress_s)")
    end
    if !isfinite(margin) || margin < 0.0 || margin >= 1.0
        error("safety_margin_fraction must be in [0, 1), got $(margin)")
    end
    for f in inst["fires"]
        fr, fc = Int(f[1]), Int(f[2])
        if !(0 <= fr < rows && 0 <= fc < cols)
            error("fire ($(fr),$(fc)) out of bounds for $(rows)x$(cols)")
        end
    end
    for a in inst["assets"]
        ar, ac = Int(a[1]), Int(a[2])
        if !(0 <= ar < rows && 0 <= ac < cols)
            error("asset ($(ar),$(ac)) out of bounds for $(rows)x$(cols)")
        end
    end
    for b in get(inst, "barriers", [])
        br, bc = Int(b[1]), Int(b[2])
        if !(0 <= br < rows && 0 <= bc < cols)
            error("barrier ($(br),$(bc)) out of bounds for $(rows)x$(cols)")
        end
    end
end

function _edge_cost_p20(inst, fire_set::Set{Tuple{Int,Int}}, is_barrier::Vector{Bool}, a, b)
    cols = Int(inst["cols"])
    build = inst["cell_build_time_s"]
    p20_vec = inst["p20_s"]
    boundary_is_anchor = get(inst, "boundary_is_anchor", true)

    if a !== nothing && b !== nothing
        ia = cell_idx0(a[1], a[2], cols)
        ib = cell_idx0(b[1], b[2], cols)
        a_fire = (a[1], a[2]) in fire_set
        b_fire = (b[1], b[2]) in fire_set
        # Match Rust planner: on edges bordering an active fire cell (p20 = 0.0),
        # deadline is determined by the unburned side.
        if a_fire && !b_fire
            p20 = _eff_p20(p20_vec, ib)
        elseif b_fire && !a_fire
            p20 = _eff_p20(p20_vec, ia)
        else
            p20 = min(_eff_p20(p20_vec, ia), _eff_p20(p20_vec, ib))
        end
        p20_opt = isfinite(p20) ? p20 : nothing
        if is_barrier[ia] || is_barrier[ib]
            return 0.0, p20_opt, true
        else
            return 0.5 * (max(0.0, Float64(build[ia])) + max(0.0, Float64(build[ib]))), p20_opt, false
        end
    elseif a !== nothing || b !== nothing
        rc = a !== nothing ? a : b
        i = cell_idx0(rc[1], rc[2], cols)
        p20 = _eff_p20(p20_vec, i)
        p20_opt = isfinite(p20) ? p20 : nothing
        if boundary_is_anchor || is_barrier[i]
            return 0.0, p20_opt, true
        else
            return max(0.0, Float64(build[i])), p20_opt, false
        end
    else
        return 0.0, nothing, true
    end
end

function build_dual_edges(inst)::Vector{DualEdge}
    _validate_instance(inst)
    rows = Int(inst["rows"])
    cols = Int(inst["cols"])
    fire_set = Set((Int(f[1]), Int(f[2])) for f in inst["fires"])
    is_barrier = fill(false, rows * cols)
    for b in get(inst, "barriers", [])
        br, bc = Int(b[1]), Int(b[2])
        if 0 <= br < rows && 0 <= bc < cols && !((br, bc) in fire_set)
            is_barrier[cell_idx0(br, bc, cols)] = true
        end
    end

    edges = DualEdge[]
    eid = 0
    for r in 0:rows, c in 0:(cols - 1)
        a = r > 0 ? (r - 1, c) : nothing
        b = r < rows ? (r, c) : nothing
        cost_s, p20_opt, is_anchor = _edge_cost_p20(inst, fire_set, is_barrier, a, b)
        push!(edges, DualEdge(eid, (r, c), (r, c + 1), a, b, cost_s, p20_opt, is_anchor))
        eid += 1
    end
    for r in 0:(rows - 1), c in 0:cols
        a = c > 0 ? (r, c - 1) : nothing
        b = c < cols ? (r, c) : nothing
        cost_s, p20_opt, is_anchor = _edge_cost_p20(inst, fire_set, is_barrier, a, b)
        push!(edges, DualEdge(eid, (r, c), (r + 1, c), a, b, cost_s, p20_opt, is_anchor))
        eid += 1
    end
    return edges
end

function _build_base_model(inst, edges::Vector{DualEdge}; binary::Bool=true, silent::Bool=true)
    rows = Int(inst["rows"])
    cols = Int(inst["cols"])
    n_cells = rows * cols
    n_edges = length(edges)
    travel_s = Float64(get(inst, "travel_s", 0.0))
    egress_s = Float64(get(inst, "egress_s", 0.0))
    margin = Float64(get(inst, "safety_margin_fraction", 0.0))

    model = Model(HiGHS.Optimizer)
    if silent
        set_silent(model)
    end
    set_optimizer_attribute(model, "threads", 1)
    set_optimizer_attribute(model, "presolve", "on")
    if binary
        set_optimizer_attribute(model, "mip_rel_gap", 0.0)
        set_optimizer_attribute(model, "mip_abs_gap", 1e-8)
    end

    if binary
        @variable(model, x[1:n_cells], Bin)
        @variable(model, y[1:n_edges], Bin)
    else
        @variable(model, 0.0 <= x[1:n_cells] <= 1.0)
        @variable(model, 0.0 <= y[1:n_edges] <= 1.0)
    end

    fire_cons = Dict{String,ConstraintRef}()
    for f in inst["fires"]
        fr, fc = Int(f[1]), Int(f[2])
        if !(0 <= fr < rows && 0 <= fc < cols)
            error("fire ($(fr),$(fc)) out of bounds for $(rows)x$(cols)")
        end
        key = "$(fr),$(fc)"
        if !haskey(fire_cons, key)
            idx = cell_idx0(fr, fc, cols)
            fire_cons[key] = @constraint(model, x[idx] >= 1.0)
        end
    end

    asset_cons = Dict{String,ConstraintRef}()
    for a in inst["assets"]
        ar, ac = Int(a[1]), Int(a[2])
        if !(0 <= ar < rows && 0 <= ac < cols)
            error("asset ($(ar),$(ac)) out of bounds for $(rows)x$(cols)")
        end
        key = "$(ar),$(ac)"
        if !haskey(asset_cons, key)
            idx = cell_idx0(ar, ac, cols)
            asset_cons[key] = @constraint(model, x[idx] <= 0.0)
        end
    end

    edge_cons_map = Dict{Int,Vector{ConstraintRef}}()
    for (ei, e) in enumerate(edges)
        clist = ConstraintRef[]
        if e.primal_a !== nothing && e.primal_b !== nothing
            ia = cell_idx0(e.primal_a[1], e.primal_a[2], cols)
            ib = cell_idx0(e.primal_b[1], e.primal_b[2], cols)
            push!(clist, @constraint(model, y[ei] >= x[ia] - x[ib]))
            push!(clist, @constraint(model, y[ei] >= x[ib] - x[ia]))
        elseif e.primal_a !== nothing
            ia = cell_idx0(e.primal_a[1], e.primal_a[2], cols)
            push!(clist, @constraint(model, y[ei] >= x[ia]))
        elseif e.primal_b !== nothing
            ib = cell_idx0(e.primal_b[1], e.primal_b[2], cols)
            push!(clist, @constraint(model, y[ei] >= x[ib]))
        end
        edge_cons_map[e.edge_id] = clist
    end

    total_cost_expr = @expression(model, sum(edges[ei].cost_s * y[ei] for ei in 1:n_edges; init=0.0))
    max_possible_cost = sum((e.cost_s for e in edges); init=0.0)

    # Coupled global completion-time feasibility constraints (exact big-M).
    # For each non-anchor edge e with finite p20[e]:
    #   travel_s + sum(cost*y) + egress_s <= p20[e]*(1-margin) - eps + M*(1 - y[e])
    time_cons = Dict{Int,ConstraintRef}()
    tightest_limit = Inf
    for (ei, e) in enumerate(edges)
        if e.is_anchor || e.cost_s <= 1e-12 || e.p20_s === nothing
            continue
        end
        lim = e.p20_s * (1.0 - margin) - FEAS_EPS
        tightest_limit = min(tightest_limit, lim)
        indiv_time = travel_s + e.cost_s + egress_s
        if indiv_time > lim
            time_cons[e.edge_id] = @constraint(model, y[ei] <= 0.0)
        else
            M = max(0.0, travel_s + max_possible_cost + egress_s - lim)
            time_cons[e.edge_id] = @constraint(
                model,
                travel_s + total_cost_expr + egress_s <= lim + M * (1.0 - y[ei])
            )
        end
    end

    # Optional explicit unit/global budget constraint (do NOT fabricate a tautological max_possible_cost bound).
    budget_con = nothing
    if haskey(inst, "budget_s") && inst["budget_s"] !== nothing
        b = Float64(inst["budget_s"])
        budget_con = @constraint(model, total_cost_expr <= b)
    end

    @objective(model, Min, total_cost_expr)
    return model, x, y, fire_cons, asset_cons, edge_cons_map, time_cons, budget_con
end

function solve_oracle_mip(inst)
    edges = build_dual_edges(inst)
    model, x, y, _, _, _, _, _ = _build_base_model(inst, edges; binary=true, silent=true)
    optimize!(model)
    status = termination_status(model)
    if status == OPTIMAL || status == LOCALLY_SOLVED
        total_cost = Float64(objective_value(model))
        cut_edge_ids = [edges[ei].edge_id for ei in 1:length(edges) if value(y[ei]) > 0.5]
        return Dict(
            "instance_id" => inst["instance_id"],
            "status" => string(status),
            "feasible" => true,
            "total_cost_s" => total_cost,
            "cut_edge_ids" => cut_edge_ids,
        )
    else
        return Dict(
            "instance_id" => inst["instance_id"],
            "status" => string(status),
            "feasible" => false,
            "total_cost_s" => nothing,
            "cut_edge_ids" => Int[],
        )
    end
end

function solve_oracle_lp_duals(inst)
    edges = build_dual_edges(inst)
    model, x, y, fire_cons, asset_cons, edge_cons_map, time_cons, budget_con =
        _build_base_model(inst, edges; binary=false, silent=true)
    optimize!(model)
    status = termination_status(model)
    if status != OPTIMAL
        return Dict(
            "instance_id" => inst["instance_id"],
            "status" => string(status),
            "feasible" => false,
            "lp_obj_s" => nothing,
            "cell_duals" => Dict{String,Float64}(),
            "edge_duals" => Dict{String,Float64}(),
            "flow_edge_duals" => Dict{String,Float64}(),
            "time_edge_duals" => Dict{String,Float64}(),
            "unit_budget_dual" => 0.0,
            "unit_budget_dual_signed" => nothing,
        )
    end

    cell_duals = Dict{String,Float64}()
    for (k, c) in fire_cons
        cell_duals["fire:$(k)"] = Float64(dual(c))
    end
    for (k, c) in asset_cons
        cell_duals["asset:$(k)"] = Float64(dual(c))
    end

    edge_duals = Dict{String,Float64}()
    flow_edge_duals = Dict{String,Float64}()
    time_edge_duals = Dict{String,Float64}()
    for e in edges
        d = sum(abs(Float64(dual(c))) for c in get(edge_cons_map, e.edge_id, ConstraintRef[]); init=0.0)
        if d > 1e-9
            edge_duals["$(e.edge_id)"] = d
            flow_edge_duals["$(e.edge_id)"] = d
        end
    end
    for (eid, c) in time_cons
        d = Float64(dual(c))
        if abs(d) > 1e-9
            edge_duals["time:$(eid)"] = abs(d)
            time_edge_duals["$(eid)"] = d
        end
    end

    unit_dual = budget_con !== nothing ? Float64(dual(budget_con)) : nothing

    return Dict(
        "instance_id" => inst["instance_id"],
        "status" => string(status),
        "feasible" => true,
        "lp_obj_s" => Float64(objective_value(model)),
        "cell_duals" => cell_duals,
        "edge_duals" => edge_duals,
        "flow_edge_duals" => flow_edge_duals,
        "time_edge_duals" => time_edge_duals,
        "unit_budget_dual" => unit_dual === nothing ? 0.0 : abs(unit_dual),
        "unit_budget_dual_signed" => unit_dual,
    )
end

end # module
