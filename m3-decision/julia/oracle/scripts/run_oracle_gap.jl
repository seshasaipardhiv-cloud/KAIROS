#!/usr/bin/env julia
# S5: Generate thousands of deterministic random small containment instances,
# solve each with both the Rust planner (`witness-cut`) and exact JuMP+HiGHS oracle,
# export sample LP dual variables, and write results/oracle_gap.md + summary JSON.
# 100% offline, deterministic, zero network calls.

using JSON
using Random
using Statistics

include(joinpath(@__DIR__, "..", "src", "oracle.jl"))
using .WitnessOracle

const GAP_FLAG_THRESHOLD_REL = 1e-4 # 0.01% relative gap threshold
const N_INSTANCES = 2000
const MASTER_SEED = 20261219

function make_random_instance(rng::AbstractRNG, idx::Int)
    # Include both small grids and >=6x6 grids (so |E| > 64 is explicitly stress-tested)
    dims = ((3, 3), (4, 4), (4, 5), (5, 5), (7, 7), (8, 8))
    rows, cols = dims[rand(rng, 1:length(dims))]
    n = rows * cols

    all_cells = [[r, c] for r in 0:(rows - 1) for c in 0:(cols - 1)]
    shuffle!(rng, all_cells)

    n_fires = rand(rng, 1:min(2, max(1, n ÷ 6)))
    fires = all_cells[1:n_fires]
    n_assets = rand(rng, 1:min(2, max(1, n ÷ 6)))
    assets = all_cells[(n_fires + 1):(n_fires + n_assets)]

    n_barriers = rand(rng, 0:min(3, max(0, n - n_fires - n_assets - 2)))
    barriers = n_barriers > 0 ? all_cells[(n_fires + n_assets + 1):(n_fires + n_assets + n_barriers)] : Vector{Int}[]

    cell_build_time_s = [round(5.0 + 15.0 * rand(rng), digits=2) for _ in 1:n]

    # Mix loose, tight, and infeasible p20 profiles (including p20=0.0 on fires, p20=null, and margin>0)
    regime = rand(rng)
    p20_s = Vector{Union{Nothing,Float64}}(undef, n)
    if regime < 0.55
        # Loose regime
        for i in 1:n
            p20_s[i] = rand(rng) < 0.05 ? nothing : round(120.0 + 180.0 * rand(rng), digits=2)
        end
    elseif regime < 0.85
        # Tight coupled regime (where iterative pruning vs global MIP can diverge!)
        for i in 1:n
            p20_s[i] = round(35.0 + 65.0 * rand(rng), digits=2)
        end
    else
        # Very tight / likely infeasible regime
        for i in 1:n
            p20_s[i] = round(15.0 + 25.0 * rand(rng), digits=2)
        end
    end
    # Stress real-world fire-border semantics: half of instances set p20=0.0 on active fire cells
    if rand(rng) < 0.5
        for f in fires
            p20_s[f[1] * cols + f[2] + 1] = 0.0
        end
    end
    safety_margin = rand(rng) < 0.4 ? round(0.05 + 0.20 * rand(rng), digits=2) : 0.0

    return Dict(
        "instance_id" => "rand_$(lpad(idx, 4, '0'))_$(rows)x$(cols)",
        "rows" => rows,
        "cols" => cols,
        "fires" => fires,
        "assets" => assets,
        "barriers" => barriers,
        "cell_build_time_s" => cell_build_time_s,
        "p20_s" => p20_s,
        "travel_s" => round(2.0 + 8.0 * rand(rng), digits=2),
        "egress_s" => round(2.0 + 8.0 * rand(rng), digits=2),
        "boundary_is_anchor" => rand(rng) < 0.8,
        "safety_margin_fraction" => safety_margin,
    )
end

function percentile(xs::Vector{Float64}, q::Float64)::Float64
    if isempty(xs)
        return 0.0
    end
    s = sort(xs)
    pos = clamp(Int(floor(q * (length(s) - 1))) + 1, 1, length(s))
    return s[pos]
end

function verify_cut_solution(inst, edges, cut_edge_ids::Vector{Int}, reported_cost::Float64)::Tuple{Bool,String}
    rows = Int(inst["rows"])
    cols = Int(inst["cols"])
    valid_ids = Set(e.edge_id for e in edges)
    cut_set = Set(cut_edge_ids)
    if length(cut_set) != length(cut_edge_ids)
        return false, "duplicate_edge_ids"
    end
    if !all(id -> id in valid_ids, cut_edge_ids)
        return false, "unknown_edge_id"
    end
    # 1. Recompute cost independently from dual edge definitions
    recomputed = sum((e.cost_s for e in edges if e.edge_id in cut_set); init=0.0)
    if abs(recomputed - reported_cost) > 1e-4
        return false, "cost_mismatch: recomputed=$(recomputed) vs reported=$(reported_cost)"
    end
    # 2. Verify fire-asset + exterior separation by BFS avoiding cut edges
    adj = [Int[] for _ in 1:(rows * cols + 1)]
    ext = rows * cols + 1
    for e in edges
        if e.edge_id in cut_set
            continue
        end
        na = e.primal_a === nothing ? ext : (e.primal_a[1] * cols + e.primal_a[2] + 1)
        nb = e.primal_b === nothing ? ext : (e.primal_b[1] * cols + e.primal_b[2] + 1)
        push!(adj[na], nb)
        push!(adj[nb], na)
    end
    vis = fill(false, rows * cols + 1)
    q = Int[]
    for f in inst["fires"]
        fn = Int(f[1]) * cols + Int(f[2]) + 1
        if !vis[fn]
            vis[fn] = true
            push!(q, fn)
        end
    end
    head = 1
    while head <= length(q)
        u = q[head]; head += 1
        for v in adj[u]
            if !vis[v]
                vis[v] = true
                push!(q, v)
            end
        end
    end
    if vis[ext]
        return false, "fire_reaches_exterior"
    end
    for a in inst["assets"]
        an = Int(a[1]) * cols + Int(a[2]) + 1
        if vis[an]
            return false, "fire_reaches_asset"
        end
    end
    # 3. Verify global time feasibility on every active non-anchor edge
    travel_s = Float64(get(inst, "travel_s", 0.0))
    egress_s = Float64(get(inst, "egress_s", 0.0))
    margin = Float64(get(inst, "safety_margin_fraction", 0.0))
    total_time = travel_s + recomputed + egress_s
    for e in edges
        if (e.edge_id in cut_set) && !e.is_anchor && e.cost_s > 1e-12 && e.p20_s !== nothing
            lim = e.p20_s * (1.0 - margin) - 1e-6
            if total_time > lim + 1e-5
                return false, "time_violation: edge=$(e.edge_id) total=$(total_time) lim=$(lim)"
            end
        end
    end
    return true, "ok"
end

function main()
    m3_root = normpath(joinpath(@__DIR__, "..", "..", ".."))
    rust_bin = joinpath(m3_root, "rust", "target", "release", "witness-cut")
    if !isfile(rust_bin)
        error("Rust binary not found at $(rust_bin). Build with `cargo build --release`.")
    end

    rng = MersenneTwister(MASTER_SEED)
    instances = [make_random_instance(rng, i) for i in 1:N_INSTANCES]

    # Run Rust planner in one batch call (fast & deterministic)
    tmp_in = tempname() * ".json"
    open(tmp_in, "w") do io
        JSON.print(io, instances)
    end
    t_rust = @elapsed begin
        rust_out_str = read(`$rust_bin $tmp_in`, String)
    end
    rm(tmp_in; force=true)
    rust_sols = JSON.parse(rust_out_str)

    # Run exact JuMP+HiGHS oracle on all N_INSTANCES
    both_feasible = 0
    both_infeasible = 0
    rust_missed_feasible = Dict[]
    oracle_missed_feasible = Dict[]
    rel_gaps = Float64[]
    abs_gaps = Float64[]
    flagged = Dict[]

    rust_invalid = String[]
    oracle_invalid = String[]

    t_oracle = @elapsed begin
        for (i, inst) in enumerate(instances)
            o = solve_oracle_mip(inst)
            r = rust_sols[i]
            rf = Bool(r["feasible"])
            of = Bool(o["feasible"])
            edges = build_dual_edges(inst)
            if rf
                r_ids = Int[Int(e["edge_id"]) for e in r["cut_edges"]]
                ok, msg = verify_cut_solution(inst, edges, r_ids, Float64(r["total_cost_s"]))
                if !ok
                    push!(rust_invalid, "$(inst["instance_id"]): $(msg)")
                end
            end
            if of
                o_ids = Int[Int(id) for id in o["cut_edge_ids"]]
                ok, msg = verify_cut_solution(inst, edges, o_ids, Float64(o["total_cost_s"]))
                if !ok
                    push!(oracle_invalid, "$(inst["instance_id"]): $(msg)")
                end
            end
            if rf && of
                both_feasible += 1
                rc = Float64(r["total_cost_s"])
                oc = Float64(o["total_cost_s"])
                raw_ag = rc - oc
                if raw_ag < -1e-4
                    push!(rust_invalid, "$(inst["instance_id"]): rust_cost_below_oracle raw_ag=$(raw_ag)")
                end
                ag = abs(raw_ag)
                rg = oc > 1e-9 ? ag / oc : ag
                push!(abs_gaps, ag)
                push!(rel_gaps, rg)
                if rg > GAP_FLAG_THRESHOLD_REL && ag > 1e-4
                    push!(flagged, Dict(
                        "instance_id" => inst["instance_id"],
                        "rust_cost_s" => round(rc, digits=4),
                        "oracle_cost_s" => round(oc, digits=4),
                        "abs_gap_s" => round(ag, digits=4),
                        "rel_gap" => round(rg, digits=6),
                        "reason" => "suboptimal_cost",
                    ))
                end
            elseif !rf && !of
                both_infeasible += 1
            elseif !rf && of
                push!(rust_missed_feasible, Dict(
                    "instance_id" => inst["instance_id"],
                    "oracle_cost_s" => round(Float64(o["total_cost_s"]), digits=4),
                    "reason" => "rust_infeasible_oracle_feasible",
                ))
            else
                push!(oracle_missed_feasible, Dict(
                    "instance_id" => inst["instance_id"],
                    "rust_cost_s" => round(Float64(r["total_cost_s"]), digits=4),
                    "reason" => "rust_feasible_oracle_infeasible",
                ))
            end
        end
    end

    # Export real LP dual shadow prices on the first feasible instance as offline fixture
    lp_fixture = nothing
    for inst in instances
        d = solve_oracle_lp_duals(inst)
        if d["feasible"]
            lp_fixture = Dict(
                "provenance" => Dict(
                    "contract_version" => "provisional-0.1",
                    "data_tag" => "derived",
                    "source" => "julia/oracle:HiGHS_LP_relaxation",
                    "generator" => "m3-decision/julia/oracle/scripts/run_oracle_gap.jl",
                    "seed" => MASTER_SEED,
                    "config_hash" => "oracle-gap-seed-$(MASTER_SEED)",
                    "deterministic" => true,
                    "notes" => ["[ASSUMPTION] LP relaxation dual variables (shadow prices) on sample instance."],
                ),
                "instance" => inst,
                "duals" => d,
            )
            break
        end
    end

    med_rel = isempty(rel_gaps) ? 0.0 : median(rel_gaps)
    p95_rel = percentile(rel_gaps, 0.95)
    max_rel = isempty(rel_gaps) ? 0.0 : maximum(rel_gaps)
    med_abs = isempty(abs_gaps) ? 0.0 : median(abs_gaps)
    p95_abs = percentile(abs_gaps, 0.95)
    max_abs = isempty(abs_gaps) ? 0.0 : maximum(abs_gaps)

    results_dir = joinpath(m3_root, "results")
    mkpath(results_dir)

    summary = Dict(
        "provenance" => Dict(
            "contract_version" => "provisional-0.1",
            "data_tag" => "simulated",
            "source" => "witness-cut vs JuMP+HiGHS oracle",
            "generator" => "m3-decision/julia/oracle/scripts/run_oracle_gap.jl",
            "seed" => MASTER_SEED,
            "config_hash" => "oracle-gap-$(N_INSTANCES)-seed-$(MASTER_SEED)",
            "deterministic" => true,
        ),
        "n_instances" => N_INSTANCES,
        "gap_flag_threshold_rel" => GAP_FLAG_THRESHOLD_REL,
        "both_feasible" => both_feasible,
        "both_infeasible" => both_infeasible,
        "rust_missed_feasible_count" => length(rust_missed_feasible),
        "oracle_missed_feasible_count" => length(oracle_missed_feasible),
        "rust_invalid_count" => length(rust_invalid),
        "oracle_invalid_count" => length(oracle_invalid),
        "rust_invalid" => rust_invalid,
        "oracle_invalid" => oracle_invalid,
        "rel_gap_median" => med_rel,
        "rel_gap_p95" => p95_rel,
        "rel_gap_worst" => max_rel,
        "abs_gap_median_s" => med_abs,
        "abs_gap_p95_s" => p95_abs,
        "abs_gap_worst_s" => max_abs,
        "rust_total_runtime_s" => round(t_rust, digits=4),
        "oracle_total_runtime_s" => round(t_oracle, digits=4),
        "flagged_instances" => flagged,
        "rust_missed_feasible" => rust_missed_feasible,
        "oracle_missed_feasible" => oracle_missed_feasible,
    )

    open(joinpath(results_dir, "oracle_gap_summary.json"), "w") do io
        JSON.print(io, summary, 2)
        write(io, "\n")
    end

    if lp_fixture !== nothing
        fixtures_dir = joinpath(m3_root, "fixtures")
        mkpath(fixtures_dir)
        open(joinpath(fixtures_dir, "oracle_duals_sample.json"), "w") do io
            JSON.print(io, lp_fixture, 2)
            write(io, "\n")
        end
    end

    # Write results/oracle_gap.md
    open(joinpath(results_dir, "oracle_gap.md"), "w") do io
        println(io, "# Rust Containment Planner vs. Exact Julia/JuMP Oracle — Gap Report")
        println(io)
        println(io, "> Generated offline & deterministically by `julia/oracle/scripts/run_oracle_gap.jl`")
        println(io, "> (`seed = $(MASTER_SEED)`, `data_tag = simulated`, **measured** runtimes).")
        println(io)
        println(io, "## Summary")
        println(io)
        println(io, "| Metric | Value |")
        println(io, "| --- | --- |")
        println(io, "| Total random instances | $(N_INSTANCES) |")
        println(io, "| Both feasible | $(both_feasible) |")
        println(io, "| Both infeasible | $(both_infeasible) |")
        println(io, "| Rust infeasible / Oracle feasible | $(length(rust_missed_feasible)) |")
        println(io, "| Rust feasible / Oracle infeasible | $(length(oracle_missed_feasible)) |")
        println(io, "| Independent verification failures (Rust / Oracle) | $(length(rust_invalid)) / $(length(oracle_invalid)) |")
        println(io, "| Stated relative gap threshold | $(GAP_FLAG_THRESHOLD_REL * 100)% |")
        println(io, "| Relative gap — median | $(med_rel) |")
        println(io, "| Relative gap — p95 | $(p95_rel) |")
        println(io, "| Relative gap — worst | $(max_rel) |")
        println(io, "| Absolute gap — median | $(med_abs) s |")
        println(io, "| Absolute gap — p95 | $(p95_abs) s |")
        println(io, "| Absolute gap — worst | $(max_abs) s |")
        println(io, "| Rust batch runtime (measured) | $(round(t_rust, digits=4)) s |")
        println(io, "| Julia/JuMP+HiGHS runtime (measured) | $(round(t_oracle, digits=4)) s |")
        println(io)
        println(io, "## Instances Above Gap Threshold ($(length(flagged)))")
        println(io)
        if isempty(flagged)
            println(io, "None.")
        else
            println(io, "| Instance | Rust Cost (s) | Oracle Cost (s) | Abs Gap (s) | Rel Gap |")
            println(io, "| --- | --- | --- | --- | --- |")
            for f in sort(flagged, by=x -> -x["rel_gap"])
                println(io, "| `$(f["instance_id"])` | $(f["rust_cost_s"]) | $(f["oracle_cost_s"]) | $(f["abs_gap_s"]) | $(round(f["rel_gap"] * 100, digits=4))% |")
            end
        end
        println(io)
        println(io, "## Feasibility Disagreements")
        println(io)
        println(io, "### Rust Infeasible / Oracle Feasible ($(length(rust_missed_feasible)))")
        println(io)
        if isempty(rust_missed_feasible)
            println(io, "None.")
        else
            for f in rust_missed_feasible
                println(io, "- `$(f["instance_id"])` (oracle cost: $(f["oracle_cost_s"]) s)")
            end
        end
        println(io)
        println(io, "### Rust Feasible / Oracle Infeasible ($(length(oracle_missed_feasible)))")
        println(io)
        if isempty(oracle_missed_feasible)
            println(io, "None.")
        else
            for f in oracle_missed_feasible
                println(io, "- `$(f["instance_id"])` (rust cost: $(f["rust_cost_s"]) s)")
            end
        end
    end

    println("ORACLE_GAP_DONE n=$(N_INSTANCES) both_feas=$(both_feasible) both_infeas=$(both_infeasible) flagged=$(length(flagged)) rust_missed=$(length(rust_missed_feasible)) oracle_missed=$(length(oracle_missed_feasible)) rust_inv=$(length(rust_invalid)) oracle_inv=$(length(oracle_invalid)) med_rel=$(med_rel) p95_rel=$(p95_rel) max_rel=$(max_rel)")
    if !isempty(rust_invalid) || !isempty(oracle_invalid) || !isempty(rust_missed_feasible) || !isempty(oracle_missed_feasible) || !isempty(flagged)
        error("Oracle gap check failed: rust_inv=$(length(rust_invalid)) oracle_inv=$(length(oracle_invalid)) rust_missed=$(length(rust_missed_feasible)) oracle_missed=$(length(oracle_missed_feasible)) flagged=$(length(flagged))")
    end
end

main()
