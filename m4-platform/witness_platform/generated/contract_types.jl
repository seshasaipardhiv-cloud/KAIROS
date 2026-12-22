# Auto-generated WITNESS Contract v0.1 types (Julia).
module WitnessContract

struct GridConfig
    rows::Int
    cols::Int
    cell_m::Float64
    dt_min::Float64
end

struct LayerMeta
    source::String
    native_res_m::Float64
    timestamp::String
    quality::String
    tag::Symbol  # :observed | :derived | :forecast | :simulated
end

struct Landscape
    elevation_m::Matrix{Float32}
    slope_rad::Matrix{Float32}
    aspect_rad::Matrix{Float32}
    fuel_id::Matrix{Int16}
    fuel_load_kgm2::Matrix{Float32}
    canopy_cover::Matrix{Float32}
    m_dead::Matrix{Float32}
    road_mask::Matrix{UInt8}
    water_mask::Matrix{UInt8}
    valid_mask::Matrix{UInt8}
    asset_value::Matrix{Float32}
    trust::Matrix{Float32}
end

struct Weather
    t_min::Vector{Float64}
    wind_speed_ms::Vector{Float32}
    wind_to_deg::Vector{Float32}
    temp_c::Vector{Float32}
    rh_pct::Vector{Float32}
    precip_mm::Vector{Float32}
end

struct SimState
    state::Matrix{Int8}
    arrival_min::Matrix{Float32}
    burnout_min::Matrix{Float32}
    suppression::Matrix{Float32}
    ros_mult::Matrix{Float32}
    moist_boost::Matrix{Float32}
    fuel_remaining::Matrix{Float32}
end

struct Action
    unit_id::Int
    kind::Symbol
    cells::Vector{Tuple{Int, Int}}
    amount::Float32
end

struct TraceMeta
    seed::UInt64
    config_hash::String
    run_hash::String
end

struct Observation
    sensor::String
    t_min_acquired::Float64
    latency_min::Float64
    footprint_m::Float64
    mask::Vector{Vector{UInt8}}
    values::Vector{Vector{Union{Float32, Nothing}}}
    quality::Vector{Vector{Float32}}
end

struct ArrivalFields
    p20_min::Matrix{Float32}
    p50_min::Matrix{Float32}
    p80_min::Matrix{Float32}
    burn_prob::Matrix{Float32}
    path_betweenness::Union{Matrix{Float32}, Nothing}
end

struct Metrics
    burned_ha::Float64
    t_contain_min::Union{Float64, Nothing}
    water_units::Float64
    line_cells::Int64
    travel_km::Float64
    assets_lost::Float64
    J::Float64
    run_hash::String
end

end # module WitnessContract
