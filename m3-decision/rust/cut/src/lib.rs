//! S4: Fast dual-graph containment-line planner for WITNESS m3-decision.
//!
//! Planar duality note:
//! A cut `(S, V \ S)` in the 4-connected primal cell graph separating fire cells (`S`)
//! from asset cells + exterior boundary (`V \ S`) corresponds exactly to a set of simple
//! closed cycles in the dual grid graph. Anchor/barrier edges have zero build cost.
//!
//! Uses:
//!   1. Dual-graph shortest-cycle / barrier-anchored Dijkstra for single-fire diagnostics,
//!   2. Primal Dinic min-cut for general multi-fire / multi-asset minimum-cost dual cycles,
//!   3. Iterative time-feasibility pruning enforcing `travel_s + total_build_s + egress_s < p20[e]`,
//!   4. Explicit partial-line fallback (`feasible = false, is_partial = true`) when infeasible.

pub mod state_model;

use serde::{Deserialize, Serialize};
use std::collections::{BinaryHeap, VecDeque};
use std::cmp::Ordering;

pub const INF_COST: f64 = 1e12;
pub const FEAS_EPS: f64 = 1e-6;

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct CutInstance {
    pub instance_id: String,
    pub rows: usize,
    pub cols: usize,
    /// Fire ignition/burning cells: `[row, col]`.
    pub fires: Vec<[usize; 2]>,
    /// Protected asset cells: `[row, col]`.
    pub assets: Vec<[usize; 2]>,
    /// Barrier cells (already contained / zero-cost anchor on their boundary).
    #[serde(default)]
    pub barriers: Vec<[usize; 2]>,
    /// Optional per-cell base line-build time (seconds), flattened row-major length rows*cols.
    pub cell_build_time_s: Vec<f64>,
    /// Per-cell p20 arrival time (seconds), flattened row-major length rows*cols; `null` = inf.
    pub p20_s: Vec<Option<f64>>,
    /// Travel time to reach the containment line (seconds).
    #[serde(default)]
    pub travel_s: f64,
    /// Required egress buffer time after line completion (seconds).
    #[serde(default)]
    pub egress_s: f64,
    /// If true, map exterior boundary edges are treated as zero-cost anchors.
    #[serde(default = "default_true")]
    pub boundary_is_anchor: bool,
    /// Multiplicative safety margin fraction `m` in `[0, 1)`: require `t_total <= (1 - m) * p20 - eps`.
    #[serde(default)]
    pub safety_margin_fraction: f64,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct DualEdge {
    pub edge_id: usize,
    /// Dual endpoints `(u_row, u_col)` and `(v_row, v_col)` in `[0..=rows] x [0..=cols]`.
    pub u: [usize; 2],
    pub v: [usize; 2],
    /// Primal cells separated by this edge (`None` = exterior outside grid).
    pub primal_a: Option<[usize; 2]>,
    pub primal_b: Option<[usize; 2]>,
    /// Line-build time cost (seconds). 0 for anchor/barrier/exterior-anchor edges.
    pub cost_s: f64,
    /// Effective p20 arrival time (seconds) on this dual edge (`None` = inf).
    pub p20_s: Option<f64>,
    pub is_anchor: bool,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct CutSolution {
    pub instance_id: String,
    pub feasible: bool,
    pub is_partial: bool,
    pub method: String,
    pub total_cost_s: f64,
    pub total_time_with_travel_egress_s: f64,
    pub min_active_p20_s: Option<f64>,
    /// Dual edges forming the containment line (closed cycle / anchored arc).
    pub cut_edges: Vec<DualEdge>,
    /// Subset of cut_edges that individually satisfy the time-feasibility rule (for partial plans).
    pub feasible_edges: Vec<DualEdge>,
    /// Cut edges that violated the time-feasibility rule.
    pub infeasible_edges: Vec<DualEdge>,
    /// Primal cell indices `(row, col)` enclosed on the fire side.
    pub enclosed_cells: Vec<[usize; 2]>,
    /// Diagnostic: shortest dual cycle cost around the first fire ignoring time feasibility.
    pub dual_cycle_cost_s: Option<f64>,
    pub iterations: usize,
}

#[inline]
fn cell_idx(r: usize, c: usize, cols: usize) -> usize {
    r * cols + c
}

#[inline]
fn effective_p20(inst: &CutInstance, idx: usize) -> f64 {
    match inst.p20_s.get(idx).copied().flatten() {
        Some(v) if v.is_finite() => v,
        _ => f64::INFINITY,
    }
}

/// Build the exact dual edge list for a `rows x cols` grid.
pub fn build_dual_edges(inst: &CutInstance) -> Vec<DualEdge> {
    let rows = inst.rows;
    let cols = inst.cols;
    let mut is_barrier = vec![false; rows * cols];
    for &[r, c] in &inst.barriers {
        if r < rows && c < cols {
            is_barrier[cell_idx(r, c, cols)] = true;
        }
    }

    let mut edges = Vec::with_capacity(rows * (cols + 1) + (rows + 1) * cols);
    let mut eid = 0usize;

    // Horizontal dual edges: between dual corners (r, c) and (r, c+1)
    // Separates primal (r-1, c) and (r, c)
    for r in 0..=rows {
        for c in 0..cols {
            let a = if r > 0 { Some([r - 1, c]) } else { None };
            let b = if r < rows { Some([r, c]) } else { None };
            let (cost_s, p20_opt, is_anchor) = edge_cost_and_p20(inst, &is_barrier, a, b);
            edges.push(DualEdge {
                edge_id: eid,
                u: [r, c],
                v: [r, c + 1],
                primal_a: a,
                primal_b: b,
                cost_s,
                p20_s: p20_opt,
                is_anchor,
            });
            eid += 1;
        }
    }

    // Vertical dual edges: between dual corners (r, c) and (r+1, c)
    // Separates primal (r, c-1) and (r, c)
    for r in 0..rows {
        for c in 0..=cols {
            let a = if c > 0 { Some([r, c - 1]) } else { None };
            let b = if c < cols { Some([r, c]) } else { None };
            let (cost_s, p20_opt, is_anchor) = edge_cost_and_p20(inst, &is_barrier, a, b);
            edges.push(DualEdge {
                edge_id: eid,
                u: [r, c],
                v: [r + 1, c],
                primal_a: a,
                primal_b: b,
                cost_s,
                p20_s: p20_opt,
                is_anchor,
            });
            eid += 1;
        }
    }

    edges
}

fn edge_cost_and_p20(
    inst: &CutInstance,
    is_barrier: &[bool],
    a: Option<[usize; 2]>,
    b: Option<[usize; 2]>,
) -> (f64, Option<f64>, bool) {
    let cols = inst.cols;
    match (a, b) {
        (Some([ar, ac]), Some([br, bc])) => {
            let ia = cell_idx(ar, ac, cols);
            let ib = cell_idx(br, bc, cols);
            let p20 = effective_p20(inst, ia).min(effective_p20(inst, ib));
            let p20_opt = if p20.is_finite() { Some(p20) } else { None };
            if is_barrier[ia] || is_barrier[ib] {
                (0.0, p20_opt, true)
            } else {
                let ca = inst.cell_build_time_s[ia].max(0.0);
                let cb = inst.cell_build_time_s[ib].max(0.0);
                (0.5 * (ca + cb), p20_opt, false)
            }
        }
        (Some([r, c]), None) | (None, Some([r, c])) => {
            let i = cell_idx(r, c, cols);
            let p20 = effective_p20(inst, i);
            let p20_opt = if p20.is_finite() { Some(p20) } else { None };
            if inst.boundary_is_anchor || is_barrier[i] {
                (0.0, p20_opt, true)
            } else {
                (inst.cell_build_time_s[i].max(0.0), p20_opt, false)
            }
        }
        (None, None) => (0.0, None, true),
    }
}

/// Dinic maximum flow over integer-scaled capacities for deterministic exact planar min-cut.
struct Dinic {
    adj: Vec<Vec<FlowEdge>>,
    level: Vec<i32>,
    iter: Vec<usize>,
}

#[derive(Clone)]
struct FlowEdge {
    to: usize,
    rev: usize,
    cap: f64,
}

impl Dinic {
    fn new(n: usize) -> Self {
        Self {
            adj: vec![Vec::new(); n],
            level: vec![-1; n],
            iter: vec![0; n],
        }
    }

    fn add_edge(&mut self, from: usize, to: usize, cap: f64) {
        let rev_to = self.adj[to].len();
        let rev_from = self.adj[from].len();
        self.adj[from].push(FlowEdge {
            to,
            rev: rev_to,
            cap,
        });
        self.adj[to].push(FlowEdge {
            to: from,
            rev: rev_from,
            cap: 0.0,
        });
    }

    fn add_undirected(&mut self, u: usize, v: usize, cap: f64) {
        self.add_edge(u, v, cap);
        self.add_edge(v, u, cap);
    }

    fn bfs(&mut self, s: usize, t: usize) -> bool {
        self.level.fill(-1);
        let mut q = VecDeque::new();
        self.level[s] = 0;
        q.push_back(s);
        while let Some(u) = q.pop_front() {
            for e in &self.adj[u] {
                if e.cap > 1e-12 && self.level[e.to] < 0 {
                    self.level[e.to] = self.level[u] + 1;
                    q.push_back(e.to);
                }
            }
        }
        self.level[t] >= 0
    }

    fn dfs(&mut self, u: usize, t: usize, pushed: f64) -> f64 {
        if u == t || pushed <= 1e-12 {
            return pushed;
        }
        while self.iter[u] < self.adj[u].len() {
            let idx = self.iter[u];
            let to = self.adj[u][idx].to;
            let cap = self.adj[u][idx].cap;
            if cap > 1e-12 && self.level[to] == self.level[u] + 1 {
                let tr = self.dfs(to, t, pushed.min(cap));
                if tr > 1e-12 {
                    self.adj[u][idx].cap -= tr;
                    let rev = self.adj[u][idx].rev;
                    self.adj[to][rev].cap += tr;
                    return tr;
                }
            }
            self.iter[u] += 1;
        }
        0.0
    }

    fn max_flow(&mut self, s: usize, t: usize) -> f64 {
        let mut total = 0.0;
        while self.bfs(s, t) {
            self.iter.fill(0);
            loop {
                let pushed = self.dfs(s, t, f64::INFINITY);
                if pushed <= 1e-12 {
                    break;
                }
                total += pushed;
            }
        }
        total
    }

    fn reachable_from_source(&self, s: usize) -> Vec<bool> {
        let mut vis = vec![false; self.adj.len()];
        let mut q = VecDeque::new();
        vis[s] = true;
        q.push_back(s);
        while let Some(u) = q.pop_front() {
            for e in &self.adj[u] {
                if e.cap > 1e-12 && !vis[e.to] {
                    vis[e.to] = true;
                    q.push_back(e.to);
                }
            }
        }
        vis
    }
}

#[derive(Copy, Clone, PartialEq)]
struct HeapNode {
    cost: f64,
    node: usize,
}
impl Eq for HeapNode {}
impl Ord for HeapNode {
    fn cmp(&self, other: &Self) -> Ordering {
        other.cost.partial_cmp(&self.cost).unwrap_or(Ordering::Equal)
            .then_with(|| other.node.cmp(&self.node))
    }
}
impl PartialOrd for HeapNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Shortest closed dual cycle enclosing a single fire cell via branch-cut ray parity.
/// (Runs Dijkstra across the dual grid from the right corner of `fire` back to itself
/// with a horizontal cut crossing penalty — classic Reif/planar shortest-cycle construction.)
pub fn shortest_dual_cycle_around_cell(
    rows: usize,
    cols: usize,
    edges: &[DualEdge],
    fire: [usize; 2],
) -> Option<f64> {
    let dw = cols + 1;
    let d_nodes = (rows + 1) * dw;
    let d_idx = |r: usize, c: usize| r * dw + c;
    // Two-layer parity graph: bit 0 tracks crossings of the ray east from center of `fire`.
    let total = d_nodes * 2;
    let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); total];

    let fr = fire[0];
    let fc = fire[1];
    // Horizontal ray goes strictly east of (fr + 0.5, fc + 0.5), crossing vertical dual edges
    // at row == fr and col > fc.
    for e in edges {
        let crosses_ray = e.u[1] == e.v[1] && e.u[0] == fr && e.u[1] > fc;
        let u0 = d_idx(e.u[0], e.u[1]);
        let v0 = d_idx(e.v[0], e.v[1]);
        let u1 = u0 + d_nodes;
        let v1 = v0 + d_nodes;
        let cost = e.cost_s;
        if crosses_ray {
            adj[u0].push((v1, cost));
            adj[v0].push((u1, cost));
            adj[u1].push((v0, cost));
            adj[v1].push((u0, cost));
        } else {
            adj[u0].push((v0, cost));
            adj[v0].push((u0, cost));
            adj[u1].push((v1, cost));
            adj[v1].push((u1, cost));
        }
    }

    // Best cycle crossing the ray at least once starts at any dual vertex (fr, c) with c > fc
    let mut best: Option<f64> = None;
    for c in (fc + 1)..=cols {
        let start = d_idx(fr, c);
        let goal = start + d_nodes;
        let mut dist = vec![f64::INFINITY; total];
        let mut heap = BinaryHeap::new();
        dist[start] = 0.0;
        heap.push(HeapNode { cost: 0.0, node: start });
        while let Some(HeapNode { cost, node }) = heap.pop() {
            if cost > dist[node] + 1e-12 {
                continue;
            }
            if node == goal {
                best = Some(match best {
                    Some(b) => b.min(cost),
                    None => cost,
                });
                break;
            }
            for &(nxt, w) in &adj[node] {
                let nc = cost + w;
                if nc + 1e-12 < dist[nxt] {
                    dist[nxt] = nc;
                    heap.push(HeapNode { cost: nc, node: nxt });
                }
            }
        }
    }
    best
}

fn p20_limit(p20_s: Option<f64>, safety_margin_fraction: f64) -> f64 {
    match p20_s {
        Some(v) if v.is_finite() => v * (1.0 - safety_margin_fraction),
        _ => f64::INFINITY,
    }
}

fn edge_is_individually_feasible(e: &DualEdge, inst: &CutInstance) -> bool {
    if e.is_anchor || e.cost_s <= 1e-12 {
        return true;
    }
    let lim = p20_limit(e.p20_s, inst.safety_margin_fraction);
    inst.travel_s + e.cost_s + inst.egress_s + FEAS_EPS < lim
}

fn solve_primal_mincut(
    inst: &CutInstance,
    edges: &[DualEdge],
    forbidden: &[bool],
) -> (f64, Vec<bool>, Vec<usize>) {
    let rows = inst.rows;
    let cols = inst.cols;
    let n_cells = rows * cols;
    let src = n_cells;
    let snk = n_cells + 1;
    let ext = n_cells + 2; // Exterior face node
    let mut dinic = Dinic::new(n_cells + 3);

    let fire_node = |r: usize, c: usize| cell_idx(r, c, cols);
    for &[r, c] in &inst.fires {
        if r < rows && c < cols {
            dinic.add_edge(src, fire_node(r, c), INF_COST);
        }
    }
    for &[r, c] in &inst.assets {
        if r < rows && c < cols {
            dinic.add_edge(fire_node(r, c), snk, INF_COST);
        }
    }
    // Exterior dummy is always outside when assets exist or boundary anchors exist
    dinic.add_edge(ext, snk, INF_COST);

    for e in edges {
        let cap = if forbidden[e.edge_id] {
            INF_COST
        } else {
            e.cost_s
        };
        let na = match e.primal_a {
            Some([r, c]) => cell_idx(r, c, cols),
            None => ext,
        };
        let nb = match e.primal_b {
            Some([r, c]) => cell_idx(r, c, cols),
            None => ext,
        };
        if cap > 1e-12 {
            dinic.add_undirected(na, nb, cap);
        }
    }

    let flow = dinic.max_flow(src, snk);
    let reach = dinic.reachable_from_source(src);
    let mut cut_ids = Vec::new();
    for e in edges {
        let ra = match e.primal_a {
            Some([r, c]) => reach[cell_idx(r, c, cols)],
            None => reach[ext],
        };
        let rb = match e.primal_b {
            Some([r, c]) => reach[cell_idx(r, c, cols)],
            None => reach[ext],
        };
        if ra != rb {
            cut_ids.push(e.edge_id);
        }
    }
    (flow, reach, cut_ids)
}

/// Solve the containment-line cut problem with time feasibility and partial-line fallback.
pub fn solve_containment_cut(inst: &CutInstance) -> CutSolution {
    let edges = build_dual_edges(inst);
    let rows = inst.rows;
    let cols = inst.cols;

    let dual_cycle_cost_s = inst
        .fires
        .first()
        .and_then(|&f| shortest_dual_cycle_around_cell(rows, cols, &edges, f));

    // Step 1: forbid edges that are individually infeasible under travel + cost + egress < p20
    let mut forbidden = vec![false; edges.len()];
    for e in &edges {
        if !edge_is_individually_feasible(e, inst) {
            forbidden[e.edge_id] = true;
        }
    }

    // Iterative pruning: if full cut completion exceeds min active p20, forbid the tightest
    // offending non-anchor edge and re-solve up to a bounded number of iterations.
    let max_iters = edges.len().min(64) + 1;
    let mut best_fallback: Option<(f64, Vec<bool>, Vec<usize>)> = None;
    let mut iterations = 0usize;

    for _ in 0..max_iters {
        iterations += 1;
        let (flow, reach, cut_ids) = solve_primal_mincut(inst, &edges, &forbidden);
        if flow >= INF_COST * 0.5 {
            break;
        }
        let cut_edges: Vec<DualEdge> = cut_ids.iter().map(|&id| edges[id].clone()).collect();
        let total_cost_s: f64 = cut_edges.iter().map(|e| e.cost_s).sum();
        let total_time = inst.travel_s + total_cost_s + inst.egress_s;

        // Check global completion feasibility against every non-anchor edge in the cut
        let mut worst_violation: Option<(f64, usize)> = None;
        let mut min_p20: Option<f64> = None;
        for e in &cut_edges {
            if e.is_anchor || e.cost_s <= 1e-12 {
                continue;
            }
            let lim = p20_limit(e.p20_s, inst.safety_margin_fraction);
            if let Some(p) = e.p20_s {
                min_p20 = Some(match min_p20 {
                    Some(m) => m.min(p),
                    None => p,
                });
            }
            let slack = lim - (total_time + FEAS_EPS);
            if slack < 0.0 {
                let viol = -slack;
                worst_violation = match worst_violation {
                    Some((wv, wid)) if wv >= viol => Some((wv, wid)),
                    _ => Some((viol, e.edge_id)),
                };
            }
        }

        if worst_violation.is_none() {
            let enclosed = collect_enclosed(&reach, rows, cols);
            return CutSolution {
                instance_id: inst.instance_id.clone(),
                feasible: true,
                is_partial: false,
                method: "dinic_dual_cut_iterative".to_string(),
                total_cost_s,
                total_time_with_travel_egress_s: total_time,
                min_active_p20_s: min_p20,
                feasible_edges: cut_edges.clone(),
                infeasible_edges: Vec::new(),
                cut_edges,
                enclosed_cells: enclosed,
                dual_cycle_cost_s,
                iterations,
            };
        }

        best_fallback = Some((total_cost_s, reach, cut_ids));
        if let Some((_, bad_id)) = worst_violation {
            forbidden[bad_id] = true;
        } else {
            break;
        }
    }

    // Infeasible fallback: compute unconstrained min-cut (only respect assets/fires)
    // and partition into feasible_edges vs infeasible_edges, explicitly flagged partial.
    let (total_cost_s, reach, cut_ids) = match best_fallback {
        Some(res) => res,
        None => {
            let none_forbidden = vec![false; edges.len()];
            let (f, r, c) = solve_primal_mincut(inst, &edges, &none_forbidden);
            let _ = f;
            let tc: f64 = c.iter().map(|&id| edges[id].cost_s).sum();
            (tc, r, c)
        }
    };
    let cut_edges: Vec<DualEdge> = cut_ids.iter().map(|&id| edges[id].clone()).collect();
    let total_time = inst.travel_s + total_cost_s + inst.egress_s;

    let mut feasible_edges = Vec::new();
    let mut infeasible_edges = Vec::new();
    let mut min_p20: Option<f64> = None;
    for e in &cut_edges {
        if !e.is_anchor && e.cost_s > 1e-12 {
            if let Some(p) = e.p20_s {
                min_p20 = Some(match min_p20 {
                    Some(m) => m.min(p),
                    None => p,
                });
            }
        }
        if edge_is_individually_feasible(e, inst) {
            feasible_edges.push(e.clone());
        } else {
            infeasible_edges.push(e.clone());
        }
    }

    CutSolution {
        instance_id: inst.instance_id.clone(),
        feasible: false,
        is_partial: true,
        method: "dinic_dual_cut_partial_fallback".to_string(),
        total_cost_s,
        total_time_with_travel_egress_s: total_time,
        min_active_p20_s: min_p20,
        cut_edges,
        feasible_edges,
        infeasible_edges,
        enclosed_cells: collect_enclosed(&reach, rows, cols),
        dual_cycle_cost_s,
        iterations,
    }
}

fn collect_enclosed(reach: &[bool], rows: usize, cols: usize) -> Vec<[usize; 2]> {
    let mut out = Vec::new();
    for r in 0..rows {
        for c in 0..cols {
            if reach[cell_idx(r, c, cols)] {
                out.push([r, c]);
            }
        }
    }
    out
}
