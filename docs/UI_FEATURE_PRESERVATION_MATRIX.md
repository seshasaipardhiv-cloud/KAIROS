# KAIROS UI feature preservation matrix

## Baseline architecture and scope

The only application frontend found in the repository is the dependency-free TypeScript Canvas 2D replay in `m4-platform/ui`. Its build script strips TypeScript and concatenates modules into `ui/dist/app.js`. The Python replay builder embeds that bundle, the HTML template and one sample trace into `m4-platform/dist/replay.html`. The standalone file needs no server or network. There is no router, application-wide store, map service or live API in this frontend. Other modules provide offline scientific and CLI workflows through the frozen contracts; their outputs are not automatically exposed as interactive screens.

The sample trace is extracted from the first manifest scenario and seed, using B0 and O-full. Selector changes do not load another trace. The scenario selector has no change handler and the strategy selectors update titles only. The bridge defaults to the mock JS adapter, and the replay draws embedded states rather than stepping that adapter. UI edits are local visual overlays. No operational execution is connected.

## Preservation inventory

| Feature / original location | Inputs, outputs and state / dependencies | Improved location | Preservation |
| --- | --- | --- | --- |
| Identity, provenance, engine, grid / app header | Embedded payload provenance and grid, bridge backend, trace grid | Application header and overview | Reorganised, labelled as offline simulation |
| PNG export / header | Optimised canvas at tick → PNG download | Header exports | Unchanged handler |
| JSON export / header | Tick, scenario, killed units, extra ignitions and run metrics → JSON | Header exports | Unchanged handler |
| CSV export / header | Both original trace grids and time step → timeline CSV | Header exports | Unchanged handler |
| Nine layer toggles / sidebar | UI_LAYERS metadata, activeLayers → canvas visibility; hillshade, fuel, moisture, wind, burn probability, posterior ghost, trust, firelines, units | Map layers panel | Same checkboxes and renderer; grouped for readability |
| Scenario selector / sidebar | Manifest scenario list; selected value is local to select, no trace-loading handler | Replay settings | Preserved limitation |
| Baseline and optimised selectors / sidebar | Manifest strategies → displayed title only; embedded trace unchanged | Replay settings | Same handlers, limitation labelled |
| Wind speed / sidebar | Range → windOverride, label and drawn wind arrows | Replay settings | Unchanged |
| Moisture multiplier / sidebar | Range → moistureScale, scaled moisture grid | Replay settings | Unchanged |
| Units active / sidebar | Range → unitLimit, sliced unit history | Replay settings | Unchanged |
| Kill next unit / sidebar | First remaining unit index → killedUnits, redraw | Replay settings | Unchanged |
| Reset ignitions / units / sidebar | Clears killedUnits and extraIgnitions | Replay settings | Unchanged |
| Click to ignite / both canvases | Pointer position → grid cell, extraIgnitions visual overlay on both traces | Comparison canvases | Unchanged |
| Keyboard ignition entry / new | Validated zero-based row and column → same local overlay | Replay settings | Accessible alternative to canvas click |
| Baseline and optimised canvases / main | Trace state, terrain, fuel, moisture, trust, probability, wind and unit history → Canvas 2D | Geospatial workspace | Same rendering and state inputs |
| Canvas state and overlay styles / layers.ts | State codes 0–4, nine visibility flags, units and paths | Maps and legend | Renderer preserved |
| Grid zoom, pan and full screen / new | Local display transform, pointer drag or arrow keys, browser full-screen API | Grid toolbar | Presentation only; click coordinates use transformed canvas bounds |
| Workspace navigation / new | Section links, URL fragment, collapsible navigation | Sidebar and mobile menu | Links to existing workspace sections |
| Play / pause / timeline | Timer, tick, speed and T → looping redraw | Playback strip | Unchanged |
| Step / reset / scrub / timeline | Stop and advance, return to zero, or input tick → redraw | Playback strip | Unchanged |
| Playback speed / timeline | 0.5×, 1×, 2×, 4× → interval restart when playing | Playback strip | Unchanged |
| Time label / timeline | Tick × dt in minutes and tick count | Playback strip | Unchanged |
| Run metrics / under canvases | Current cell counts, original run J and hash → text | Beneath each canvas | Unchanged |
| Leave-one-out credit / below timeline | experiments.loo_unit_credit → unit, role, mean and 95% interval table or empty state | Analysis section | Same data and empty state |
| Engine bridge / engine_bridge.ts | Optional local WASM hook, injected adapter or deterministic mock fallback | Existing module and header | Unchanged |
| Worker / worker.ts | Init and step messages → state, backend and events | Existing worker integration | Unchanged, no new UI implied |
| Contract validation, evaluation, experiments, twist and docs | Existing CLI tools and offline artifacts | Existing CLI and documentation | Outside interactive UI, unchanged |
| Inference, planning and dispatch research modules | Offline module contracts and results | Existing module workflows | No new integration or operational controls claimed |
| Keyboard interaction | Native buttons, selects, range and checkbox keyboard handling; no custom shortcuts found | All controls | Native behavior retained |

## Data interpretation

The embedded sample is simulated. Layer provenance tags come from the existing layer metadata. A missing observation (`mask=0`) is never a no-fire label. Posterior ghost outlines use the existing burn-probability thresholds; they are not observed perimeters. No observation ingestion, planning alternatives, per-region explanations or arrival quantile fields are exposed by the current replay payload.
