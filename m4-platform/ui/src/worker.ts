// S7: Web Worker host for engine.wasm or MockJsEngine.
import { createEngineBridge } from "./engine_bridge.ts";
import type { Action, EngineAdapter, Landscape, Scenario, SimState, Weather } from "./types.ts";

let engine: EngineAdapter | null = null;
let currentState: SimState | null = null;

interface WorkerMsg {
  id: number;
  op: "init" | "step";
  wasmUrl?: string;
  landscape?: Landscape;
  weather?: Weather;
  scenario?: Scenario;
  actions?: Action[];
  tick?: number;
}

const g = globalThis as unknown as {
  onmessage: ((ev: { data: WorkerMsg }) => Promise<void>) | null;
  postMessage: (data: unknown) => void;
};

if (typeof g.postMessage === "function") {
  g.onmessage = async (ev: { data: WorkerMsg }) => {
    const msg = ev.data;
    try {
      if (msg.op === "init") {
        engine = await createEngineBridge({ wasmUrl: msg.wasmUrl });
        currentState = engine.init(msg.landscape!, msg.weather!, msg.scenario!);
        g.postMessage({ id: msg.id, ok: true, backend: engine.backend, state: currentState });
      } else if (msg.op === "step") {
        if (!engine || !currentState) {
          throw new Error("Engine not initialized");
        }
        const out = engine.step(currentState, msg.actions ?? [], msg.tick ?? 0);
        currentState = out.state;
        g.postMessage({ id: msg.id, ok: true, backend: engine.backend, state: currentState, events: out.events });
      }
    } catch (err) {
      g.postMessage({ id: msg.id, ok: false, error: String(err) });
    }
  };
}
