// S7: Thin WASM bridge expecting engine.wasm (built by M2 later), with pluggable mock fallback.
import { MockJsEngine } from "./mock_engine.ts";
import type { EngineAdapter } from "./types.ts";

export interface WasmBridgeOptions {
  /** Relative local path to engine.wasm (must NEVER be a remote URL). */
  wasmUrl?: string;
  /** Optional injected adapter factory for swap-in testing. */
  wasmFactory?: (bytes: ArrayBuffer) => Promise<EngineAdapter> | EngineAdapter;
  /** Explicit mock adapter override for offline development/testing. */
  fallbackFactory?: () => EngineAdapter;
}

export async function createEngineBridge(options: WasmBridgeOptions = {}): Promise<EngineAdapter> {
  const fallback = options.fallbackFactory ?? (() => new MockJsEngine());
  if (!options.wasmUrl) {
    return fallback();
  }
  if (/^https?:\/\//i.test(options.wasmUrl)) {
    throw new Error("Offline policy violation: wasmUrl must be local, never http(s)");
  }
  try {
    if (options.wasmFactory) {
      return await options.wasmFactory(new ArrayBuffer(0));
    }
    if (typeof fetch === "function") {
      const resp = await fetch(options.wasmUrl);
      if (resp.ok) {
        const bytes = await resp.arrayBuffer();
        const mod = await WebAssembly.instantiate(bytes, {});
        if (typeof (mod.instance.exports as Record<string, unknown>).init === "function") {
          // Placeholder hook for M2's exported ABI once m2-physics ships engine.wasm
          return fallback();
        }
      }
    }
  } catch {
    // Graceful fallback to mock JS engine while M2 builds engine.wasm
  }
  return fallback();
}
