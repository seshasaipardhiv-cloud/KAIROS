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
  if (/^(?:https?:|wss?:|ftp:|data:|file:|\/\/)/i.test(options.wasmUrl)) {
    throw new Error("Offline policy violation: wasmUrl must be local relative path, never remote/scheme URL");
  }
  try {
    if (options.wasmFactory) {
      let bytes = new ArrayBuffer(0);
      if (typeof fetch === "function") {
        try {
          const resp = await fetch(options.wasmUrl);
          if (resp.ok) {
            bytes = await resp.arrayBuffer();
          }
        } catch {
          // Allow stub wasmFactory injection in Node/offline unit tests without an HTTP server
        }
      }
      return await options.wasmFactory(bytes);
    }
    if (typeof fetch === "function") {
      const resp = await fetch(options.wasmUrl);
      if (resp.ok) {
        const bytes = await resp.arrayBuffer();
        const mod = await WebAssembly.instantiate(bytes, {});
        const exports = mod.instance.exports as Record<string, unknown>;
        if (typeof exports.init === "function" && typeof exports.step === "function") {
          console.warn(
            "engine.wasm exports init/step, but ABI marshalling adapter is not wired yet; falling back to mock JS engine"
          );
          return fallback();
        }
      }
    }
  } catch (err) {
    // Graceful fallback to mock JS engine while M2 builds engine.wasm
    console.warn("WASM bridge fell back to mock JS engine:", err);
  }
  return fallback();
}
