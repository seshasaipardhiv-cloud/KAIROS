// Zero-dependency offline TypeScript bundler using Node's built-in stripTypeScriptTypes.
import fs from "node:fs";
import path from "node:path";
import moduleApi from "node:module";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const srcDir = path.join(__dirname, "src");
const distDir = path.join(__dirname, "dist");
fs.mkdirSync(distDir, { recursive: true });

const order = ["mock_engine.ts", "engine_bridge.ts", "layers.ts", "app.ts"];

function stripModuleSyntax(code) {
  let out = code;
  if (typeof moduleApi.stripTypeScriptTypes === "function") {
    out = moduleApi.stripTypeScriptTypes(out, { mode: "strip" });
  } else {
    throw new Error("Node version does not support stripTypeScriptTypes (requires Node 22.6+)");
  }
  // Handle multi-line named/default imports and side-effect imports
  out = out.replace(/^\s*import\s+(?:type\s+)?[\s\S]*?\s+from\s+["'][^"']+["']\s*;?\s*$/gm, "");
  out = out.replace(/^\s*import\s+["'][^"']+["']\s*;?\s*$/gm, "");
  out = out.replace(/\bexport\s+(?=(?:async\s+)?(?:function|class|const|let|var)\b)/g, "");
  return out;
}

const chunks = ["// Auto-built offline zero-network WITNESS UI bundle\n(() => {\n\"use strict\";\n"];
for (const file of order) {
  const full = path.join(srcDir, file);
  const raw = fs.readFileSync(full, "utf8");
  chunks.push(`\n// --- ${file} ---\n`);
  chunks.push(stripModuleSyntax(raw));
}
chunks.push("\n})();\n");

const outFile = path.join(distDir, "app.js");
fs.writeFileSync(outFile, chunks.join(""), "utf8");
console.log(`Built ${outFile} (${fs.statSync(outFile).size} bytes, zero network/deps)`);
