import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import vm from "node:vm";

// Exercise the bundled UI with a small DOM and Canvas adapter. This does not
// replace visual testing in a browser.
async function workspace() {
  const nodes = new Map();
  const views = [];
  const links = [];
  const downloads = [];
  let timer;
  class Element {
    constructor(id = "") {
      this.id = id;
      this.dataset = {};
      this.attributes = {};
      this.listeners = {};
      this.children = [];
      this.value = "";
      this.style = {};
      const classes = new Set();
      this.classList = {
        contains: (c) => classes.has(c),
        remove: (c) => classes.delete(c),
        toggle: (c, force) => {
          const next = force ?? !classes.has(c);
          if (next) classes.add(c); else classes.delete(c);
          return next;
        },
      };
    }
    set innerHTML(value) {
      this.html = value;
      if (this.id === "app") {
        for (const match of value.matchAll(/id="([^"]+)"/g)) {
          nodes.set(match[1], new Element(match[1]));
        }
        for (const match of value.matchAll(/data-view="([^"]+)"/g)) {
          const item = new Element();
          item.dataset.view = match[1];
          views.push(item);
        }
        for (const match of value.matchAll(/class="nav-link" href="([^"]+)"/g)) {
          const item = new Element();
          item.setAttribute("href", match[1]);
          links.push(item);
        }
      }
    }
    addEventListener(type, fn) { (this.listeners[type] ??= []).push(fn); }
    fire(type, event = {}) {
      for (const fn of this.listeners[type] ?? []) fn({ target: this, preventDefault() {}, ...event });
    }
    click() { this.fire("click"); }
    setAttribute(k, v) { this.attributes[k] = v; }
    getAttribute(k) { return this.attributes[k] ?? null; }
    removeAttribute(k) { delete this.attributes[k]; }
    appendChild(child) { this.children.push(child); }
    remove() {}
    add(option) { this.children.push(option); }
    querySelector() { return this.input ??= new Element(); }
    getBoundingClientRect() { return { left: 0, top: 0, width: 480, height: 360 }; }
    getContext() {
      return new Proxy({}, { get: (obj, key) => obj[key] ?? (() => {}), set: (obj, key, value) => { obj[key] = value; return true; } });
    }
    toDataURL() { return "data:image/png;base64,"; }
  }
  nodes.set("app", new Element("app"));
  const shell = new Element();
  const details = new Element();
  const document = {
    readyState: "complete",
    getElementById: (id) => nodes.get(id),
    querySelector: (selector) => selector === ".shell" ? shell : details,
    querySelectorAll: (selector) => selector === ".nav-link" ? links : views,
    createElement: () => new Element(),
    body: new Element(),
  };
  const grid = [[0, 1], [2, 3]];
  const matrix = [[1, 1], [1, 1]];
  const trace = {
    scenario_id: "test", seed: 1, grid: { rows: 2, cols: 2, cell_m: 45, dt_min: 5 },
    baseline_name: "B0", optimised_name: "O-full",
    baseline_state_t: [grid, grid], optimised_state_t: [grid, grid],
    baseline_units: [[], []], optimised_units: [[], []],
    elevation: matrix, fuel_load: matrix, m_dead: matrix, trust: matrix, burn_prob: matrix,
    wind_speed_ms: [5, 5], wind_to_deg: [90, 90],
    baseline_metrics: { J: 2, run_hash: "base" }, optimised_metrics: { J: 1, run_hash: "opt" },
  };
  const window = {
    __WITNESS_REPLAY__: { provenance: "simulated", scenarios: ["test"], strategies: ["B0", "O-full"], experiments: {}, sample_trace: trace },
    location: { hash: "" }, matchMedia: () => ({ matches: false, addEventListener() {} }),
    addEventListener() {}, setInterval: (fn) => { timer = fn; return 1; }, clearInterval: () => { timer = undefined; },
  };
  const url = { createObjectURL: (blob) => { downloads.push(blob); return "blob:test"; }, revokeObjectURL() {} };
  const bundle = fs.readFileSync(new URL("../dist/app.js", import.meta.url), "utf8");
  vm.runInNewContext(bundle, {
    window, document, URL: url, Blob,
    Option: class { constructor(text) { this.text = text; } },
  });
  await new Promise((resolve) => setImmediate(resolve));
  return { nodes, views, links, shell, downloads, tick: () => timer?.() };
}

test("workspace controls retain replay and local edit behavior", async () => {
  const { nodes, views, links, shell, downloads, tick } = await workspace();
  const node = (id) => nodes.get(id);
  assert.match(node("m-opt").textContent, /Burning: 1/);
  node("zoom-in").click();
  assert.equal(node("zoom-level").textContent, "150%");
  node("zoom-fit").click();
  assert.equal(node("zoom-level").textContent, "100%");
  views[2].click();
  assert.equal(node("canvas-grid").classList.contains("compare"), true);
  assert.equal(views[2].getAttribute("aria-pressed"), "true");
  views[1].click();
  assert.equal(node("view-opt").hidden, true);
  node("menu-toggle").click();
  assert.equal(shell.classList.contains("compact"), true);
  links[3].click();
  assert.equal(links[3].getAttribute("aria-current"), "location");
  node("btn-play").click();
  tick();
  assert.match(node("lbl-tick").textContent, /t = 5/);
  node("btn-step").click();
  assert.equal(node("btn-play").textContent, "Play");
  node("btn-reset").click();
  assert.match(node("lbl-tick").textContent, /t = 0/);
  node("ignition-row").value = "0";
  node("ignition-col").value = "0";
  node("ignition-form").fire("submit");
  assert.match(node("m-opt").textContent, /Burning: 2/);
  node("btn-exp-json").click();
  assert.deepEqual(JSON.parse(await downloads[0].text()).extra_ignitions, [[0, 0]]);
  node("btn-reset-edits").click();
  assert.match(node("m-opt").textContent, /Burning: 1/);
  const layer = node("layers-box").children.find((child) => child.html?.includes('data-layer="units"'));
  layer.input.checked = false;
  layer.input.fire("change");
  assert.equal(node("legend-units").hidden, true);
});
