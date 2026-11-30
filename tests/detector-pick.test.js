import test from "node:test";
import assert from "node:assert/strict";
import { pickBackends } from "../detector.js";

test("WebGPU available: try it first, then fall back to WASM", () => {
  assert.deepEqual(pickBackends({ hasWebGPU: true }), ["webgpu", "wasm"]);
});

test("no WebGPU: WASM only", () => {
  assert.deepEqual(pickBackends({ hasWebGPU: false }), ["wasm"]);
});

test("forcing WASM skips WebGPU even when it is available", () => {
  assert.deepEqual(pickBackends({ hasWebGPU: true, forced: "wasm" }), ["wasm"]);
});

test("forcing WebGPU on a device without it still ends on WASM", () => {
  assert.deepEqual(pickBackends({ hasWebGPU: false, forced: "webgpu" }), ["wasm"]);
});

test("an unknown forced value is ignored", () => {
  assert.deepEqual(pickBackends({ hasWebGPU: true, forced: "cuda" }), ["webgpu", "wasm"]);
});

test("called with nothing it assumes no WebGPU", () => {
  assert.deepEqual(pickBackends(), ["wasm"]);
});
