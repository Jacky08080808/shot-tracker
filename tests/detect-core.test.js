import test from "node:test";
import assert from "node:assert/strict";
import { letterbox, decodeYolo, iou, nms, mapToSource, CLASS_NAMES } from "../detect-core.js";

test("class names are ball then hoop", () => {
  assert.deepEqual(CLASS_NAMES, ["ball", "hoop"]);
});

test("letterbox: landscape source pads top and bottom", () => {
  assert.deepEqual(letterbox(1280, 720, 640), { scale: 0.5, newW: 640, newH: 360, padX: 0, padY: 140 });
});

test("letterbox: portrait source pads left and right", () => {
  assert.deepEqual(letterbox(720, 1280, 640), { scale: 0.5, newW: 360, newH: 640, padX: 140, padY: 0 });
});

test("letterbox: odd remainder is floored so padding stays whole pixels", () => {
  const lb = letterbox(960, 541, 640);
  assert.equal(lb.newW, 640);
  assert.equal(lb.newH, 361);
  assert.equal(lb.padY, 139);
});

// Build a [1, 6, N] tensor from per-anchor rows [cx, cy, w, h, sBall, sHoop].
function tensor(rows) {
  const n = rows.length, data = new Float32Array(6 * n);
  rows.forEach((r, i) => r.forEach((v, k) => { data[k * n + i] = v; }));
  return { data, dims: [1, 6, n] };
}

test("decodeYolo keeps anchors above the threshold with arg-max class and corner coords", () => {
  const { data, dims } = tensor([
    [100, 200, 20, 40, 0.9, 0.1],   // ball
    [300, 300, 60, 50, 0.05, 0.6],  // hoop
    [50, 50, 10, 10, 0.2, 0.1],     // below threshold
  ]);
  const out = decodeYolo(data, dims, { numClasses: 2, confThr: 0.25 });
  assert.equal(out.length, 2);
  const ball = out.find((b) => b.cls === 0), hoop = out.find((b) => b.cls === 1);
  assert.deepEqual([ball.x1, ball.y1, ball.x2, ball.y2], [90, 180, 110, 220]);
  assert.ok(Math.abs(ball.score - 0.9) < 1e-6);
  assert.deepEqual([hoop.x1, hoop.y1, hoop.x2, hoop.y2], [270, 275, 330, 325]);
  assert.ok(Math.abs(hoop.score - 0.6) < 1e-6);
});

test("decodeYolo rejects a tensor whose shape does not match numClasses", () => {
  assert.throws(() => decodeYolo(new Float32Array(10), [1, 5, 2], { numClasses: 2, confThr: 0.25 }), /shape/);
});

test("decodeYolo skips non-finite rows instead of emitting NaN boxes", () => {
  const { data, dims } = tensor([[NaN, 10, 10, 10, 0.9, 0.1], [20, 20, 10, 10, 0.8, 0.1]]);
  const out = decodeYolo(data, dims, { numClasses: 2, confThr: 0.25 });
  assert.equal(out.length, 1);
  assert.equal(out[0].x1, 15);
});

test("iou: identical is 1, disjoint is 0, half overlap is 1/3", () => {
  const a = { x1: 0, y1: 0, x2: 10, y2: 10 };
  assert.equal(iou(a, a), 1);
  assert.equal(iou(a, { x1: 20, y1: 20, x2: 30, y2: 30 }), 0);
  assert.ok(Math.abs(iou(a, { x1: 5, y1: 0, x2: 15, y2: 10 }) - 1 / 3) < 1e-9);
});

test("nms keeps the higher score among overlapping boxes of one class", () => {
  const boxes = [
    { x1: 0, y1: 0, x2: 10, y2: 10, score: 0.6, cls: 0 },
    { x1: 1, y1: 1, x2: 11, y2: 11, score: 0.9, cls: 0 },
    { x1: 100, y1: 100, x2: 110, y2: 110, score: 0.5, cls: 0 },
  ];
  const out = nms(boxes, 0.5);
  assert.deepEqual(out.map((b) => b.score), [0.9, 0.5]);
});

test("nms never suppresses across classes", () => {
  const boxes = [
    { x1: 0, y1: 0, x2: 10, y2: 10, score: 0.6, cls: 0 },
    { x1: 0, y1: 0, x2: 10, y2: 10, score: 0.9, cls: 1 },
  ];
  assert.equal(nms(boxes, 0.5).length, 2);
});

for (const [name, W, H] of [["landscape", 1280, 720], ["portrait", 720, 1280]]) {
  test(`mapToSource round-trips a ${name} box through the letterbox`, () => {
    const lb = letterbox(W, H, 640);
    const src = { x1: 200, y1: 100, x2: 260, y2: 170 };
    const model = { x1: src.x1 * lb.scale + lb.padX, y1: src.y1 * lb.scale + lb.padY, x2: src.x2 * lb.scale + lb.padX, y2: src.y2 * lb.scale + lb.padY, score: 0.7, cls: 1 };
    const back = mapToSource(model, lb);
    for (const k of ["x1", "y1", "x2", "y2"]) assert.ok(Math.abs(back[k] - src[k]) < 1e-9, k);
    assert.equal(back.score, 0.7);
    assert.equal(back.cls, 1);
  });
}

test("mapToSource adds the crop offset", () => {
  const lb = letterbox(400, 400, 640);
  const back = mapToSource({ x1: 160, y1: 160, x2: 320, y2: 320, score: 1, cls: 0 }, lb, { x: 300, y: 50 });
  assert.deepEqual([back.x1, back.y1, back.x2, back.y2], [400, 150, 500, 250]);
});

import { outputLooksSane } from "../detect-core.js";

test("outputLooksSane accepts a normal tensor", () => {
  const { data, dims } = tensor([[100, 200, 20, 40, 0.9, 0.1], [300, 300, 60, 50, 0.0, 1.0]]);
  assert.equal(outputLooksSane(data, dims, 2), true);
});

test("outputLooksSane rejects NaN, infinities, out-of-range scores and wrong shapes", () => {
  let t = tensor([[100, 200, 20, 40, NaN, 0.1]]);
  assert.equal(outputLooksSane(t.data, t.dims, 2), false);
  t = tensor([[Infinity, 200, 20, 40, 0.5, 0.1]]);
  assert.equal(outputLooksSane(t.data, t.dims, 2), false);
  t = tensor([[100, 200, 20, 40, 1.7, 0.1]]);
  assert.equal(outputLooksSane(t.data, t.dims, 2), false);
  t = tensor([[100, 200, 20, 40, -0.4, 0.1]]);
  assert.equal(outputLooksSane(t.data, t.dims, 2), false);
  assert.equal(outputLooksSane(new Float32Array(10), [1, 5, 2], 2), false);
  assert.equal(outputLooksSane(new Float32Array(0), [1, 6, 0], 2), false);
});
