import test from "node:test";
import assert from "node:assert/strict";
import { createHoopLock, createBallTrack, pickBest } from "../track.js";

const box = (x1, y1, x2, y2, extra = {}) => ({ x1, y1, x2, y2, ...extra });
const near = (a, b, tol) => ["x1", "y1", "x2", "y2"].every((k) => Math.abs(a[k] - b[k]) <= tol);
// Deterministic jitter in [-1, 1]
const jit = (i) => Math.sin(i * 12.9898) * 0.999;

test("hoop lock: consistent detections lock to their median and progress rises to 1", () => {
  const lock = createHoopLock();
  let prev = 0;
  for (let i = 0; i < 12; i++) {
    lock.push(box(100 + jit(i), 50 + jit(i + 7), 140 + jit(i + 3), 80 + jit(i + 5)));
    assert.ok(lock.progress >= prev, `progress went down at ${i}`);
    prev = lock.progress;
  }
  assert.ok(lock.locked, "should be locked after 12 good samples");
  assert.ok(near(lock.locked, box(100, 50, 140, 80), 2));
  assert.equal(lock.progress, 1);
  assert.equal(lock.source, "auto");
});

test("hoop lock: not locked before enough samples", () => {
  const lock = createHoopLock();
  for (let i = 0; i < 11; i++) lock.push(box(100, 50, 140, 80));
  assert.equal(lock.locked, null);
  assert.ok(lock.progress > 0 && lock.progress < 1);
});

test("hoop lock: no detections at all stays unlocked with zero progress", () => {
  const lock = createHoopLock();
  for (let i = 0; i < 20; i++) lock.push(null);
  assert.equal(lock.locked, null);
  assert.equal(lock.progress, 0);
});

test("hoop lock: manual placement works with zero detections, reset clears it", () => {
  const lock = createHoopLock();
  lock.set(box(10, 20, 60, 55));
  assert.deepEqual(lock.locked, box(10, 20, 60, 55));
  assert.equal(lock.source, "manual");
  assert.equal(lock.progress, 1);
  lock.reset();
  assert.equal(lock.locked, null);
  assert.equal(lock.progress, 0);
  assert.equal(lock.source, null);
});

test("hoop lock: manual placement normalises a box dragged from bottom-right to top-left", () => {
  const lock = createHoopLock();
  lock.set(box(60, 55, 10, 20));
  assert.deepEqual(lock.locked, box(10, 20, 60, 55));
});

test("hoop lock: one outlier does not move the locked box", () => {
  const lock = createHoopLock();
  for (let i = 0; i < 6; i++) lock.push(box(100, 50, 140, 80));
  lock.push(box(600, 400, 640, 430));
  for (let i = 0; i < 6; i++) lock.push(box(100, 50, 140, 80));
  assert.ok(lock.locked);
  assert.ok(near(lock.locked, box(100, 50, 140, 80), 2));
});

test("hoop lock: alternating between two far-apart hoops never locks", () => {
  const lock = createHoopLock();
  for (let i = 0; i < 60; i++) lock.push(i % 2 ? box(100, 50, 140, 80) : box(700, 60, 740, 90));
  assert.equal(lock.locked, null);
});

test("hoop lock: detections are ignored once locked until reset", () => {
  const lock = createHoopLock();
  for (let i = 0; i < 12; i++) lock.push(box(100, 50, 140, 80));
  for (let i = 0; i < 30; i++) lock.push(box(500, 300, 540, 330));
  assert.ok(near(lock.locked, box(100, 50, 140, 80), 2));
  lock.reset();
  for (let i = 0; i < 12; i++) lock.push(box(500, 300, 540, 330));
  assert.ok(near(lock.locked, box(500, 300, 540, 330), 2));
});

test("hoop lock: a degenerate box is ignored", () => {
  const lock = createHoopLock();
  for (let i = 0; i < 20; i++) lock.push(box(100, 50, 100, 80));
  assert.equal(lock.locked, null);
  lock.set(box(5, 5, 5, 5));
  assert.equal(lock.locked, null);
});

const ball = (cx, cy, w = 20, h = 20, score = 0.8) => ({ x1: cx - w / 2, y1: cy - h / 2, x2: cx + w / 2, y2: cy + h / 2, score });

test("ball track: accepts a plausible sequence and exposes the last point", () => {
  const tr = createBallTrack();
  assert.equal(tr.push(ball(100, 100), 0), true);
  assert.equal(tr.push(ball(110, 95), 33), true);
  assert.equal(tr.points.length, 2);
  assert.deepEqual({ x: tr.last.x, y: tr.last.y, w: tr.last.w, h: tr.last.h, t: tr.last.t }, { x: 110, y: 95, w: 20, h: 20, t: 33 });
  assert.equal(tr.last.score, 0.8);
});

test("ball track: a box that is far from square is rejected", () => {
  const tr = createBallTrack();
  assert.equal(tr.push(ball(100, 100, 10, 30), 0), false);
  assert.equal(tr.points.length, 0);
});

test("ball track: a 5-diameter jump one frame later is rejected and does not hijack the track", () => {
  const tr = createBallTrack();
  tr.push(ball(100, 100), 0);
  assert.equal(tr.push(ball(200, 100), 33), false);
  assert.equal(tr.last.x, 100);
  assert.equal(tr.push(ball(108, 98), 66), true);
});

test("ball track: the same jump after a long gap is accepted", () => {
  const tr = createBallTrack();
  tr.push(ball(100, 100), 0);
  assert.equal(tr.push(ball(200, 100), 400), true);
});

test("ball track: after 500 ms without an accepted point any detection restarts the track", () => {
  const tr = createBallTrack();
  tr.push(ball(100, 100), 0);
  assert.equal(tr.push(ball(900, 500), 33), false);
  assert.equal(tr.push(ball(905, 498), 560), true);
});

test("ball track: points older than maxAgeMs are dropped, null pushes still age the track", () => {
  const tr = createBallTrack();
  tr.push(ball(100, 100), 0);
  tr.push(ball(104, 100), 100);
  assert.equal(tr.push(null, 1550), false);
  assert.equal(tr.points.length, 1);
  tr.push(null, 1700);
  assert.equal(tr.points.length, 0);
  assert.equal(tr.last, null);
});

test("ball track: clear empties it", () => {
  const tr = createBallTrack();
  tr.push(ball(100, 100), 0);
  tr.clear();
  assert.equal(tr.points.length, 0);
  assert.equal(tr.last, null);
});

test("pickBest returns the highest-scoring detection of a class, or null", () => {
  const dets = [{ cls: 0, score: 0.3 }, { cls: 1, score: 0.9 }, { cls: 0, score: 0.7 }];
  assert.equal(pickBest(dets, 0).score, 0.7);
  assert.equal(pickBest(dets, 1).score, 0.9);
  assert.equal(pickBest([], 0), null);
  assert.equal(pickBest(null, 0), null);
});

import { inHoopRegion, pickBall } from "../track.js";

const HOOP = { x1: 100, y1: 100, x2: 140, y2: 140 };   // 中心 (120,120)，寬高 40

test("inHoopRegion: one hoop-width either side, one height above, half a height below", () => {
  assert.equal(inHoopRegion({ x: 120, y: 120 }, HOOP), true);
  assert.equal(inHoopRegion({ x: 85, y: 85 }, HOOP), true);
  assert.equal(inHoopRegion({ x: 75, y: 120 }, HOOP), false);   // 太左
  assert.equal(inHoopRegion({ x: 120, y: 75 }, HOOP), false);   // 太高
  assert.equal(inHoopRegion({ x: 120, y: 145 }, HOOP), false);  // 太低
  assert.equal(inHoopRegion({ x: 120, y: 120 }, null), false);
});

const bd = (cx, cy, score) => ({ cls: 0, score, x1: cx - 10, y1: cy - 10, x2: cx + 10, y2: cy + 10 });

test("pickBall: needs 0.3 in open court but only 0.15 next to the locked hoop", () => {
  assert.equal(pickBall([bd(500, 400, 0.2)], HOOP), null);
  assert.equal(pickBall([bd(500, 400, 0.35)], HOOP).score, 0.35);
  assert.equal(pickBall([bd(120, 110, 0.2)], HOOP).score, 0.2);
  assert.equal(pickBall([bd(120, 110, 0.2)], null), null);
  assert.equal(pickBall([bd(120, 110, 0.1)], HOOP), null);
});

test("pickBall: highest score wins and hoops are never returned", () => {
  const dets = [bd(500, 400, 0.5), bd(300, 200, 0.8), { cls: 1, score: 0.99, x1: 100, y1: 100, x2: 140, y2: 140 }];
  assert.equal(pickBall(dets, HOOP).score, 0.8);
  assert.equal(pickBall([], HOOP), null);
  assert.equal(pickBall(null, HOOP), null);
});
