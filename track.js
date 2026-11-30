// 籃框鎖定與球的軌跡（純函式，不碰 DOM，可在 node 測試）
// 所有座標都是來源畫面像素。

const median = (arr) => {
  const s = arr.slice().sort((a, b) => a - b), m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};
const normBox = (b) => ({ x1: Math.min(b.x1, b.x2), y1: Math.min(b.y1, b.y2), x2: Math.max(b.x1, b.x2), y2: Math.max(b.y1, b.y2) });
const valid = (b) => b && [b.x1, b.y1, b.x2, b.y2].every(Number.isFinite) && Math.abs(b.x2 - b.x1) > 0 && Math.abs(b.y2 - b.y1) > 0;

/** 從偵測結果挑出某類別分數最高的一個 */
export function pickBest(dets, cls) {
  let best = null;
  for (const d of dets || []) if (d.cls === cls && (!best || d.score > best.score)) best = d;
  return best;
}

/**
 * 籃框鎖定。腳架固定時籃框不會動，所以連續看到位置一致的籃框後就鎖住，不再每幀更新。
 * 最近 window 次裡有 need 次的中心落在「中位數中心 ± tol × 對角線」內就鎖定在這些樣本的中位數。
 * 鎖定後 push 會被忽略，直到 reset()；set(box) 是手動指定。
 */
export function createHoopLock({ need = 12, window = 20, tol = 0.5 } = {}) {
  let samples = [];
  const lock = {
    locked: null, progress: 0, source: null,
    push(b) {
      if (lock.locked) return;
      samples.push(valid(b) ? normBox(b) : null);
      if (samples.length > window) samples.shift();
      const good = samples.filter(Boolean);
      if (!good.length) { lock.progress = 0; return; }
      const cx = median(good.map((s) => (s.x1 + s.x2) / 2)), cy = median(good.map((s) => (s.y1 + s.y2) / 2));
      const diag = Math.hypot(median(good.map((s) => s.x2 - s.x1)), median(good.map((s) => s.y2 - s.y1)));
      const inl = good.filter((s) => Math.hypot((s.x1 + s.x2) / 2 - cx, (s.y1 + s.y2) / 2 - cy) <= tol * diag);
      if (inl.length >= need) {
        lock.locked = { x1: median(inl.map((s) => s.x1)), y1: median(inl.map((s) => s.y1)), x2: median(inl.map((s) => s.x2)), y2: median(inl.map((s) => s.y2)) };
        lock.progress = 1; lock.source = "auto"; samples = [];
      } else {
        lock.progress = Math.max(lock.progress, inl.length / need);
      }
    },
    set(b) {
      if (!valid(b)) return;
      lock.locked = normBox(b); lock.progress = 1; lock.source = "manual"; samples = [];
    },
    reset() { lock.locked = null; lock.progress = 0; lock.source = null; samples = []; },
  };
  return lock;
}

/**
 * 球的軌跡。保留最近 maxAgeMs 內的點，並擋掉不合理的偵測：
 * - 長寬比超過 maxAspect（球應該接近正方形）
 * - 移動速度超過 maxDiamPerSec 個球徑／秒（外加 slackDiam 個球徑的容許量），代表跳到別的東西上
 * 超過 gapMs 沒有被接受的點時，下一個偵測直接接受，軌跡才不會卡在一開始的誤判上。
 * push 回傳這次偵測有沒有被接受；box 為 null 時只做過期清理。
 */
export function createBallTrack({ maxAgeMs = 1500, maxDiamPerSec = 60, slackDiam = 1.5, maxAspect = 1.4, gapMs = 500 } = {}) {
  const tr = {
    points: [], last: null,
    push(b, t) {
      while (tr.points.length && t - tr.points[0].t > maxAgeMs) tr.points.shift();
      tr.last = tr.points.length ? tr.points[tr.points.length - 1] : null;
      if (!valid(b)) return false;
      const w = Math.abs(b.x2 - b.x1), h = Math.abs(b.y2 - b.y1);
      if (w > h * maxAspect || h > w * maxAspect) return false;
      const p = { x: (b.x1 + b.x2) / 2, y: (b.y1 + b.y2) / 2, w, h, t, score: b.score ?? 0 };
      const last = tr.last;
      if (last && t - last.t < gapMs) {
        const diam = Math.max(last.w, last.h);
        const limit = diam * (maxDiamPerSec * Math.max(0, t - last.t) / 1000 + slackDiam);
        if (Math.hypot(p.x - last.x, p.y - last.y) > limit) return false;
      }
      tr.points.push(p); tr.last = p;
      return true;
    },
    clear() { tr.points = []; tr.last = null; },
  };
  return tr;
}

/** 點是否在籃框附近：左右各一個框寬、上方一個框高、下方半個框高 */
export function inHoopRegion(pt, hoop) {
  if (!hoop || !pt) return false;
  const w = hoop.x2 - hoop.x1, h = hoop.y2 - hoop.y1, cx = (hoop.x1 + hoop.x2) / 2, cy = (hoop.y1 + hoop.y2) / 2;
  return pt.x > cx - w && pt.x < cx + w && pt.y > cy - h && pt.y < cy + 0.5 * h;
}

/**
 * 從偵測結果挑出這一幀的籃球。一般位置要求分數 ≥ hi；
 * 球在籃框旁常被籃網或籃板干擾而分數偏低，所以籃框已定位時，框附近只要求 ≥ lo。
 */
export function pickBall(dets, hoop, { hi = 0.3, lo = 0.15 } = {}) {
  let best = null;
  for (const d of dets || []) {
    if (d.cls !== 0) continue;
    const ok = d.score >= hi || (d.score >= lo && inHoopRegion({ x: (d.x1 + d.x2) / 2, y: (d.y1 + d.y2) / 2 }, hoop));
    if (ok && (!best || d.score > best.score)) best = d;
  }
  return best;
}
