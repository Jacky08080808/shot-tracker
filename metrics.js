// 投籃姿勢指標計算（純函式，不碰 DOM，可在 node 測試）
// 輸入：MediaPipe Pose 每幀 33 個關節點
//   img[i]   = {x, y, z, visibility}  正規化影像座標 (0~1)
//   world[i] = {x, y, z}              公尺，原點在髖中點；x 右、y 下、z 朝鏡頭為負
export const LM = {
  nose: 0, l_sho: 11, r_sho: 12, l_elb: 13, r_elb: 14, l_wri: 15, r_wri: 16,
  l_pinky: 17, r_pinky: 18, l_index: 19, r_index: 20, l_hip: 23, r_hip: 24,
  l_knee: 25, r_knee: 26, l_ank: 27, r_ank: 28, l_heel: 29, r_heel: 30, l_toe: 31, r_toe: 32,
};
const RAD = 180 / Math.PI;
const sub = (a, b) => ({ x: a.x - b.x, y: a.y - b.y, z: a.z - b.z });
const add = (a, b) => ({ x: a.x + b.x, y: a.y + b.y, z: a.z + b.z });
const mul = (a, k) => ({ x: a.x * k, y: a.y * k, z: a.z * k });
const dot = (a, b) => a.x * b.x + a.y * b.y + a.z * b.z;
const norm = (a) => Math.hypot(a.x, a.y, a.z);
const unit = (a) => { const n = norm(a) || 1e-9; return mul(a, 1 / n); };
const mid = (a, b) => mul(add(a, b), 0.5);
const horiz = (a) => ({ x: a.x, y: 0, z: a.z });          // 投影到地面 (xz 平面)
const up = (a) => -a.y;                                     // 向上為正

/** 三點夾角（b 為頂點），度 */
export function angle3(a, b, c) {
  const v1 = sub(a, b), v2 = sub(c, b);
  const cos = dot(v1, v2) / ((norm(v1) * norm(v2)) || 1e-9);
  return Math.acos(Math.max(-1, Math.min(1, cos))) * RAD;
}
/** 兩向量夾角，度 */
export function angleV(v1, v2) {
  const cos = dot(v1, v2) / ((norm(v1) * norm(v2)) || 1e-9);
  return Math.acos(Math.max(-1, Math.min(1, cos))) * RAD;
}
/** 地面上從 d 轉到 v 的有號角度（以 L 為正方向），度 */
function signedHorizAngle(v, d, L) {
  const a = angleV(horiz(v), horiz(d));
  return dot(horiz(v), L) >= 0 ? a : -a;
}

/** 單一幀的關節角度（世界座標 3D 角） */
export function jointAngles(w, hand = "right") {
  const S = hand === "right" ? "r" : "l", O = hand === "right" ? "l" : "r";
  const g = (k) => w[LM[k]];
  const res = {
    elbow: angle3(g(S + "_sho"), g(S + "_elb"), g(S + "_wri")),
    // 肩角：上臂相對軀幹（肩→髖）的夾角，手臂貼身=0°，高舉過頭=180°
    shoulder: angle3(g(S + "_elb"), g(S + "_sho"), g(S + "_hip")),
    // 腕角：前臂與手（腕→食指）的夾角，180°=手掌與前臂成直線，越小代表手腕下壓(snap)越多
    wrist: angle3(g(S + "_elb"), g(S + "_wri"), g(S + "_index")),
    r_knee: angle3(w[LM.r_hip], w[LM.r_knee], w[LM.r_ank]),
    l_knee: angle3(w[LM.l_hip], w[LM.l_knee], w[LM.l_ank]),
    r_hip: angle3(w[LM.r_sho], w[LM.r_hip], w[LM.r_knee]),
    l_hip: angle3(w[LM.l_sho], w[LM.l_hip], w[LM.l_knee]),
    offElbow: angle3(g(O + "_sho"), g(O + "_elb"), g(O + "_wri")),
  };
  // 軀幹前傾：肩中點→髖中點 與鉛直線夾角
  const torso = sub(mid(w[LM.l_sho], w[LM.r_sho]), mid(w[LM.l_hip], w[LM.r_hip]));
  res.trunkLean = angleV(torso, { x: 0, y: -1, z: 0 });
  return res;
}

/** 投籃方向（籃框方向）：出手時前臂的水平投影；太垂直時改用肩→腕 */
export function shootDir(w, hand = "right") {
  const S = hand === "right" ? "r" : "l";
  let v = horiz(sub(w[LM[S + "_wri"]], w[LM[S + "_elb"]]));
  if (norm(v) < 0.05) v = horiz(sub(w[LM[S + "_wri"]], mid(w[LM.l_sho], w[LM.r_sho])));
  return unit(v);
}
/** 身體左側方向（水平）：右肩→左肩 */
export function leftDir(w) {
  return unit(horiz(sub(w[LM.l_sho], w[LM.r_sho])));
}

/**
 * 腳的方向與站位。d = 投籃方向、L = 身體左側。
 * 回傳角度：0 = 腳尖正對籃框(12 點鐘)，正值 = 朝左(11 點鐘方向 ≈ +30°)，負值 = 朝右
 */
export function footMetrics(w, d, L, scale = 1) {
  const foot = (side) => sub(w[LM[side + "_toe"]], w[LM[side + "_heel"]]);
  const rAng = signedHorizAngle(foot("r"), d, L);
  const lAng = signedHorizAngle(foot("l"), d, L);
  const dAnk = sub(w[LM.r_ank], w[LM.l_ank]);
  const shoulderW = norm(horiz(sub(w[LM.l_sho], w[LM.r_sho]))) * scale;
  const hipW = norm(horiz(sub(w[LM.l_hip], w[LM.r_hip]))) * scale;
  return {
    widthHip: hipW > 0 ? (-dot(dAnk, L) * scale) / hipW : null,   // 幾個髖寬（目標 ≈ 1）
    rFootDeg: rAng, lFootDeg: lAng,
    rClock: degToClock(rAng), lClock: degToClock(lAng),
    staggerCm: dot(dAnk, d) * scale * 100,          // 正值 = 右腳在前
    widthCm: -dot(dAnk, L) * scale * 100,           // 兩腳左右距離
    widthShoulder: shoulderW > 0 ? (-dot(dAnk, L) * scale) / shoulderW : null,
  };
}
export function degToClock(deg) {
  // 12 點鐘 = 0°，每 30° 一個鐘點；朝左為 11、10…，朝右為 1、2…
  let h = 12 - deg / 30;
  h = ((h % 12) + 12) % 12;
  h = Math.round(h * 2) / 2;      // 到半小時
  return h === 0 ? 12 : h;
}

/**
 * 出手手臂與下肢是否在同一直線（正面/背面平面）。
 * 以右腳踝→右腕為基準線，看膝、髖、肩、肘各偏離多少（公分）。
 */
export function alignment(w, d, L, hand = "right", scale = 1) {
  const S = hand === "right" ? "r" : "l";
  const g = (k) => w[LM[S + "_" + k]];
  const ank = g("ank"), wri = g("wri");
  const lat = (p) => dot(sub(p, ank), L) * scale;     // 左右（正 = 偏左）
  const ver = (p) => (up(p) - up(ank)) * scale;       // 高度
  const fwd = (p) => dot(sub(p, ank), d) * scale;     // 前後（正 = 朝籃框）
  const H = ver(wri) || 1e-9, Lw = lat(wri), Fw = fwd(wri);
  const dev = {};
  for (const k of ["knee", "hip", "sho", "elb"]) {
    const p = g(k), t = ver(p) / H;
    dev[k] = (lat(p) - Lw * t) * 100;                 // 偏離 踝→腕 直線的左右距離 (cm)
  }
  const lineLeanLat = Math.atan2(Lw, H) * RAD;         // 直線左右傾斜（正=腕在踝的左側）
  const lineLeanFwd = Math.atan2(Fw, H) * RAD;         // 直線前後傾斜（正=腕在踝前方）
  const maxDev = Math.max(...Object.values(dev).map(Math.abs));
  return { devCm: dev, maxDevCm: maxDev, lineLeanLatDeg: lineLeanLat, lineLeanFwdDeg: lineLeanFwd };
}

/** 出手高度（腕相對腳踝最低點），公尺 */
export function releaseHeight(w, hand = "right", scale = 1) {
  const S = hand === "right" ? "r" : "l";
  const ankY = Math.min(up(w[LM.l_ank]), up(w[LM.r_ank]));
  return (up(w[LM[S + "_wri"]]) - ankY) * scale;
}

/**
 * 時間事件。frames: [{t, img, world}]（已按時間排序），releaseIdx: 出手幀 index
 * 用影像座標的髖中點與腳踝找：最低點、起跳、最高點
 */
export function timing(frames, releaseIdx, fps, hand = "right") {
  const hipY = frames.map((f) => (f.img[LM.l_hip].y + f.img[LM.r_hip].y) / 2);
  const ankY = frames.map((f) => (f.img[LM.l_ank].y + f.img[LM.r_ank].y) / 2);
  const bodyH = frames.map((f) => ankY[frames.indexOf(f)] - f.img[LM.nose].y);
  // 最低點：從出手幀往回找「髖開始上升」之前的那個局部最低點（避免抓到更早的運球蹲低）
  let lowest = releaseIdx;
  const eps = 0.004 * (bodyH[releaseIdx] || 1);
  // 先跳過出手前髖還在上升的區段，再跳過平台/雜訊
  while (lowest > 0 && hipY[lowest - 1] >= hipY[lowest] - eps && releaseIdx - lowest < Math.round(fps * 1.5)) lowest--;
  // 在附近 ±3 幀取真正最大值
  let best = lowest;
  for (let i = Math.max(0, lowest - 3); i <= Math.min(releaseIdx, lowest + 3); i++) if (hipY[i] > hipY[best]) best = i;
  lowest = best;
  // 起跳：最低點之後腳踝開始上升超過身高 2%
  const base = ankY[lowest];
  let takeoff = null;
  for (let i = lowest; i <= Math.min(frames.length - 1, releaseIdx + Math.round(fps * 0.3)); i++) {
    if (base - ankY[i] > 0.02 * bodyH[lowest]) { takeoff = i; break; }
  }
  let peak = releaseIdx;
  for (let i = Math.max(0, releaseIdx - 5); i < Math.min(frames.length, releaseIdx + Math.round(fps * 0.6)); i++) if (ankY[i] < ankY[peak]) peak = i;
  const jumpNorm = (ankY[lowest] - ankY[peak]) / (bodyH[lowest] || 1);   // 以身高(鼻~踝)為單位
  return {
    lowestIdx: lowest, takeoffIdx: takeoff, peakIdx: peak,
    lowestToReleaseS: (releaseIdx - lowest) / fps,
    takeoffToReleaseS: takeoff != null ? (releaseIdx - takeoff) / fps : null,
    jumpNorm,
  };
}

/** 自動找出手幀：手肘從彎曲快速伸直後第一次 ≥ thr 的幀 */
export function autoRelease(frames, hand = "right", thr = 150) {
  const el = frames.map((f) => jointAngles(f.world, hand).elbow);
  let minI = 0;
  for (let i = 0; i < el.length; i++) if (el[i] < el[minI]) minI = i;
  for (let i = minI; i < el.length; i++) if (el[i] >= thr) return i;
  return el.indexOf(Math.max(...el));
}

/** 力量傳遞方向：起跳段髖中點位移 vs 出手前腕位移，兩者方向夾角（度，0 = 同方向） */
export function forceTransfer(frames, lowestIdx, releaseIdx, hand = "right") {
  const S = hand === "right" ? "r" : "l";
  const hipAt = (i) => mid(frames[i].world[LM.l_hip], frames[i].world[LM.r_hip]);
  // world 原點在髖中點，髖位移要用影像座標；用正規化影像座標的 (x, y) 當作正面平面
  const hipImg = (i) => ({ x: (frames[i].img[LM.l_hip].x + frames[i].img[LM.r_hip].x) / 2, y: (frames[i].img[LM.l_hip].y + frames[i].img[LM.r_hip].y) / 2, z: 0 });
  const wriImg = (i) => ({ x: frames[i].img[LM[S + "_wri"]].x, y: frames[i].img[LM[S + "_wri"]].y, z: 0 });
  const a = Math.min(releaseIdx, lowestIdx + Math.max(2, Math.round((releaseIdx - lowestIdx) * 0.7)));
  const hipV = sub(hipImg(a), hipImg(lowestIdx));
  const b = Math.max(0, releaseIdx - 3);
  const wriV = sub(wriImg(releaseIdx), wriImg(b));
  if (norm(hipV) < 1e-4 || norm(wriV) < 1e-4) return { angleDeg: null };
  return {
    angleDeg: angleV(hipV, wriV),
    hipDirDeg: Math.atan2(-hipV.x, -hipV.y) * RAD,   // 相對鉛直向上，正 = 偏左(畫面)
    wristDirDeg: Math.atan2(-wriV.x, -wriV.y) * RAD,
  };
}

/** 物理推算：飛行時間 T、水平距離 D、高度差 dh → 出手角/速度/入框角 */
export function physics(T, D, releaseH, rimH = 3.05, g = 9.81) {
  const dh = rimH - releaseH;
  const vx = D / T, vy = (dh + 0.5 * g * T * T) / T;
  return {
    angleDeg: Math.atan2(vy, vx) * RAD,
    speed: Math.hypot(vx, vy),
    apexAboveRelease: (vy * vy) / (2 * g),
    entryDeg: Math.atan2(g * T - vy, vx) * RAD,
  };
}

/** 影片平滑：對每個關節做 3 點中值+均值，降低抖動（回傳新陣列） */
export function smooth(frames) {
  const out = frames.map((f) => ({ ...f, img: f.img.map((p) => ({ ...p })), world: f.world.map((p) => ({ ...p })) }));
  for (let i = 1; i < frames.length - 1; i++) {
    for (let k = 0; k < 33; k++) {
      for (const key of ["img", "world"]) {
        for (const c of ["x", "y", "z"]) {
          const a = frames[i - 1][key][k][c], b = frames[i][key][k][c], d = frames[i + 1][key][k][c];
          const med = [a, b, d].sort((p, q) => p - q)[1];
          out[i][key][k][c] = 0.5 * b + 0.5 * med;
        }
      }
    }
  }
  return out;
}

/** 2D 影像平面角度（除錯/比對用） */
export function jointAngles2D(img, hand = "right") {
  const S = hand === "right" ? "r" : "l";
  const p = (k) => ({ x: img[LM[k]].x, y: img[LM[k]].y, z: 0 });
  return {
    elbow: angle3(p(S + "_sho"), p(S + "_elb"), p(S + "_wri")),
    wrist: angle3(p(S + "_elb"), p(S + "_wri"), p(S + "_index")),
    r_knee: angle3(p("r_hip"), p("r_knee"), p("r_ank")),
    l_knee: angle3(p("l_hip"), p("l_knee"), p("l_ank")),
  };
}

/**
 * 用影像座標估腳尖方向（適合正前/正後/斜 45° 機位，世界座標的腳深度太不準）。
 * 原理：腳長已知(≈0.15×身高)，影像上腳的垂直分量被透視壓縮，用腳長反推壓縮比。
 * phiDeg：鏡頭「遠離方向」相對籃框方向的方位角，朝投籃者左側為正
 *   正後方 0、正前方 180、左側 -90、右側 +90、左後 45° -45、右後 45° +45
 * 回傳角度：0 = 腳尖朝籃框，正 = 朝左（11 點 ≈ +30°）
 */
export function footMetricsImage(img, W, H, phiDeg, heightM = 1.85) {
  const P = (i) => ({ x: img[i].x * W, y: img[i].y * H });
  const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
  const shankPx = (dist(P(LM.l_ank), P(LM.l_knee)) + dist(P(LM.r_ank), P(LM.r_knee))) / 2;
  const cmPerPx = (heightM * 100 * 0.25) / (shankPx || 1);        // 小腿 ≈ 25% 身高
  const footPx = (heightM * 100 * 0.15) / cmPerPx;                 // 腳長 ≈ 15% 身高
  const ks = [], ok = {};
  const yaw = (heel, toe, side) => {
    const dx = toe.x - heel.x, dy = heel.y - toe.y;                // dy 正 = 腳尖離鏡頭較遠
    const visOk = (img[LM[side + "_heel"]].visibility ?? 1) > 0.5 && (img[LM[side + "_toe"]].visibility ?? 1) > 0.5;
    ok[side] = visOk && Math.hypot(dx, dy) > 0.25 * footPx;        // 腳在畫面上太短 = 幾乎正對鏡頭或被遮，判不準
    let dyTrue;
    if (Math.abs(dx) >= footPx * 0.95) dyTrue = Math.sign(dy || 1) * footPx * 0.31;
    else dyTrue = Math.sign(dy || 1) * Math.sqrt(footPx * footPx - dx * dx);
    if (Math.abs(dyTrue) > 1) ks.push(Math.min(1, Math.abs(dy / dyTrue)));
    const camLeftDeg = -Math.atan2(dx, dyTrue) * RAD;              // 相對鏡頭遠離方向，鏡頭左側為正
    let a = camLeftDeg + phiDeg;
    a = ((a + 180) % 360 + 360) % 360 - 180;
    return a;
  };
  const rDeg = yaw(P(LM.r_heel), P(LM.r_toe), "r");
  const lDeg = yaw(P(LM.l_heel), P(LM.l_toe), "l");
  const k = ks.length ? ks.reduce((a, b) => a + b) / ks.length : 0.35;
  // 站位：兩腳踝在鏡頭座標的左右(dx)與深度(dy/k)，再旋轉到籃框座標
  const ra = P(LM.r_ank), la = P(LM.l_ank);
  const camLat = -(ra.x - la.x) * cmPerPx;                         // 右腳相對左腳，鏡頭左側為正
  const camFwd = ((la.y - ra.y) / k) * cmPerPx;                    // 右腳相對左腳，遠離鏡頭為正
  const phi = phiDeg / RAD;
  const fwd = camFwd * Math.cos(phi) - camLat * Math.sin(phi);     // 沿籃框方向（正 = 右腳在前）
  const lat = camFwd * Math.sin(phi) + camLat * Math.cos(phi);     // 朝投籃者左側
  const hipWcm = dist(P(LM.l_hip), P(LM.r_hip)) * cmPerPx;
  return { rFootDeg: rDeg, lFootDeg: lDeg, rClock: degToClock(rDeg), lClock: degToClock(lDeg),
    staggerCm: fwd, widthCm: -lat, widthHip: hipWcm > 0 ? Math.abs(lat) / hipWcm : null, foreshorten: k,
    rReliable: !!ok.r, lReliable: !!ok.l };
}
