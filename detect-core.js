// YOLO 偵測的座標換算與後處理（純函式，不碰 DOM，可在 node 測試）
// 模型類別：0 = 籃球 (ball)、1 = 籃框 (hoop)
export const CLASS_NAMES = ["ball", "hoop"];

/**
 * 把 srcW×srcH 的畫面等比例縮進 size×size 的正方形，四周補邊。
 * 回傳縮放比例與補邊量，之後用 mapToSource 換回原始座標。
 */
export function letterbox(srcW, srcH, size) {
  const scale = Math.min(size / srcW, size / srcH);
  const newW = Math.round(srcW * scale), newH = Math.round(srcH * scale);
  return { scale, newW, newH, padX: Math.floor((size - newW) / 2), padY: Math.floor((size - newH) / 2) };
}

/**
 * 解碼 YOLOv8 的原始輸出。data 形狀為 [1, 4 + numClasses, N]（先屬性、後錨點）：
 * 前四列是 cx, cy, w, h（模型輸入像素），之後每列是一個類別的分數。
 * 回傳超過門檻的框 {x1, y1, x2, y2, score, cls}，座標仍是模型輸入像素。
 */
export function decodeYolo(data, dims, { numClasses = CLASS_NAMES.length, confThr = 0.25 } = {}) {
  const rows = dims[dims.length - 2], n = dims[dims.length - 1];
  if (rows !== 4 + numClasses || data.length < rows * n) {
    throw new Error(`unexpected output shape [${dims}] for ${numClasses} classes`);
  }
  const out = [];
  for (let i = 0; i < n; i++) {
    let best = 0, cls = -1;
    for (let c = 0; c < numClasses; c++) {
      const s = data[(4 + c) * n + i];
      if (s > best) { best = s; cls = c; }
    }
    if (cls < 0 || best < confThr) continue;
    const cx = data[i], cy = data[n + i], w = data[2 * n + i], h = data[3 * n + i];
    if (!Number.isFinite(cx + cy + w + h)) continue;
    out.push({ x1: cx - w / 2, y1: cy - h / 2, x2: cx + w / 2, y2: cy + h / 2, score: best, cls });
  }
  return out;
}

/** 兩個框的交集除以聯集 */
export function iou(a, b) {
  const iw = Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1);
  const ih = Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1);
  if (iw <= 0 || ih <= 0) return 0;
  const inter = iw * ih;
  const union = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
  return union > 0 ? inter / union : 0;
}

/** 非極大值抑制：同類別重疊超過 iouThr 的框只留分數最高的；回傳依分數由高到低排序 */
export function nms(boxes, iouThr = 0.5) {
  const sorted = boxes.slice().sort((p, q) => q.score - p.score);
  const keep = [];
  for (const b of sorted) {
    if (!keep.some((k) => k.cls === b.cls && iou(k, b) > iouThr)) keep.push(b);
  }
  return keep;
}

/** 把模型輸入像素的框換回來源畫面像素；crop 是送進模型前裁切區域的左上角 */
export function mapToSource(box, lb, crop = { x: 0, y: 0 }) {
  return {
    ...box,
    x1: (box.x1 - lb.padX) / lb.scale + crop.x,
    y1: (box.y1 - lb.padY) / lb.scale + crop.y,
    x2: (box.x2 - lb.padX) / lb.scale + crop.x,
    y2: (box.y2 - lb.padY) / lb.scale + crop.y,
  };
}

/**
 * 模型輸出是否合理：形狀正確、數值都是有限數、類別分數落在 0 到 1。
 * 有些顯示晶片的 WebGPU 會算出壞掉的數值，啟動時用這個檢查，不合理就改用 WASM。
 */
export function outputLooksSane(data, dims, numClasses = CLASS_NAMES.length) {
  const rows = dims[dims.length - 2], n = dims[dims.length - 1];
  if (rows !== 4 + numClasses || n <= 0 || data.length < rows * n) return false;
  for (let i = 0; i < 4 * n; i++) if (!Number.isFinite(data[i])) return false;
  for (let i = 4 * n; i < rows * n; i++) {
    const s = data[i];
    if (!(s >= -1e-3 && s <= 1 + 1e-3)) return false;
  }
  return true;
}
