// 籃球 / 籃框偵測器：載入 ONNX Runtime Web 與 YOLO 模型，輸入影格、輸出偵測框。
// 優先用 WebGPU，失敗或不支援時自動退回 WASM。
import { letterbox, decodeYolo, nms, mapToSource, outputLooksSane, CLASS_NAMES } from "./detect-core.js";

const ENTRY = { webgpu: "ort.webgpu.min.mjs", wasm: "ort.wasm.min.mjs" };
const LABEL = { webgpu: "WebGPU", wasm: "WASM" };
// WebGPU 第一次要編譯著色器，手機上可能要十幾秒；超過這個時間就當作卡住，改用 WASM
const START_TIMEOUT_MS = { webgpu: 30000, wasm: 60000 };

function withTimeout(promise, ms, what) {
  let timer;
  const timeout = new Promise((_, reject) => { timer = setTimeout(() => reject(new Error(`${what} 逾時`)), ms); });
  return Promise.race([promise, timeout]).finally(() => clearTimeout(timer));
}

/** 依裝置能力決定要嘗試的運算後端順序（純函式） */
export function pickBackends({ hasWebGPU = false, forced } = {}) {
  if (forced === "wasm" || !hasWebGPU) return ["wasm"];
  return ["webgpu", "wasm"];
}

async function detectWebGPU() {
  try {
    if (typeof navigator === "undefined" || !navigator.gpu) return false;
    return !!(await navigator.gpu.requestAdapter());
  } catch { return false; }
}

/**
 * 建立偵測器。
 * @returns {Promise<{backend:string, size:number, lastMs:number,
 *   detect:(source:CanvasImageSource, opts?:{crop?:{x,y,w,h}, confThr?:number, iouThr?:number}) => Promise<Array|null>,
 *   dispose:() => Promise<void>}>}
 * detect 回傳的框是來源畫面像素：{cls, name, score, x1, y1, x2, y2}；上一次推論還沒結束時回傳 null。
 */
export async function createDetector({
  modelUrl = new URL("./models/ballhoop-640.onnx", import.meta.url).href, size = 640,
  ortBase = new URL("./vendor/ort/", import.meta.url).href, forced, onStatus = () => {},
} = {}) {
  // 預設路徑以本檔案位置為準；呼叫端自己給的相對路徑則以頁面為準
  const base = new URL(ortBase, document.baseURI).href;
  const attempts = pickBackends({ hasWebGPU: await detectWebGPU(), forced });
  onStatus("下載偵測模型…");
  const res = await fetch(modelUrl);
  if (!res.ok) throw new Error(`模型下載失敗 (${res.status})`);
  const modelBytes = new Uint8Array(await res.arrayBuffer());

  let lastErr = null;
  for (const backend of attempts) {
    try {
      onStatus(`啟動偵測模型 (${LABEL[backend]})…`);
      const det = await withTimeout((async () => {
        const ort = await import(base + ENTRY[backend]);
        ort.env.wasm.wasmPaths = base;
        ort.env.wasm.numThreads = globalThis.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 4) : 1;
        ort.env.logLevel = "error";
        const session = await ort.InferenceSession.create(modelBytes, { executionProviders: [backend], graphOptimizationLevel: "all" });
        const d = makeDetector(ort, session, backend, size);
        await d.warmup();   // 第一次推論若失敗或結果不合理（例如 GPU 不支援某運算），在這裡就換下一個後端
        return d;
      })(), START_TIMEOUT_MS[backend], `啟動 ${LABEL[backend]}`);
      return det;
    } catch (e) {
      lastErr = e;
      console.warn(`[detector] ${backend} 失敗`, e);
    }
  }
  throw new Error("偵測模型啟動失敗：" + (lastErr && lastErr.message ? lastErr.message : lastErr));
}

function makeDetector(ort, session, backend, size) {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = size;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  const plane = size * size;
  const input = new Float32Array(3 * plane);
  const inName = session.inputNames[0], outName = session.outputNames[0];
  let busy = false;

  async function infer() {
    const out = await session.run({ [inName]: new ort.Tensor("float32", input, [1, 3, size, size]) });
    const t = out[outName];
    const data = t.data instanceof Float32Array ? t.data : await t.getData();
    return { data, dims: t.dims };
  }

  const det = {
    backend, size, lastMs: 0,
    async warmup() {
      input.fill(114 / 255);
      const { data, dims } = await infer();
      if (!outputLooksSane(data, dims, CLASS_NAMES.length)) throw new Error(`模型輸出不合理 [${dims}]`);
    },
    async detect(source, { crop, confThr = 0.25, iouThr = 0.5 } = {}) {
      if (busy) return null;
      const sw = source.videoWidth || source.naturalWidth || source.width;
      const sh = source.videoHeight || source.naturalHeight || source.height;
      if (!sw || !sh) return [];
      const c = crop || { x: 0, y: 0, w: sw, h: sh };
      if (c.w <= 0 || c.h <= 0) return [];
      busy = true;
      const t0 = performance.now();
      try {
        const lb = letterbox(c.w, c.h, size);
        ctx.fillStyle = "rgb(114,114,114)";
        ctx.fillRect(0, 0, size, size);
        ctx.drawImage(source, c.x, c.y, c.w, c.h, lb.padX, lb.padY, lb.newW, lb.newH);
        const px = ctx.getImageData(0, 0, size, size).data;
        for (let i = 0, j = 0; i < plane; i++, j += 4) {
          input[i] = px[j] / 255;
          input[plane + i] = px[j + 1] / 255;
          input[2 * plane + i] = px[j + 2] / 255;
        }
        const { data, dims } = await infer();
        const boxes = nms(decodeYolo(data, dims, { numClasses: CLASS_NAMES.length, confThr }), iouThr);
        return boxes.map((b) => ({ ...mapToSource(b, lb, c), name: CLASS_NAMES[b.cls] }));
      } finally {
        det.lastMs = performance.now() - t0;
        busy = false;
      }
    },
    async dispose() { try { await session.release(); } catch {} },
  };
  return det;
}
