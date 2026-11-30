# Live Detection Foundation (Step 1) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a live mode to the 投籃分析 page that detects the basketball and the hoop from the phone camera (or a video file) in real time, and make the page installable on a phone.

**Architecture:** Static site, native ES modules, no build step. A YOLOv8n ONNX model runs in the browser through ONNX Runtime Web (WebGPU, falling back to WASM). Pure logic (decode, NMS, hoop lock, ball track) lives in dependency-free modules tested with `node --test`; browser glue (`detector.js`, `live.js`) is covered by a Playwright smoke test that feeds a video file through the same pipeline.

**Tech Stack:** Vanilla JS (ES modules), onnxruntime-web 1.31.1 (vendored), MediaPipe Tasks Vision (already vendored), `node:test`, Playwright (pre-installed), Ultralytics (export only, not shipped).

**Spec:** `docs/superpowers/specs/2026-11-30-live-shot-tracking-design.md`

## Global Constraints

- No server, no build step, no external CDN at runtime: every runtime file is served from the site itself.
- Pose stays on MediaPipe; YOLO is used only for ball and hoop. Do not add YOLO-Pose.
- `metrics.js` is not modified. The existing upload-and-analyze flow keeps working unchanged.
- UI copy is Traditional Chinese, existing dark theme and CSS variables.
- Camera requires a secure context; the page must degrade to video-file input with a clear message when the camera is unavailable.
- Model classes: `0 = ball` (Basketball), `1 = hoop` (Basketball Hoop).
- Detection coordinates exchanged between modules are always **source pixels** (the video's intrinsic `videoWidth × videoHeight`).

## Review Focus

1. Camera permission denied or no camera: the live card shows 「無法使用鏡頭」 with the reason, and choosing a video file still works. (Task 5 e2e)
2. WebGPU missing or failing at session creation or first run: detector falls back to WASM and reports `backend: "wasm"`. (Task 3 unit test of `pickBackends`, Task 5 e2e with `?backend=wasm`)
3. Hoop never detected: lock stays unlocked, status asks the user to place it by hand, and manual placement works with zero detections. (Task 4 unit tests)
4. Orientation change or a new source with different dimensions: overlay is re-fitted and the hoop lock is reset, so boxes never drift from the picture. (Task 4 unit test of `mapToSource` with crop and aspect; Task 5 resets on `resize`/`loadedmetadata`)
5. Second launch offline, and an update deployed after install: cached shell loads offline; HTML and JS are network-first so a new deploy is not stuck behind an old service worker. (Task 6 e2e)

---

### Task 1: Model evaluation and export

**Files:**
- Create: `tools/export_model.py`, `models/ballhoop-640.onnx`, `models/README.md`
- Scratch only (not committed): evaluation images

**Interfaces:**
- Produces: `models/ballhoop-640.onnx`, input `images` float32 `[1,3,640,640]` RGB 0..1, output `output0` float32 `[1,6,8400]` (rows: cx, cy, w, h, score_ball, score_hoop; model-input pixels).

- [ ] **Step 1:** Run the public `best.pt` on sampled frames of `demo.mp4` and the reference practice clip at imgsz 640; save annotated contact sheets and per-class detection rate. Pass: hoop found in most frames where it is visible; ball found in most in-flight frames.
- [ ] **Step 2:** If ball recall in flight is poor, compare against COCO `yolo11n` class 32 on the same frames and record which is better in `models/README.md`.
- [ ] **Step 3:** Write `tools/export_model.py` (`YOLO(path).export(format="onnx", imgsz=640, opset=17, simplify=True, dynamic=False, nms=False)`), run it, copy the result to `models/ballhoop-640.onnx`.
- [ ] **Step 4:** Verify with onnxruntime (Python) that the ONNX output on one frame matches the PyTorch boxes within 2 px after decode.
- [ ] **Step 5:** Write `models/README.md` (source, classes, export command, licence note) and commit.

### Task 2: `detect-core.js` (pure decode maths)

**Files:**
- Create: `detect-core.js`, `tests/detect-core.test.js`, `package.json` (`"type":"module"`, script `test: node --test tests/`)

**Interfaces:**
- Produces:
  - `letterbox(srcW, srcH, size) → {scale, padX, padY, newW, newH}`
  - `decodeYolo(data: Float32Array, dims: number[], {numClasses, confThr}) → Box[]` where `Box = {x1,y1,x2,y2,score,cls}` in model-input pixels; accepts `[1, 4+nc, N]`
  - `iou(a, b) → number`
  - `nms(boxes, iouThr = 0.5) → Box[]` (per class, highest score first)
  - `mapToSource(box, lb, crop = {x:0,y:0}) → Box` (undo letterbox, add crop offset)
  - `CLASS_NAMES = ["ball", "hoop"]`

- [ ] **Step 1: failing tests**
  - `letterbox(1280, 720, 640)` → `scale 0.5, newW 640, newH 360, padX 0, padY 140`
  - `letterbox(720, 1280, 640)` → `scale 0.5, newW 360, newH 640, padX 140, padY 0`
  - `decodeYolo` on a hand-built `[1,6,3]` tensor returns only anchors above `confThr`, with the arg-max class and corner coordinates `cx ± w/2`
  - `iou` of identical boxes is 1, of disjoint boxes 0
  - `nms` keeps the higher-scored of two overlapping same-class boxes and keeps both when classes differ
  - `mapToSource` round-trips a source box through `letterbox` maths for both landscape and portrait, and adds the crop offset
- [ ] **Step 2:** run `node --test tests/detect-core.test.js`, expect failures.
- [ ] **Step 3:** implement.
- [ ] **Step 4:** run, expect pass.
- [ ] **Step 5:** commit.

### Task 3: `detector.js` (ONNX Runtime wrapper)

**Files:**
- Create: `detector.js`, `vendor/ort/*` (from onnxruntime-web 1.31.1 `dist/`: `ort.webgpu.min.mjs`, `ort-wasm-simd-threaded.asyncify.{mjs,wasm}`, `ort.wasm.min.mjs`, `ort-wasm-simd-threaded.{mjs,wasm}`), `tests/detector-pick.test.js`

**Interfaces:**
- Consumes: everything from `detect-core.js`.
- Produces:
  - `pickBackends({hasWebGPU: boolean, forced?: "webgpu"|"wasm"}) → ("webgpu"|"wasm")[]` (pure; ordered attempts)
  - `createDetector({modelUrl = "./models/ballhoop-640.onnx", size = 640, ortBase = "./vendor/ort/", forced, onStatus}) → Promise<Detector>`
  - `Detector = {backend, size, detect(source, {crop?, confThr = 0.25, iouThr = 0.5}) → Promise<Detection[]>, dispose()}`
  - `Detection = {cls, name, score, x1, y1, x2, y2}` in source pixels. `source` is anything `drawImage` accepts; `crop = {x,y,w,h}` in source pixels.

- [ ] **Step 1: failing test** `pickBackends({hasWebGPU:true})` → `["webgpu","wasm"]`; `({hasWebGPU:false})` → `["wasm"]`; `({hasWebGPU:true, forced:"wasm"})` → `["wasm"]`; `({hasWebGPU:false, forced:"webgpu"})` → `["wasm"]`.
- [ ] **Step 2:** run, expect fail.
- [ ] **Step 3:** implement. Each backend attempt = dynamic `import()` of the matching ORT entry, `env.wasm.wasmPaths = ortBase`, `numThreads = crossOriginIsolated ? min(4, hardwareConcurrency) : 1`, create session, run one warm-up inference on zeros; any throw moves to the next backend. Preprocess: draw the crop letterboxed onto a reused `size×size` canvas filled `rgb(114,114,114)`, `getImageData`, fill a reused `Float32Array` in CHW order divided by 255. `detect` must not run concurrently with itself (return the in-flight promise's result or skip).
- [ ] **Step 4:** run unit test, expect pass (browser path is exercised in Task 5).
- [ ] **Step 5:** commit.

### Task 4: `track.js` (hoop lock and ball track)

**Files:**
- Create: `track.js`, `tests/track.test.js`

**Interfaces:**
- Produces:
  - `createHoopLock({need = 12, window = 20, tol = 0.5}) → {push(box|null), locked: Box|null, progress: 0..1, set(box), reset()}`. Locks to the per-coordinate median once `need` of the last `window` samples have centres within `tol × median box diagonal` of the median centre. After locking, `push` is ignored until `reset()`. `set(box)` locks immediately (manual placement).
  - `createBallTrack({maxAgeMs = 1500, maxDiamPerSec = 60, slackDiam = 1.5, maxAspect = 1.4, gapMs = 500}) → {push(box|null, tMs), points: {x,y,w,h,t,score}[], last, clear()}`. Rejects boxes with aspect beyond `maxAspect` or that move faster than `maxDiamPerSec` ball diameters per second (plus `slackDiam`) from the previous point; after `gapMs` without an accepted point any detection restarts the track; drops points older than `maxAgeMs`. (Changed during implementation: a fixed jump limit rejected real shots at low frame rates.)
  - `inHoopRegion(pt, hoop)`, `pickBall(dets, hoop, {hi = 0.3, lo = 0.15})`: ball needs score ≥ `hi`, or ≥ `lo` next to the located hoop.
  - `pickBest(dets, cls) → Detection|null` (highest score of that class).

- [ ] **Step 1: failing tests**
  - lock: 12 jittered samples around `(100,50,140,80)` → `locked` within 2 px of it; `progress` rises monotonically to 1
  - lock: 20 `null` pushes → `locked === null`, `progress === 0` (Review Focus 3)
  - lock: `set(box)` with no detections → `locked` equals `box`; `reset()` clears it
  - lock: one outlier among good samples does not move the median by more than 2 px
  - lock: samples alternating between two far-apart hoops never lock
  - ball: a 10×30 box is rejected; a 5-diameter jump 33 ms later is rejected; the same jump 400 ms later is accepted; points older than 1500 ms are dropped
- [ ] **Step 2:** run, expect fail. **Step 3:** implement. **Step 4:** run, expect pass. **Step 5:** commit.

### Task 5: Live mode UI (`live.js` + `index.html`)

**Files:**
- Create: `live.js`, `tests/e2e/serve.mjs` (tiny static server), `tests/e2e/live.smoke.mjs`
- Modify: `index.html` (tab bar, `#mode-live` section, wrap existing cards in `#mode-analyze`, load `live.js`)

**Interfaces:**
- Consumes: `createDetector`, `createHoopLock`, `createBallTrack`, `pickBest`.
- Produces: `window.__live = {state, stats: {frames, fps, backend, ballFrames, hoopLocked}, hoop, ball}` for tests and later steps; `initLive(root)` exported from `live.js`.

UI (all inside `#mode-live`): status line; 「開啟鏡頭」/「停止」; 「用影片測試」 file input; stage with `<video playsinline muted>` and overlay canvas; readout chips for backend, fps, hoop state; 「重新定位籃框」; 「手動框選籃框」 (drag on the stage to draw the box). URL params: `?backend=wasm|webgpu` forces a backend, `#analyze` opens the old mode.

Behaviour:
- Camera: `getUserMedia({video:{facingMode:{ideal:"environment"}, width:{ideal:1280}, height:{ideal:720}}, audio:false})`. On rejection show 「無法使用鏡頭：<reason>」 and keep the file option enabled.
- Loop: `requestVideoFrameCallback` when available, else `requestAnimationFrame`; one inference at a time; frames arriving mid-inference are skipped. Pause when `document.hidden`.
- Until the hoop is locked every inference feeds the lock; after locking only the ball is tracked.
- Overlay: hoop box (green when locked, dashed amber while locking), ball box plus trail of track points.
- On `loadedmetadata`/`resize` of the video: resize overlay to `videoWidth × videoHeight`, reset hoop lock and ball track.
- Switching to the analyze tab stops the camera and the loop.

- [ ] **Step 1:** write `tests/e2e/live.smoke.mjs`: serve repo, open `/?backend=wasm`, set the file input to a test clip, wait until `__live.stats.frames ≥ 20`, assert `backend === "wasm"`, `ballFrames > 0`, `hoopLocked === true`; second page with camera permission denied asserts status contains 「無法使用鏡頭」; third assertion: `#analyze` still shows the existing upload card and `#demo` flow reaches 「完成」.
- [ ] **Step 2:** run, expect fail. **Step 3:** implement `live.js` and the HTML changes. **Step 4:** run, expect pass; run `npm test`. **Step 5:** commit.

### Task 6: Installable and offline (`sw.js`, manifest, icons)

**Files:**
- Create: `sw.js`, `manifest.webmanifest`, `icons/icon-192.png`, `icons/icon-512.png`, `icons/apple-touch-icon.png`, `tests/e2e/offline.smoke.mjs`, `README.md`
- Modify: `index.html` (manifest link, theme-color, apple-touch-icon, service worker registration)

Service worker rules:
- `CACHE = "shot-v1"`. Cache-first for `.wasm`, `.onnx`, `/vendor/`, `/wasm/`, `/icons/`, `pose_landmarker.wasm`. Network-first with cache fallback for navigations, `.html`, `.js`, `.mjs` outside `/vendor/`, and the manifest.
- Add `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp` to navigation responses so WASM threads are available; the page reloads once (guarded by `sessionStorage`) when it gains a controller but is not yet `crossOriginIsolated`.
- `skipWaiting()` + `clients.claim()`; delete caches whose name is not `CACHE`.
- Registration is skipped on `file:` and when `?nosw` is present.

- [ ] **Step 1:** write `tests/e2e/offline.smoke.mjs`: load page, wait for SW controller and for the detector to be ready once, set context offline, reload, assert the live card renders and the detector becomes ready again; assert `crossOriginIsolated === true` after the controlled load.
- [ ] **Step 2:** run, expect fail. **Step 3:** implement. **Step 4:** run all e2e and unit tests, expect pass. **Step 5:** write `README.md` (what it is, how to deploy, how to add to home screen) and commit.

### Task 7: Deliver

- [ ] Build a zip of the site for the project folder, attach it, and deploy to the host the user chose.
- [ ] Report: what was verified here (desktop Chromium, WASM), what could not be verified (real phone camera, WebGPU on the user's phone), and what the user should check on first launch (backend chip and fps).

## Outcome (2026-11-30)

Tasks 1 to 6 are implemented and committed. Verified in headless Chromium: 41 unit tests, live smoke test (WASM, video source, fake camera, denied camera, manual hoop, `#demo`), offline smoke test, and one WebGPU run on a software adapter giving the same boxes as WASM. Not verified: a real phone camera, and WebGPU on the user's phone.

Measurements worth keeping for step 2:
- WASM at 640: about 320 ms per frame single-threaded and 145 ms with 4 threads on the dev container.
- Shrinking the whole frame hurts the ball badly on the practice clip: ball found in 53% of frames at 640, 36% at 416, 16% at 320. The hoop holds up (99%, 99%, 95%).
- A native-resolution crop around the hoop fed to the model at 416 finds the ball near the hoop about as often as the full frame at 640 (425 vs 417 frames) at under half the cost, and the two miss different frames. `detector.detect` already accepts `crop`.
- COCO `yolo11n` "sports ball" found the ball in 1% of `demo.mp4` frames, so the generic model is not a fallback.
