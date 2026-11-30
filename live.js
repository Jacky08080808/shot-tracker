// 即時練習模式：鏡頭（或測試影片）→ YOLO 偵測籃球與籃框 → 籃框鎖定、球軌跡 → 疊圖。
import { createDetector } from "./detector.js";
import { createHoopLock, createBallTrack, pickBest, pickBall } from "./track.js";

const DETECT_CONF = 0.15;   // 送進後處理的最低分數（球在籃框旁會用到低分的偵測）
const HOOP_CONF = 0.4;      // 用來鎖定籃框的最低分數
const BALL_FRESH_MS = 400;  // 球多久沒看到就不畫目前位置
const $ = (id) => document.getElementById(id);

const CAM_REASONS = {
  NotAllowedError: "沒有鏡頭權限，請在瀏覽器設定裡允許這個網站使用相機",
  SecurityError: "沒有鏡頭權限，請在瀏覽器設定裡允許這個網站使用相機",
  NotFoundError: "找不到鏡頭",
  OverconstrainedError: "找不到符合條件的鏡頭",
  NotReadableError: "鏡頭正被其他 App 使用",
  AbortError: "鏡頭啟動被中斷",
};

export function initLive() {
  const params = new URLSearchParams(location.search);
  const forced = params.get("backend") || undefined;
  const video = $("lv-video"), ov = $("lv-ov"), ctx = ov.getContext("2d"), stage = $("lv-stage");
  const hoopLock = createHoopLock(), ballTrack = createBallTrack();
  const stats = { frames: 0, fps: 0, backend: null, inferMs: 0, ballFrames: 0, hoopFrames: 0, hoopLocked: false };
  const live = {
    state: "idle", source: null, stats,
    get hoop() { return hoopLock.locked ? { ...hoopLock.locked } : null; },
    get hoopSource() { return hoopLock.source; },
    get ball() { return ballTrack.last ? { ...ballTrack.last } : null; },
    get track() { return ballTrack.points; },
  };
  window.__live = live;

  let detector = null, detectorPromise = null;
  let stream = null, objectUrl = null, wakeLock = null;
  let token = 0;               // 每次開始或停止都加一，讓舊的迴圈自己結束
  let hoopCand = null;         // 還沒鎖定時，最近一次看到的籃框（畫虛線用）
  let framesSinceReset = 0, errorsInRow = 0;
  let manual = false, drag = null;
  let userActed = false;       // 使用者操作過之後，背景預載的進度訊息就不再蓋掉畫面上的訊息
  const stamps = [];           // 最近處理過的影格時間，用來算 fps

  const setStatus = (m) => { $("lv-status").textContent = m; };

  // ---------- 偵測模型 ----------
  function ensureDetector() {
    if (!detectorPromise) {
      detectorPromise = createDetector({ forced, onStatus: (m) => { if (live.state === "starting" || !userActed) setStatus(m); } })
        .then((d) => { detector = d; stats.backend = d.backend; chips(); return d; })
        .catch((e) => { detectorPromise = null; throw e; });
    }
    return detectorPromise;
  }

  // ---------- 開始與停止 ----------
  async function stop({ keepStatus = false } = {}) {
    token++;
    live.state = "idle"; live.source = null;
    if (stream) { for (const t of stream.getTracks()) t.stop(); stream = null; }
    video.pause();
    video.srcObject = null;
    if (objectUrl) { video.removeAttribute("src"); video.load(); URL.revokeObjectURL(objectUrl); objectUrl = null; }
    releaseWake();
    setManual(false);
    $("lv-stop").disabled = true;
    if (!keepStatus) setStatus("已停止。按「開啟鏡頭」重新開始。");
  }

  function resetTracking() {
    hoopLock.reset(); ballTrack.clear(); hoopCand = null; framesSinceReset = 0;
    stats.hoopLocked = false;
    chips(); draw();
  }

  async function begin(source) {
    const my = ++token;
    live.source = source; live.state = "starting";
    stats.frames = 0; stats.ballFrames = 0; stats.hoopFrames = 0; stats.fps = 0; stamps.length = 0; errorsInRow = 0;
    resetTracking();
    stage.style.display = "";
    $("lv-stop").disabled = false;
    // 鏡頭先開始播放，載入模型時就能看到預覽；影片則等模型好了才播，免得開頭的畫面沒被分析到
    if (source === "camera") { try { await video.play(); } catch {} }
    if (video.readyState < 1) {
      await new Promise((res) => {
        const done = () => { video.removeEventListener("loadedmetadata", done); video.removeEventListener("error", done); res(); };
        video.addEventListener("loadedmetadata", done); video.addEventListener("error", done);
        setTimeout(done, 8000);
      });
    }
    if (my !== token) return;
    if (!video.videoWidth) { await stop({ keepStatus: true }); setStatus("無法讀取影像，請換一支影片或重新開啟鏡頭。"); return; }
    fit();
    let det;
    try { det = await ensureDetector(); }
    catch (e) { if (my === token) { await stop({ keepStatus: true }); setStatus(e.message + "。請重新整理頁面再試一次。"); } return; }
    if (my !== token) return;
    if (video.paused && !video.ended) {
      try { await video.play(); }
      catch (e) { if (my === token) { await stop({ keepStatus: true }); setStatus("影像無法播放：" + (e.message || e.name)); } return; }
    }
    if (my !== token) return;
    live.state = "running";
    setStatus("正在找籃框…請把手機架穩，讓籃框完整入鏡。");
    acquireWake();
    schedule(my, det);
  }

  // 連點按鈕時，上一次啟動還沒完成就不再啟動一次（否則會留下一個關不掉的鏡頭串流）
  let startingNow = false;
  const guarded = (fn) => async (...args) => {
    if (startingNow) return;
    startingNow = true;
    try { await fn(...args); } finally { startingNow = false; }
  };

  async function startCamera() {
    await stop({ keepStatus: true });
    setStatus("開啟鏡頭中…");
    try {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        throw Object.assign(new Error(window.isSecureContext ? "這個瀏覽器不支援鏡頭" : "需要 https 網址才能使用鏡頭"), { name: "Unsupported" });
      }
      stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: "environment" }, width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false,
      });
    } catch (e) {
      setStatus(`無法使用鏡頭：${CAM_REASONS[e.name] || e.message || e.name}。也可以按「用影片測試」。`);
      return;
    }
    video.srcObject = stream;
    await begin("camera");
  }

  async function startFile(file) {
    await stop({ keepStatus: true });
    setStatus("載入影片中…");
    objectUrl = URL.createObjectURL(file);
    video.src = objectUrl; video.loop = false;
    await begin("file");
  }

  // ---------- 逐幀迴圈 ----------
  function schedule(my, det) {
    if (my !== token) return;
    const cb = () => tick(my, det);
    if (typeof video.requestVideoFrameCallback === "function") video.requestVideoFrameCallback(cb);
    else requestAnimationFrame(cb);
  }

  async function tick(my, det) {
    if (my !== token) return;
    if (!document.hidden && video.readyState >= 2 && video.videoWidth) {
      if (ov.width !== video.videoWidth || ov.height !== video.videoHeight) fit();
      // 影片用影片本身的時間，鏡頭用取得影格當下的時間（推論前先記下）
      const t = live.source === "file" ? video.currentTime * 1000 : performance.now();
      let dets = null;
      try { dets = await det.detect(video, { confThr: DETECT_CONF }); errorsInRow = 0; }
      catch (e) {
        console.error("[live] 偵測失敗", e);
        if (++errorsInRow >= 5 && my === token) { await stop({ keepStatus: true }); setStatus("偵測連續失敗：" + (e.message || e) + "。請重新整理頁面。"); return; }
      }
      if (my !== token) return;
      if (dets) onDetections(dets, t, det);
    }
    schedule(my, det);
  }

  function onDetections(dets, t, det) {
    const hoopDet = pickBest(dets, 1);
    if (hoopDet) stats.hoopFrames++;
    if (!hoopLock.locked) {
      const good = hoopDet && hoopDet.score >= HOOP_CONF ? hoopDet : null;
      hoopCand = good;
      hoopLock.push(good);
      if (hoopLock.locked) { hoopCand = null; setStatus("籃框已鎖定，開始追蹤籃球。"); }
    }
    if (ballTrack.push(pickBall(dets, hoopLock.locked), t)) stats.ballFrames++;
    stats.frames++; framesSinceReset++;
    stats.hoopLocked = !!hoopLock.locked;
    stats.inferMs = Math.round(det.lastMs);
    const now = performance.now();
    stamps.push(now);
    while (stamps.length > 2 && now - stamps[0] > 2000) stamps.shift();
    stats.fps = stamps.length > 1 ? (stamps.length - 1) * 1000 / (now - stamps[0]) : 0;
    if (!hoopLock.locked && framesSinceReset === 45 && hoopLock.progress < 0.5) {
      setStatus("還沒找到籃框。請調整角度讓籃框完整入鏡，或按「手動框選籃框」自己框。");
    }
    chips(); draw();
  }

  // ---------- 畫面 ----------
  function fit() {
    if (!video.videoWidth) return;
    if (ov.width === video.videoWidth && ov.height === video.videoHeight) return;
    const hadHoop = !!hoopLock.locked;
    ov.width = video.videoWidth; ov.height = video.videoHeight;
    resetTracking();   // 畫面大小變了（例如手機轉向），舊的座標不能再用
    if (hadHoop && live.state === "running") setStatus("畫面方向或大小改變了，重新尋找籃框…");
  }

  function chips() {
    $("lv-backend").textContent = "運算：" + (stats.backend ? (stats.backend === "webgpu" ? "WebGPU" : "WASM") : "–");
    $("lv-fps").textContent = stats.fps ? `${stats.fps.toFixed(1)} fps（${stats.inferMs} ms）` : "– fps";
    const hoopEl = $("lv-hoop");
    if (hoopLock.locked) hoopEl.textContent = hoopLock.source === "manual" ? "籃框：手動" : "籃框：已鎖定";
    else hoopEl.textContent = live.state === "running" ? `籃框：尋找中 ${Math.round(hoopLock.progress * 100)}%` : "籃框：–";
    hoopEl.classList.toggle("ok", !!hoopLock.locked);
    const b = ballTrack.last, fresh = b && isFresh(b);
    $("lv-ball").textContent = fresh ? `球：${b.score.toFixed(2)}` : "球：–";
    $("lv-ball").classList.toggle("ok", !!fresh);
  }

  const trackNow = () => (live.source === "file" ? video.currentTime * 1000 : performance.now());
  const isFresh = (p) => Math.abs(trackNow() - p.t) < BALL_FRESH_MS;

  function draw() {
    const w = ov.width, h = ov.height;
    ctx.clearRect(0, 0, w, h);
    const lw = Math.max(2, w / 320), font = Math.max(14, Math.round(w / 45));
    ctx.lineWidth = lw; ctx.font = `600 ${font}px -apple-system, "PingFang TC", sans-serif`; ctx.textBaseline = "bottom";
    const label = (text, x, y, color) => {
      const tw = ctx.measureText(text).width + font * 0.5, ty = Math.max(font * 1.25, y - lw);
      ctx.fillStyle = "rgba(15,17,21,.75)"; ctx.fillRect(x, ty - font * 1.25, tw, font * 1.25);
      ctx.fillStyle = color; ctx.fillText(text, x + font * 0.25, ty - font * 0.1);
    };
    const rect = (b, color, dashed) => {
      ctx.strokeStyle = color; ctx.setLineDash(dashed ? [lw * 3, lw * 2] : []);
      ctx.strokeRect(b.x1, b.y1, b.x2 - b.x1, b.y2 - b.y1); ctx.setLineDash([]);
    };
    if (hoopLock.locked) {
      rect(hoopLock.locked, "#5ad38a", false);
      label(hoopLock.source === "manual" ? "籃框（手動）" : "籃框", hoopLock.locked.x1, hoopLock.locked.y1, "#5ad38a");
    } else if (hoopCand) {
      rect(hoopCand, "#ffb347", true);
      label(`籃框？${Math.round(hoopLock.progress * 100)}%`, hoopCand.x1, hoopCand.y1, "#ffb347");
    }
    const pts = ballTrack.points;
    if (pts.length > 1) {
      ctx.lineCap = "round"; ctx.lineJoin = "round";
      for (let i = 1; i < pts.length; i++) {
        ctx.strokeStyle = `rgba(255,179,71,${(0.25 + 0.75 * i / pts.length).toFixed(2)})`;
        ctx.beginPath(); ctx.moveTo(pts[i - 1].x, pts[i - 1].y); ctx.lineTo(pts[i].x, pts[i].y); ctx.stroke();
      }
    }
    const b = ballTrack.last;
    if (b && isFresh(b)) {
      ctx.strokeStyle = "#ffb347";
      ctx.beginPath(); ctx.arc(b.x, b.y, Math.max(b.w, b.h) / 2 + lw, 0, Math.PI * 2); ctx.stroke();
    }
    if (drag) rect({ x1: drag.x0, y1: drag.y0, x2: drag.x1, y2: drag.y1 }, "#6ab0ff", true);
  }

  // ---------- 手動框選籃框 ----------
  function setManual(on) {
    manual = on; drag = null;
    stage.classList.toggle("drawing", on);
    $("lv-manual").textContent = on ? "取消框選" : "手動框選籃框";
    if (on) setStatus("在畫面上從籃框的左上角拖到右下角，把籃框和籃網框起來。");
  }
  const toSource = (e) => {
    const r = video.getBoundingClientRect();
    const clamp = (v, hi) => Math.max(0, Math.min(hi, v));
    return { x: clamp((e.clientX - r.left) * ov.width / r.width, ov.width), y: clamp((e.clientY - r.top) * ov.height / r.height, ov.height) };
  };
  stage.addEventListener("pointerdown", (e) => {
    if (!manual || !ov.width) return;
    e.preventDefault(); stage.setPointerCapture(e.pointerId);
    const p = toSource(e); drag = { x0: p.x, y0: p.y, x1: p.x, y1: p.y }; draw();
  });
  stage.addEventListener("pointermove", (e) => {
    if (!manual || !drag) return;
    const p = toSource(e); drag.x1 = p.x; drag.y1 = p.y; draw();
  });
  const endDrag = (e) => {
    if (!manual || !drag) return;
    const d = drag; drag = null;
    const minSide = Math.max(6, ov.width / 200);
    if (e.type === "pointerup" && Math.abs(d.x1 - d.x0) >= minSide && Math.abs(d.y1 - d.y0) >= minSide) {
      hoopLock.set({ x1: d.x0, y1: d.y0, x2: d.x1, y2: d.y1 });
      hoopCand = null; stats.hoopLocked = true;
      setManual(false);
      setStatus("已手動設定籃框位置。");
    } else if (e.type === "pointerup") {
      setStatus("框太小了，請再拖一次，把整個籃框和籃網框起來。");
    }
    chips(); draw();
  };
  stage.addEventListener("pointerup", endDrag);
  stage.addEventListener("pointercancel", endDrag);

  // ---------- 螢幕保持開啟 ----------
  async function acquireWake() {
    try { if ("wakeLock" in navigator && !wakeLock) { wakeLock = await navigator.wakeLock.request("screen"); wakeLock.addEventListener("release", () => { wakeLock = null; }); } } catch {}
  }
  function releaseWake() { try { if (wakeLock) wakeLock.release(); } catch {} wakeLock = null; }
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden && live.state === "running") { acquireWake(); if (video.paused && !video.ended) video.play().catch(() => {}); }
  });

  // ---------- 控制項 ----------
  const startCameraOnce = guarded(startCamera), startFileOnce = guarded(startFile);
  $("lv-cam").addEventListener("click", () => { userActed = true; startCameraOnce(); });
  $("lv-stop").addEventListener("click", () => { userActed = true; stop(); });
  $("lv-file").addEventListener("change", (e) => { const f = e.target.files[0]; e.target.value = ""; if (f) { userActed = true; startFileOnce(f); } });
  $("lv-relock").addEventListener("click", () => {
    userActed = true;
    setManual(false); resetTracking();
    setStatus(live.state === "running" ? "重新尋找籃框中…" : "已清除籃框位置。");
  });
  $("lv-manual").addEventListener("click", () => {
    userActed = true;
    if (!ov.width || live.state === "idle") { setStatus("請先開啟鏡頭或選一支影片，再框選籃框。"); return; }
    setManual(!manual);
  });
  video.addEventListener("resize", fit);
  video.addEventListener("loadedmetadata", fit);
  video.addEventListener("ended", () => {
    if (live.source !== "file" || live.state !== "running") return;
    token++; live.state = "ended"; releaseWake(); $("lv-stop").disabled = true;
    setStatus(`影片播放完畢。共處理 ${stats.frames} 幀，其中 ${stats.ballFrames} 幀偵測到球。`);
  });

  chips();
  return { live, stop, preload: () => (window.__swReady || Promise.resolve()).then(ensureDetector)
      .then(() => { if (!userActed) setStatus("準備好了。按「開啟鏡頭」開始，把手機架穩並讓籃框完整入鏡。"); })
      .catch((e) => { if (!userActed) setStatus(e.message + "。請重新整理頁面再試一次。"); }),
  };
}

// ---------- 分頁 ----------
export function initTabs(liveCtl) {
  const tabs = { live: $("tab-live"), analyze: $("tab-analyze") };
  const sections = { live: $("mode-live"), analyze: $("mode-analyze") };
  function show(mode) {
    for (const k of Object.keys(tabs)) {
      tabs[k].classList.toggle("on", k === mode);
      tabs[k].setAttribute("aria-selected", k === mode ? "true" : "false");
      sections[k].hidden = k !== mode;
    }
    if (mode !== "live") liveCtl.stop({ keepStatus: true });
    else liveCtl.preload();
  }
  tabs.live.addEventListener("click", () => show("live"));
  tabs.analyze.addEventListener("click", () => show("analyze"));
  show(location.hash === "#analyze" || location.hash === "#demo" ? "analyze" : "live");
}

initTabs(initLive());
