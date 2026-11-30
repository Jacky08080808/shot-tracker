// Service worker：讓網頁可以加到主畫面、離線開啟，並補上跨來源隔離標頭（WASM 多執行緒需要）。
//
// 快取規則
// - 大型且不常變的檔案（.wasm、.onnx、vendor/、wasm/、icons/、vision_bundle.mjs）：快取優先。
//   這些檔案內容若有更新，請改檔名或把下面的 CACHE 版本加一。
// - 頁面與程式（導覽、.html、.js、.mjs、manifest）：網路優先，連不上才用快取，
//   所以重新部署後，手機連網開啟就會拿到新版。
const CACHE = "shot-v1";
const SHELL = ["./", "./index.html", "./live.js", "./detector.js", "./detect-core.js", "./track.js", "./metrics.js",
  "./manifest.webmanifest", "./icons/icon-192.png", "./icons/apple-touch-icon.png"];

self.addEventListener("install", (e) => {
  e.waitUntil(caches.open(CACHE).then((c) => c.addAll(SHELL)).catch(() => {}).then(() => self.skipWaiting()));
});

self.addEventListener("activate", (e) => {
  e.waitUntil((async () => {
    for (const k of await caches.keys()) if (k !== CACHE) await caches.delete(k);
    await self.clients.claim();
  })());
});

const isStatic = (url) => /\.(wasm|onnx|png)$/.test(url.pathname) || /\/(vendor|wasm|icons)\//.test(url.pathname) || url.pathname.endsWith("/vision_bundle.mjs");

// 補上跨來源隔離標頭。GitHub Pages 不能自訂回應標頭，所以由這裡統一加在每個回應上。
function isolate(res) {
  if (!res || res.status === 0) return res;
  const headers = new Headers(res.headers);
  headers.set("Cross-Origin-Opener-Policy", "same-origin");
  headers.set("Cross-Origin-Embedder-Policy", "require-corp");
  headers.set("Cross-Origin-Resource-Policy", "same-origin");
  return new Response(res.body, { status: res.status, statusText: res.statusText, headers });
}

async function put(req, res) {
  if (res && res.ok && res.status === 200) {
    try { const c = await caches.open(CACHE); await c.put(req, res.clone()); } catch {}
  }
}

async function cacheFirst(req) {
  const hit = await caches.match(req, { ignoreSearch: true });
  if (hit) return hit;
  const res = await fetch(req);
  await put(req, res);
  return res;
}

async function networkFirst(req) {
  try {
    const res = await fetch(req, { cache: "no-cache" });
    await put(req, res);
    return res;
  } catch (err) {
    const hit = await caches.match(req, { ignoreSearch: true }) || (req.mode === "navigate" ? await caches.match("./index.html") : null);
    if (hit) return hit;
    throw err;
  }
}

self.addEventListener("fetch", (e) => {
  const req = e.request;
  if (req.method !== "GET") return;
  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;
  if (req.headers.has("range")) return;   // 影片的分段要求交給瀏覽器自己處理
  e.respondWith((isStatic(url) ? cacheFirst(req) : networkFirst(req)).then(isolate));
});
