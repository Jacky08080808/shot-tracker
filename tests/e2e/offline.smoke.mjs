// 加到主畫面與離線使用的冒煙測試。用法：node tests/e2e/offline.smoke.mjs
// 伺服器不送跨來源隔離標頭，確認 sw.js 會自己補上（GitHub Pages 無法自訂標頭）。
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { startServer } from "./serve.mjs";

const { chromium } = createRequire(import.meta.url)("playwright");
const srv = await startServer({ isolate: false });
const browser = await chromium.launch();
const ctx = await browser.newContext({ viewport: { width: 420, height: 860 } });
const page = await ctx.newPage();
const errors = [];
page.on("pageerror", (e) => errors.push("pageerror: " + e.message));
const results = [];
async function step(name, fn) {
  const t0 = Date.now();
  try { await fn(); results.push(`ok   ${name} (${Date.now() - t0} ms)`); }
  catch (e) { results.push(`FAIL ${name}: ${e.message}`); process.exitCode = 1; }
}
const ready = () => page.waitForFunction(() => window.__live && window.__live.stats.backend && document.getElementById("status").textContent.includes("就緒"), null, { timeout: 120000 });

await step("首次開啟：service worker 接管，頁面取得跨來源隔離", async () => {
  await page.goto(`${srv.url}/?backend=wasm`);
  await page.waitForFunction(() => navigator.serviceWorker && navigator.serviceWorker.controller && window.crossOriginIsolated === true, null, { timeout: 60000 });
  await ready();
  assert.equal(await page.isVisible("#mode-live"), true);
});

await step("manifest 與圖示可取得，頁面有掛上 manifest", async () => {
  const m = await page.evaluate(async () => {
    const link = document.querySelector('link[rel="manifest"]');
    const man = await (await fetch(link.href)).json();
    const icons = await Promise.all(man.icons.map(async (i) => (await fetch(new URL(i.src, link.href))).status));
    return { man, icons, apple: (await fetch(document.querySelector('link[rel="apple-touch-icon"]').href)).status };
  });
  assert.equal(m.man.display, "standalone");
  assert.equal(m.man.start_url, "./");
  assert.ok(m.man.icons.some((i) => i.sizes === "192x192") && m.man.icons.some((i) => i.sizes === "512x512"));
  assert.deepEqual(m.icons, m.icons.map(() => 200));
  assert.equal(m.apple, 200);
});

await step("離線重新整理：頁面、偵測模型、姿勢模型都從快取載入", async () => {
  await ctx.setOffline(true);
  const total = () => Object.values(srv.hits).reduce((a, b) => a + b, 0);
  const before = total();
  await page.reload();
  await ready();
  assert.equal(total(), before, "離線期間不應該有任何要求送到伺服器");
  assert.equal(await page.evaluate(() => fetch("./README.md?x=" + Date.now()).then(() => "online", () => "offline")), "offline");
  assert.equal(await page.evaluate(() => window.crossOriginIsolated), true);
  assert.equal(await page.isVisible("#lv-cam"), true);
  await ctx.setOffline(false);
});

await step("恢復連線後重新整理會向伺服器要最新的頁面與程式", async () => {
  const before = { ...srv.hits };
  await page.reload();
  await ready();
  for (const p of ["/", "/live.js", "/detector.js"]) assert.ok((srv.hits[p] || 0) > (before[p] || 0), `${p} 沒有重新向伺服器要`);
  for (const p of ["/models/ballhoop-640.onnx", "/vendor/ort/ort-wasm-simd-threaded.wasm"]) assert.equal(srv.hits[p] || 0, before[p] || 0, `${p} 應該直接用快取`);
});

await step("?nosw 不註冊 service worker", async () => {
  const ctx2 = await browser.newContext();
  const p2 = await ctx2.newPage();
  await p2.goto(`${srv.url}/?backend=wasm&nosw`);
  await p2.waitForFunction(() => window.__live && window.__live.stats.backend, null, { timeout: 120000 });
  assert.equal(await p2.evaluate(async () => (await navigator.serviceWorker.getRegistrations()).length), 0);
  await ctx2.close();
});

await step("過程中沒有頁面錯誤", async () => { assert.deepEqual(errors, []); });

await browser.close(); await srv.close();
console.log(results.join("\n"));
console.log(process.exitCode ? "\nFAILED" : "\nALL OK");
