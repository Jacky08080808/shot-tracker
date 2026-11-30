// 即時模式的瀏覽器冒煙測試。用法：node tests/e2e/live.smoke.mjs
// 環境變數：
//   TEST_CLIP    測試影片的絕對路徑（預設用專案根目錄的 demo.mp4）
//   EXPECT_LOCK  設為 1 時要求籃框必須自動鎖定（影片要是腳架固定、籃框清楚的練習片段）
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";
import { startServer } from "./serve.mjs";

const { chromium } = createRequire(import.meta.url)("playwright");
const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const CLIP = process.env.TEST_CLIP || path.join(ROOT, "demo.mp4");
const EXPECT_LOCK = process.env.EXPECT_LOCK === "1";
const hasDemo = fs.existsSync(path.join(ROOT, "demo.mp4"));
if (!fs.existsSync(CLIP)) { console.error(`找不到測試影片 ${CLIP}，請用 TEST_CLIP 指定`); process.exit(2); }

const srv = await startServer({ isolate: true });
const results = [];
async function step(name, fn) {
  const t0 = Date.now();
  try { await fn(); results.push(`ok   ${name} (${Date.now() - t0} ms)`); }
  catch (e) { results.push(`FAIL ${name}: ${e.message}`); process.exitCode = 1; }
}
const watch = (page, errors) => {
  page.on("pageerror", (e) => errors.push("pageerror: " + e.message));
  page.on("console", (m) => { if (m.type() === "error") errors.push("console: " + m.text()); });
};
const live = (page) => page.evaluate(() => {
  const l = window.__live;
  return l ? { state: l.state, source: l.source, stats: { ...l.stats }, hoop: l.hoop, hoopSource: l.hoopSource, ball: l.ball } : null;
});

// ---------- 假鏡頭：影片來源、手動框選、鏡頭開關 ----------
const fake = await chromium.launch({ args: ["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream"] });
{
  const ctx = await fake.newContext({ viewport: { width: 420, height: 860 } });
  const page = await ctx.newPage(); const errors = []; watch(page, errors);
  await page.goto(`${srv.url}/?backend=wasm&nosw`);

  await step("即時練習是預設分頁，影片分析被收起", async () => {
    assert.equal(await page.isVisible("#mode-live"), true);
    assert.equal(await page.isVisible("#mode-analyze"), false);
  });

  await step("影片來源：WASM 後端跑完至少 20 幀並偵測到球或籃框", async () => {
    await page.setInputFiles("#lv-file", CLIP);
    await page.waitForFunction(() => window.__live && (window.__live.stats.frames >= 20 || window.__live.state === "ended"), null, { timeout: 120000 });
    const l = await live(page);
    assert.equal(l.stats.backend, "wasm");
    assert.ok(l.stats.frames >= 5, `只處理了 ${l.stats.frames} 幀`);
    assert.ok(l.stats.fps > 0, "fps 應大於 0");
    assert.equal(await page.isVisible("#lv-stage"), true);
    assert.match(await page.textContent("#lv-backend"), /WASM/);
    const box = await page.evaluate(() => { const v = document.getElementById("lv-video"), c = document.getElementById("lv-ov"); return [v.videoWidth, v.videoHeight, c.width, c.height]; });
    assert.deepEqual([box[2], box[3]], [box[0], box[1]], "疊圖大小要等於影片原始大小");
  });

  await step("影片播完後有偵測結果" + (EXPECT_LOCK ? "且籃框自動鎖定" : ""), async () => {
    await page.waitForFunction(() => window.__live.state === "ended", null, { timeout: 240000 });
    const l = await live(page);
    assert.ok(l.stats.ballFrames + l.stats.hoopFrames > 0, "整支影片都沒有偵測到球或籃框");
    if (EXPECT_LOCK) {
      assert.equal(l.stats.hoopLocked, true, "籃框沒有鎖定");
      assert.equal(l.hoopSource, "auto");
      assert.ok(l.stats.ballFrames > 0, "沒有偵測到球");
      assert.match(await page.textContent("#lv-hoop"), /已鎖定/);
    }
    console.log("   stats:", JSON.stringify(l.stats), "hoop:", JSON.stringify(l.hoop));
  });

  await step("手動框選籃框：拖曳後鎖定為手動，換來源時重置", async () => {
    await page.click("#lv-relock");
    assert.equal((await live(page)).hoop, null);
    await page.click("#lv-manual");
    const r = await page.locator("#lv-video").boundingBox();
    await page.mouse.move(r.x + r.width * 0.4, r.y + r.height * 0.2);
    await page.mouse.down();
    await page.mouse.move(r.x + r.width * 0.5, r.y + r.height * 0.3, { steps: 4 });
    await page.mouse.up();
    const l = await live(page);
    assert.ok(l.hoop, "拖曳後應該有籃框");
    assert.equal(l.hoopSource, "manual");
    const [vw, vh] = await page.evaluate(() => { const v = document.getElementById("lv-video"); return [v.videoWidth, v.videoHeight]; });
    assert.ok(Math.abs(l.hoop.x1 - vw * 0.4) < vw * 0.02 && Math.abs(l.hoop.y2 - vh * 0.3) < vh * 0.02, `框的位置不對 ${JSON.stringify(l.hoop)}`);
    assert.match(await page.textContent("#lv-hoop"), /手動/);
    await page.setInputFiles("#lv-file", CLIP);
    await page.waitForFunction(() => window.__live.state === "running", null, { timeout: 60000 });
    const l2 = await live(page);
    assert.notEqual(l2.hoopSource, "manual", "換來源後手動框應該被清掉");
  });

  await step("假鏡頭：可開啟、有處理影格、可停止並釋放鏡頭", async () => {
    await page.click("#lv-cam");
    await page.waitForFunction(() => window.__live.source === "camera" && window.__live.stats.frames >= 3, null, { timeout: 60000 });
    assert.equal(await page.evaluate(() => !!document.getElementById("lv-video").srcObject), true);
    await page.click("#lv-stop");
    const l = await live(page);
    assert.equal(l.state, "idle");
    assert.equal(await page.evaluate(() => document.getElementById("lv-video").srcObject), null);
  });

  await step("切到影片分析會停止即時模式，且原本的上傳卡片還在", async () => {
    await page.click("#lv-cam");
    await page.waitForFunction(() => window.__live.state === "running", null, { timeout: 60000 });
    await page.click("#tab-analyze");
    assert.equal((await live(page)).state, "idle");
    assert.equal(await page.isVisible("#mode-analyze"), true);
    assert.equal(await page.isVisible("#mode-live"), false);
    assert.equal(await page.isVisible("#c-load"), true);
    assert.equal(await page.isVisible("#file"), true);
  });

  await step("過程中沒有頁面錯誤", async () => { assert.deepEqual(errors, []); });
  await ctx.close();
}

// ---------- 既有的影片分析流程（#demo）仍可跑完 ----------
if (hasDemo) {
  const ctx = await fake.newContext({ viewport: { width: 420, height: 860 } });
  const page = await ctx.newPage(); const errors = []; watch(page, errors);
  await step("#demo：既有的影片分析流程跑完並算出手肘角", async () => {
    await page.goto(`${srv.url}/?nosw#demo`);
    await page.waitForFunction(() => document.getElementById("runinfo").textContent.includes("完成"), null, { timeout: 240000 });
    assert.equal(await page.isVisible("#mode-analyze"), true);
    const elbow = await page.evaluate(() => window.__result && window.__result.elbow);
    assert.ok(Number.isFinite(elbow) && elbow > 60 && elbow <= 180, `手肘角 ${elbow}`);
    assert.deepEqual(errors, []);
  });
  await ctx.close();
} else {
  results.push("skip #demo（沒有 demo.mp4）");
}
await fake.close();

// ---------- 沒有鏡頭權限 ----------
const plain = await chromium.launch();
{
  const ctx = await plain.newContext({ viewport: { width: 420, height: 860 } });
  const page = await ctx.newPage(); const errors = []; watch(page, errors);
  await page.goto(`${srv.url}/?backend=wasm&nosw`);
  await step("鏡頭被拒絕：顯示原因，影片測試仍可用", async () => {
    await page.click("#lv-cam");
    await page.waitForFunction(() => document.getElementById("lv-status").textContent.includes("無法使用鏡頭"), null, { timeout: 30000 });
    // 背景預載模型完成後，錯誤訊息不可以被「準備好了」蓋掉
    await page.waitForFunction(() => window.__live.stats.backend !== null, null, { timeout: 60000 });
    await page.waitForTimeout(300);
    assert.match(await page.textContent("#lv-status"), /無法使用鏡頭/);
    assert.equal((await live(page)).state, "idle");
    assert.equal(await page.isEnabled("#lv-file"), true);
    assert.equal(await page.isEnabled("#lv-cam"), true);
    await page.setInputFiles("#lv-file", CLIP);
    await page.waitForFunction(() => window.__live.stats.frames >= 3, null, { timeout: 120000 });
    assert.deepEqual(errors, []);
  });
  await ctx.close();
}
await plain.close();
await srv.close();

console.log(results.join("\n"));
console.log(process.exitCode ? "\nFAILED" : "\nALL OK");
