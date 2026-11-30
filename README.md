# 投籃分析

純瀏覽器的投籃練習工具，所有運算都在手機上完成，不需要伺服器，影像不會上傳。

- **即時練習**：手機架在身後、正對籃框，用鏡頭即時偵測籃球與籃框（YOLOv8n）。
  目前完成偵測、籃框鎖定與球的軌跡；出手數與命中率計算是下一步。
- **影片分析**：上傳一支投籃影片、標記出手瞬間，計算手肘、肩、腕、膝角度、站位與力量傳遞等姿勢指標
  （MediaPipe Pose）。

## 在手機上使用

1. 用手機瀏覽器開啟網站的網址（必須是 https，鏡頭才能用）。
2. iPhone：Safari 的分享選單選「加入主畫面」。Android：Chrome 選單選「安裝應用程式」或「加到主畫面」。
3. 第一次開啟需要網路，會下載約 40 到 60 MB 的模型。之後沒有網路也能開。
4. 開啟後看畫面上的「運算」標籤：`WebGPU` 代表用顯示晶片運算，速度最快；`WASM` 代表用處理器運算，比較慢。
   iPhone 需要 iOS 26 以上才有 WebGPU。

網址後面可以加參數：`?backend=wasm` 或 `?backend=webgpu` 強制指定運算方式，`?nosw` 不使用離線快取，
`#analyze` 直接開影片分析。

## 部署

整個資料夾就是網站，沒有建置步驟，放到任何 https 靜態空間即可（例如 GitHub Pages：
Settings → Pages → Deploy from a branch → `main` / root）。

更新時直接覆蓋檔案。頁面與程式是「網路優先」，手機連網開啟就會拿到新版。
模型這類大檔是「快取優先」，換模型時請改檔名，或把 `sw.js` 裡的 `CACHE` 版本加一。

## 開發

```bash
npm test                 # 純函式的單元測試（node 內建測試）
npm run serve            # 本機預覽 http://127.0.0.1:8080
npm run e2e              # 瀏覽器冒煙測試（需要 Playwright 與 Chromium）
# 用腳架固定的練習影片驗證籃框自動鎖定：
TEST_CLIP=/path/to/practice.mp4 EXPECT_LOCK=1 node tests/e2e/live.smoke.mjs
```

| 檔案 | 用途 |
|---|---|
| `index.html` | 頁面、樣式、影片分析流程 |
| `live.js` | 即時練習：鏡頭、逐幀迴圈、疊圖、控制項 |
| `detector.js` | 載入 ONNX Runtime Web 與 YOLO 模型，影格進、偵測框出 |
| `detect-core.js` | 純函式：letterbox、YOLO 輸出解碼、NMS、座標換算 |
| `track.js` | 純函式：籃框鎖定、球的軌跡與挑選 |
| `metrics.js` | 純函式：姿勢指標 |
| `sw.js`、`manifest.webmanifest`、`icons/` | 加到主畫面與離線快取 |
| `models/` | 籃球與籃框模型，來源與授權見 `models/README.md` |
| `vendor/ort/` | ONNX Runtime Web 1.31.1（MIT） |
| `vision_bundle.mjs`、`wasm/`、`pose_landmarker.wasm` | MediaPipe Tasks Vision 與姿勢模型 |
| `docs/superpowers/` | 設計文件與實作計畫 |

## 授權注意

籃球與籃框模型的權重是 Ultralytics YOLOv8 的訓練產物，標記為 AGPL-3.0。詳見 `models/README.md`。
