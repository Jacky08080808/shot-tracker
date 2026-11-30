# 模型

## ballhoop-640.onnx

- 用途：偵測籃球與籃框。類別 `0 = ball`、`1 = hoop`。
- 架構：YOLOv8n（Ultralytics），輸入 `images` 1×3×640×640（RGB，0 到 1），
  輸出 `output0` 1×6×8400（cx, cy, w, h, 籃球分數, 籃框分數；模型輸入像素）。
- 權重來源：公開專案 [avishah3/AI-Basketball-Shot-Detection-Tracker](https://github.com/avishah3/AI-Basketball-Shot-Detection-Tracker)
  的 `best.pt`（原始類別名稱 Basketball、Basketball Hoop，作者回報 mAP50 0.91）。
- 授權：權重檔內標記為 AGPL-3.0（Ultralytics 訓練產物的預設授權）。原專案沒有另外附授權檔。
  AGPL-3.0 允許再散布，條件是原始碼一併公開。

## 重新產生

```bash
pip install ultralytics onnx onnxslim onnxruntime
# 1. 用受限的讀取方式把第三方權重複製到乾淨的 YOLOv8n 模型（不執行檔案內的任何程式碼）
python tools/safe_convert.py best.pt ballhoop.pt
# 2. 匯出 ONNX
python tools/export_model.py ballhoop.pt 640
```

## 實測（2026-11-30，imgsz 640，CPU）

| 影片 | 籃框偵測到的幀 | 籃球偵測到的幀 |
|---|---|---|
| 腳架固定、鏡頭在投籃者身後的練習片段（960×540） | 99% | 53%（球被身體擋住或在手上時常偵測不到，飛行中大多偵測得到） |
| `demo.mp4`（比賽、手持、側面逆光） | 38% | 30% |

通用 COCO 模型（yolo11n 的 sports ball 類別）在 `demo.mp4` 只有 1% 的幀偵測到球，所以不採用。
