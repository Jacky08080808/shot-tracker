"""Export the ball/hoop YOLOv8n checkpoint to ONNX for the browser.

Usage: python tools/export_model.py path/to/ballhoop.pt [imgsz]
Writes models/ballhoop-<imgsz>.onnx (input "images" 1x3xSxS RGB 0..1, output "output0" 1x6x8400 at S=640).
"""
import shutil, sys
from pathlib import Path
from ultralytics import YOLO

src = Path(sys.argv[1]); imgsz = int(sys.argv[2]) if len(sys.argv) > 2 else 640
out = YOLO(str(src)).export(format="onnx", imgsz=imgsz, opset=17, simplify=True, dynamic=False, nms=False, half=False)
dst = Path(__file__).resolve().parent.parent / "models" / f"ballhoop-{imgsz}.onnx"
shutil.move(out, dst)
print("wrote", dst, dst.stat().st_size, "bytes")
