"""Rebuild a clean YOLOv8n checkpoint from a third-party .pt without unpickling arbitrary code.

The source file is opened with torch's restricted unpickler (weights_only=True) and an explicit
allowlist of the Ultralytics/torch layer classes that a stock YOLOv8 detection model contains.
Anything outside the allowlist makes the load fail instead of executing. Only tensors are kept:
they are copied into a fresh model built from Ultralytics' own yolov8n.yaml.
"""
import sys
import torch
from torch import nn
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel
from ultralytics.nn.modules.block import Bottleneck, C2f, DFL, SPPF
from ultralytics.nn.modules.conv import Concat, Conv
from ultralytics.nn.modules.head import Detect

src, dst = sys.argv[1], sys.argv[2]
allow = [DetectionModel, Bottleneck, C2f, DFL, SPPF, Concat, Conv, Detect,
         nn.SiLU, nn.BatchNorm2d, nn.ModuleList, nn.Sequential, nn.Conv2d, nn.MaxPool2d, nn.Upsample,
         set]
with torch.serialization.safe_globals(allow):
    ck = torch.load(src, map_location="cpu", weights_only=True)

print("checkpoint keys:", sorted(ck.keys()) if isinstance(ck, dict) else type(ck))
old = ck["model"] if isinstance(ck, dict) else ck
sd = {k: v.float() for k, v in old.state_dict().items()}
names = getattr(old, "names", None)
print("names in checkpoint:", names)
nc = sd[[k for k in sd if k.endswith("cv3.0.2.weight")][0]].shape[0]
print("num classes:", nc, "tensors:", len(sd))

fresh = YOLO("yolov8n.yaml").model  # architecture only, random weights
fresh = DetectionModel(fresh.yaml, ch=3, nc=nc, verbose=False)
missing, unexpected = fresh.load_state_dict(sd, strict=False)
print("missing:", missing, "unexpected:", unexpected)
assert not missing and not unexpected, "state dict does not match stock yolov8n"
fresh.names = {0: "ball", 1: "hoop"}
fresh.eval()

y = YOLO("yolov8n.yaml")
y.model = fresh
y.model.args = {"imgsz": 640}
y.save(dst)
print("saved", dst)
