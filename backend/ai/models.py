"""Cache verified CPU templates, never a live tracking predictor."""
import copy
import hashlib
import os

from functools import lru_cache
from time import perf_counter

from backend.setup_models import MODELS, WEIGHTS

os.environ["YOLO_OFFLINE"] = "true"
os.environ["YOLO_AUTOINSTALL"] = "false"
state = {"status": "Not loaded"}


@lru_cache(maxsize=3)
def template(name):
    from ultralytics import YOLO

    path = MODELS / name
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != WEIGHTS[name]:
        raise ValueError(f"Missing or invalid {name}. Verify weights with python -m backend.setup_models.")
    model = YOLO(str(path))
    model.model.eval()
    return model


def device_info(preference):
    import torch
    available = False
    name = None
    try:
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            if preference != "CPU":
                torch.zeros(1, device="cuda").add_(1)
                available = True
    except (RuntimeError, AssertionError):
        available = False
    return {"device": "cuda:0" if available else "cpu", "gpu": name,
            "fallback": preference == "CUDA" and not available}


class Models:
    def __init__(self, cfg):
        import torch
        self.cfg = cfg
        torch.set_num_threads(max(1,min(4,os.cpu_count() or 1)))
        self.info = device_info(cfg["device"])
        self.info.update(detector=cfg["detector"], pose="yolo11n-pose.pt" if cfg["pose"] else None)
        state.update(self.info, status="Loading")
        try:
            self.detector = copy.deepcopy(template(cfg["detector"]))
            self.pose = copy.deepcopy(template("yolo11n-pose.pt")) if cfg["pose"] else None
        except Exception:
            state.update(status="Load failed")
            raise
        self.ids = [k for k, v in self.detector.names.items() if v in cfg["classes"]] or None
        self.samples = 0
        self.total_ms = 0.
        self.torch = torch
        state.update(status="Loaded")

    def detect(self, frame):
        params = dict(device=self.info["device"], imgsz=self.cfg["image_size"],
                      conf=self.cfg["confidence"], iou=self.cfg["iou"], verbose=False)
        t = perf_counter()
        try:
            return self._infer(frame,params,t)
        except RuntimeError as error:
            if not self.info["device"].startswith("cuda") or not any(
                word in str(error).lower() for word in ("cuda","cudnn","out of memory","kernel image")
            ):
                raise
        self.detector = self.pose = None
        self.torch.cuda.empty_cache()
        self.detector = copy.deepcopy(template(self.cfg["detector"]))
        self.pose = copy.deepcopy(template("yolo11n-pose.pt")) if self.cfg["pose"] else None
        self.info.update(device="cpu",fallback=True)
        state.update(self.info)
        params["device"] = "cpu"
        return self._infer(frame,params,t)

    def _infer(self,frame,params,t):
        with self.torch.inference_mode():
            result = self.detector.predict(frame, classes=self.ids, **params)[0]
            pose = None
            if self.pose and self.samples % self.cfg["pose_every_samples"] == 0 and 0 in result.boxes.cls.tolist():
                pose = self.pose.predict(frame, **params)[0]
        self.samples += 1
        self.total_ms += (perf_counter()-t)*1000
        self.info["inference_ms"] = round(self.total_ms/self.samples, 2)
        return result, pose

    def close(self):
        self.detector = self.pose = None
        if self.info["device"].startswith("cuda"):
            self.torch.cuda.empty_cache()
        state.update(status="Weights cached")
