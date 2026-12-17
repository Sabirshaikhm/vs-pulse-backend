"""Fetch verified model weights once, outside the processing loop."""
import hashlib
from urllib.request import urlopen

from pathlib import Path

MODELS = Path(__file__).resolve().parents[1] / "models"

WEIGHTS = {
    "yolov8n.pt": "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36",
    "yolo11n.pt": "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1",
    "yolo11n-pose.pt": "869e83fcdffdc7371fa4e34cd8e51c838cc729571d1635e5141e3075e9319dc0",
}

def install():
    MODELS.mkdir(exist_ok=True)
    for name, digest in WEIGHTS.items():
        path = MODELS / name
        if not path.exists():
            with urlopen(f"https://github.com/ultralytics/assets/releases/download/v8.3.0/{name}", timeout=120) as response:
                data = response.read()
        else:
            data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch for {name}")
        if not path.exists():
            tmp = path.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.replace(path)
        print(f"Verified {name}")


if __name__ == "__main__":
    try:
        install()
    except (OSError, ValueError) as error:
        raise SystemExit(f"Model setup failed: {error}. Check storage and network, then retry.") from None
