"""Shared isolated storage and synthetic camera footage."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from backend import api, config_manager


@pytest.fixture
def sample_video(tmp_path: Path) -> bytes:
    """Create a synthetic CCTV video with a moving bright rectangle."""
    out = tmp_path / "sample.mp4"
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
    assert writer.isOpened()
    for i in range(15):
        frame = np.full((240, 320, 3), 24, dtype=np.uint8)
        x = 20 + i * 18
        cv2.rectangle(frame, (x, 60), (x + 55, 160), (235, 220, 180), -1)
        writer.write(frame)
    writer.release()
    return out.read_bytes()


@pytest.fixture()
def isolated_data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolate all VisionPulse backend storage paths inside tmp_path."""
    monkeypatch.setenv("VISIONPULSE_STORAGE", "files")
    data_dir = tmp_path / "data"
    monkeypatch.setattr(config_manager, "DATA_DIR", data_dir)
    monkeypatch.setattr(config_manager, "UPLOADS_DIR", data_dir / "uploads")
    monkeypatch.setattr(config_manager, "PROCESSED_DIR", data_dir / "processed")
    monkeypatch.setattr(config_manager, "EXPORTS_DIR", data_dir / "exports")
    monkeypatch.setattr(config_manager, "SETTINGS_PATH", data_dir / "settings.json")
    monkeypatch.setattr(config_manager, "APP_STATE_PATH", data_dir / "app_state.json")
    monkeypatch.setattr(config_manager, "NOTIFICATIONS_PATH", data_dir / "notifications.json")
    api.bootstrap()
    return data_dir
