"""Configuration, paths, and JSON state management for VisionPulse."""

from __future__ import annotations

import copy
from backend.ai.options import validate
from backend import database
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import dotenv_values

BASE_DIR = Path(__file__).resolve().parents[1]


def _data_directory() -> Path:
    values = dotenv_values(BASE_DIR / ".env", interpolate=False)
    location = os.getenv("VISIONPULSE_DATA_DIR", values.get("VISIONPULSE_DATA_DIR"))
    path = (BASE_DIR / ((location or "").strip() or "data")).resolve()
    if path == BASE_DIR or path in BASE_DIR.parents:
        raise ValueError("VISIONPULSE_DATA_DIR must point to a dedicated data directory.")
    return path


DATA_DIR = _data_directory()
UPLOADS_DIR = DATA_DIR / "uploads"
PROCESSED_DIR = DATA_DIR / "processed"
EXPORTS_DIR = DATA_DIR / "exports"

SETTINGS_PATH = DATA_DIR / "settings.json"
APP_STATE_PATH = DATA_DIR / "app_state.json"
NOTIFICATIONS_PATH = DATA_DIR / "notifications.json"

RESOLUTION_OPTIONS: dict[str, tuple[int, int] | None] = {
    "Original": None,
    "720p (1280x720)": (1280, 720),
    "480p (854x480)": (854, 480),
    "360p (640x360)": (640, 360),
}

DEFAULT_SETTINGS: dict[str, Any] = {
    "theme_accent": "Aurora",
    "reduced_motion": False,
    "frame_sampling_rate": 2,
    "motion_sensitivity": 25,
    "min_contour_area": 500,
    "high_motion_threshold": 12.0,
    "motion_algorithm": "Frame Differencing",
    "processing_resolution": "720p (1280x720)",
    "preview_default_mode": "Side-by-Side",
    "autoplay_preview": False,
    "export_format": "Both",
    "notifications_enabled": True,
    "alert_on_upload": True,
    "alert_on_processing": True,
    "alert_on_high_motion": True,
    "alert_on_export": True,
    "updated_at": "",
}

DEFAULT_APP_STATE: dict[str, Any] = {
    "selected_video_id": "",
    "last_processed_video_id": "",
    "last_updated": "",
}


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def ensure_directories() -> None:
    """Create all required local data directories if missing."""
    for folder in (DATA_DIR, UPLOADS_DIR, PROCESSED_DIR, EXPORTS_DIR):
        folder.mkdir(parents=True, exist_ok=True)


def _read_json_safe(path: Path, fallback: dict[str, Any]) -> dict[str, Any]:
    """Read a JSON object safely, returning a deep copy of fallback on error."""
    ensure_directories()
    if database.enabled() and path in (SETTINGS_PATH, APP_STATE_PATH):
        return {**copy.deepcopy(fallback), **(database.read_state(path.stem) or {})}
    if not path.is_file():
        return copy.deepcopy(fallback)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            merged = copy.deepcopy(fallback)
            merged.update(data)
            return merged
    except (OSError, json.JSONDecodeError):
        pass
    return copy.deepcopy(fallback)


def _write_json_safe(path: Path, payload: dict[str, Any]) -> None:
    """Write a JSON dictionary atomically with UTF-8 encoding."""
    ensure_directories()
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if database.enabled() and path in (SETTINGS_PATH, APP_STATE_PATH):
        database.save_state(path.stem,payload)
    tmp_path.replace(path)


def load_settings() -> dict[str, Any]:
    """Load persisted settings from data/settings.json, creating defaults if absent."""
    settings = _read_json_safe(SETTINGS_PATH, DEFAULT_SETTINGS)
    if not SETTINGS_PATH.is_file() or (database.enabled() and database.read_state("settings") is None):
        settings["updated_at"] = utc_now_iso()
        _write_json_safe(SETTINGS_PATH, settings)
    return settings


def save_settings(new_settings: dict[str, Any]) -> dict[str, Any]:
    """Validate, merge, and persist application settings to data/settings.json."""
    merged = load_settings()
    merged.update(new_settings)
    merged["vision"] = validate(merged.get("vision"))
    merged["frame_sampling_rate"] = max(1, min(15, int(merged.get("frame_sampling_rate", 2))))
    merged["motion_sensitivity"] = max(5, min(100, int(merged.get("motion_sensitivity", 25))))
    merged["min_contour_area"] = max(100, min(10000, int(merged.get("min_contour_area", 500))))
    merged["high_motion_threshold"] = max(
        1.0, min(80.0, float(merged.get("high_motion_threshold", 12.0)))
    )
    if merged.get("processing_resolution") not in RESOLUTION_OPTIONS:
        merged["processing_resolution"] = DEFAULT_SETTINGS["processing_resolution"]
    merged["updated_at"] = utc_now_iso()
    _write_json_safe(SETTINGS_PATH, merged)
    return merged


def reset_settings() -> dict[str, Any]:
    """Restore default settings and persist to data/settings.json."""
    defaults = copy.deepcopy(DEFAULT_SETTINGS)
    defaults["updated_at"] = utc_now_iso()
    _write_json_safe(SETTINGS_PATH, defaults)
    return defaults


def load_app_state() -> dict[str, Any]:
    """Load persisted local application state JSON."""
    return _read_json_safe(APP_STATE_PATH, DEFAULT_APP_STATE)


def save_app_state(updates: dict[str, Any]) -> dict[str, Any]:
    """Update and persist local application state JSON."""
    state = load_app_state()
    state.update(updates)
    state["last_updated"] = utc_now_iso()
    _write_json_safe(APP_STATE_PATH, state)
    return state


def clear_storage_directories() -> dict[str, int]:
    """Remove all uploaded, processed, and exported files safely."""
    ensure_directories()
    removed = {"uploads": 0, "processed": 0, "exports": 0}
    for key, folder in (
        ("uploads", UPLOADS_DIR),
        ("processed", PROCESSED_DIR),
        ("exports", EXPORTS_DIR),
    ):
        for item in folder.iterdir():
            try:
                if item.is_file() or item.is_symlink():
                    item.unlink()
                    removed[key] += 1
                elif item.is_dir():
                    shutil.rmtree(item)
                    removed[key] += 1
            except OSError:
                pass
    return removed
