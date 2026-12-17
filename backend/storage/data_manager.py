"""CSV, JSON, and Pandas data management for VisionPulse."""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from pathlib import Path
from typing import Any

import pandas as pd

from backend import config_manager, database

CSV_SCHEMAS: dict[str, list[str]] = {
    "videos": [
        "video_id",
        "filename",
        "original_filename",
        "file_hash",
        "file_path",
        "processed_path",
        "file_size_bytes",
        "duration_sec",
        "fps",
        "frame_count",
        "width",
        "height",
        "resolution",
        "codec",
        "status",
        "uploaded_at",
        "processed_at",
        "motion_event_count",
        "avg_motion_percent",
        "max_motion_percent",
        "avg_brightness",
    ],
    "frame_metrics": [
        "metric_id",
        "video_id",
        "frame_index",
        "timestamp_sec",
        "timestamp_str",
        "motion_percent",
        "motion_pixels",
        "contour_count",
        "avg_brightness",
        "min_brightness",
        "max_brightness",
        "motion_level",
    ],
    "processing_history": [
        "run_id",
        "video_id",
        "filename",
        "status",
        "started_at",
        "completed_at",
        "processing_duration_sec",
        "frames_total",
        "frames_sampled",
        "sample_rate",
        "target_resolution",
        "output_codec",
        "processed_path",
        "avg_motion_percent",
        "max_motion_percent",
        "motion_events_detected",
        "error_message",
    ],
    "motion_events": [
        "event_id",
        "video_id",
        "filename",
        "timestamp_sec",
        "timestamp_str",
        "frame_index",
        "motion_percent",
        "contour_count",
        "bbox_summary",
        "severity",
        "created_at",
    ],
    "activity_logs": [
        "log_id",
        "event_type",
        "video_id",
        "filename",
        "message",
        "details",
        "timestamp",
    ],
}


def csv_path(name: str) -> Path:
    """Return the Path for a managed CSV table."""
    if name not in CSV_SCHEMAS:
        raise ValueError(f"Unknown CSV table: {name}")
    return config_manager.DATA_DIR / f"{name}.csv"


def ensure_csv_files() -> None:
    """Initialize all managed CSV files with column headers if missing or empty."""
    config_manager.ensure_directories()
    for name, columns in CSV_SCHEMAS.items():
        path = csv_path(name)
        if not path.is_file() or path.stat().st_size == 0:
            pd.DataFrame(columns=columns).to_csv(path, index=False)


def load_csv(name: str) -> pd.DataFrame:
    """Load a managed CSV into a Pandas DataFrame with guaranteed schema columns."""
    ensure_csv_files()
    columns = CSV_SCHEMAS[name]
    if database.enabled():
        return pd.DataFrame(database.rows(name), columns=columns, dtype=object)
    path = csv_path(name)
    try:
        df = pd.read_csv(path, dtype=object, keep_default_na=False)
    except (pd.errors.EmptyDataError, OSError):
        return pd.DataFrame(columns=columns)
    for col in columns:
        if col not in df.columns:
            df[col] = ""
    return df[columns]


def save_csv(name: str, df: pd.DataFrame) -> None:
    """Write a Pandas DataFrame to a managed CSV safely."""
    ensure_csv_files()
    columns = CSV_SCHEMAS[name]
    for col in columns:
        if col not in df.columns:
            df[col] = pd.NA
    path = csv_path(name)
    tmp_path = path.with_suffix(".csv.tmp")
    df[columns].to_csv(tmp_path, index=False)
    if database.enabled():
        database.save_table(name,df[columns],columns[0])
    tmp_path.replace(path)


def sanitize_filename(filename: str) -> str:
    """Sanitize an uploaded filename to prevent directory traversal and unsafe characters."""
    base = Path(filename or "video.mp4").name
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(base).stem).strip("._-") or "cctv_clip"
    suffix = re.sub(r"[^A-Za-z0-9.]+", "", Path(base).suffix.lower())
    if not suffix.startswith("."):
        suffix = ".mp4"
    return f"{stem[:80]}{suffix}"


def compute_bytes_sha256(payload: bytes) -> str:
    """Compute SHA-256 hex digest for duplicate upload detection."""
    return hashlib.sha256(payload).hexdigest()


def find_video_by_hash(file_hash: str) -> dict[str, Any] | None:
    """Return existing video metadata row if file hash is already registered."""
    df = load_csv("videos")
    if df.empty or not file_hash:
        return None
    matches = df[df["file_hash"].astype(str) == str(file_hash)]
    if matches.empty:
        return None
    row = matches.iloc[0].to_dict()
    file_path = Path(str(row.get("file_path", "")))
    if not file_path.is_file():
        return None
    return row


def list_videos() -> pd.DataFrame:
    """Return all registered videos sorted newest-first."""
    df = load_csv("videos")
    if df.empty:
        return df
    return df.sort_values(by="uploaded_at", ascending=False).reset_index(drop=True)


def get_video(video_id: str) -> dict[str, Any] | None:
    """Retrieve a single video metadata record by video_id."""
    if not video_id:
        return None
    df = load_csv("videos")
    if df.empty:
        return None
    matches = df[df["video_id"].astype(str) == str(video_id)]
    if matches.empty:
        return None
    return matches.iloc[0].fillna("").to_dict()


def register_video(
    original_filename: str,
    saved_path: Path,
    file_hash: str,
    file_size_bytes: int,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """Insert a new video record into videos.csv and write companion JSON metadata."""
    df = load_csv("videos")
    existing = find_video_by_hash(file_hash)
    if existing is not None:
        return existing

    video_id = f"vid_{uuid.uuid4().hex[:10]}"
    record: dict[str, Any] = {
        "video_id": video_id,
        "filename": saved_path.name,
        "original_filename": Path(original_filename).name,
        "file_hash": file_hash,
        "file_path": str(saved_path),
        "processed_path": "",
        "file_size_bytes": int(file_size_bytes),
        "duration_sec": float(metadata.get("duration_sec", 0.0)),
        "fps": float(metadata.get("fps", 0.0)),
        "frame_count": int(metadata.get("frame_count", 0)),
        "width": int(metadata.get("width", 0)),
        "height": int(metadata.get("height", 0)),
        "resolution": str(metadata.get("resolution", "0x0")),
        "codec": str(metadata.get("codec", "unknown")),
        "status": "Uploaded",
        "uploaded_at": config_manager.utc_now_iso(),
        "processed_at": "",
        "motion_event_count": 0,
        "avg_motion_percent": 0.0,
        "max_motion_percent": 0.0,
        "avg_brightness": 0.0,
    }
    updated_df = pd.concat([df, pd.DataFrame([record])], ignore_index=True)
    save_csv("videos", updated_df)
    save_json_metadata(video_id, record)
    config_manager.save_app_state({"selected_video_id": video_id})
    return record


def update_video_record(video_id: str, updates: dict[str, Any]) -> None:
    """Update fields for a video in videos.csv and refresh its JSON metadata."""
    df = load_csv("videos")
    if df.empty:
        return
    mask = df["video_id"].astype(str) == str(video_id)
    if not mask.any():
        return
    for key, value in updates.items():
        if key in df.columns:
            df[key] = df[key].astype("object")
            df.loc[mask, key] = value
    save_csv("videos", df)
    updated_row = get_video(video_id)
    if updated_row is not None:
        save_json_metadata(video_id, updated_row)


def save_json_metadata(video_id: str, payload: dict[str, Any]) -> Path:
    """Persist per-video metadata in JSON."""
    config_manager.ensure_directories()
    meta_path = config_manager.UPLOADS_DIR / f"{video_id}_meta.json"
    meta_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return meta_path


def save_processing_summary_json(video_id: str, summary: dict[str, Any]) -> Path:
    """Persist a detailed processing summary JSON in data/processed/."""
    config_manager.ensure_directories()
    summary_path = config_manager.PROCESSED_DIR / f"{video_id}_summary.json"
    config_manager._write_json_safe(summary_path,summary)
    return summary_path


def load_processing_summary_json(video_id: str) -> dict[str, Any] | None:
    """Load processing summary JSON for a video if present."""
    summary_path = config_manager.PROCESSED_DIR / f"{video_id}_summary.json"
    if not summary_path.is_file():
        return None
    try:
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def replace_video_frame_metrics(video_id: str, metrics_rows: list[dict[str, Any]]) -> None:
    """Replace frame_metrics.csv rows for a video so reprocessing never duplicates records."""
    df = load_csv("frame_metrics")
    if not df.empty:
        df = df[df["video_id"].astype(str) != str(video_id)]
    if metrics_rows:
        new_df = pd.DataFrame(metrics_rows)
        df = pd.concat([df, new_df], ignore_index=True)
    save_csv("frame_metrics", df)


def replace_video_motion_events(video_id: str, event_rows: list[dict[str, Any]]) -> None:
    """Replace motion_events.csv rows for a video cleanly on reprocessing."""
    df = load_csv("motion_events")
    if not df.empty:
        df = df[df["video_id"].astype(str) != str(video_id)]
    if event_rows:
        new_df = pd.DataFrame(event_rows)
        df = pd.concat([df, new_df], ignore_index=True)
    save_csv("motion_events", df)


def append_processing_history(record: dict[str, Any]) -> None:
    """Append a processing run record to processing_history.csv."""
    df = load_csv("processing_history")
    updated = pd.concat([df, pd.DataFrame([record])], ignore_index=True)
    save_csv("processing_history", updated)


def log_activity(
    event_type: str,
    message: str,
    video_id: str = "",
    filename: str = "",
    details: str = "",
) -> dict[str, Any]:
    """Append a chronological system event to activity_logs.csv."""
    df = load_csv("activity_logs")
    row = {
        "log_id": f"log_{uuid.uuid4().hex[:10]}",
        "event_type": event_type,
        "video_id": video_id,
        "filename": filename,
        "message": message,
        "details": details,
        "timestamp": config_manager.utc_now_iso(),
    }
    updated = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    save_csv("activity_logs", updated)
    return row


def delete_video(video_id: str) -> dict[str, Any] | None:
    """Delete an uploaded video, its processed output, and associated CSV/JSON records."""
    video = get_video(video_id)
    if video is None:
        return None

    from backend.storage import sessions
    for session in sessions.history(video_id):
        sessions.remove(session["run_id"])
    for path_key in ("file_path", "processed_path"):
        raw = str(video.get(path_key, "")).strip()
        if raw:
            target = Path(raw)
            folder = config_manager.UPLOADS_DIR if path_key == "file_path" else config_manager.PROCESSED_DIR
            if target.is_file() and target.resolve().is_relative_to(folder.resolve()):
                try:
                    target.unlink()
                except OSError:
                    pass

    for extra_json in (
        config_manager.UPLOADS_DIR / f"{video_id}_meta.json",
        config_manager.PROCESSED_DIR / f"{video_id}_source.webm",
        config_manager.PROCESSED_DIR / f"{video_id}_summary.json",
    ):
        if extra_json.is_file():
            try:
                extra_json.unlink()
            except OSError:
                pass

    for table in ("videos", "frame_metrics", "motion_events", "processing_history", "activity_logs"):
        df = load_csv(table)
        if not df.empty:
            df = df[df["video_id"].astype(str) != str(video_id)]
            save_csv(table, df)

    from backend.storage import notification_manager
    notification_manager.remove_video_notifications(video_id)
    log_activity(
        event_type="File Deleted",
        message="Removed a local video and its telemetry.",
        details="Local video, processed clip, and CSV telemetry removed.",
    )
    return video


def reset_all_csvs() -> None:
    """Clear all managed CSV tables back to empty headers."""
    config_manager.ensure_directories()
    for name, columns in CSV_SCHEMAS.items():
        save_csv(name, pd.DataFrame(columns=columns))
