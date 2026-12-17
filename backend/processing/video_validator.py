"""Video validation and safe upload ingestion for VisionPulse."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2

from backend import config_manager
from backend.storage import data_manager, notification_manager

SUPPORTED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}


@dataclass
class ValidationResult:
    """Structured outcome from validating an uploaded CCTV video."""

    is_valid: bool
    error_code: str = ""
    message: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


def _decode_fourcc(fourcc_val: float) -> str:
    code = int(fourcc_val) if fourcc_val and not math.isnan(fourcc_val) else 0
    if code <= 0:
        return "unknown"
    chars = [chr((code >> (8 * i)) & 0xFF) for i in range(4)]
    text = "".join(ch if 32 <= ord(ch) <= 126 else "" for ch in chars).strip()
    return text or "unknown"


def validate_video_file(file_path: Path) -> ValidationResult:
    """Validate an on-disk video file using OpenCV and extract technical metadata."""
    if not file_path.is_file():
        return ValidationResult(
            is_valid=False,
            error_code="missing_file",
            message=f"Video file not found: {file_path.name}",
        )

    if file_path.stat().st_size == 0:
        return ValidationResult(
            is_valid=False,
            error_code="empty_file",
            message="Uploaded file is empty (0 bytes).",
        )

    ext = file_path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        return ValidationResult(
            is_valid=False,
            error_code="unsupported_format",
            message=(
                f"Unsupported format '{ext}'. Supported containers: "
                f"{', '.join(sorted(SUPPORTED_EXTENSIONS))}."
            ),
        )

    cap: cv2.VideoCapture | None = None
    try:
        cap = cv2.VideoCapture(str(file_path))
        if not cap.isOpened():
            return ValidationResult(
                is_valid=False,
                error_code="corrupted_video",
                message="OpenCV could not open the video stream. The file may be corrupted or missing a decoder.",
            )

        ret, first_frame = cap.read()
        if not ret or first_frame is None or first_frame.size == 0:
            return ValidationResult(
                is_valid=False,
                error_code="no_readable_frames",
                message="Video container opened, but no decodable frames were found.",
            )

        height, width = first_frame.shape[:2]
        prop_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or width)
        prop_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or height)
        final_w = prop_width if prop_width > 0 else width
        final_h = prop_height if prop_height > 0 else height

        raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        fps_estimated = False
        if math.isnan(raw_fps) or math.isinf(raw_fps) or raw_fps <= 0.1 or raw_fps > 240.0:
            fps = 25.0
            fps_estimated = True
        else:
            fps = round(raw_fps, 2)

        raw_frames = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        if math.isnan(raw_frames) or raw_frames <= 0:
            counted = 1
            while counted < 50000:
                ok, _ = cap.read()
                if not ok:
                    break
                counted += 1
            frame_count = counted
        else:
            frame_count = int(raw_frames)

        duration_sec = round(frame_count / fps, 2) if fps > 0 else 0.0
        codec = _decode_fourcc(cap.get(cv2.CAP_PROP_FOURCC))

        metadata = {
            "width": final_w,
            "height": final_h,
            "resolution": f"{final_w}x{final_h}",
            "fps": fps,
            "fps_estimated": fps_estimated,
            "frame_count": frame_count,
            "duration_sec": duration_sec,
            "codec": codec,
        }
        return ValidationResult(
            is_valid=True,
            message="Video validated successfully.",
            metadata=metadata,
        )
    except Exception as exc:
        return ValidationResult(
            is_valid=False,
            error_code="validation_exception",
            message=f"Unexpected error while validating video: {exc}",
        )
    finally:
        if cap is not None:
            cap.release()


def ingest_uploaded_video(original_filename: str, payload: bytes) -> dict[str, Any]:
    """Validate uploaded video bytes, prevent duplicates/traversal, save locally, and log events."""
    config_manager.ensure_directories()
    safe_name = data_manager.sanitize_filename(original_filename)
    ext = Path(original_filename or "").suffix.lower()

    if not payload:
        msg = f"Upload rejected: '{safe_name}' is empty (0 bytes)."
        notification_manager.add_notification(
            category="Invalid Video",
            title="Empty Video Upload",
            message=msg,
            level="error",
        )
        return {"ok": False, "is_duplicate": False, "message": msg}

    if ext not in SUPPORTED_EXTENSIONS:
        msg = (
            f"Unsupported file '{Path(original_filename).name}'. "
            f"Allowed formats: MP4, AVI, MOV, MKV."
        )
        notification_manager.add_notification(
            category="Unsupported File",
            title="Unsupported Video Format",
            message=msg,
            level="warning",
        )
        return {"ok": False, "is_duplicate": False, "message": msg}

    file_hash = data_manager.compute_bytes_sha256(payload)
    existing = data_manager.find_video_by_hash(file_hash)
    if existing is not None:
        config_manager.save_app_state({"selected_video_id": existing["video_id"]})
        return {
            "ok": True,
            "is_duplicate": True,
            "video": existing,
            "message": f"Video '{existing['original_filename']}' is already uploaded (duplicate skipped).",
        }

    target_path = config_manager.UPLOADS_DIR / f"{file_hash[:8]}_{safe_name}"
    target_path.write_bytes(payload)

    validation = validate_video_file(target_path)
    if not validation.is_valid:
        try:
            target_path.unlink(missing_ok=True)
        except OSError:
            pass
        notification_manager.add_notification(
            category="Invalid Video",
            title="Invalid or Corrupted Video",
            message=f"{safe_name}: {validation.message}",
            level="error",
        )
        data_manager.log_activity(
            event_type="Processing Error",
            filename=safe_name,
            message=f"Upload validation failed for '{safe_name}'.",
            details=validation.message,
        )
        return {"ok": False, "is_duplicate": False, "message": validation.message}

    record = data_manager.register_video(
        original_filename=original_filename,
        saved_path=target_path,
        file_hash=file_hash,
        file_size_bytes=len(payload),
        metadata=validation.metadata,
    )

    fps_note = " (FPS estimated)" if validation.metadata.get("fps_estimated") else ""
    data_manager.log_activity(
        event_type="Video Uploaded",
        video_id=record["video_id"],
        filename=record["original_filename"],
        message=(
            f"Uploaded '{record['original_filename']}' "
            f"({record['resolution']}, {record['fps']} FPS{fps_note}, {record['duration_sec']}s)."
        ),
        details=f"SHA256={file_hash[:12]} | Size={len(payload)} bytes",
    )
    notification_manager.add_notification(
        category="Successful Video Upload",
        title="Video Uploaded",
        message=f"'{record['original_filename']}' validated ({record['resolution']}, {record['duration_sec']}s).",
        level="success",
        video_id=record["video_id"],
    )
    return {
        "ok": True,
        "is_duplicate": False,
        "video": record,
        "message": f"Uploaded '{record['original_filename']}' successfully.",
    }
