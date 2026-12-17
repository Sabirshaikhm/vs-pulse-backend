"""Persistent JSON notification manager for VisionPulse."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

from backend import config_manager, database

VALID_LEVELS = ("success", "info", "warning", "error")

NOTIFICATION_CATEGORIES = (
    "Review events",
    "Successful Video Upload",
    "Unsupported File",
    "Invalid Video",
    "Processing Started",
    "Processing Completed",
    "Processing Failed",
    "High Motion Level",
    "Export Completed",
)


def _notifications_path() -> Path:
    return config_manager.NOTIFICATIONS_PATH


def _load_raw() -> list[dict[str, Any]]:
    config_manager.ensure_directories()
    path = _notifications_path()
    if database.enabled():
        return database.rows("notifications")
    if not path.is_file():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            return [item for item in payload if isinstance(item, dict)]
    except (OSError, json.JSONDecodeError):
        pass
    return []


def _save_raw(items: list[dict[str, Any]]) -> None:
    config_manager.ensure_directories()
    path = _notifications_path()
    tmp_path = path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(items, indent=2), encoding="utf-8")
    if database.enabled():
        database.save_notifications(items)
    tmp_path.replace(path)


def _should_notify(category: str, settings: dict[str, Any]) -> bool:
    if not settings.get("notifications_enabled", True):
        return False
    if category in ("Successful Video Upload", "Unsupported File", "Invalid Video"):
        return bool(settings.get("alert_on_upload", True))
    if category in ("Processing Started", "Processing Completed", "Processing Failed"):
        return bool(settings.get("alert_on_processing", True))
    if category == "High Motion Level":
        return bool(settings.get("alert_on_high_motion", True))
    if category == "Export Completed":
        return bool(settings.get("alert_on_export", True))
    return True


def add_notification(
    category: str,
    title: str,
    message: str,
    level: str = "info",
    video_id: str = "",
) -> dict[str, Any] | None:
    """Append a notification to persistent JSON storage if enabled in settings."""
    settings = config_manager.load_settings()
    if not _should_notify(category, settings):
        return None

    clean_level = level if level in VALID_LEVELS else "info"
    entry: dict[str, Any] = {
        "id": uuid.uuid4().hex[:12],
        "category": category,
        "title": title,
        "message": message,
        "level": clean_level,
        "video_id": video_id,
        "read": False,
        "timestamp": config_manager.utc_now_iso(),
    }
    items = _load_raw()
    items.insert(0, entry)
    _save_raw(items[:250])
    return entry


def get_notifications(
    level_filter: str | None = None,
    category_filter: str | None = None,
    unread_only: bool = False,
) -> list[dict[str, Any]]:
    """Return notifications sorted newest-first with optional filters."""
    items = _load_raw()
    results: list[dict[str, Any]] = []
    for item in items:
        if level_filter and level_filter != "All" and item.get("level") != level_filter.lower():
            continue
        if category_filter and category_filter != "All" and item.get("category") != category_filter:
            continue
        if unread_only and item.get("read", False):
            continue
        results.append(item)
    return results


def get_unread_count() -> int:
    """Count unread notifications."""
    return sum(1 for item in _load_raw() if not item.get("read", False))


def mark_as_read(notification_id: str) -> bool:
    """Mark a single notification as read."""
    items = _load_raw()
    changed = False
    for item in items:
        if item.get("id") == notification_id and not item.get("read", False):
            item["read"] = True
            changed = True
            break
    if changed:
        _save_raw(items)
    return changed


def mark_all_as_read() -> int:
    """Mark all notifications as read and return updated count."""
    items = _load_raw()
    updated = 0
    for item in items:
        if not item.get("read", False):
            item["read"] = True
            updated += 1
    if updated:
        _save_raw(items)
    return updated


def clear_notifications() -> None:
    """Clear all stored notifications."""
    _save_raw([])


def remove_video_notifications(video_id):
    _save_raw([item for item in _load_raw() if item.get("video_id") != video_id])
