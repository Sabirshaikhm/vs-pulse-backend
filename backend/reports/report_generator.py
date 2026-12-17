"""Rule-based report generator, CSV/JSON exporter, and local telemetry answers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from backend.reports import analytics
from backend import config_manager
from backend.storage import data_manager, notification_manager


def build_rule_based_report(video_id: str | None = None) -> dict[str, Any]:
    """Build a deterministic rule-based analytical report using Python and Pandas."""
    videos_df = data_manager.load_csv("videos")
    if video_id:
        video = data_manager.get_video(video_id)
        target_videos = [video] if video else []
    else:
        target_videos = videos_df.fillna("").to_dict(orient="records") if not videos_df.empty else []

    metrics_df = analytics.get_motion_over_time(video_id)
    brightness_df = analytics.get_brightness_analysis(video_id)
    history_df = analytics.get_processing_history(video_id)
    events_df = data_manager.load_csv("motion_events")
    if video_id and not events_df.empty:
        events_df = events_df[events_df["video_id"].astype(str) == str(video_id)]

    motion_stats: dict[str, Any] = {
        "frames_analyzed": int(len(metrics_df)),
        "avg_motion_percent": 0.0,
        "median_motion_percent": 0.0,
        "max_motion_percent": 0.0,
        "std_motion_percent": 0.0,
        "peak_timestamp": "N/A",
        "avg_brightness": 0.0,
        "min_brightness": 0.0,
        "max_brightness": 0.0,
    }
    if not metrics_df.empty:
        m_vals = pd.to_numeric(metrics_df["motion_percent"], errors="coerce").fillna(0)
        peak_idx = int(m_vals.idxmax())
        motion_stats.update(
            {
                "avg_motion_percent": round(float(m_vals.mean()), 2),
                "median_motion_percent": round(float(m_vals.median()), 2),
                "max_motion_percent": round(float(m_vals.max()), 2),
                "std_motion_percent": round(float(m_vals.std(ddof=0)), 2),
                "peak_timestamp": str(metrics_df.loc[peak_idx, "timestamp_str"]),
            }
        )
    if not brightness_df.empty:
        motion_stats.update(
            {
                "avg_brightness": round(float(brightness_df["avg_brightness"].mean()), 2),
                "min_brightness": round(float(brightness_df["min_brightness"].min()), 2),
                "max_brightness": round(float(brightness_df["max_brightness"].max()), 2),
            }
        )

    total_processing_sec = (
        round(float(history_df["processing_duration_sec"].sum()), 2)
        if not history_df.empty
        else 0.0
    )

    severity_counts = (
        events_df["severity"].astype(str).value_counts().to_dict()
        if not events_df.empty
        else {}
    )

    observations: list[str] = []
    if not target_videos:
        observations.append("No CCTV video data available yet. Upload and process a video to generate metrics.")
    elif motion_stats["frames_analyzed"] == 0:
        observations.append("Video(s) uploaded, but OpenCV processing has not been executed yet.")
    else:
        if motion_stats["max_motion_percent"] >= 15.0:
            observations.append(
                f"High motion spike recorded ({motion_stats['max_motion_percent']}%) at {motion_stats['peak_timestamp']}."
            )
        elif motion_stats["avg_motion_percent"] >= 3.0:
            observations.append(
                f"Moderate continuous activity observed (average motion {motion_stats['avg_motion_percent']}%)."
            )
        else:
            observations.append(
                f"Scene remained largely static (average motion {motion_stats['avg_motion_percent']}%)."
            )

        if motion_stats["avg_brightness"] < 55.0:
            observations.append(
                f"Low ambient illumination detected (mean luminance {motion_stats['avg_brightness']}/255)."
            )
        elif motion_stats["avg_brightness"] > 200.0:
            observations.append(
                f"High exposure / bright lighting detected (mean luminance {motion_stats['avg_brightness']}/255)."
            )
        else:
            observations.append(
                f"Balanced scene illumination measured (mean luminance {motion_stats['avg_brightness']}/255)."
            )

    vision_results = {}
    for item in target_videos:
        clip_id = item["video_id"]
        ai = (data_manager.load_processing_summary_json(clip_id) or {}).get("vision")
        if ai:
            vision_results[clip_id] = {
                "peak": ai["peak"], "latest": ai["latest"], "activities": ai["activities"],
                "classes": sorted({track["label"] for track in ai["tracks"]}),
            }
    report: dict[str, Any] = {
        "vision_results": vision_results,
        "report_type": "Rule-Based Analytical Report (Not AI-Generated)",
        "ai_integration_status": "Local vision results where available; rule-based narrative",
        "generated_at": config_manager.utc_now_iso(),
        "scope": f"Video {video_id}" if video_id else "All Uploaded Videos",
        "video_information": target_videos,
        "processing_statistics": {
            "total_runs": int(len(history_df)),
            "total_processing_duration_sec": total_processing_sec,
            "completed_runs": int((history_df["status"].astype(str) == "Completed").sum())
            if not history_df.empty
            else 0,
            "failed_runs": int((history_df["status"].astype(str) == "Failed").sum())
            if not history_df.empty
            else 0,
        },
        "motion_analysis": motion_stats,
        "event_summary": {
            "total_motion_events": int(len(events_df)),
            "severity_breakdown": severity_counts,
        },
        "rule_based_observations": observations,
        "ai_provider_note": "Local rule-based summaries from saved video telemetry.",
    }
    return report


def export_report_json(report: dict[str, Any], prefix: str = "visionpulse_report") -> tuple[Path, str]:
    """Save report to data/exports/ as JSON and return path and serialized string."""
    config_manager.ensure_directories()
    stamp = config_manager.utc_now_iso().replace(":", "-").replace("T", "_").rstrip("Z")
    out_path = config_manager.EXPORTS_DIR / f"{prefix}_{stamp}.json"
    content = json.dumps(report, indent=2, default=str)
    out_path.write_text(content, encoding="utf-8")
    notification_manager.add_notification(
        category="Export Completed",
        title="JSON Report Exported",
        message=f"Saved rule-based JSON report to {out_path.name}.",
        level="success",
    )
    data_manager.log_activity(
        event_type="Export Completed",
        message=f"Exported JSON report '{out_path.name}'.",
        details=f"Scope={report.get('scope', '')}",
    )
    return out_path, content


def export_report_csv(report: dict[str, Any], prefix: str = "visionpulse_report") -> tuple[Path, str]:
    """Flatten rule-based report metrics into a CSV file in data/exports/."""
    config_manager.ensure_directories()
    stamp = config_manager.utc_now_iso().replace(":", "-").replace("T", "_").rstrip("Z")
    out_path = config_manager.EXPORTS_DIR / f"{prefix}_{stamp}.csv"

    rows: list[dict[str, Any]] = []
    videos = report.get("video_information") or [{}]
    motion = report.get("motion_analysis", {})
    proc = report.get("processing_statistics", {})
    ev = report.get("event_summary", {})
    for vid in videos:
        vision = report.get("vision_results", {}).get(vid.get("video_id"), {})
        rows.append(
            {
                "report_type": report.get("report_type", ""),
                "generated_at": report.get("generated_at", ""),
                "video_id": vid.get("video_id", "ALL"),
                "filename": vid.get("original_filename", "ALL"),
                "peak_occupancy": vision.get("peak", ""),
                "last_occupancy": vision.get("latest", ""),
                "tracked_classes": ", ".join(vision.get("classes", [])),
                "activity_samples": json.dumps(vision["activities"]) if vision else "",
                "resolution": vid.get("resolution", ""),
                "fps": vid.get("fps", ""),
                "duration_sec": vid.get("duration_sec", ""),
                "status": vid.get("status", ""),
                "frames_analyzed": motion.get("frames_analyzed", 0),
                "avg_motion_percent": motion.get("avg_motion_percent", 0.0),
                "max_motion_percent": motion.get("max_motion_percent", 0.0),
                "peak_timestamp": motion.get("peak_timestamp", "N/A"),
                "avg_brightness": motion.get("avg_brightness", 0.0),
                "total_motion_events": ev.get("total_motion_events", 0),
                "total_processing_duration_sec": proc.get("total_processing_duration_sec", 0.0),
                "observations": " | ".join(report.get("rule_based_observations", [])),
            }
        )

    csv_text = pd.DataFrame(rows).to_csv(index=False)
    out_path.write_text(csv_text, encoding="utf-8")
    notification_manager.add_notification(
        category="Export Completed",
        title="CSV Report Exported",
        message=f"Saved rule-based CSV report to {out_path.name}.",
        level="success",
    )
    data_manager.log_activity(
        event_type="Export Completed",
        message=f"Exported CSV report '{out_path.name}'.",
        details=f"Scope={report.get('scope', '')}",
    )
    return out_path, csv_text


def answer_rule_based_question(question: str, video_id: str | None = None) -> str:
    """Answer user telemetry questions deterministically without generative AI."""
    q = (question or "").strip().lower()
    if not q:
        return "Please enter a question about your uploaded CCTV videos or motion telemetry."

    video = data_manager.get_video(video_id) if video_id else None
    if video is None:
        videos_df = data_manager.list_videos()
        if not videos_df.empty:
            video = videos_df.iloc[0].fillna("").to_dict()

    if video is None:
        return (
            "No CCTV videos are currently uploaded. Go to **CCTV Monitoring** to upload a video, "
            "then ask about its duration, resolution, FPS, or motion statistics.\n\n"
            "_Note: Answers use local rules and saved analysis results._"
        )

    vid_id = str(video["video_id"])
    name = str(video.get("original_filename", vid_id))
    report = build_rule_based_report(vid_id)
    motion = report["motion_analysis"]
    events_count = report["event_summary"]["total_motion_events"]

    if any(k in q for k in ("people", "person", "occupancy", "object", "laptop", "chair", "bag", "fall", "activity")):
        ai = report["vision_results"].get(vid_id)
        if not ai:
            return "Run AI analysis in People Detection first for this clip."
        labels = ", ".join(ai["classes"]) or "none"
        counts = ", ".join(f"{k}: {v}" for k, v in ai["activities"].items()) or "none"
        return (
            f"**{name}** - Peak occupancy: {ai['peak']}, last sample: {ai['latest']}. "
            f"Tracked classes: {labels}. Activity estimates (person samples): {counts}."
        )

    parts: list[str] = [f"**Rule-Based Telemetry Answer for `{name}`:**"]
    matched = False

    if any(k in q for k in ("duration", "long", "length", "time")):
        parts.append(f"- **Duration:** `{video.get('duration_sec', 0)} seconds` ({video.get('frame_count', 0)} total frames)")
        matched = True

    if any(k in q for k in ("resolution", "size", "width", "height", "dimension")):
        size_mb = round(float(video.get("file_size_bytes", 0)) / (1024 * 1024), 2)
        parts.append(f"- **Resolution:** `{video.get('resolution', 'N/A')}` | **File Size:** `{size_mb} MB`")
        matched = True

    if any(k in q for k in ("fps", "frame rate", "frames")):
        parts.append(f"- **Frame Rate:** `{video.get('fps', 0)} FPS` | **Total Frames:** `{video.get('frame_count', 0)}`")
        matched = True

    if any(k in q for k in ("motion", "activity", "event", "peak", "spike", "brightness", "light", "summary", "summarize", "status")):
        if motion["frames_analyzed"] == 0:
            parts.append("- **Motion Telemetry:** Not processed yet. Click **Process Video** on the CCTV Monitoring page.")
        else:
            parts.append(
                f"- **Motion Stats:** Avg `{motion['avg_motion_percent']}%`, Peak `{motion['max_motion_percent']}%` "
                f"at `{motion['peak_timestamp']}`, Events Detected: `{events_count}`"
            )
            parts.append(
                f"- **Brightness:** Mean `{motion['avg_brightness']}`, Range `{motion['min_brightness']} - {motion['max_brightness']}`"
            )
        matched = True

    if not matched:
        parts.append(
            f"- **Overview:** `{video.get('resolution', 'N/A')}`, `{video.get('fps', 0)} FPS`, "
            f"`{video.get('duration_sec', 0)}s`, Status: `{video.get('status', 'Uploaded')}`"
        )
        if motion["frames_analyzed"] > 0:
            parts.append(
                f"- **Motion:** Avg `{motion['avg_motion_percent']}%`, Peak `{motion['max_motion_percent']}%`, "
                f"Events: `{events_count}`"
            )

    parts.append("\n_Source: Deterministic Python/OpenCV/Pandas backend (Generative AI integration pending)._")
    return "\n".join(parts)
