"""Pandas and NumPy analytics engine for VisionPulse charts and KPIs."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from backend.storage import data_manager


def get_overview_kpis() -> dict[str, Any]:
    """Compute real backend KPIs for the Overview dashboard."""
    videos_df = data_manager.load_csv("videos")
    metrics_df = data_manager.load_csv("frame_metrics")
    history_df = data_manager.load_csv("processing_history")
    events_df = data_manager.load_csv("motion_events")

    total_videos = int(len(videos_df))
    processed_videos = (
        int((videos_df["status"].astype(str) == "Processed").sum())
        if not videos_df.empty
        else 0
    )
    total_frames_analyzed = int(len(metrics_df))
    total_motion_events = int(len(events_df))

    avg_motion = 0.0
    max_motion = 0.0
    avg_brightness = 0.0
    if not metrics_df.empty:
        motion_series = pd.to_numeric(metrics_df["motion_percent"], errors="coerce").dropna()
        bright_series = pd.to_numeric(metrics_df["avg_brightness"], errors="coerce").dropna()
        if not motion_series.empty:
            avg_motion = round(float(np.mean(motion_series)), 2)
            max_motion = round(float(np.max(motion_series)), 2)
        if not bright_series.empty:
            avg_brightness = round(float(np.mean(bright_series)), 2)

    last_run: dict[str, Any] | None = None
    if not history_df.empty:
        last_run = history_df.iloc[-1].fillna("").to_dict()

    occupancy = {}
    if last_run:
        summary = data_manager.load_processing_summary_json(last_run["video_id"]) or {}
        if summary.get("vision"):
            occupancy["last_occupancy"] = summary["vision"]["latest"]
    return {
        **occupancy,
        "total_videos": total_videos,
        "processed_videos": processed_videos,
        "total_frames_analyzed": total_frames_analyzed,
        "total_motion_events": total_motion_events,
        "avg_motion_percent": avg_motion,
        "max_motion_percent": max_motion,
        "avg_brightness": avg_brightness,
        "last_run": last_run,
    }


def get_motion_over_time(video_id: str | None = None) -> pd.DataFrame:
    """Return frame-level motion telemetry filtered optionally by video_id."""
    df = data_manager.load_csv("frame_metrics")
    if df.empty:
        return df
    if video_id:
        df = df[df["video_id"].astype(str) == str(video_id)]
    if df.empty:
        return df
    df = df.copy()
    for col in ("frame_index", "timestamp_sec", "motion_percent", "contour_count", "avg_brightness"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    return df.sort_values(by=["video_id", "frame_index"]).reset_index(drop=True)


def get_brightness_analysis(video_id: str | None = None) -> pd.DataFrame:
    """Return frame brightness (mean/min/max) telemetry filtered optionally by video_id."""
    df = data_manager.load_csv("frame_metrics")
    if df.empty:
        return df
    if video_id:
        df = df[df["video_id"].astype(str) == str(video_id)]
    if df.empty:
        return df
    df = df.copy()
    for col in ("frame_index", "timestamp_sec", "avg_brightness", "min_brightness", "max_brightness"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    return df.sort_values(by=["video_id", "frame_index"]).reset_index(drop=True)


def get_processing_history(video_id: str | None = None) -> pd.DataFrame:
    """Return processing run history sorted newest-first."""
    df = data_manager.load_csv("processing_history")
    if df.empty:
        return df
    if video_id:
        df = df[df["video_id"].astype(str) == str(video_id)]
    if df.empty:
        return df
    df = df.copy()
    for col in ("processing_duration_sec", "frames_total", "frames_sampled", "avg_motion_percent", "max_motion_percent"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    return df.sort_values(by="started_at", ascending=False).reset_index(drop=True)


def get_processing_statistics() -> pd.DataFrame:
    """Aggregate processing counts and average run durations by status."""
    df = data_manager.load_csv("processing_history")
    if df.empty:
        return pd.DataFrame(columns=["status", "run_count", "avg_duration_sec", "total_frames"])
    df = df.copy()
    df["processing_duration_sec"] = pd.to_numeric(df["processing_duration_sec"], errors="coerce").fillna(0)
    df["frames_total"] = pd.to_numeric(df["frames_total"], errors="coerce").fillna(0)
    grouped = (
        df.groupby("status", as_index=False)
        .agg(
            run_count=("run_id", "count"),
            avg_duration_sec=("processing_duration_sec", "mean"),
            total_frames=("frames_total", "sum"),
        )
    )
    grouped["avg_duration_sec"] = grouped["avg_duration_sec"].round(2)
    return grouped


def get_motion_event_distribution(video_id: str | None = None) -> pd.DataFrame:
    """Count detected motion events grouped by severity."""
    df = data_manager.load_csv("motion_events")
    if df.empty:
        return pd.DataFrame(columns=["severity", "event_count", "avg_motion_percent"])
    if video_id:
        df = df[df["video_id"].astype(str) == str(video_id)]
    if df.empty:
        return pd.DataFrame(columns=["severity", "event_count", "avg_motion_percent"])
    df = df.copy()
    df["motion_percent"] = pd.to_numeric(df["motion_percent"], errors="coerce").fillna(0)
    grouped = (
        df.groupby("severity", as_index=False)
        .agg(
            event_count=("event_id", "count"),
            avg_motion_percent=("motion_percent", "mean"),
        )
    )
    grouped["avg_motion_percent"] = grouped["avg_motion_percent"].round(2)
    return grouped


def get_video_duration_comparison() -> pd.DataFrame:
    """Return comparison dataset across all uploaded videos."""
    df = data_manager.load_csv("videos")
    if df.empty:
        return df
    df = df.copy()
    for col in ("duration_sec", "fps", "frame_count", "avg_motion_percent", "max_motion_percent", "motion_event_count"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    return df.sort_values(by="uploaded_at", ascending=False).reset_index(drop=True)


def get_activity_timeline(
    event_type: str | None = None,
    video_id: str | None = None,
    search_query: str = "",
) -> pd.DataFrame:
    """Return filtered chronological activity logs sorted newest-first."""
    df = data_manager.load_csv("activity_logs")
    if df.empty:
        return df
    if event_type and event_type != "All":
        df = df[df["event_type"].astype(str) == event_type]
    if video_id and video_id != "All":
        df = df[df["video_id"].astype(str) == str(video_id)]
    if search_query.strip():
        q = search_query.strip().lower()
        mask = (
            df["message"].astype(str).str.lower().str.contains(q, regex=False)
            | df["filename"].astype(str).str.lower().str.contains(q, regex=False)
            | df["details"].astype(str).str.lower().str.contains(q, regex=False)
            | df["event_type"].astype(str).str.lower().str.contains(q, regex=False)
        )
        df = df[mask]
    return df.sort_values(by="timestamp", ascending=False).reset_index(drop=True)
