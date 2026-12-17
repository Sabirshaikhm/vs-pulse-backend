"""Public operations available to the local dashboard."""
import json
import re
from inspect import signature


from backend.processing import live_camera
from backend.reports import analytics, report_generator
from backend import config_manager
from backend.storage import data_manager, notification_manager
from backend.processing import video_processor

from backend.processing import jobs
from backend.storage import sessions, local_media
from backend import database
from backend.ai import models, options


def model_status():
    error = None
    try:
        settings = options.validate(config_manager.load_settings().get("vision"))
    except ValueError as exc:
        settings = options.validate()
        error = str(exc)
    info = models.device_info(settings["device"])
    return {"error_message":error, "schema":options.SCHEMA, "settings":settings, "runtime":models.state.copy(),
            "weights":{name:(models.MODELS/name).is_file() for name in models.WEIGHTS}, **info}


OPERATIONS = {
        "live_camera.start": live_camera.start,
    "live_camera.frame": live_camera.frame,
    "live_camera.stop": live_camera.stop,
    "models.status":model_status,
    "jobs.start":jobs.start,
    "jobs.status":jobs.status,
    "jobs.control":jobs.control,
    "sessions.history":sessions.history,
    "sessions.get":sessions.get,
    "sessions.modify":sessions.modify,
    "sessions.remove":sessions.remove,
    "media.ticket":local_media.ticket,
    "health": database.health,
    "storage": lambda: "MongoDB" if database.enabled() else "CSV / JSON",
    "analytics.get_activity_timeline": analytics.get_activity_timeline,
    "analytics.get_brightness_analysis": analytics.get_brightness_analysis,
    "analytics.get_motion_event_distribution": analytics.get_motion_event_distribution,
    "analytics.get_motion_over_time": analytics.get_motion_over_time,
    "analytics.get_overview_kpis": analytics.get_overview_kpis,
    "analytics.get_processing_history": analytics.get_processing_history,
    "analytics.get_processing_statistics": analytics.get_processing_statistics,
    "analytics.get_video_duration_comparison": analytics.get_video_duration_comparison,
    "config_manager.clear_storage_directories": config_manager.clear_storage_directories,
    "config_manager.load_app_state": config_manager.load_app_state,
    "config_manager.load_settings": config_manager.load_settings,
    "config_manager.reset_settings": config_manager.reset_settings,
    "config_manager.resolutions": lambda: list(config_manager.RESOLUTION_OPTIONS),
    "config_manager.save_app_state": config_manager.save_app_state,
    "config_manager.save_settings": config_manager.save_settings,
    "config_manager.utc_now_iso": config_manager.utc_now_iso,
    "data_manager.delete_video": data_manager.delete_video,
    "data_manager.get_video": data_manager.get_video,
    "data_manager.list_videos": data_manager.list_videos,
    "data_manager.load_csv": data_manager.load_csv,
    "data_manager.load_processing_summary_json": data_manager.load_processing_summary_json,
    "data_manager.reset_all_csvs": data_manager.reset_all_csvs,
    "notification_manager.add_notification": notification_manager.add_notification,
    "notification_manager.categories": lambda: notification_manager.NOTIFICATION_CATEGORIES,
    "notification_manager.clear_notifications": notification_manager.clear_notifications,
    "notification_manager.get_notifications": notification_manager.get_notifications,
    "notification_manager.get_unread_count": notification_manager.get_unread_count,
    "notification_manager.mark_all_as_read": notification_manager.mark_all_as_read,
    "notification_manager.mark_as_read": notification_manager.mark_as_read,
    "report_generator.answer_rule_based_question": report_generator.answer_rule_based_question,
    "report_generator.build_rule_based_report": report_generator.build_rule_based_report,
    "report_generator.export_report_csv": report_generator.export_report_csv,
    "report_generator.export_report_json": report_generator.export_report_json,
    "video_processor.process_video": video_processor.process_video,
}


def parse_arguments(name: str, body: bytes) -> tuple[list, dict]:
    """Validate the request before starting a streaming response."""
    args, kwargs = json.loads(body)
    if not isinstance(args, list) or not isinstance(kwargs, dict):
        raise ValueError("Expected positional and keyword arguments")

    if name == "media":
        if kwargs or len(args) != 2 or not all(isinstance(v, str) for v in args):
            raise ValueError("Expected video ID and media type")
        return args, kwargs

    bound = signature(OPERATIONS[name]).bind(*args, **kwargs)
    if "run_id" in bound.arguments:
        sessions.directory(bound.arguments["run_id"])
    if name=="config_manager.save_settings":
        options.validate(bound.arguments["new_settings"].get("vision"))
    video_id = bound.arguments.get("video_id")
    if video_id is not None and not re.fullmatch(r"[\w-]+", video_id):
        raise ValueError("Invalid video ID")
    if {"prefix","progress_callback","control"} & bound.arguments.keys():
        raise ValueError("Server-managed argument")
    return args, kwargs
