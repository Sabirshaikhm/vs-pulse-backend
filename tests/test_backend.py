"""Storage, validation, processing and analytics tests."""
from pathlib import Path

import cv2

from backend.reports import analytics, report_generator
from backend import config_manager
from backend.storage import data_manager, notification_manager
from backend.processing import video_processor, video_validator


def test_bootstrap_initializes_data_files(isolated_data_dir: Path) -> None:
    """Ensure bootstrap creates all required CSVs, directories, and settings.json."""
    for folder in ("uploads", "processed", "exports"):
        assert (isolated_data_dir / folder).is_dir()
    for csv_name in ("videos.csv", "frame_metrics.csv", "processing_history.csv", "motion_events.csv", "activity_logs.csv"):
        assert (isolated_data_dir / csv_name).is_file()
    assert (isolated_data_dir / "settings.json").is_file()


def test_upload_validation_and_sanitization(isolated_data_dir: Path, sample_video: bytes) -> None:
    """Verify empty, unsupported, corrupted, duplicate, and valid video uploads."""
    assert ".." not in data_manager.sanitize_filename("../../evil/cam clip?.mp4")

    empty_res = video_validator.ingest_uploaded_video("empty.mp4", b"")
    assert empty_res["ok"] is False

    bad_ext = video_validator.ingest_uploaded_video("notes.txt", b"hello")
    assert bad_ext["ok"] is False

    corrupt = video_validator.ingest_uploaded_video("broken.mp4", b"not_a_real_mp4_stream")
    assert corrupt["ok"] is False

    ok_res = video_validator.ingest_uploaded_video("lobby_cam.mp4", sample_video)
    assert ok_res["ok"] is True
    assert ok_res["is_duplicate"] is False
    assert ok_res["video"]["resolution"] == "320x240"

    dup_res = video_validator.ingest_uploaded_video("lobby_cam_copy.mp4", sample_video)
    assert dup_res["ok"] is True
    assert dup_res["is_duplicate"] is True
    assert len(data_manager.list_videos()) == 1


def test_opencv_processing_analytics_reports_and_cleanup(isolated_data_dir: Path, sample_video: bytes) -> None:
    """Verify full OpenCV video processing, Pandas analytics, reports, notifications, settings, and deletion."""
    ingested = video_validator.ingest_uploaded_video("hallway.mp4", sample_video)
    assert ingested["ok"] is True
    vid_id = ingested["video"]["video_id"]

    progress_updates: list[float] = []
    res = video_processor.process_video(
        vid_id,
        progress_callback=lambda pct, cur, tot, msg: progress_updates.append(pct),
    )
    assert res["ok"] is True
    assert progress_updates and progress_updates[-1] == 1.0

    summary = res["summary"]
    out_path = Path(summary["processed_path"])
    assert out_path.is_file()
    assert out_path.stat().st_size > 0
    assert summary["frames_total"] == 15

    # Verify OpenCV can read back the generated processed file
    cap = cv2.VideoCapture(str(out_path))
    assert cap.isOpened()
    ok_read, frame = cap.read()
    cap.release()
    assert ok_read and frame is not None

    # Reprocessing must not duplicate video rows
    res2 = video_processor.process_video(vid_id)
    assert res2["ok"] is True
    assert len(data_manager.list_videos()) == 1

    # Verify Pandas analytics
    kpis = analytics.get_overview_kpis()
    assert kpis["total_videos"] == 1
    assert kpis["processed_videos"] == 1
    assert kpis["total_frames_analyzed"] > 0
    assert not analytics.get_motion_over_time(vid_id).empty
    assert not analytics.get_brightness_analysis(vid_id).empty
    assert not analytics.get_processing_statistics().empty
    assert not analytics.get_video_duration_comparison().empty
    assert not analytics.get_activity_timeline().empty

    # Verify rule-based report & JSON/CSV export
    report = report_generator.build_rule_based_report(vid_id)
    assert "Rule-Based" in report["report_type"]
    json_path, json_txt = report_generator.export_report_json(report)
    csv_path, csv_txt = report_generator.export_report_csv(report)
    assert json_path.is_file() and "Rule-Based" in json_txt
    assert csv_path.is_file() and "hallway.mp4" in csv_txt

    # Verify rule-based Q&A
    ans = report_generator.answer_rule_based_question("What is the resolution and FPS?", vid_id)
    assert "320x240" in ans

    # Verify notifications
    notifs = notification_manager.get_notifications()
    assert len(notifs) >= 3
    notification_manager.mark_all_as_read()
    assert notification_manager.get_unread_count() == 0

    # Verify settings persistence
    saved_cfg = config_manager.save_settings({"frame_sampling_rate": 4, "motion_sensitivity": 40})
    assert saved_cfg["frame_sampling_rate"] == 4
    assert config_manager.load_settings()["motion_sensitivity"] == 40

    # Verify deletion
    deleted = data_manager.delete_video(vid_id)
    assert deleted is not None
    assert len(data_manager.list_videos()) == 0
