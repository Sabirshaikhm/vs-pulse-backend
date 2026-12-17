"""Opt-in integration check using a unique disposable local database."""
import os
import uuid

import pytest

from backend import api, config_manager, database
from backend.storage import data_manager, notification_manager
from backend.processing import video_processor, video_validator


@pytest.mark.skipif(os.getenv("VISIONPULSE_TEST_MONGO") != "1", reason="Requires local MongoDB")
def test_migration_and_round_trip(isolated_data_dir, sample_video, monkeypatch):
    record = video_validator.ingest_uploaded_video("migration.mp4", sample_video)
    vid = record["video"]["video_id"]
    name = "vp_test_" + uuid.uuid4().hex
    monkeypatch.setenv("VISIONPULSE_STORAGE", "mongodb")
    monkeypatch.setenv("MONGODB_DATABASE", name)
    monkeypatch.setenv("MONGODB_URI", "mongodb://127.0.0.1:27017")
    monkeypatch.setattr(database, "_db", None)
    monkeypatch.setattr(database, "_client", None)
    try:
        api.bootstrap()
        db = database._db
        assert db.name == name
        assert db.videos.count_documents({}) == 1
        assert database.health()
        assert notification_manager.get_notifications()
        config_manager.save_settings({"frame_sampling_rate": 3})
        assert db.state.find_one({"_id":"settings"})["frame_sampling_rate"] == 3
        result = video_processor.process_video(vid)
        assert result["ok"], result["message"]
        assert db.frame_metrics.count_documents({"video_id":vid}) == 5
        assert db.processing_history.count_documents({}) == 1
        assert db.motion_events.count_documents({}) == len(data_manager.load_csv("motion_events"))
        assert db.activity_logs.count_documents({}) > 0
        data_manager.csv_path("videos").unlink()
        database._client.close()
        database._db = None
        api.bootstrap()
        assert data_manager.get_video(vid)["status"] == "Processed"
        data_manager.delete_video(vid)
        assert not database._db.videos.count_documents({})
        assert not database._db.frame_metrics.count_documents({})
        notification_manager.clear_notifications()
        assert not database._db.notifications.count_documents({})
    finally:
        if database._db is not None and database._db.name == name:
            database._client.drop_database(name)
            database._client.close()
