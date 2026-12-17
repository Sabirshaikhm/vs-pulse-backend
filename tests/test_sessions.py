import time


import pytest

from backend.processing import jobs, video_validator
from backend.storage import sessions, data_manager
from backend.ai.options import validate
from backend.setup_models import MODELS
from backend.ai.occupancy import Occupancy
from backend.ai.events import Events
from backend.ai.movement import Movement


def test_crossings():
    o = Occupancy(validate({"crossings":True}))
    for t,x in enumerate([20,49,51,65,49,45,35,70,46]):
        o.update([dict(id=1,x=x,y=45)],t,100,100)
    assert (o.entries,o.exits,o.estimate,o.peak) == (2,1,1,1)
    o.update([dict(id=1,x=80,y=45)],15,100,100)
    assert len(o.crossings) == 3
    with pytest.raises(ValueError):
        validate({"crossings":True,"roi_left":65})


def test_event_debounce_and_density():
    events = Events(validate(dict(group_seconds=1, group_size=2, unattended_seconds=1,
                                  occupancy_limit=1, fall_seconds=1, inactivity_seconds=1)))
    density = Movement()
    for i in range(9):
        p = dict(label="person",x=20,y=20 if not i else 70,id=1,box=[0,0,50,100],
                 torso=0 if not i else 80,still_s=i/2,displacement=2)
        events.update([p,dict(p,id=2,torso=0,still_s=0),dict(p,label="cup",x=200,id=3)],2,i/2)
        density.update([p],300,200)
    assert len(events.events) == len({e["category"] for e in events.events}) == 5
    for grid in density.summary().values():
        assert max(map(max,grid)) == 1


def wait_for(state):
    limit = time.monotonic()+30
    while time.monotonic() < limit:
        current = jobs.status("owner")
        if current["status"] == state:
            return current
        assert current["status"] != "Failed",current
        time.sleep(.02)
    pytest.fail(str(current))


def test_controls(isolated_data_dir, sample_video):
    vid = video_validator.ingest_uploaded_video("control.mp4",sample_video)["video"]["video_id"]
    for action,expected in [("Resume","Completed"),("Stop","Stopped")]:
        with jobs.LOCK:
            job = jobs.start(vid,False,"owner")
            assert "error" in jobs.start(vid,False,"owner")
            assert "error" in jobs.control("other",job["job_id"],"Stop")
            jobs.control("owner",job["job_id"],"Pause")
        frame = wait_for("Paused")["frames"]
        time.sleep(.1)
        assert jobs.status("owner")["frames"] == frame
        jobs.control("owner",job["job_id"],action)
        wait_for(expected)
        jobs.control("owner",job["job_id"],"Reset")
        assert jobs.status("owner")["status"] == "Idle"
    assert len(sessions.history(vid)) == 1
    run = sessions.history(vid)[0]["run_id"]
    assert sessions.artifact(run,"video").stat().st_size
    assert sessions.get(run)["frames_total"] == 15
    assert sessions.remove(run)
    assert not sessions.history(vid)
    assert not data_manager.get_video(vid)["processed_path"]
    with pytest.raises(ValueError):
        sessions.directory("../invalid")


def test_invalid_configuration():
    for bad in ({"confidence":1.2},{"classes":["unsupported"]},{"line_percent":-5},
                {"blur_faces":True,"classes":["bus"]},{"device":"Invalid"}):
        with pytest.raises(ValueError):
            validate(bad)


def test_directions_and_roi():
    o = Occupancy(validate({"crossings":True, "axis":"Horizontal","entry_direction":"Decreasing",
                             "roi_left":20,"initial_count":3}))
    for t,y in enumerate([75,30,29,75]):
        o.update([dict(id=1,x=10,y=y),dict(id=2,x=40,y=y)],t,100,100)
    assert [r["kind"] for r in o.crossings] == ["Entry","Exit"]
    assert o.estimate == 3 and o.estimate_peak == 4


@pytest.mark.skipif(not (MODELS/"yolov8n.pt").exists(),reason="Weights missing")
def test_review_and_reset(isolated_data_dir,sample_video):
    from backend import config_manager
    from backend.processing import video_processor
    config_manager.save_settings({"vision":{"crossings":True,"initial_count":2,"occupancy_limit":1,
                                            "evidence":True,"detector":"yolov8n.pt","pose":False}})
    vid = video_validator.ingest_uploaded_video("test.mp4",sample_video)["video"]["video_id"]
    result = video_processor.process_video(vid,vision=True)
    assert result["ok"],result["message"]
    run = result["summary"]["run_id"]
    ai = result["summary"]["vision"]
    assert ai["peak"] == 0 and ai["estimated"] == 2
    assert len(ai["events"]) == 1
    event = ai["events"][0]["event_id"]
    assert sessions.artifact(run,event).is_file()
    assert sessions.modify(run,"review",event,"Dismissed")
    assert sessions.get(run)["vision"]["events"][0]["review"] == "Dismissed"
    assert sessions.modify(run,"reset_density")
    assert not sessions.get(run)["vision"]["density"]
    assert sessions.artifact(run,"detections").read_text().startswith("frame,seconds")
    data_manager.delete_video(vid)
    assert not sessions.directory(run).exists()


def test_missing_weights(tmp_path,monkeypatch):
    from backend.ai import models
    monkeypatch.setattr(models,"MODELS",tmp_path)
    models.template.cache_clear()
    with pytest.raises(ValueError, match="Missing or invalid"):
        models.template("yolo11n.pt")


def test_cpu_fallback(monkeypatch):
    import torch
    from backend.ai.models import device_info
    monkeypatch.setattr(torch.cuda,"is_available",lambda:False)
    assert device_info("CUDA") == dict(device="cpu",gpu=None,fallback=True)
