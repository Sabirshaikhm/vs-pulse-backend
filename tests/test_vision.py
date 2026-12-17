"""Exercise the actual local model weights on a short test clip."""
import cv2
import numpy as np
import pytest

from backend.reports import report_generator
from backend.processing import video_processor, video_validator
from backend.setup_models import MODELS
from backend.ai.activity import Activities
from backend.ai.options import validate


@pytest.mark.parametrize("torso,hip,knee,expected", [
    (5,170,165,"Standing"), (10,90,92,"Sitting"), (55,92,160,"Bending"),
    (None,None,None,"Unknown"),
])
def test_activity(torso,hip,knee,expected):
    activity = Activities(validate())
    for i in range(12):
        r = dict(id=1, seconds=i*.2, x=50, y=50, box=[0,0,100,100],
                 points=[None]*17, torso=torso, left_hip=hip, left_knee=knee)
        activity.update(r)
        if not i:
            assert r["activity"] == "Unknown"
    assert r["activity"] == expected


@pytest.mark.skipif(not (MODELS / "yolo11n.pt").exists(), reason="Run backend.setup_models first")
def test_real_vision(isolated_data_dir, tmp_path):
    from ultralytics.utils import ASSETS
    image = cv2.imread(str(ASSETS / "bus.jpg"))
    image = cv2.resize(image, (480, 640))
    path = tmp_path / "scene.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (480, 640))
    for offset in range(8):
        shift = np.float32([[1, 0, offset * 4], [0, 1, 0]])
        writer.write(cv2.warpAffine(image, shift, (480, 640)))
    writer.release()
    record = video_validator.ingest_uploaded_video("scene.mp4", path.read_bytes())
    result = video_processor.process_video(record["video"]["video_id"], vision=True)
    assert result["ok"], result["message"]
    ai = result["summary"]["vision"]
    assert ai["peak"] >= 1 and ai["activities"]
    assert any(t["label"] == "bus" for t in ai["tracks"])
    assert any(t["label"] == "person" and len(t["path"]) > 1 and t["distance_px"] > 5
               for t in ai["tracks"])
    video_id = record["video"]["video_id"]
    report = report_generator.build_rule_based_report(video_id)
    assert report["vision_results"][video_id]["peak"] == ai["peak"]
    assert "bus" in report_generator.export_report_csv(report)[1]
    assert "bus" in report_generator.answer_rule_based_question("Which objects?", video_id)


@pytest.mark.parametrize("step,expected", [(4,"Walking"),(35,"Running")])
def test_leg_motion(step,expected):
    engine = Activities(validate())
    for i in range(14):
        pts = [None]*17
        pts[15], pts[16] = [30*(i%2),100,.9],[10,100,.9]
        row = dict(id=1,seconds=i*.2,x=10+step*i,y=60,box=[0,0,100,100],points=pts,torso=10)
        engine.update(row)
    assert row["activity"] == expected


def test_pose_matching_and_mask():
    from types import SimpleNamespace
    from backend.ai.pose import associate, draw
    from backend.vision import blur_heads
    a = [0,0,50,100]
    b = [80,0,130,100]
    points = np.array([[[x+i,5*i,.9] for i in range(17)] for x in [90,10]])
    pose = SimpleNamespace(boxes=SimpleNamespace(xyxy=np.array([b,a])),
                           keypoints=SimpleNamespace(data=points))
    rows = [dict(id=i, label="person", box=rect,seconds=0) for i,rect in enumerate([a,b])]
    associate(rows,pose,{},.5)
    assert rows[0]["points"][0][0] == 10
    assert rows[1]["points"][0][0] == 90
    canvas = np.zeros((100,150,3),dtype=np.uint8)
    draw(canvas,rows[0]["points"],validate())
    assert canvas.any()
    before = canvas.copy()
    blur_heads(canvas,rows)
    assert not np.array_equal(canvas,before)
