"""Local analysis archives. Only generated IDs may address files."""
import json
import re
import shutil

import pandas as pd

from backend import config_manager as config
from backend.storage import data_manager as data

TABLES = ("timeline","tracks","activity_history","crossings","events")


def directory(run_id):
    if not isinstance(run_id,str) or not re.fullmatch("run_[0-9a-f]{10}",run_id):
        raise ValueError("Invalid session")
    parent = config.PROCESSED_DIR.resolve()
    folder = (parent/"sessions"/run_id).resolve()
    if not folder.is_relative_to(parent) or folder.name != run_id or folder.parent.name != "sessions":
        raise ValueError("Invalid storage location")
    return folder


def get(run_id):
    file = directory(run_id)/"summary.json"
    if file.is_symlink() or not file.is_file():
        return None
    return json.loads(file.read_text(encoding="utf8"))


def history(video_id=None):
    df = data.load_csv("processing_history")
    if video_id:
        df = df[df.video_id == video_id]
    return [dict(run_id=r.run_id,video_id=r.video_id,filename=r.filename,started=r.started_at)
            for r in df.iloc[::-1].itertuples()
            if r.status == "Completed" and (directory(r.run_id)/"summary.json").is_file()]


def save(summary):
    root = directory(summary["run_id"])
    ai = summary.get("vision") or {}
    for table in TABLES:
        if ai.get(table):
            pd.DataFrame(ai[table]).to_csv(root/(table+".csv"),index=False)
    config._write_json_safe(root/"summary.json",summary)


def modify(run_id, action, event_id=None, status=None):
    record = get(run_id)
    if not record or not record.get("vision"):
        return False
    ai = record["vision"]
    if action == "review" and status in ("Needs review","Confirmed","Dismissed"):
        event = next((e for e in ai["events"] if e["event_id"] == event_id), None)
        if not event:
            return False
        event["review"] = status
    elif action == "reset_density":
        ai["density"] = {}
    else:
        return False
    save(record)
    latest = data.load_processing_summary_json(record["video_id"]) or {}
    if latest.get("run_id") == run_id:
        data.save_processing_summary_json(record["video_id"],record)
    return True


def remove(run_id):
    record = get(run_id)
    if not record:
        return False
    video_id = record["video_id"]
    root = directory(run_id)
    if (data.load_processing_summary_json(video_id) or {}).get("run_id") == run_id:
        (config.PROCESSED_DIR/f"{video_id}_summary.json").unlink(missing_ok=True)
        data.update_video_record(video_id,dict(status="Uploaded",processed_path="",processed_at="",
            motion_event_count=0,avg_motion_percent=0,max_motion_percent=0,avg_brightness=0))
        data.replace_video_frame_metrics(video_id,[])
        data.replace_video_motion_events(video_id,[])
    history_df = data.load_csv("processing_history")
    data.save_csv("processing_history",history_df[history_df.run_id != run_id])
    shutil.rmtree(root)
    return True


def artifact(run_id, kind):
    root = directory(run_id)
    record = get(run_id)
    if not record:
        return None
    if kind == "video":
        path = root / ("annotated."+record["processed_path"].rsplit(".",1)[-1])
    elif kind in (*TABLES,"detections","metrics","motion"):
        path = root/(kind+".csv")
    elif re.fullmatch("[a-f0-9]{32}",kind):
        path = root/(kind+".jpg")
    else:
        return None
    return path if path.is_file() and path.resolve().parent == root else None
