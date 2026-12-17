"""MongoDB persistence for the local dashboard and its Pandas table interface."""
import json
import os
import re
from pathlib import Path
from uuid import uuid4

import pandas as pd
from dotenv import dotenv_values
from pymongo import MongoClient
from pymongo.uri_parser import parse_uri

ROOT = Path(__file__).resolve().parents[1]
_db = None
_client = None


def enabled():
    return _db is not None


def health():
    return not enabled() or bool(_db.command("ping")["ok"])


def connect(folder, schemas):
    """Import once, only into a dedicated database for this storage directory."""
    global _db, _client
    env = {**dotenv_values(ROOT / ".env", interpolate=False), **os.environ}
    mode = env.get("VISIONPULSE_STORAGE", "files")
    if mode == "files":
        return
    if mode != "mongodb":
        raise ValueError("VISIONPULSE_STORAGE must be mongodb or files")
    uri = env.get("MONGODB_URI", "mongodb://127.0.0.1:27017")
    name = env.get("MONGODB_DATABASE", "visionpulse")
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,60}", name) or name in {"admin","config","local"}:
        raise ValueError("Choose a dedicated application database")
    if not uri.startswith("mongodb://") or any(
        host not in {"127.0.0.1", "localhost", "::1"} for host, _ in parse_uri(uri)["nodelist"]
    ):
        raise ValueError("Only local MongoDB connections are supported")
    if enabled():
        if _db.name != name or _db.metadata.find_one({"_id":"storage"})["path"] != str(folder.resolve()):
            raise RuntimeError("Restart before switching storage")
        health()
        return
    client = MongoClient(uri, appname="VisionPulse", serverSelectionTimeoutMS=4000,
                         connectTimeoutMS=4000, directConnection=True)
    db = client[name]
    db.command("ping")
    key = {"_id": "storage"}
    marker = db.metadata.find_one(key)
    location = str(folder.resolve())
    if not marker:
        if db.list_collection_names():
            raise RuntimeError("Selected MongoDB database is already in use")
        marker = {**key, "path":location, "ready":False}
        db.metadata.insert_one(marker)
    if marker.get("path") != location:
        raise RuntimeError("This database belongs to a different media folder")
    if not marker["ready"]:
        for table, columns in schemas.items():
            path = folder / (table+".csv")
            frame = pd.read_csv(path, dtype=object, keep_default_na=False)
            if not set(columns).issubset(frame.columns):
                raise ValueError(f"Invalid columns in {table}.csv")
            _publish(db, table, frame[columns], columns[0])
        for filename in ("settings","app_state","notifications"):
            path = folder / (filename+".json")
            if path.exists():
                payload = json.loads(path.read_text(encoding="utf-8"))
                if filename == "notifications":
                    _publish(db,filename,pd.DataFrame(payload),"id")
                else:
                    db.state.replace_one({"_id":filename},{"_id":filename,**payload},upsert=True)
        db.metadata.update_one(key,{"$set":{"ready":True}})
    _client, _db = client, db


def _publish(db, name, frame, primary):
    """Publish a complete ordered snapshot so readers never see partial writes."""
    stage = db.create_collection("_vp_stage_"+uuid4().hex)
    try:
        for start in range(0,len(frame),2000):
            batch = frame.iloc[start:start+2000].to_dict("records")
            for i, row in enumerate(batch,start):
                row.update(_id=row[primary], _order=i)
            stage.insert_many(batch)
        stage.create_index("_order")
        if "video_id" in frame.columns:
            stage.create_index("video_id")
        stage.rename(name,dropTarget=True)
    except Exception:
        stage.drop()
        raise


def rows(name):
    return list(_db[name].find({},{"_id":0,"_order":0}).sort("_order",1))


def save_table(name, frame, primary):
    # Match CSV read semantics for the existing analytics and export routines.
    _publish(_db,name,frame.fillna("").astype(str),primary)


def save_notifications(items):
    _publish(_db,"notifications",pd.DataFrame(items),"id")


def read_state(name):
    return _db.state.find_one({"_id":name},{"_id":0})


def save_state(name, payload):
    _db.state.replace_one({"_id":name},{**payload,"_id":name},upsert=True)
