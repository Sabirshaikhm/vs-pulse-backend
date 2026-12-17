"""Shared schema for persisted analysis settings and Streamlit controls."""
import math

# Each descriptor is [default, choices] or [default, minimum, maximum].
SCHEMA = {
    "Inference": {
        "detector": ["yolo11n.pt", ["yolo11n.pt", "yolov8n.pt"]],
        "device": ["Auto", ["Auto", "CPU", "CUDA"]],
        "confidence": [.30, .05, .95],
        "iou": [.60, .1, .95],
        "image_size": [480, [320, 416, 480, 640]],
        "tracking": [True], "pose": [True], "pose_every_samples": [1, 1, 12],
        "keypoint_confidence": [.5, .1, .95],
        "classes": [[], ["person","chair","laptop","backpack","handbag","suitcase","cell phone",
                         "bottle","cup","book","dining table","tv","bus","car","truck","bicycle","dog","cat"]],
    },
    "Overlays and privacy": {
        "boxes": [True], "labels": [True], "scores": [True], "track_ids": [True],
        "skeleton": [True], "keypoints": [True], "posture": [True], "trails": [True],
        "box_color": ["Gold", ["Gold","Mint","Blue"]],
        "blur_faces": [False], "evidence": [False],
    },
    "Doorway and occupancy": {
        "crossings": [False], "axis": ["Vertical", ["Vertical","Horizontal"]],
        "entry_direction": ["Increasing", ["Increasing","Decreasing"]],
        "line_percent": [50, 5, 95], "initial_count": [0, 0, 1000],
        "roi_left": [0, 0, 99], "roi_right": [100, 1, 100],
        "roi_top": [0, 0, 99], "roi_bottom": [100, 1, 100],
        "hysteresis_percent": [2, 1, 8], "cooldown_seconds": [2., 0., 60.],
        "occupancy_limit": [10, 1, 1000],
    },
    "Activity and review events": {
        "minimum_activity_seconds": [.5, .1, 5.],
        "inactivity_seconds": [60, 1, 3600], "fall_seconds": [2, 1, 60],
        "group_seconds": [10, 1, 600], "group_size": [3, 2, 20],
        "unattended_seconds": [60, 1, 3600],
        "flag_falls": [True], "flag_inactivity": [True], "flag_crowding": [True],
        "flag_groups": [True], "flag_unattended": [True],
    },
}


def validate(raw=None):
    values = {}
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("Invalid vision settings")
    for section in SCHEMA.values():
        for key, spec in section.items():
            default = spec[0]
            v = raw.get(key, default)
            if isinstance(default, float) and type(v) is int:
                v = float(v)
            valid = type(v) is type(default)
            if valid and len(spec) == 3:
                valid = math.isfinite(v) and spec[1] <= v <= spec[2]
            if valid and len(spec) == 2:
                valid = all(x in spec[1] for x in v) if isinstance(v, list) else v in spec[1]
            if not valid:
                raise ValueError(f"Invalid {key}")
            values[key] = v
    if values["roi_left"] >= values["roi_right"] or values["roi_top"] >= values["roi_bottom"]:
        raise ValueError("ROI must have a positive width and height.")
    if values["blur_faces"] and values["classes"] and "person" not in values["classes"]:
        raise ValueError("Include person detection to enable face masking.")
    if values["crossings"]:
        low, high = ("left", "right") if values["axis"] == "Vertical" else ("top", "bottom")
        line, margin = values["line_percent"], values["hysteresis_percent"]
        if not values["roi_"+low] < line-margin < line+margin < values["roi_"+high]:
            raise ValueError("Place the line and its hysteresis band inside the ROI.")
        if not values["tracking"] or (values["classes"] and "person" not in values["classes"]):
            raise ValueError("Crossings require person detection and tracking.")
    return values
