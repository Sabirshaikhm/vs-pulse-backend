"""One isolated inference pipeline per video analysis session."""
import csv
import json
from collections import Counter

import cv2
import numpy as np

from backend.setup_models import MODELS
from backend.ai import pose
from backend.ai.activity import Activities
from backend.ai.events import Events
from backend.ai.models import Models
from backend.ai.movement import Movement
from backend.ai.occupancy import Occupancy
from backend.ai.options import validate
from backend.ai.tracking import Tracks

FIELDS = ["frame","seconds","class_id","label","confidence","id","box","x","y","displacement",
          "activity","heuristic_score","torso","left_knee","right_knee","left_hip","right_hip","points"]


def blur_heads(image, rows):
    """Best-effort upper-person masking, without face identification."""
    h,w = image.shape[:2]
    for row in rows:
        if row["label"] != "person":
            continue
        x,y,x2,y2 = row["box"]
        bottom = y+max(1,(y2-y)//3)
        pts = [p for p in row.get("points",[])[:5] if p]
        if pts:
            pad = max(12,(x2-x)//3)
            x,y = min(x,min(p[0] for p in pts)-pad), min(y,min(p[1] for p in pts)-pad)
            x2,bottom = max(x2,max(p[0] for p in pts)+pad),max(bottom,max(p[1] for p in pts)+pad)
        patch = image[max(y,0):min(h,bottom),max(0,x):min(w,x2)]
        if patch.size:
            patch[:] = cv2.GaussianBlur(patch,(0,0),max(8,min(patch.shape[:2])/5))


class Vision:
    def __init__(self, folder, settings):
        self.cfg = c = validate(settings)
        self.folder = folder
        self.tracking = Tracks(c["tracking"])
        self.models = Models(c)
        self.poses = {}
        self.activities = Activities(c)
        self.events = Events(c)
        self.room = Occupancy(c)
        self.density = Movement()
        self.counts = Counter()
        self.categories = Counter()
        self.timeline = []
        self.stride = 1
        self.last = None
        self.file = (folder/"detections.csv").open("w", newline="", encoding="utf8")
        self.writer = csv.DictWriter(self.file, fieldnames=FIELDS, extrasaction="ignore")
        self.writer.writeheader()

    def analyze(self, frame, canvas, timestamp, index):
        h,w = frame.shape[:2]
        c = self.cfg
        result, poses = self.models.detect(frame)
        rows = self.tracking.update(result,index,timestamp)
        pose.associate(rows,poses,self.poses,c["keypoint_confidence"])
        people = [r for r in rows if r["label"] == "person"]
        for r in people:
            self.activities.update(r)
            self.counts[r["activity"]] += 1
            if r["id"] is not None:
                self.tracking.history[r["id"]]["activity"] = r["activity"]
        self.room.update(people,timestamp,w,h)
        new_events = self.events.update(rows,self.room.estimate,timestamp)
        self.density.update(people,w,h)
        self.categories.update(r["label"] for r in rows if r["label"] != "person")
        self.last = dict(seconds=timestamp,people=len(people),objects=len(rows)-len(people),
                                  estimate=self.room.estimate,entries=self.room.entries,exits=self.room.exits,
                                  active=sum(r["activity"] in ("Walking","Running","Bending") for r in people),
                                  pixels=round(sum(r["displacement"] for r in people),2))
        if (self.room.samples-1) % self.stride == 0:
            self.timeline.append(self.last)
        if len(self.timeline) >= 8000:
            self.timeline = self.timeline[::2]
            self.stride *= 2
        if self.room.samples % 120 == 0:
            for memory in (self.poses,self.activities.memory,self.tracking.previous,self.room.sides,self.room.last):
                for key in memory.keys()-self.tracking.live:
                    del memory[key]
        if c["blur_faces"]:
            blur_heads(canvas,people)
        self.room.draw(canvas)
        for r in rows:
            self.writer.writerow({**r, "points":json.dumps(r.get("points",[]))})
            self.draw(canvas,r)
        cv2.putText(canvas, f"Visible: {len(people)}", (12,h-15), cv2.FONT_HERSHEY_SIMPLEX,.7,(100,245,130),2)
        if c["evidence"]:
            for event in new_events:
                if cv2.imwrite(str(self.folder/(event["event_id"]+".jpg")), canvas):
                    event["evidence"] = True

    def draw(self, canvas, r):
        c = self.cfg
        color = {"Gold":(55,194,245),"Mint":(127,230,95),"Blue":(255,180,75)}[c["box_color"]]
        x,y,x2,y2 = r["box"]
        if c["boxes"]:
            cv2.rectangle(canvas,(x,y),(x2,y2),color,2,cv2.LINE_AA)
        parts = []
        if c["labels"]:
            parts.append(r["label"])
        if c["scores"]:
            parts.append(f'{r["confidence"]:.0%}')
        if r["id"] is not None:
            if c["track_ids"]:
                parts.append(f'#{r["id"]}')
            path = self.tracking.history[r["id"]]["path"]
            if c["trails"] and len(path)>1:
                cv2.polylines(canvas,[np.int32([p[1:] for p in path[-30:]])],False,color,2)
        if c["posture"] and "activity" in r:
            parts.append(r["activity"])
        if r.get("points"):
            pose.draw(canvas,r["points"],c)
        if parts:
            label = " ".join(parts)
            width = cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,.48,1)[0][0]+8
            x = max(0,min(x,canvas.shape[1]-width))
            y = max(21,y)
            cv2.rectangle(canvas,(x,y-21),(x+width,y),color,-1)
            cv2.putText(canvas,label,(x+4,y-6),cv2.FONT_HERSHEY_SIMPLEX,.48,(15,15,15),1,cv2.LINE_AA)

    def summary(self):
        room = self.room
        if self.timeline[-1] is not self.last:
            self.timeline.append(self.last)
        tracks = list(self.tracking.history.values())
        return dict(timeline=self.timeline, tracks=tracks, activities=dict(self.counts),
                    activity_history=self.activities.history, crossings=room.crossings, events=self.events.events,
                    peak=room.peak, average=round(room.total/room.samples,2), latest=self.timeline[-1]["people"],
                    estimated=room.estimate, entries=room.entries, exits=room.exits,
                    estimated_peak=room.estimate_peak if room.estimate is not None else None,
                    estimated_average=round(room.estimate_total/room.samples,2) if room.estimate is not None else None,
                    objects=dict(self.categories), density=self.density.summary(), settings=self.cfg,
                    person_tracks=sum(t["label"]=="person" for t in tracks), **self.models.info)

    def close(self):
        self.file.close()
        self.models.close()
