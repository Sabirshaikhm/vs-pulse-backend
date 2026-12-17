"""Local review suggestions. A score is rule support, never a probability."""
from math import hypot
from uuid import uuid4

PORTABLE = {"backpack","handbag","suitcase","laptop","cell phone","bottle","book","cup"}


def distance(a,b):
    return hypot(a["x"]-b["x"],a["y"]-b["y"])


def height(a):
    return max(1,a["box"][3]-a["box"][1])


class Events:
    def __init__(self, cfg):
        self.cfg = cfg
        self.events = []
        self.pending = {}
        self.upright = {}
        self.positions = {}
        self.low = set()
        self.previous = None
        self.visible = set()

    def update(self, rows, estimate, t):
        cfg = self.cfg
        people = [r for r in rows if r["label"] == "person"]
        conditions = {}
        if self.previous is not None and t-self.previous > 2:
            self.pending.clear()
            self.low.clear()
            self.positions.clear()
        visible = {r["id"] for r in rows if r["id"] is not None}
        for missing in self.visible-visible:
            self.positions.pop(missing,None)
            self.low.discard(missing)
            self.upright.pop(missing,None)
        self.visible = visible
        self.previous = t
        if cfg["flag_crowding"] and estimate is not None and estimate > cfg["occupancy_limit"]:
            conditions["Overcrowding",0] = (0, "Doorway estimate exceeds the occupancy limit.")
        for p in people:
            k = p["id"]
            if k is None:
                continue
            if cfg["flag_inactivity"] and p.get("still_s",0) >= cfg["inactivity_seconds"]:
                conditions["Inactivity",k] = (0, f"Track {k} has limited image movement.")
            torso = p.get("torso")
            if torso is not None and torso < 30:
                self.upright[k] = (t,p["y"],height(p))
                self.low.discard(k)
            if cfg["flag_falls"] and torso is not None and torso > 62 and k in self.upright:
                old, y, h = self.upright[k]
                if t-old <= 1.3 and p["y"]-y > .24*h:
                    self.low.add(k)
                if k in self.low and p["y"]-y > .2*h:
                    conditions["Fall",k] = (cfg["fall_seconds"], f"Track {k} dropped rapidly and stayed horizontal.")
            elif torso is not None:
                self.low.discard(k)
            if cfg["flag_groups"]:
                near = [q for q in people if q["id"] is not None and distance(p,q) <= .7*min(height(p),height(q))]
                if len(near) >= cfg["group_size"]:
                    group = tuple(sorted(q["id"] for q in near))
                    conditions["Gathering",group] = (cfg["group_seconds"], "Several tracks remain close in the image.")
        # Overlapping neighbourhoods describe a single gathering.
        groups = [key for key in conditions if key[0]=="Gathering"]
        claimed = set()
        for key in sorted(groups,key=lambda item: -len(item[1])):
            if claimed.intersection(key[1]):
                del conditions[key]
            else:
                claimed.update(key[1])
        if cfg["flag_unattended"] and (not cfg["classes"] or "person" in cfg["classes"]):
            for obj in rows:
                k = obj["id"]
                if k is None or obj["label"] not in PORTABLE:
                    continue
                if any(distance(p,obj) < .9*height(p) for p in people):
                    self.positions.pop(k,None)
                    continue
                origin = self.positions.setdefault(k,obj)
                if distance(obj,origin) > max(6,.2*height(obj)):
                    self.positions[k] = obj
                    self.pending.pop(("Unattended object",k),None)
                conditions["Unattended object",k] = (cfg["unattended_seconds"],
                    f"{obj['label']} track {k} remained stationary without a nearby visible person.")
        new = []
        for key in list(self.pending):
            if key not in conditions:
                if key[0] == "Fall" and t-self.pending[key]["seen"] <= .6:
                    continue
                del self.pending[key]
        for key,(delay,desc) in conditions.items():
            start = t
            if key[0] == "Inactivity":
                start -= next(p["still_s"] for p in people if p["id"] == key[1])
            item = self.pending.setdefault(key,dict(start=start,seen=t))
            item["seen"] = t
            duration = round(t-item["start"],3)
            if duration < delay:
                continue
            if "event" not in item:
                item["event"] = dict(event_id=uuid4().hex, category="Possible "+key[0].lower(),
                    description=desc, seconds=round(item["start"],3), review="Needs review")
                self.events.append(item["event"])
                new.append(item["event"])
            # Report sustained rule support, not a calibrated incident probability.
            threshold = delay or (cfg["inactivity_seconds"] if key[0]=="Inactivity" else 1)
            score = duration/(duration+threshold)
            if key[0]=="Overcrowding":
                score = (estimate-cfg["occupancy_limit"])/max(1,estimate)
            item["event"].update(duration=duration, heuristic_score=round(score,2))
        return new
