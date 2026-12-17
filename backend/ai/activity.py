"""Conservative temporal rules, not trained action probabilities."""
from collections import Counter, deque
from math import hypot


class Activities:
    def __init__(self, cfg):
        self.cfg = cfg
        self.memory = {}
        self.history = []

    def update(self, row):
        key, t = row["id"], row["seconds"]
        if key is None:
            row.update(activity="Unknown", heuristic_score=0)
            return
        m = self.memory.setdefault(key, {})
        if t-m.get("last", t) > 2:
            m.clear()
        m["last"] = t
        window = m.setdefault("window", deque(maxlen=120))
        height = max(1, row["box"][3]-row["box"][1])
        x, y = row["x"], row["y"]
        anchor = m.setdefault("anchor", (t,x,y))
        if hypot(x-anchor[1], y-anchor[2]) > .08*height:
            anchor = m["anchor"] = (t,x,y)
        row["still_s"] = round(t-anchor[0],3)
        points = row.get("points")
        if points:
            m["pose"] = row.copy()
        pose = m.get("pose", {})
        if t-pose.get("seconds",t) > .6:
            pose = {}
        feet = pose.get("points")
        stride = (feet[15][0]-feet[16][0])/height if feet and feet[15] and feet[16] else None
        window.append((t,x,y,stride))
        while len(window) > 2 and t-window[1][0] > 1.2:
            window.popleft()
        dt = t-window[0][0]
        speed = hypot(x-window[0][1],y-window[0][2])/height/max(.01,dt)
        ankles = [q[3] for q in window if q[3] is not None]
        knees = [pose.get(side+"_knee") for side in ("left","right")]
        hips = [pose.get(side+"_hip") for side in ("left","right")]
        torso = pose.get("torso")
        candidate = "Unknown"
        if dt > 0 and torso is not None:
            if row["still_s"] >= self.cfg["inactivity_seconds"]:
                candidate = "Inactive"
            elif feet and any(feet[k] and feet[k+4] and feet[k+4][1] < feet[k][1] for k in (5,6)):
                candidate = "Hand raised"
            elif torso > 37 and any(h and h < 145 for h in hips):
                candidate = "Bending"
            elif speed > .15 and ankles and max(ankles)-min(ankles) > .09:
                candidate = "Running" if speed > 1.35 else "Walking"
            elif speed <= .15 and torso < 35:
                if any(k and h and k < 130 and h < 135 for k,h in zip(knees,hips)):
                    candidate = "Sitting"
                elif any(k and h and k > 150 and h > 145 for k,h in zip(knees,hips)):
                    candidate = "Standing"
        votes = m.setdefault("votes", deque(maxlen=5))
        votes.append(candidate)
        best, n = Counter(votes).most_common(1)[0]
        if best != m.get("candidate"):
            m.update(candidate=best, since=t)
        if torso is None or (not points and self.cfg["pose_every_samples"] == 1):
            m["state"] = "Unknown"
        elif t-m["since"] >= self.cfg["minimum_activity_seconds"] and n >= 2:
            m["state"] = best
        state = m.get("state","Unknown")
        score = round(votes.count(state)/len(votes),2) if state != "Unknown" else 0
        row.update(activity=state, heuristic_score=score)
        segment = m.get("segment")
        if not segment or segment["activity"] != state:
            segment = dict(id=key, activity=state, start=t, end=t)
            self.history.append(segment)
            m["segment"] = segment
        segment.update(end=t, heuristic_score=score)
