"""Count both directions on one calibrated virtual doorway."""
import cv2


class Occupancy:
    def __init__(self, cfg):
        self.cfg = cfg
        self.estimate = cfg["initial_count"] if cfg["crossings"] else None
        self.sides = {}
        self.last = {}
        self.crossings = []
        self.entries = self.exits = 0
        self.peak = self.total = self.samples = 0
        self.estimate_total = self.estimate_peak = 0

    def update(self, persons, t, width, height):
        cfg = self.cfg
        self.samples += 1
        self.peak = max(self.peak,len(persons))
        self.total += len(persons)
        if self.estimate is None:
            return
        for p in persons:
            key = p["id"]
            if key is None:
                continue
            x, y = 100*p["x"]/width, 100*p["y"]/height
            if not (cfg["roi_left"] <= x <= cfg["roi_right"] and cfg["roi_top"] <= y <= cfg["roi_bottom"]):
                self.sides.pop(key, None)
                continue
            delta = (x if cfg["axis"] == "Vertical" else y)-cfg["line_percent"]
            if abs(delta) < cfg["hysteresis_percent"]:
                if key in self.sides and t-self.sides[key][1] <= 2:
                    self.sides[key] = self.sides[key][0], t
                continue
            side = 1 if delta > 0 else -1
            old, seen = self.sides.get(key,(side,t))
            self.sides[key] = side,t
            if old == side or t-seen > 2 or t-self.last.get(key,-1000) < cfg["cooldown_seconds"]:
                continue
            self.last[key] = t
            direction = "Increasing" if side > 0 else "Decreasing"
            entry = direction == cfg["entry_direction"]
            self.entries += int(entry)
            self.exits += int(not entry)
            self.estimate = max(0,self.estimate+(1 if entry else -1))
            self.crossings.append(dict(seconds=t,id=key,kind="Entry" if entry else "Exit",
                                       direction=direction, estimate=self.estimate))
        self.estimate_peak = max(self.estimate_peak,self.estimate)
        self.estimate_total += self.estimate

    def draw(self, canvas):
        if self.estimate is None:
            return
        h,w = canvas.shape[:2]
        c = self.cfg
        x1,x2 = [int(w*c["roi_"+k]/100) for k in ("left","right")]
        y1,y2 = [int(h*c["roi_"+k]/100) for k in ("top","bottom")]
        cv2.rectangle(canvas,(x1,y1),(x2,y2),(130,130,130),1)
        if c["axis"] == "Vertical":
            x = int(w*c["line_percent"]/100)
            a,b = (x,y1),(x,y2)
        else:
            y = int(h*c["line_percent"]/100)
            a,b = (x1,y),(x2,y)
        cv2.line(canvas,a,b,(40,180,255),2)
        cv2.putText(canvas,f"In {self.entries}  Out {self.exits}  Est {self.estimate}",
                    (12,h-44),cv2.FONT_HERSHEY_SIMPLEX,.6,(40,180,255),2)
