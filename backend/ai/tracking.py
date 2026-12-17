"""Keep raw detections, including those not yet confirmed by ByteTrack."""
from math import hypot


class Tracks:
    def __init__(self, enabled):
        self.tracker = None
        if enabled:
            from ultralytics.trackers.byte_tracker import BYTETracker
            from ultralytics.utils import IterableSimpleNamespace, YAML
            from ultralytics.utils.checks import check_yaml
            settings = YAML.load(check_yaml("bytetrack.yaml"))
            self.tracker = BYTETracker(IterableSimpleNamespace(**settings))
        self.history = {}
        self.previous = {}
        self.live = set()

    def update(self, result, frame, timestamp):
        boxes = result.boxes.cpu().numpy()
        assigned = {}
        if self.tracker:
            tracks = self.tracker.update(boxes, result.orig_img)
            assigned = {int(row[-1]): int(row[4]) for row in tracks}
            lost = {x.track_id for x in self.tracker.lost_stracks}
            for key in self.live:
                self.history[key]["status"] = "Lost" if key in lost else "Ended"
            self.live = set(assigned.values()) | (lost & self.history.keys())
        rows = []
        for i, coords in enumerate(boxes.xyxy):
            x1, y1, x2, y2 = map(int, coords)
            x, y = (x1+x2)//2, (y1+y2)//2
            key = assigned.get(i)
            cls = int(boxes.cls[i])
            label = result.names[cls]
            row = dict(frame=frame, seconds=timestamp, class_id=cls, label=label,
                       confidence=round(float(boxes.conf[i]), 4), id=key,
                       box=[x1,y1,x2,y2], x=x, y=y, displacement=0.)
            rows.append(row)
            if key is None:
                continue
            item = self.history.setdefault(key, dict(id=key, label=label, start=timestamp,
                                                     distance_px=0., path=[], samples=0))
            px, py = self.previous.get(key, (x, y))
            self.previous[key] = x, y
            row["displacement"] = round(hypot(x-px, y-py), 2)
            item.update(end=timestamp, status="Active", age_s=round(timestamp-item["start"], 3),
                        samples=item["samples"]+1, distance_px=round(item["distance_px"]+row["displacement"], 2))
            path = item["path"]
            if not path or timestamp-path[-1][0] >= .25:
                if len(path) >= 240:
                    path[:] = path[::2]
                path.append([timestamp,x,y])
        return rows
