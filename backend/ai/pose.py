"""COCO-17 matching by current overlap with a track-specific continuity bonus."""
from math import atan2, degrees, hypot

import cv2

EDGES = [(0,1),(0,2),(1,3),(2,4),(5,6),(5,7),(7,9),(6,8),(8,10),
         (5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16)]


def overlap(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = sum((x2-x1)*(y2-y1) for x1,y1,x2,y2 in (a,b))
    return w*h / max(1,area-w*h)


def angle(a, b, c):
    x, y = a[0]-b[0], a[1]-b[1]
    u, v = c[0]-b[0], c[1]-b[1]
    if min(hypot(x,y), hypot(u,v)) < 1:
        return None
    return round(degrees(atan2(abs(x*v-y*u), x*u+y*v)), 1)


def geometry(points):
    out = {}
    for side, offset in [("left",0), ("right",1)]:
        s, h, k, a = [points[i+offset] for i in (5,11,13,15)]
        if s and h and hypot(s[0]-h[0],s[1]-h[1]) > 1:
            out["torso"] = round(degrees(atan2(abs(s[0]-h[0]), abs(s[1]-h[1]))),1)
            if k:
                out[side+"_hip"] = angle(s,h,k)
        if h and k and a:
            out[side+"_knee"] = angle(h,k,a)
    return out


def associate(rows, pose, previous, threshold):
    if pose is None or pose.keypoints is None:
        return
    rects = pose.boxes.xyxy.tolist()
    points = pose.keypoints.data.tolist()
    candidates = []
    for i, r in enumerate(rows):
        if r["label"] != "person":
            continue
        for j, rect in enumerate(rects):
            score = overlap(r["box"],rect)
            if score >= .35:
                old = previous.get(r["id"])
                if old and r["seconds"]-old[0] < 1:
                    score += .2*overlap(old[1],rect)
                candidates.append((score,i,j))
    used = set()
    for _, i, j in sorted(candidates, reverse=True):
        r = rows[i]
        if j in used or "points" in r or len(points[j]) != 17:
            continue
        used.add(j)
        if r["id"] is not None:
            previous[r["id"]] = (r["seconds"],rects[j])
        r["points"] = [[round(x),round(y),round(p,3)] if p >= threshold else None
                       for x,y,p in points[j]]
        r.update(geometry(r["points"]))


def draw(canvas, points, cfg):
    if cfg["skeleton"]:
        for i,j in EDGES:
            if points[i] and points[j]:
                cv2.line(canvas, tuple(points[i][:2]), tuple(points[j][:2]), (255,180,60), 2, cv2.LINE_AA)
    if cfg["keypoints"]:
        for p in points:
            if p:
                cv2.circle(canvas, tuple(p[:2]), 3, (60,225,255), -1)
