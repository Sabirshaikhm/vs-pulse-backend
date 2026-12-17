"""Small fixed grids. Positions and displacement are in output pixels."""
import cv2
import numpy as np


class Movement:
    def __init__(self):
        self.grids = {name: np.zeros((18,32), np.float32) for name in ("occupancy","movement")}

    def update(self, people, width, height):
        for r in people:
            y = min(17, max(0, int(18*r["y"]/height)))
            x = min(31, max(0, int(32*r["x"]/width)))
            self.grids["occupancy"][y,x] += 1
            self.grids["movement"][y,x] += r["displacement"]

    def summary(self):
        result = {}
        for name, grid in self.grids.items():
            smooth = cv2.GaussianBlur(grid,(5,5),.85)
            result[name] = np.round(smooth/max(float(smooth.max()),1e-8),3).tolist()
        return result
