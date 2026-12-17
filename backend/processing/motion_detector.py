"""OpenCV and NumPy motion detection, brightness analysis, and HUD rendering."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from backend import config_manager

# VisionPulse BGR colors for OpenCV overlays
BGR_GOLD = (55, 175, 212)       # #D4AF37
BGR_CHAMPAGNE = (119, 212, 242) # #F2D477
BGR_OBSIDIAN = (14, 14, 14)     # #0E0E0E
BGR_SUCCESS = (94, 197, 34)     # #22C55E
BGR_WARNING = (11, 158, 245)    # #F59E0B
BGR_ERROR = (75, 75, 240)       # #F04B4B


@dataclass
class FrameMotionResult:
    """Telemetry and annotated output for a single analyzed frame."""

    annotated_frame: np.ndarray
    motion_percent: float
    motion_pixels: int
    contour_count: int
    avg_brightness: float
    min_brightness: float
    max_brightness: float
    motion_level: str
    bboxes: list[tuple[int, int, int, int]]


def resize_frame_for_processing(
    frame: np.ndarray,
    resolution_label: str,
) -> np.ndarray:
    """Resize a frame while preserving aspect ratio within target bounds."""
    target = config_manager.RESOLUTION_OPTIONS.get(resolution_label)
    if target is None:
        return frame
    max_w, max_h = target
    h, w = frame.shape[:2]
    if w <= max_w and h <= max_h:
        return frame
    scale = min(max_w / float(w), max_h / float(h))
    new_w = max(2, int(round(w * scale)) // 2 * 2)
    new_h = max(2, int(round(h * scale)) // 2 * 2)
    return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)


def preprocess_frame(frame: np.ndarray, blur_size: int = 21) -> np.ndarray:
    """Convert BGR frame to blurred grayscale for noise-resistant motion detection."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    k = blur_size if blur_size % 2 == 1 else blur_size + 1
    return cv2.GaussianBlur(gray, (k, k), 0)


def compute_brightness_metrics(gray_frame: np.ndarray) -> tuple[float, float, float]:
    """Use NumPy to compute mean, min, and max frame luminance."""
    arr = gray_frame.astype(np.float32, copy=False)
    return (
        round(float(np.mean(arr)), 2),
        round(float(np.min(arr)), 2),
        round(float(np.max(arr)), 2),
    )


def classify_motion_level(motion_percent: float, high_threshold: float = 12.0) -> str:
    """Categorize motion percentage into discrete severity levels."""
    if motion_percent >= high_threshold * 1.75:
        return "Critical"
    if motion_percent >= high_threshold:
        return "High"
    if motion_percent >= max(1.5, high_threshold * 0.25):
        return "Moderate"
    return "Low"


class MotionDetector:
    """Stateful OpenCV motion detector supporting Frame Differencing and MOG2."""

    def __init__(
        self,
        sensitivity: int = 25,
        min_contour_area: int = 500,
        high_motion_threshold: float = 12.0,
        algorithm: str = "Frame Differencing",
    ) -> None:
        self.sensitivity = max(5, min(100, int(sensitivity)))
        self.min_contour_area = max(100, int(min_contour_area))
        self.high_motion_threshold = float(high_motion_threshold)
        self.algorithm = algorithm
        self.delta_threshold = max(8, int(65 - (self.sensitivity * 0.55)))
        self._prev_gray: np.ndarray | None = None
        self._bg_subtractor = (
            cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=28, detectShadows=False)
            if algorithm == "MOG2 Background Subtraction"
            else None
        )
        self._dilate_kernel = np.ones((5, 5), dtype=np.uint8)

    def analyze_frame(
        self,
        frame: np.ndarray,
        timestamp_str: str,
        frame_index: int,
    ) -> FrameMotionResult:
        """Analyze a video frame for motion and render VisionPulse HUD overlays."""
        blurred_gray = preprocess_frame(frame)
        avg_b, min_b, max_b = compute_brightness_metrics(blurred_gray)

        if self._bg_subtractor is not None:
            fg_mask = self._bg_subtractor.apply(blurred_gray)
            _, thresh = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)
        else:
            if self._prev_gray is None or self._prev_gray.shape != blurred_gray.shape:
                self._prev_gray = blurred_gray
                thresh = np.zeros_like(blurred_gray)
            else:
                frame_delta = cv2.absdiff(self._prev_gray, blurred_gray)
                _, thresh = cv2.threshold(frame_delta, self.delta_threshold, 255, cv2.THRESH_BINARY)
                self._prev_gray = blurred_gray

        dilated = cv2.dilate(thresh, self._dilate_kernel, iterations=2)
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        bboxes: list[tuple[int, int, int, int]] = []
        for cnt in contours:
            if cv2.contourArea(cnt) >= self.min_contour_area:
                x, y, w, h = cv2.boundingRect(cnt)
                bboxes.append((x, y, w, h))

        total_pixels = max(1, dilated.shape[0] * dilated.shape[1])
        motion_pixels = int(np.count_nonzero(dilated))
        motion_percent = round((motion_pixels / float(total_pixels)) * 100.0, 2)
        motion_level = classify_motion_level(motion_percent, self.high_motion_threshold)

        annotated = self._draw_overlay(
            frame=frame,
            bboxes=bboxes,
            motion_percent=motion_percent,
            motion_level=motion_level,
            timestamp_str=timestamp_str,
            frame_index=frame_index,
        )

        return FrameMotionResult(
            annotated_frame=annotated,
            motion_percent=motion_percent,
            motion_pixels=motion_pixels,
            contour_count=len(bboxes),
            avg_brightness=avg_b,
            min_brightness=min_b,
            max_brightness=max_b,
            motion_level=motion_level,
            bboxes=bboxes,
        )

    def _draw_overlay(
        self,
        frame: np.ndarray,
        bboxes: list[tuple[int, int, int, int]],
        motion_percent: float,
        motion_level: str,
        timestamp_str: str,
        frame_index: int,
    ) -> np.ndarray:
        canvas = frame.copy()
        level_color = BGR_GOLD
        if motion_level == "Critical":
            level_color = BGR_ERROR
        elif motion_level == "High":
            level_color = BGR_WARNING
        elif motion_level == "Low":
            level_color = BGR_SUCCESS

        for idx, (x, y, w, h) in enumerate(bboxes[:25], start=1):
            cv2.rectangle(canvas, (x, y), (x + w, y + h), BGR_GOLD, 2)
            corner = max(6, min(14, min(w, h) // 4))
            cv2.line(canvas, (x, y), (x + corner, y), BGR_CHAMPAGNE, 2)
            cv2.line(canvas, (x, y), (x, y + corner), BGR_CHAMPAGNE, 2)
            cv2.line(canvas, (x + w, y + h), (x + w - corner, y + h), BGR_CHAMPAGNE, 2)
            cv2.line(canvas, (x + w, y + h), (x + w, y + h - corner), BGR_CHAMPAGNE, 2)

            cv2.putText(
                canvas,
                f"MOTION #{idx}",
                (x, max(16, y - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                BGR_CHAMPAGNE,
                1,
                cv2.LINE_AA,
            )

        h, w = canvas.shape[:2]
        hud_h = min(36, max(28, int(h * 0.07)))
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, 0), (w, hud_h), BGR_OBSIDIAN, -1)
        cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0, canvas)
        cv2.line(canvas, (0, hud_h), (w, hud_h), BGR_GOLD, 1)

        hud_text = (
            f"VISIONPULSE | {timestamp_str} | F:{frame_index} | "
            f"MOTION: {motion_percent:.1f}% ({motion_level.upper()}) | ZONES: {len(bboxes)}"
        )
        font_scale = 0.42 if w < 640 else 0.52
        cv2.putText(
            canvas,
            hud_text,
            (10, int(hud_h * 0.68)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            BGR_CHAMPAGNE,
            1,
            cv2.LINE_AA,
        )
        cv2.circle(canvas, (max(12, w - 16), hud_h // 2), 5, level_color, -1)
        return canvas
