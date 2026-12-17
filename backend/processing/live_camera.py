"""Moving phone video with independently updated person detections."""

from __future__ import annotations

import logging
import os
import secrets
import threading
import time
from urllib.parse import urlsplit

import cv2
import torch
from ultralytics import YOLO

from backend.processing import jobs
from backend.setup_models import MODELS


VIDEO_FPS = 18
VIDEO_WIDTH = 800
DETECTION_SIZE = 320
IDLE_SECONDS = 20
BOX_MAX_AGE = 1.1

_lock = threading.Lock()
_session: CameraSession | None = None


def _phone_video_url() -> str:
    snapshot_url = os.environ.get("VISIONPULSE_CAMERA_SNAPSHOT_URL", "").strip()
    parts = urlsplit(snapshot_url)

    if (
        parts.scheme != "http"
        or not parts.hostname
        or parts.username is not None
        or parts.password is not None
        or not parts.path.endswith("/shot.jpg")
    ):
        raise ValueError(
            "Set VISIONPULSE_CAMERA_SNAPSHOT_URL to your working HTTP /shot.jpg address."
        )

    return parts._replace(
        path=parts.path.removesuffix("/shot.jpg") + "/video",
        query="",
        fragment="",
    ).geturl()


class CameraSession:
    def __init__(self, owner: str, video_url: str):
        self.owner = owner
        self.video_url = video_url
        self.ticket = secrets.token_urlsafe(24)

        self.stop_event = threading.Event()
        self.ready = threading.Condition()

        self.frame_id = 0
        self.latest_frame = None
        self.boxes: list[tuple[int, int, int, int, float]] = []
        self.detection_time = 0.0
        self.last_viewed = time.monotonic()
        self.error = ""

        self.capture_thread = threading.Thread(
            target=self.capture,
            name="vp-live-capture",
            daemon=True,
        )
        self.detect_thread = threading.Thread(
            target=self.detect,
            name="vp-live-detection",
            daemon=True,
        )

    def start(self) -> None:
        self.capture_thread.start()
        self.detect_thread.start() 

    def stop(self) -> None:
        self.stop_event.set()
        with self.ready:
            self.ready.notify_all()

    def fail(self, message: str) -> None:
        with self.ready:
            self.error = message
        self.stop()

    def capture(self) -> None:
        camera = cv2.VideoCapture()

        try:
            opened = camera.open(
                self.video_url,
                cv2.CAP_FFMPEG,
                [
                    cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 4000,
                    cv2.CAP_PROP_READ_TIMEOUT_MSEC, 3000,
                ],
            )
            if not opened:
                self.fail("Could not open the phone's /video stream.")
                return

            while not self.stop_event.is_set():
                with self.ready:
                    idle = time.monotonic() - self.last_viewed > IDLE_SECONDS

                if idle:
                    self.stop()
                    return

                ok, frame = camera.read()
                if not ok:
                    self.fail("The phone stream stopped. Check the camera app and reconnect.")
                    return

                height, width = frame.shape[:2]
                if width > VIDEO_WIDTH:
                    frame = cv2.resize(
                        frame,
                        (VIDEO_WIDTH, max(1, round(height * VIDEO_WIDTH / width))),
                        interpolation=cv2.INTER_AREA,
                    )

                # Keep only the newest frame. Old frames never queue for inference.
                with self.ready:
                    self.latest_frame = frame
                    self.frame_id += 1
                    self.ready.notify_all()

        except Exception:
            logging.exception("Live Camera capture failed")
            self.fail("Could not read video from the phone.")
        finally:
            camera.release()

    def detect(self) -> None:
        try:
            device = 0 if torch.cuda.is_available() else "cpu"
            model = YOLO(str(MODELS / "yolov8n.pt"))
            previous_frame = 0

            while not self.stop_event.is_set():
                with self.ready:
                    self.ready.wait_for(
                        lambda: (
                            self.stop_event.is_set()
                            or self.frame_id != previous_frame
                        ),
                        timeout=0.5,
                    )
                    if self.stop_event.is_set():
                        break

                    image = self.latest_frame
                    if image is None or self.frame_id == previous_frame:
                        continue

                    previous_frame = self.frame_id

                if jobs.busy():
                    self.fail("Live Camera stopped because another analysis job started.")
                    break

                result = model.predict(
                    image,
                    imgsz=DETECTION_SIZE,
                    classes=[0],
                    conf=0.35,
                    max_det=30,
                    device=device,
                    verbose=False,
                )[0]

                boxes = [
                    (int(x1), int(y1), int(x2), int(y2), float(confidence))
                    for x1, y1, x2, y2, confidence, _class_id
                    in result.boxes.data.cpu().tolist()
                ]

                with self.ready:
                    self.boxes = boxes
                    self.detection_time = time.monotonic()

        except Exception:
            logging.exception("Live Camera YOLO inference failed")
            self.fail("YOLO could not start or analyze the phone feed. Check analysis.log.")


def start(owner: str) -> dict:
    global _session

    if not isinstance(owner, str) or not 16 <= len(owner) <= 128:
        return {"ok": False, "message": "Invalid camera session."}

    with _lock:
        current = _session

        if current is not None:
            if not current.stop_event.is_set():
                if current.owner == owner:
                    with current.ready:
                        current.last_viewed = time.monotonic()
                    return {"ok": True, "stream_path": f"/live-camera/{current.ticket}"}

                return {"ok": False, "message": "The camera is open in another dashboard session."}

            if current.capture_thread.is_alive() or current.detect_thread.is_alive():
                return {"ok": False, "message": "The previous session is closing. Retry in a few seconds."}

        if jobs.busy():
            return {"ok": False, "message": "Finish the current analysis job first."}

        if not (MODELS / "yolov8n.pt").is_file():
            return {"ok": False, "message": "Run python -m backend.setup_models to install yolov8n.pt."}

        try:
            video_url = _phone_video_url()
        except ValueError as exc:
            return {"ok": False, "message": str(exc)}

        _session = CameraSession(owner, video_url)
        _session.start()

        return {"ok": True, "stream_path": f"/live-camera/{_session.ticket}"}


def frame(owner: str) -> dict:
    """Report session status through the existing frontend API contract."""
    with _lock:
        current = _session

        if current is None or current.owner != owner:
            return {"ok": False, "message": "The camera session has ended."}

        with current.ready:
            return {
                "ok": not current.stop_event.is_set(),
                "message": current.error or "The camera session has ended.",
            }


def stop(owner: str) -> dict:
    with _lock:
        if _session is not None and _session.owner == owner:
            _session.stop()

    return {"ok": True}


def serve(handler, ticket: str) -> None:
    """Stream annotated JPEG frames to the authenticated dashboard viewer."""
    with _lock:
        current = _session
        if (
            current is None
            or current.stop_event.is_set()
            or not secrets.compare_digest(ticket, current.ticket)
        ):
            handler.reply(404)
            return

    handler.send_response(200)
    handler.send_header("Content-Type", "multipart/x-mixed-replace; boundary=vpframe")
    handler.send_header("Cache-Control", "no-store")
    handler.end_headers()

    last_sent_id = 0

    try:
        while not current.stop_event.is_set():
            with current.ready:
                current.last_viewed = time.monotonic()
                current.ready.wait_for(
                    lambda: (
                        current.stop_event.is_set()
                        or current.frame_id != last_sent_id
                    ),
                    timeout=0.5,
                )

                if current.stop_event.is_set():
                    break

                if current.latest_frame is None or current.frame_id == last_sent_id:
                    continue

                image = current.latest_frame
                last_sent_id = current.frame_id
                has_recent_detection = (
                    current.detection_time > 0
                    and time.monotonic() - current.detection_time <= BOX_MAX_AGE
                )
                boxes = current.boxes if has_recent_detection else []

            display = image.copy()
            gold = (161, 195, 237)

            for x1, y1, x2, y2, confidence in boxes:
                cv2.rectangle(display, (x1, y1), (x2, y2), gold, 2, cv2.LINE_AA)
                cv2.putText(
                    display,
                    f"Person {confidence:.0%}",
                    (x1, max(18, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    gold,
                    1,
                    cv2.LINE_AA,
                )

            label = (
                f"Visible people: {len(boxes)}"
                if has_recent_detection
                else "Waiting for detection"
            )

            cv2.rectangle(display, (8, 8), (228, 38), (20, 17, 16), -1)
            cv2.putText(
                display,
                label,
                (16, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                gold,
                1,
                cv2.LINE_AA,
            )

            ok, jpeg = cv2.imencode(
                ".jpg",
                display,
                [cv2.IMWRITE_JPEG_QUALITY, 76],
            )
            if not ok:
                continue

            payload = jpeg.tobytes()
            header = (
                "--vpframe\r\n"
                "Content-Type: image/jpeg\r\n"
                f"Content-Length: {len(payload)}\r\n\r\n"
            )
            handler.wfile.write(header.encode("ascii") + payload + b"\r\n")
            current.stop_event.wait(1.0 / VIDEO_FPS)

    except (OSError, TimeoutError):
        # Closing the dashboard disconnects the browser from this stream.
        pass