"""One managed inference slot. Control messages are keyed by job and browser owner."""
import logging
import threading
import time
import uuid

from backend.storage import data_manager
from backend.processing import video_processor

LOCK = threading.Condition()
ACTIVE = {"Starting","Running","Pausing","Paused","Stopping","Saving"}
current = None


class Job:
    def __init__(self, video_id, vision, owner):
        self.owner = owner
        self.vision = vision
        self.paused = 0.
        self.started = time.monotonic()
        self.status = dict(job_id=uuid.uuid4().hex, video_id=video_id, status="Starting",
                           frames=0,total=0,seconds=0.,fps=0.,message="Preparing analysis")

    def checkpoint(self, frames, total, source_fps):
        with LOCK:
            if self.status["status"] == "Pausing":
                start = time.monotonic()
                self.status.update(status="Paused")
                # A lost browser must not leave the sole processing slot blocked forever.
                if not LOCK.wait_for(lambda: self.status["status"] != "Paused", timeout=1800):
                    self.status.update(status="Stopping")
                self.paused += time.monotonic()-start
            if self.status["status"] == "Stopping":
                raise video_processor.Cancelled()
            elapsed = max(.001,time.monotonic()-self.started-self.paused)
            self.status.update(status="Running",frames=frames,total=total,
                               seconds=round(frames/source_fps,2),fps=round(frames/elapsed,2))

    def finish(self):
        with LOCK:
            if self.status["status"] == "Stopping":
                raise video_processor.Cancelled()
            self.status.update(status="Saving", message="Checking and saving output")

    def progress(self, fraction, frames, total, message):
        with LOCK:
            self.status["message"] = message

    def run(self):
        try:
            result = video_processor.process_video(self.status["video_id"], vision=self.vision,
                                                    progress_callback=self.progress,control=self)
            state = "Completed" if result["ok"] else "Stopped" if result.get("cancelled") else "Failed"
            with LOCK:
                self.status.update(status=state, message=result["message"])
                if result["ok"]:
                    s = result["summary"]
                    self.status.update(run_id=s["run_id"],fps=s["processing_fps"],total=s["frames_total"])
        except Exception as error:
            logging.error("Worker stopped: %s",type(error).__name__)
            with LOCK:
                self.status.update(status="Failed",message="Analysis interrupted. Check storage and video format.")


def busy():
    with LOCK:
        return bool(current and current.status["status"] in ACTIVE)


def status(owner):
    with LOCK:
        if not current:
            return {"status":"Idle"}
        if current.owner != owner:
            return {"status":"Busy" if busy() else "Idle"}
        return current.status.copy()


def start(video_id, vision, owner):
    global current
    with LOCK:
        if busy():
            return {"error":"Another analysis is already in progress."}
        if not owner or type(vision) is not bool or not data_manager.get_video(video_id):
            return {"error":"Choose a valid uploaded video."}
        current = Job(video_id,vision,owner)
        threading.Thread(target=current.run, name="visionpulse-analysis", daemon=True).start()
        return status(owner)


def control(owner, job_id, action):
    global current
    with LOCK:
        if not current or current.owner != owner or current.status["job_id"] != job_id:
            return {"error":"This analysis is no longer active."}
        state = current.status["status"]
        if action == "Pause" and state in ("Starting","Running"):
            current.status.update(status="Pausing")
        elif action == "Resume" and state in ("Paused","Pausing"):
            current.status.update(status="Running")
        elif action == "Stop" and state in {"Starting","Running","Pausing","Paused"}:
            current.status.update(status="Stopping")
        elif action == "Reset" and not busy():
            current = None
        LOCK.notify_all()
        return status(owner)
