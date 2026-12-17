"""Loopback-only VisionPulse API. Serialize requests to protect CSV writes."""

import json
import logging
import mmap
import os
import shutil
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer as HTTPServer
from logging.handlers import RotatingFileHandler
from pathlib import Path
from urllib.parse import unquote

import cv2
import pandas as pd

from backend import config_manager, database
from backend.operations import OPERATIONS, parse_arguments
from backend.processing import jobs, live_camera, video_validator
from backend.storage import data_manager, local_media


def bootstrap():
    config_manager.ensure_directories()
    data_manager.ensure_csv_files()
    database.connect(config_manager.DATA_DIR, data_manager.CSV_SCHEMAS)
    config_manager.load_settings()

    for video in data_manager.list_videos().itertuples():
        if video.status == "Processing":
            data_manager.update_video_record(
                video.video_id,
                {"status": "Interrupted"},
            )


def _extract_preview_frame(video_path: Path) -> bytes | None:
    if not video_path.is_file():
        return None

    capture = cv2.VideoCapture(str(video_path))
    try:
        ok, frame = capture.read()
        if not ok or frame is None:
            return None

        encoded, buffer = cv2.imencode(".jpg", frame)
        return buffer.tobytes() if encoded else None
    finally:
        capture.release()


def encode(value):
    if isinstance(value, pd.DataFrame):
        return {
            "table": json.loads(
                value.to_json(orient="split", date_format="iso")
            )
        }

    return {"result": value}


POST_LOCK = threading.Lock()

OPERATIONS_BLOCKED_DURING_ANALYSIS = {
    "video_processor.process_video",
    "data_manager.delete_video",
    "data_manager.reset_all_csvs",
    "config_manager.clear_storage_directories",
    "sessions.remove",
    "sessions.modify",
    "upload",
    "config_manager.save_settings",
    "config_manager.reset_settings",
    "report_generator.export_report_json",
    "report_generator.export_report_csv",
    "notification_manager.clear_notifications",
    "notification_manager.mark_all_as_read",
    "notification_manager.mark_as_read",
    "notification_manager.add_notification",
    "config_manager.save_app_state",
}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        # Keep signed URLs, video filenames, and request arguments out of access logs.
        pass

    def setup(self):
        super().setup()
        self.connection.settimeout(60)

    def do_GET(self):
        if self.path.startswith("/live-camera/"):
            ticket = self.path.removeprefix("/live-camera/")

            if len(ticket) != 32 or not ticket.isascii():
                return self.reply(404)

            return live_camera.serve(self, ticket)

        try:
            local_media.serve(self)
        except (ConnectionError, TimeoutError):
            pass
        except (ValueError, OSError):
            self.reply(400)

    def reply(self, status, payload=b"", mime="application/octet-stream"):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def event(self, obj):
        self.wfile.write((json.dumps(obj, default=str) + "\n").encode())

    def media(self, video_id, kind):
        video = data_manager.get_video(video_id)

        if not video or kind not in {"original", "processed", "preview"}:
            return self.reply(404)

        processed = kind == "processed"
        path_key = "processed_path" if processed else "file_path"
        path = Path(video[path_key]).resolve()
        folder = (
            config_manager.PROCESSED_DIR
            if processed
            else config_manager.UPLOADS_DIR
        )

        if not path.is_relative_to(folder.resolve()) or not path.is_file():
            return self.reply(404)

        if kind == "preview":
            return self.reply(
                200,
                _extract_preview_frame(path) or b"",
                "image/jpeg",
            )

        with path.open("rb") as source:
            self.send_response(200)
            self.send_header("Content-Length", str(path.stat().st_size))
            self.end_headers()
            shutil.copyfileobj(source, self.wfile)

    def do_POST(self):
        if self.path in ("/jobs.control", "/jobs.status"):
            return self.handle_post()

        with POST_LOCK:
            self.handle_post()

    def handle_post(self):
        if self.headers.get("X-VisionPulse") != "1" or self.headers.get("Origin"):
            return self.reply(403)

        name = self.path[1:]
        if name not in OPERATIONS and name not in {"upload", "media"}:
            return self.reply(404)

        try:
            size = int(self.headers.get("Content-Length", "0"))
            limit = 500 if name == "upload" else 16

            if not 0 <= size <= limit * 1024**2:
                return self.reply(413)

            if name == "upload":
                filename = Path(
                    unquote(self.headers.get("X-Filename", ""))
                ).name

                if not filename:
                    return self.reply(400)

                if not size:
                    return self.stream_result(name, [filename, b""], {})

                with tempfile.TemporaryFile(dir=config_manager.UPLOADS_DIR) as temporary:
                    remaining = size

                    while remaining:
                        chunk = self.rfile.read(min(remaining, 1024 * 1024))
                        if not chunk:
                            return self.reply(400)

                        temporary.write(chunk)
                        remaining -= len(chunk)

                    temporary.flush()

                    with mmap.mmap(
                        temporary.fileno(),
                        0,
                        access=mmap.ACCESS_READ,
                    ) as payload:
                        return self.stream_result(name, [filename, payload], {})

            args, kwargs = parse_arguments(name, self.rfile.read(size))

        except ValueError as error:
            if name == "config_manager.save_settings":
                payload = json.dumps({"error": str(error)}).encode()
                return self.reply(200, payload, "application/x-ndjson")

            return self.reply(400)

        except (TypeError, AttributeError, OSError):
            return self.reply(400)

        if name == "media":
            return self.media(*args)

        self.stream_result(name, args, kwargs)

    def stream_result(self, name, args, kwargs):
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.end_headers()

        try:
            if name in OPERATIONS_BLOCKED_DURING_ANALYSIS and jobs.busy():
                self.event(
                    {
                        "error": (
                            "Finish or stop the active analysis "
                            "before changing local data."
                        )
                    }
                )
                return

            if name == "video_processor.process_video":
                kwargs["progress_callback"] = lambda *values: self.event(
                    {"progress": values}
                )

            operation = (
                video_validator.ingest_uploaded_video
                if name == "upload"
                else OPERATIONS[name]
            )
            result = operation(*args, **kwargs)

            if name.startswith("report_generator.export_"):
                result = (result[0].name, result[1])

            self.event(encode(result))

        except Exception as exc:
            logging.error("Failed operation %s (%s)", name, type(exc).__name__)
            self.event(
                {
                    "error": (
                        "Local operation failed. "
                        "Check settings, disk space and the backend log."
                    )
                }
            )


if __name__ == "__main__":
    bootstrap()

    logging.basicConfig(
        level=logging.ERROR,
        handlers=[
            RotatingFileHandler(
                config_manager.DATA_DIR / "analysis.log",
                maxBytes=1_000_000,
                backupCount=2,
            )
        ],
    )

    port = int(os.getenv("VISIONPULSE_PORT", "8765"))
    with HTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"VisionPulse listening on {server.server_address}")
        server.serve_forever()