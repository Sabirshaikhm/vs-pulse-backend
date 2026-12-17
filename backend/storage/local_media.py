"""Expiring loopback media capabilities with byte-range support for HTML5 playback."""
import hashlib
import hmac
import mimetypes
import re
import secrets
import time
from pathlib import Path

from backend import config_manager as config
from backend.storage import data_manager, sessions

SECRET = secrets.token_bytes(32)


def locate(identifier, kind):
    if identifier.startswith("run_"):
        return sessions.artifact(identifier,kind)
    if kind not in ("original","processed") or not re.fullmatch("vid_[a-f0-9]{10}",identifier):
        return None
    video = data_manager.get_video(identifier)
    if not video:
        return None
    proxy = config.PROCESSED_DIR / f"{identifier}_source.webm"
    if kind == "original" and proxy.is_file() and not proxy.is_symlink():
        return proxy
    processed = kind == "processed"
    root = config.PROCESSED_DIR if processed else config.UPLOADS_DIR
    path = Path(video["processed_path" if processed else "file_path"]).resolve()
    return path if path.is_file() and path.is_relative_to(root.resolve()) else None


def sign(value):
    return hmac.new(SECRET,value.encode(),hashlib.sha256).hexdigest()


def ticket(identifier, kind, download=False):
    path = locate(identifier,kind)
    if not path:
        return None
    value = f"{identifier}/{kind}/{int(bool(download))}/{(int(time.time())//600+12)*600}"
    return f"/local/{value}/{sign(value)}"


def serve(handler):
    parts = handler.path.split("/")
    if len(parts)!=7 or parts[1]!="local":
        return handler.reply(404)
    _,_,identifier,kind,download,expires,mac = parts
    if not hmac.compare_digest(sign("/".join(parts[2:6])),mac) or int(expires)<time.time():
        return handler.reply(403)
    path = locate(identifier,kind)
    if not path:
        return handler.reply(404)
    size = path.stat().st_size
    start,end = 0,size-1
    request = handler.headers.get("Range")
    if request:
        match = re.fullmatch(r"bytes=(\d*)-(\d*)",request)
        if not match or not any(match.groups()):
            return handler.reply(416)
        a,b = match.groups()
        start = int(a) if a else max(0,size-int(b))
        if b and a:
            end = min(end,int(b))
        if start>end:
            return handler.reply(416)
    handler.send_response(206 if request else 200)
    handler.send_header("Content-Type",mimetypes.guess_type(str(path))[0] or "application/octet-stream")
    handler.send_header("Cache-Control","no-store")
    handler.send_header("Accept-Ranges","bytes")
    handler.send_header("X-Content-Type-Options","nosniff")
    handler.send_header("Content-Length",str(end-start+1))
    if request:
        handler.send_header("Content-Range",f"bytes {start}-{end}/{size}")
    if download:
        handler.send_header("Content-Disposition",f'attachment; filename="{identifier}_{kind}{path.suffix}"')
    handler.end_headers()
    with path.open("rb") as source:
        source.seek(start)
        remaining = end-start+1
        while remaining:
            block = source.read(min(remaining,256*1024))
            if not block:
                break
            handler.wfile.write(block)
            remaining -= len(block)
