"""Loopback-only UI. Send results as each model finishes, never persist inputs."""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock

from vision import ROOT, MODEL, OBJECTS, decode_image, experiment, availability, ollama

PORT = 8765
ORIGIN = f"http://127.0.0.1:{PORT}"
lock = Lock()


class App(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(60)

    def log_message(self, *args):
        # Keep prompts, file names, images and replies out of access logs.
        pass

    def headers_for(self, mime, status=200):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'none'; img-src 'self' data: blob:; "
                         "style-src 'self' 'unsafe-inline'; script-src 'self'; connect-src 'self'; "
                         "frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        self.end_headers()

    def host_ok(self):
        return self.headers.get("Host") in (f"127.0.0.1:{PORT}", f"localhost:{PORT}")

    def emit(self, row):
        self.wfile.write((json.dumps(row, ensure_ascii=False, allow_nan=False)+"\n").encode())
        self.wfile.flush()

    def do_GET(self):
        if not self.host_ok():
            return self.send_error(403)
        if self.path == "/status":
            self.headers_for("application/json")
            try:
                ok = any(x["name"] == MODEL for x in ollama("tags")["models"])
                error = "" if ok else "Model missing. Run ollama pull " + MODEL
            except RuntimeError as exc:
                error = str(exc)
            return self.emit(dict(model=MODEL, error=error, objects=sorted(OBJECTS), **availability()))
        assets = {"/": ("index.html","text/html; charset=utf-8"),
                  "/app.js": ("app.js","text/javascript; charset=utf-8"),
                  "/style.css": ("style.css","text/css; charset=utf-8")}
        if self.path not in assets:
            return self.send_error(404)
        file, mime = assets[self.path]
        self.headers_for(mime)
        self.wfile.write((ROOT / file).read_bytes())

    def do_POST(self):
        if not self.host_ok() or self.headers.get("Origin") != "http://" + self.headers["Host"]:
            return self.send_error(403)
        if self.path != "/ask" or self.headers.get_content_type() != "application/json":
            return self.send_error(400)
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 1 <= length <= 7_000_000:
                return self.send_error(413)
            data = json.loads(self.rfile.read(length))
            if not isinstance(data, dict) or not isinstance(data.get("question"), str):
                raise ValueError("A question is required.")
            question = data["question"].strip()
            if not 1 <= len(question) <= 1000 or not isinstance(data.get("image"), str):
                raise ValueError("Choose an image and ask a question up to 1,000 characters.")
            image = decode_image(data["image"])
        except (ValueError, TypeError, RecursionError):
            self.headers_for("application/json", 400)
            return self.emit({"error":"Invalid image or question. Choose a new image and try again."})
        if not lock.acquire(blocking=False):
            self.headers_for("application/json", 409)
            return self.emit({"error":"Another local question is running. Please retry in a moment."})
        try:
            self.headers_for("application/x-ndjson")
            try:
                for result in experiment(image, question):
                    self.emit(result)
                self.emit({"stage":"done"})
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as exc:
                reason = str(exc) if isinstance(exc, RuntimeError) and (
                    str(exc).startswith(("Local Ollama","Ollama returned","Model unavailable","The vision model"))
                ) else f"Local inference failed ({type(exc).__name__}). Check the setup and retry."
                self.emit({"stage":"error", "text": reason})
        finally:
            lock.release()


if __name__ == "__main__":
    print("EviSlot Live at " + ORIGIN, flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), App).serve_forever()
