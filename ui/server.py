"""nfLLM web UI: serves ui/static and POST /api/chat over harness.run (standard library only).

    py ui/server.py                         # http://127.0.0.1:8765, this machine only
    py ui/server.py --host 0.0.0.0          # also reachable from your phone on the same Wi-Fi
"""
import argparse
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import harness  # noqa: E402

STATIC = os.path.join(ROOT, "ui", "static")
FILES = {"/": ("index.html", "text/html"), "/app.css": ("app.css", "text/css"),
         "/app.js": ("app.js", "text/javascript")}
ROLES = {"user", "assistant", "tool"}
MAX_BODY = 200_000
LOCK = threading.Lock()  # Ollama runs one generation at a time; queue requests instead of racing


def clean_history(messages):
    """Validate the client-held history before it reaches the model."""
    if not isinstance(messages, list) or not messages or len(messages) > 60:
        raise ValueError("messages must be a non-empty list of at most 60 turns")
    out = []
    for m in messages:
        if not isinstance(m, dict) or m.get("role") not in ROLES or not isinstance(m.get("content", ""), str):
            raise ValueError("each message needs a role (user/assistant/tool) and string content")
        out.append({k: m[k] for k in ("role", "content", "tool_calls", "tool_name") if k in m})
    if out[-1]["role"] != "user":
        raise ValueError("the last message must be from the user")
    return out


class Handler(BaseHTTPRequestHandler):
    model = "football-qwen3b-q8"

    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/api/info":
            return self._send(200, {"model": self.model})
        if path not in FILES:
            return self._send(404, {"error": "not found"})
        name, ctype = FILES[path]
        with open(os.path.join(STATIC, name), "rb") as f:
            self._send(200, f.read(), ctype)

    def do_POST(self):
        if self.path != "/api/chat":
            return self._send(404, {"error": "not found"})
        try:
            n = int(self.headers.get("Content-Length", 0))
            if n <= 0 or n > MAX_BODY:
                raise ValueError("request body missing or too large")
            history = clean_history(json.loads(self.rfile.read(n)).get("messages"))
        except (ValueError, AttributeError) as e:
            return self._send(400, {"error": str(e)})
        try:
            with LOCK:
                out = harness.run(history, self.model)
        except Exception as e:  # Ollama down, model missing, timeout
            return self._send(502, {"error": f"model call failed: {type(e).__name__}: {e}"})
        self._send(200, out)

    def log_message(self, fmt, *args):
        sys.stderr.write("%s %s\n" % (self.address_string(), fmt % args))


def main():
    p = argparse.ArgumentParser(prog="server.py")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--model", default=Handler.model)
    a = p.parse_args()
    Handler.model = a.model
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    print(f"nfLLM UI on http://{a.host}:{a.port}  (model {a.model})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
