"""
python server.py: connects the web frontend to ode_solver.py (which stays unchanged).

Run:   python python server.py
Open:  http://localhost:8000
"""
import os
import io
import json
import builtins
import contextlib
import threading

os.environ.setdefault("MPLBACKEND", "Agg")
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(DIR)
import ode_solver as ode  # noqa: E402

LOCK = threading.Lock()
FRONT = r"C:\Users\HomePC\VSCodeProjects\ode_frontend"

STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/script.js": ("script.js", "application/javascript; charset=utf-8"),
    "/cooling_comparison.png": ("cooling_comparison.png", "image/png"),
}


def run(func, answers):
    """Run an interactive ode_solver function with scripted answers."""
    queue = list(answers)

    def fake_input(prompt=""):
        if not queue:
            raise EOFError
        value = str(queue.pop(0))
        print(f"{prompt}{value}")
        return value

    buf = io.StringIO()
    with LOCK, contextlib.redirect_stdout(buf):
        old_input = builtins.input
        builtins.input = fake_input
        try:
            func()
        except EOFError:
            print("\nHitilafu ya ingizo: angalia thamani ulizoandika.")
        except Exception as exc:
            print("\nHitilafu:", exc)
        finally:
            builtins.input = old_input
    return buf.getvalue()


def build(tool, v, ic):
    g = lambda k: str(v.get(k, "")).strip()
    if tool == "first_order":
        return ode.solve_first_order, [g("f")] + (["y", g("x0"), g("y0")] if ic else ["n"])
    if tool == "second_order":
        tail = ["y", g("x0"), g("y0"), g("dy0")] if ic else ["n"]
        return ode.solve_second_order, [g("a"), g("b"), g("c"), g("f") or "0"] + tail
    if tool == "cooling":
        return ode.cooling_model, [g(k) for k in ("T0", "Ts", "T1", "time1", "target")]
    if tool == "laplace_fixed":
        return ode.laplace_assignment, []
    if tool == "euler":
        return ode.euler_rk4_general, [g(k) for k in ("f", "x0", "y0", "h", "xe")]
    if tool == "laplace":
        answers = [g("a"), g("b"), g("c"), g("f") or "0", g("y0")]
        try:
            needs_dy0 = float(g("a")) != 0
        except ValueError:
            needs_dy0 = True
        if needs_dy0:
            answers.append(g("dy0") or "0")
        return ode.laplace_general, answers
    if tool == "tests":
        return ode.run_tests, []
    return None, None


class Handler(BaseHTTPRequestHandler):
    def send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in STATIC:
            name, ctype = STATIC[path]
            try:
                base = DIR if name.endswith(".png") else FRONT
                with open(os.path.join(base, name), "rb") as fh:
                    return self.send(200, fh.read(), ctype)
            except OSError:
                pass
        self.send(404, b"Not found", "text/plain")

    def do_POST(self):
        if not self.path.startswith("/api/"):
            return self.send(404, b"Not found", "text/plain")
        tool = self.path[5:]
        size = int(self.headers.get("Content-Length", 0))
        try:
            data = json.loads(self.rfile.read(size) or b"{}")
        except ValueError:
            data = {}
        func, answers = build(tool, data.get("values", {}), bool(data.get("ic")))
        if func is None:
            return self.send(404, b"Unknown tool", "text/plain")
        output = run(func, answers)
        reply = {"output": output, "image": "/cooling_comparison.png" if tool == "cooling" else None}
        self.send(200, json.dumps(reply).encode("utf-8"), "application/json; charset=utf-8")


if __name__ == "__main__":
    print("Mfumo upo tayari: fungua http://localhost:8000 kwenye browser")
    ThreadingHTTPServer(("127.0.0.1", 8000), Handler).serve_forever()