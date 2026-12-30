"""Tiny zero-dependency HTTP bridge between the phone-accurate HTML viewer and dice_ntuple6.exe."""

from __future__ import annotations

import http.server
import json
import os
import subprocess
import threading
import webbrowser

HOST = "0.0.0.0"
PORT = 8765
VIEWER_DIR = os.path.dirname(os.path.abspath(__file__))
SOLVER_EXE = r"d:\Projects\DiceMerge\sim\dice_ntuple6.exe"
MODEL_BIN = r"d:\Projects\DiceMerge\sim\ntuple6_pd03.bin"


class SolverBridge:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.proc: subprocess.Popen | None = None
        self.cfg = ("pd03", 50.0, 3, 16, 8)
        self._start(*self.cfg)

    def _start(self, preset: str, budget_ms: float, max_depth: int, root_k: int, inner_k: int) -> None:
        self.close()
        cmd = [SOLVER_EXE, "play", preset, str(budget_ms), str(max_depth), str(root_k), str(inner_k), MODEL_BIN]
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, bufsize=1,
        )
        assert self.proc.stdout is not None
        ready = self.proc.stdout.readline().strip()
        if ready != "READY":
            raise RuntimeError(f"Solver failed to start: {ready!r}")
        self.cfg = (preset, budget_ms, max_depth, root_k, inner_k)

    def configure(self, preset: str, budget_ms: float, max_depth: int, root_k: int, inner_k: int) -> None:
        with self.lock:
            new_cfg = (preset, float(budget_ms), int(max_depth), int(root_k), int(inner_k))
            if new_cfg != self.cfg or self.proc is None or self.proc.poll() is not None:
                self._start(*new_cfg)

    def clear_tt(self) -> None:
        with self.lock:
            if self.proc and self.proc.poll() is None and self.proc.stdin and self.proc.stdout:
                self.proc.stdin.write("CLEAR\n")
                self.proc.stdin.flush()
                self.proc.stdout.readline()

    def best_move(self, grid: list[int], has_two: bool, va: int, vb: int,
                  score: int, max_piece: int, elapsed: float) -> dict:
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                self._start(*self.cfg)
            assert self.proc and self.proc.stdin and self.proc.stdout
            line = " ".join(map(str, grid)) + f" {1 if has_two else 0} {va} {vb} {score} {max_piece} {elapsed:.1f} 15\n"
            self.proc.stdin.write(line)
            self.proc.stdin.flush()
            resp = self.proc.stdout.readline().strip()
            if not resp or resp == "GAMEOVER":
                return {"gameover": True}
            p = resp.split()
            return {
                "gameover": False,
                "has_two": int(p[0]) == 1,
                "xA": int(p[1]), "yA": int(p[2]),
                "xB": int(p[3]), "yB": int(p[4]),
                "solve_ms": float(p[5]),
            }

    def close(self) -> None:
        if self.proc and self.proc.poll() is None:
            try:
                assert self.proc.stdin is not None
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
            except Exception:
                pass
            self.proc.terminate()
        self.proc = None


SOLVER = SolverBridge()


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=VIEWER_DIR, **kwargs)

    def log_message(self, format: str, *args) -> None:
        pass  # quiet logs for ultra-fast stepping

    def _send_json(self, obj: dict, code: int = 200) -> None:
        data = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
        if self.path == "/api/config":
            SOLVER.configure(
                body.get("preset", "pd03"),
                body.get("budget_ms", 50.0),
                body.get("max_depth", 3),
                body.get("root_k", 16),
                body.get("inner_k", 8),
            )
            self._send_json({"ok": True, "cfg": list(SOLVER.cfg)})
        elif self.path == "/api/clear":
            SOLVER.clear_tt()
            self._send_json({"ok": True})
        elif self.path == "/api/move":
            res = SOLVER.best_move(
                body["grid"], body["has_two"], body["va"], body["vb"],
                body.get("score", 0), body.get("max_piece", 0), body.get("elapsed", 0.0),
            )
            self._send_json(res)
        else:
            self._send_json({"error": "not found"}, 404)


def main() -> None:
    server = http.server.ThreadingHTTPServer((HOST, PORT), Handler)
    url = f"http://{HOST}:{PORT}/"
    print(f"Dice Merge AI Viewer running at {url}  (Ctrl+C to stop)")
    threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping viewer...")
    finally:
        SOLVER.close()
        server.server_close()


if __name__ == "__main__":
    main()
