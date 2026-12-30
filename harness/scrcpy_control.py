"""Ultra-low-latency touch injector via scrcpy-server v3.0.2 raw TCP control socket (<5 ms/event)."""

from __future__ import annotations

import os
import socket
import struct
import subprocess
import time

DEFAULT_SCRCPY_SERVER = r"D:\Development\scrcpy\scrcpy-win64-v3.0.2\scrcpy-server"
SC_CONTROL_MSG_TYPE_INJECT_TOUCH_EVENT = 2
ACTION_DOWN = 0
ACTION_UP = 1
ACTION_MOVE = 2


class ScrcpyControl:
    def __init__(self, adb_bin: str, device_id: str | None, screen_size: tuple[int, int] = (1080, 2340),
                 port: int = 27183, server_path: str = DEFAULT_SCRCPY_SERVER, version: str = "3.0.2"):
        self.adb_bin = adb_bin
        self.device_id = device_id
        self.screen_w, self.screen_h = screen_size
        self.port = port
        self.base_cmd = [adb_bin] + (["-s", device_id] if device_id else [])
        self._proc: subprocess.Popen | None = None
        self._sock: socket.socket | None = None

        if not os.path.exists(server_path):
            raise FileNotFoundError(f"scrcpy-server not found at {server_path}")

        # 1. Push server jar once
        subprocess.run([*self.base_cmd, "push", server_path, "/data/local/tmp/scrcpy-server.jar"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

        # 2. Unique scid & forward socket
        scid = "000d1ce1"
        subprocess.run([*self.base_cmd, "forward", f"tcp:{port}", f"localabstract:scrcpy_{scid}"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

        # 3. Start control-only scrcpy-server (no video/audio overhead!)
        cmd = [
            *self.base_cmd, "shell",
            f"CLASSPATH=/data/local/tmp/scrcpy-server.jar "
            f"app_process / com.genymobile.scrcpy.Server {version} "
            f"scid={scid} tunnel_forward=true video=false audio=false control=true "
            f"cleanup=false log_level=error"
        ]
        self._proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        # 4. Connect TCP control socket (retry briefly while app_process boots)
        deadline = time.time() + 5.0
        last_err: Exception | None = None
        while time.time() < deadline:
            try:
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s.settimeout(2.0)
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                s.connect(("127.0.0.1", port))
                # scrcpy server sends a 1-byte dummy header when tunnel_forward=true
                dummy = s.recv(1)
                if len(dummy) == 1:
                    self._sock = s
                    return
                s.close()
            except Exception as e:
                last_err = e
                time.sleep(0.1)
        self.close()
        raise RuntimeError(f"Failed to connect scrcpy control socket: {last_err}")

    def _send_touch(self, action: int, x: int, y: int, pointer_id: int = 1) -> None:
        assert self._sock is not None
        x = max(0, min(self.screen_w - 1, int(x)))
        y = max(0, min(self.screen_h - 1, int(y)))
        pressure = 0xFFFF if action != ACTION_UP else 0
        action_btn = 1 if action in (ACTION_DOWN, ACTION_UP) else 0
        buttons = 1 if action != ACTION_UP else 0
        pkt = struct.pack(
            ">BBqiiHHHII",
            SC_CONTROL_MSG_TYPE_INJECT_TOUCH_EVENT,
            action,
            pointer_id,
            x, y,
            self.screen_w, self.screen_h,
            pressure,
            action_btn,
            buttons,
        )
        self._sock.sendall(pkt)

    def tap(self, x: int, y: int, hold_s: float = 0.015) -> None:
        self._send_touch(ACTION_DOWN, x, y)
        if hold_s > 0:
            time.sleep(hold_s)
        self._send_touch(ACTION_UP, x, y)

    def drag(self, x0: int, y0: int, x1: int, y1: int, steps: int = 3,
             step_s: float = 0.010, hold_s: float = 0.055, pre_tap: tuple[int, int] | None = None) -> None:
        if pre_tap is not None:
            self.tap(pre_tap[0], pre_tap[1], hold_s=0.015)
            time.sleep(0.140)
        self._send_touch(ACTION_DOWN, x0, y0)
        time.sleep(0.012)
        for i in range(1, steps + 1):
            t = i / steps
            x = int(round(x0 + (x1 - x0) * t))
            y = int(round(y0 + (y1 - y0) * t))
            self._send_touch(ACTION_MOVE, x, y)
            if step_s > 0:
                time.sleep(step_s)
        if hold_s > 0:
            time.sleep(hold_s)
        self._send_touch(ACTION_UP, x1, y1)

    def close(self) -> None:
        if self._sock:
            try: self._sock.close()
            except Exception: pass
            self._sock = None
        if self._proc and self._proc.poll() is None:
            try: self._proc.terminate()
            except Exception: pass
            self._proc = None
