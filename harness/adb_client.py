"""Low-latency ADB + scrcpy client (reuses the fast PrintWindow + motionevent pattern from D:\\Projects\\gamer)."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import os
import re
import shutil
import subprocess
import time
import cv2
import numpy as np

from scrcpy_control import ScrcpyControl

DEFAULT_ADB = r"D:\Development\scrcpy\scrcpy-win64-v3.0.2\adb.exe"
DEFAULT_SCRCPY = r"D:\Development\scrcpy\scrcpy-win64-v3.0.2\scrcpy.exe"
SCRCPY_TITLE = "dicemerge_scrcpy"


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", wintypes.LONG),
        ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


class ADBClient:
    def __init__(self, device_id: str | None = None, use_scrcpy: bool = True, virtual_display: bool = False):
        self.adb_bin = DEFAULT_ADB if os.path.exists(DEFAULT_ADB) else (shutil.which("adb") or "adb")
        self.scrcpy_bin = DEFAULT_SCRCPY if os.path.exists(DEFAULT_SCRCPY) else shutil.which("scrcpy")

        subprocess.run([self.adb_bin, "start-server"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if device_id is None:
            device_id = self._auto_detect_device()
        self.device_id = device_id
        self.base_cmd = [self.adb_bin]
        if device_id:
            self.base_cmd.extend(["-s", device_id])

        self._shell: subprocess.Popen | None = None
        self._use_scrcpy = use_scrcpy and bool(self.scrcpy_bin)
        self._virtual_display = virtual_display and self._use_scrcpy
        self._display_id: int | None = None
        self._scrcpy_proc: subprocess.Popen | None = None
        self._device_size: tuple[int, int] | None = None
        self._ctrl: ScrcpyControl | None = None
        if self.device_id and use_scrcpy and not virtual_display:
            try:
                self._ctrl = ScrcpyControl(self.adb_bin, self.device_id, self._get_device_size())
                print("scrcpy control socket READY (<5 ms touch injection!)")
            except Exception as e:
                print(f"scrcpy control socket unavailable ({e}); falling back to adb shell input.")
                self._ctrl = None

        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass

    def _auto_detect_device(self) -> str | None:
        for _ in range(3):
            res = subprocess.run([self.adb_bin, "devices"], capture_output=True, text=True)
            online = []
            for line in res.stdout.splitlines()[1:]:
                parts = line.split()
                if len(parts) >= 2 and parts[1] == "device":
                    online.append(parts[0])
            if online:
                # Prefer explicit ip:port over offline mDNS alias
                ip_devs = [d for d in online if ":" in d]
                return ip_devs[0] if ip_devs else online[0]
            # Try connecting to mDNS service if present
            mdns = subprocess.run([self.adb_bin, "mdns", "services"], capture_output=True, text=True)
            m = re.search(r"(\d+\.\d+\.\d+\.\d+:\d+)", mdns.stdout)
            if m:
                subprocess.run([self.adb_bin, "connect", m.group(1)], capture_output=True)
                time.sleep(0.5)
            else:
                time.sleep(0.8)
        return None

    def _get_shell(self) -> subprocess.Popen:
        if self._shell is None or self._shell.poll() is not None:
            self._shell = subprocess.Popen(
                [*self.base_cmd, "shell"],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
            )
        return self._shell

    def _get_device_size(self) -> tuple[int, int]:
        if self._device_size is None:
            res = subprocess.run([*self.base_cmd, "shell", "wm", "size"], capture_output=True, text=True)
            m = re.search(r"(\d+)x(\d+)", res.stdout)
            self._device_size = (int(m.group(1)), int(m.group(2))) if m else (1080, 2340)
        return self._device_size

    def _get_display_id(self) -> int | None:
        if not self._virtual_display:
            return None
        if self._display_id is None:
            res = subprocess.run([*self.base_cmd, "shell", "dumpsys display"], capture_output=True, text=True)
            m = re.search(r'DisplayInfo\{"scrcpy",\s*displayId\s+(\d+)', res.stdout)
            if m:
                self._display_id = int(m.group(1))
        return self._display_id

    def _input_prefix(self) -> str:
        did = self._get_display_id()
        return f"input -d {did}" if did is not None else "input"

    def _find_scrcpy_hwnd(self) -> int:
        return int(ctypes.windll.user32.FindWindowW(None, SCRCPY_TITLE))

    def ensure_scrcpy(self) -> int:
        if not self._use_scrcpy or not self.scrcpy_bin:
            return 0
        hwnd = self._find_scrcpy_hwnd()
        if hwnd:
            self._get_display_id()
            return hwnd
        if self._scrcpy_proc is None or self._scrcpy_proc.poll() is not None:
            self._display_id = None
            cmd = [
                self.scrcpy_bin,
                "--no-audio",
                f"--window-title={SCRCPY_TITLE}",
                "--window-x=20",
                "--window-y=35",
                "--window-height=900",
                "--max-fps=60",
                "--video-bit-rate=8M",
            ]
            if self._virtual_display:
                cmd.extend(["--new-display=1080x2340/420", "--start-app=com.staplegames.dice"])
            if self.device_id:
                cmd.extend(["-s", self.device_id])
            self._scrcpy_proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        deadline = time.time() + 6.0
        while time.time() < deadline:
            hwnd = self._find_scrcpy_hwnd()
            if hwnd:
                time.sleep(0.5)
                self._get_display_id()
                return hwnd
            time.sleep(0.1)
        return 0

    def _screencap_scrcpy(self) -> np.ndarray | None:
        hwnd = self.ensure_scrcpy()
        if not hwnd:
            return None
        user32 = ctypes.windll.user32
        gdi32 = ctypes.windll.gdi32
        if user32.IsIconic(hwnd):
            return None
        rect = wintypes.RECT()
        if not user32.GetClientRect(hwnd, ctypes.byref(rect)):
            return None
        w_win, h_win = rect.right - rect.left, rect.bottom - rect.top
        if w_win <= 10 or h_win <= 10:
            return None
        hdc = user32.GetDC(hwnd)
        cdc = gdi32.CreateCompatibleDC(hdc)
        bmp = gdi32.CreateCompatibleBitmap(hdc, w_win, h_win)
        old_bmp = gdi32.SelectObject(cdc, bmp)
        ok = user32.PrintWindow(hwnd, cdc, 3)  # PW_CLIENTONLY | PW_RENDERFULLCONTENT
        img = None
        if ok:
            bmi = _BITMAPINFOHEADER(ctypes.sizeof(_BITMAPINFOHEADER), w_win, -h_win, 1, 32, 0, 0, 0, 0, 0, 0)
            buf = np.empty((h_win, w_win, 4), dtype=np.uint8)
            gdi32.GetDIBits(cdc, bmp, 0, h_win, ctypes.c_void_p(buf.ctypes.data), ctypes.byref(bmi), 0)
            img = buf[:, :, :3].copy()
        gdi32.SelectObject(cdc, old_bmp)
        gdi32.DeleteObject(bmp)
        gdi32.DeleteDC(cdc)
        user32.ReleaseDC(hwnd, hdc)
        if img is None:
            return None
        dev_w, dev_h = self._get_device_size()
        if (w_win, h_win) != (dev_w, dev_h):
            img = cv2.resize(img, (dev_w, dev_h), interpolation=cv2.INTER_LINEAR)
        return img

    def screencap(self) -> np.ndarray:
        if self._use_scrcpy:
            img = self._screencap_scrcpy()
            if img is not None:
                return img
        res = subprocess.run([*self.base_cmd, "exec-out", "screencap", "-p"], capture_output=True, check=True)
        img = cv2.imdecode(np.frombuffer(res.stdout, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError("Failed to decode screenshot from ADB.")
        return img

    def tap(self, x: int, y: int) -> None:
        if self._ctrl is not None:
            self._ctrl.tap(x, y)
            return
        proc = self._get_shell()
        assert proc.stdin is not None
        inp = self._input_prefix()
        proc.stdin.write(f"{inp} tap {int(x)} {int(y)}\n")
        proc.stdin.flush()

    def drag(self, x0: int, y0: int, x1: int, y1: int, duration_ms: int = 125, pre_tap: tuple[int, int] | None = None) -> None:
        """Ultra-fast drag: uses scrcpy TCP control socket (<5 ms/event) with distance-scaled settle hold."""
        if self._ctrl is not None:
            dist = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
            hold_s = max(duration_ms / 1000.0, 0.11 + 0.00009 * dist)
            self._ctrl.drag(x0, y0, x1, y1, steps=3, step_s=0.008, hold_s=hold_s, pre_tap=pre_tap)
            return
        proc = self._get_shell()
        assert proc.stdin is not None
        inp = self._input_prefix()
        x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)
        hold = max(0.05, duration_ms / 1000.0)
        prefix = f"{inp} tap {int(pre_tap[0])} {int(pre_tap[1])}; sleep 0.06; " if pre_tap else ""
        cmd = (
            f"{prefix}{inp} motionevent DOWN {x0} {y0}; "
            f"{inp} motionevent MOVE {x1} {y1}; sleep {hold:.3f}; "
            f"{inp} motionevent UP {x1} {y1}\n"
        )
        try:
            proc.stdin.write(cmd)
            proc.stdin.flush()
        except BrokenPipeError:
            self._shell = None
            self.drag(x0, y0, x1, y1, duration_ms, pre_tap)

    def close(self) -> None:
        if self._ctrl is not None:
            self._ctrl.close()
            self._ctrl = None
        if self._shell and self._shell.poll() is None:
            self._shell.terminate()
