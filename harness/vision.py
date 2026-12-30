"""Ultra-fast OpenCV board & tray reader for Dice Merge (calibrated for 1080x2340 S24+)."""

from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np

# Exact grid lines measured from phone_calib.png (1080x2340):
GRID_X_LINES = [94.5, 272.5, 450.5, 628.5, 806.5, 984.5]   # spacing = 178.0 px
GRID_Y_LINES = [493.5, 671.5, 849.5, 1027.5, 1206.0, 1383.5] # spacing = 178.0 px
CELL_SIZE = 178.0

# Tray region strictly above the bottom New Game / Settings buttons
TRAY_Y0 = 1420
TRAY_Y1 = 1835
TRAY_CENTER = (540, 1674)


@dataclass
class TrayPiece:
    has_two: bool
    val_a: int
    val_b: int
    center_a: tuple[float, float]
    center_b: tuple[float, float] | None
    dx: int  # B - A in grid direction: (1,0), (-1,0), (0,1), (0,-1)
    dy: int

    @property
    def center(self) -> tuple[float, float]:
        if not self.has_two or self.center_b is None:
            return self.center_a
        return ((self.center_a[0] + self.center_b[0]) * 0.5,
                (self.center_a[1] + self.center_b[1]) * 0.5)


def cell_center(x: int, y: int) -> tuple[int, int]:
    """Grid index (x=0..4 left->right, y=0..4 top->bottom) -> pixel center."""
    cx = int(round((GRID_X_LINES[x] + GRID_X_LINES[x + 1]) * 0.5))
    cy = int(round((GRID_Y_LINES[y] + GRID_Y_LINES[y + 1]) * 0.5))
    return cx, cy


def count_pips_in_die(die_bgr: np.ndarray) -> int:
    """Count dark pips inside a single cropped die face (works in both dark and light modes)."""
    h, w = die_bgr.shape[:2]
    margin = max(10, int(min(h, w) * 0.10))
    sub = die_bgr[margin:h - margin, margin:w - margin]
    if sub.size == 0:
        return 0
    # Median face brightness (robust to pips occupying small fraction of area)
    lum = sub.max(axis=2)
    face_val = float(np.median(lum))
    if face_val < 95:
        return 0  # empty/dark cell
    # Pips are much darker than the solid die face (works for all 6 colors & themes!)
    pip_thresh = min(115.0, face_val * 0.58)
    pip_mask = (lum < pip_thresh).astype(np.uint8)
    num, _, stats, _ = cv2.connectedComponentsWithStats(pip_mask)
    pips = 0
    min_area = max(60, int(sub.shape[0] * sub.shape[1] * 0.008))
    max_area = int(sub.shape[0] * sub.shape[1] * 0.16)
    for i in range(1, num):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if min_area <= area <= max_area:
            pips += 1
    return pips


# Exact RGB colors extracted from DieSettingsDark in sharedassets0.assets (stored as BGR for OpenCV)
DIE_COLORS_BGR = {
    1: np.array([178, 174, 174], dtype=np.float32),
    2: np.array([255, 132,  10], dtype=np.float32),
    3: np.array([ 88, 209,  48], dtype=np.float32),
    4: np.array([242,  90, 191], dtype=np.float32),
    5: np.array([ 10, 214, 255], dtype=np.float32),
    6: np.array([ 48,  59, 255], dtype=np.float32),
}


def classify_die(die_bgr: np.ndarray) -> int:
    """Classify die value 1..6 by exact median BGR color (immune to floating +6/+25 score text!)."""
    h, w = die_bgr.shape[:2]
    margin = max(12, int(min(h, w) * 0.14))
    sub = die_bgr[margin:h - margin, margin:w - margin]
    if sub.size == 0:
        return 0
    # Exclude dark pips & pure white floating score text when computing median face color
    lum = sub.max(axis=2)
    mask = (lum > 95) & ~((sub.min(axis=2) > 230))
    if np.count_nonzero(mask) < int(sub.shape[0] * sub.shape[1] * 0.25):
        # Fallback if a popup covers most of the die
        mask = lum > 95
    if np.count_nonzero(mask) < 50:
        return 0
    med = np.median(sub[mask], axis=0).astype(np.float32)
    best_v, best_d = 0, 1e9
    for v, ref in DIE_COLORS_BGR.items():
        d = float(np.linalg.norm(med - ref))
        if d < best_d:
            best_d = d
            best_v = v
    if best_d < 70.0:
        return best_v
    return count_pips_in_die(die_bgr)


def read_board(img: np.ndarray) -> tuple[list[int], bool]:
    """
    Returns (grid[0..24] row-major, valid_flag).
    0 = empty, 1..6 = die face value.
    """
    grid: list[int] = []
    valid = True
    for y in range(5):
        y0 = int(round(GRID_Y_LINES[y])) + 10
        y1 = int(round(GRID_Y_LINES[y + 1])) - 10
        for x in range(5):
            x0 = int(round(GRID_X_LINES[x])) + 10
            x1 = int(round(GRID_X_LINES[x + 1])) - 10
            cell = img[y0:y1, x0:x1]
            bright_frac = float(np.mean(cell.max(axis=2) > 95))
            if bright_frac < 0.25:
                grid.append(0)
                continue
            if bright_frac < 0.55:
                valid = False
                grid.append(0)
                continue
            val = classify_die(cell)
            if 1 <= val <= 6:
                grid.append(val)
            else:
                valid = False
                grid.append(0)
    return grid, valid


def read_tray(img: np.ndarray) -> TrayPiece | None:
    """Detect current single or double piece in the spawn tray."""
    roi = img[TRAY_Y0:TRAY_Y1, :]
    mask = (roi.max(axis=2) > 95).astype(np.uint8)
    num, _, stats, centroids = cv2.connectedComponentsWithStats(mask)

    blobs = []
    for i in range(1, num):
        x, y, bw, bh, area = stats[i]
        # A tray die is ~160x160 (area ~22k-25k). Allow some animation tolerance.
        if area > 12000 and 110 <= bw <= 200 and 110 <= bh <= 200:
            crop = roi[y:y + bh, x:x + bw]
            pips = classify_die(crop)
            if 1 <= pips <= 6:
                cx, cy = float(centroids[i][0]), float(centroids[i][1]) + TRAY_Y0
                blobs.append((cx, cy, pips, x, y + TRAY_Y0, bw, bh))

    if len(blobs) == 1:
        cx, cy, pips, *_ = blobs[0]
        return TrayPiece(False, pips, 0, (cx, cy), None, 0, 0)

    if len(blobs) == 2:
        # Sort canonically: left-to-right, then top-to-bottom
        blobs.sort(key=lambda b: (round(b[0] / 30), round(b[1] / 30)))
        a, b = blobs[0], blobs[1]
        vx = b[0] - a[0]
        vy = b[1] - a[1]
        if abs(vx) >= abs(vy):
            dx, dy = (1 if vx >= 0 else -1), 0
        else:
            dx, dy = 0, (1 if vy >= 0 else -1)
        return TrayPiece(True, a[2], b[2], (a[0], a[1]), (b[0], b[1]), dx, dy)

    return None


def draw_debug_overlay(img: np.ndarray, grid: list[int], piece: TrayPiece | None,
                       move: tuple[int, int, int, int, int] | None = None) -> np.ndarray:
    out = img.copy()
    for y in range(5):
        for x in range(5):
            cx, cy = cell_center(x, y)
            v = grid[y * 5 + x]
            color = (0, 255, 0) if v > 0 else (120, 120, 120)
            cv2.putText(out, str(v) if v > 0 else ".", (cx - 12, cy + 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 3)
    if piece:
        cv2.circle(out, (int(piece.center_a[0]), int(piece.center_a[1])), 18, (0, 255, 255), 3)
        cv2.putText(out, f"A:{piece.val_a}", (int(piece.center_a[0]) - 35, int(piece.center_a[1]) - 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 3)
        if piece.has_two and piece.center_b:
            cv2.circle(out, (int(piece.center_b[0]), int(piece.center_b[1])), 18, (255, 255, 0), 3)
            cv2.putText(out, f"B:{piece.val_b}", (int(piece.center_b[0]) - 35, int(piece.center_b[1]) - 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 3)
    if move:
        has_two, xA, yA, xB, yB = move
        pA = cell_center(xA, yA)
        cv2.circle(out, pA, 34, (0, 0, 255), 5)
        cv2.putText(out, "A", (pA[0] - 12, pA[1] + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)
        if has_two and xB >= 0 and yB >= 0:
            pB = cell_center(xB, yB)
            cv2.circle(out, pB, 34, (255, 0, 255), 5)
            cv2.line(out, pA, pB, (0, 165, 255), 5)
            cv2.putText(out, "B", (pB[0] - 12, pB[1] + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 255), 3)
    return out
