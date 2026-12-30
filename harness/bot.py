"""Low-latency, sim-verified live phone harness for Dice Merge (Challenge Mode pd03)."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
import cv2

from adb_client import ADBClient
import sim_check
import vision

SOLVER_EXE = r"d:\Projects\DiceMerge\sim\dice_ntuple6.exe"
MODEL_BIN = r"d:\Projects\DiceMerge\sim\ntuple6_pd03.bin"
LOG_JSONL = r"d:\Projects\DiceMerge\harness\run.jsonl"

# Empirically calibrated on S24+ (1080x2340):
# Dragging anchor die to (x, y) places it at (x, y - 178).
# For a horizontal pair (L, R), anchor is R (max_x, y).
# For a vertical pair   (T, B), anchor is T (x, min_y).
# For a single die      (A),    anchor is A (xA, yA).
DRAG_LIFT_Y = 178


class SolverClient:
    def __init__(self, preset: str, budget_ms: float, max_depth: int, root_k: int, inner_k: int):
        cmd = [SOLVER_EXE, "play", preset, str(budget_ms), str(max_depth), str(root_k), str(inner_k), MODEL_BIN]
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, bufsize=1,
        )
        assert self.proc.stdout is not None
        ready = self.proc.stdout.readline().strip()
        if ready != "READY":
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"Solver failed to start (got {ready!r}): {err}")

    def best_move(self, grid: list[int], has_two: bool, va: int, vb: int,
                  score: int, max_piece: int, elapsed_sec: float, dir_mask: int = 15) -> tuple[int, int, int, int, int, float] | None:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        line = " ".join(map(str, grid)) + f" {1 if has_two else 0} {va} {vb} {score} {max_piece} {elapsed_sec:.1f} {dir_mask}\n"
        self.proc.stdin.write(line)
        self.proc.stdin.flush()
        resp = self.proc.stdout.readline().strip()
        if not resp or resp == "GAMEOVER":
            return None
        parts = resp.split()
        return int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4]), float(parts[5])

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                assert self.proc.stdin is not None
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
            except Exception:
                pass
            self.proc.terminate()


def wait_tray(adb: ADBClient, timeout: float = 0.9) -> vision.TrayPiece | None:
    deadline = time.time() + timeout
    prev = None
    while time.time() < deadline:
        img = adb.screencap()
        p = vision.read_tray(img)
        if p is not None:
            key = (p.has_two, p.val_a, p.val_b, p.dx, p.dy)
            if key == prev:
                return p
            prev = key
        else:
            prev = None
        time.sleep(0.025)
    return None


def wait_stable_state(adb: ADBClient, timeout: float = 5.0) -> tuple[list[int], vision.TrayPiece, object] | None:
    deadline = time.time() + timeout
    prev = None
    while time.time() < deadline:
        img = adb.screencap()
        grid, valid = vision.read_board(img)
        piece = vision.read_tray(img)
        if valid and piece is not None:
            key = (tuple(grid), piece.has_two, piece.val_a, piece.val_b, piece.dx, piece.dy)
            if key == prev:
                return grid, piece, img
            prev = key
        else:
            prev = None
        time.sleep(0.02)
    return None


def wait_next_state_fast(adb: ADBClient, known_grid: list[int] | None, timeout: float = 4.0) -> tuple[list[int], vision.TrayPiece, object] | None:
    """Fast state reader: if previous move was already sim-verified, grab tray on the very first valid frame."""
    deadline = time.time() + timeout
    prev = None
    while time.time() < deadline:
        img = adb.screencap()
        piece = vision.read_tray(img)
        if known_grid is not None:
            if piece is not None:
                return known_grid, piece, img
            time.sleep(0.012)
            continue
        grid, valid = vision.read_board(img)
        if valid and piece is not None:
            key = (tuple(grid), piece.has_two, piece.val_a, piece.val_b, piece.dx, piece.dy)
            if key == prev:
                return grid, piece, img
            prev = key
        else:
            prev = None
        time.sleep(0.015)
    return None


def wait_expected_grid(adb: ADBClient, expected: list[int], timeout: float = 2.0) -> tuple[list[int], bool, object]:
    """Wait until phone board matches expected grid (polls every 15ms so we move the instant animations finish!)."""
    deadline = time.time() + timeout
    last_grid: list[int] = []
    last_img = None
    while time.time() < deadline:
        img = adb.screencap()
        g, valid = vision.read_board(img)
        last_grid, last_img = g, img
        if valid and g == expected:
            return g, True, img
        time.sleep(0.015)
    return last_grid, False, last_img


def compute_drag_target(has_two: bool, xA: int, yA: int, xB: int, yB: int,
                        rot_taps: int, lift_y: int) -> tuple[int, int]:
    """Exact calibrated drag target for S24+ DieSpawner (accounts for rotation & heldDieA lift)."""
    pA = vision.cell_center(xA, yA)
    if not has_two:
        return pA[0], pA[1] + lift_y
    pB = vision.cell_center(xB, yB)
    mid_x = int(round((pA[0] + pB[0]) * 0.5))
    mid_y = int(round((pA[1] + pB[1]) * 0.5))
    r = rot_taps % 4
    if r == 0 or r == 2:
        # Horizontal: exact midpoint (was mid_x + 89 which sat on the rounding boundary!)
        return mid_x, mid_y + lift_y
    else:  # vertical (r == 1 or r == 3): exact calibrated offset = +267 px (lift_y + 89)
        return mid_x, mid_y + (lift_y + 89)


def main() -> None:
    ap = argparse.ArgumentParser(description="Live Dice Merge AI Harness (S24+)")
    ap.add_argument("--preset", default="pd03")
    ap.add_argument("--budget", type=float, default=50.0)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--root-k", type=int, default=16)
    ap.add_argument("--inner-k", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--max-moves", type=int, default=0)
    ap.add_argument("--lift-y", type=int, default=DRAG_LIFT_Y)
    ap.add_argument("--drag-ms", type=int, default=125)
    ap.add_argument("--max-taps", type=int, default=1, help="1 = restrict to 0 or 1 tap clockwise (max speed), 3 = all 4 orientations")
    ap.add_argument("--new-game", action="store_true")
    ap.add_argument("--virtual", action="store_true")
    ap.add_argument("--no-scrcpy", action="store_true")
    ap.add_argument("--no-verify", action="store_true", help="Disable strict auto-stop on sim mismatch")
    args = ap.parse_args()

    adb = ADBClient(use_scrcpy=not args.no_scrcpy, virtual_display=args.virtual)
    print(f"Connected: {adb.device_id} (scrcpy={not args.no_scrcpy})")
    if args.new_game:
        print("Tapping New Game...")
        adb.tap(163, 1939)
        time.sleep(0.9)

    solver = SolverClient(args.preset, args.budget, args.depth, args.root_k, args.inner_k)
    print(f"Solver READY ({args.preset}, {args.budget}ms, d={args.depth}, {args.root_k}x{args.inner_k})")

    start_time = time.time()
    max_piece = 0
    move_num = 0
    approx_score = 0
    known_grid: list[int] | None = None
    log_f = open(LOG_JSONL, "a", encoding="utf-8")

    try:
        while True:
            t_mv0 = time.time()
            state = wait_next_state_fast(adb, known_grid, timeout=6.0)
            if state is None:
                print("No stable board/tray detected. Stopping.")
                break
            grid, piece, img_before = state
            for v in grid:
                if v > max_piece: max_piece = v
            if piece.val_a > max_piece: max_piece = piece.val_a
            if piece.has_two and piece.val_b > max_piece: max_piece = piece.val_b

            elapsed = time.time() - start_time
            # Freshly spawned double pieces are horizontal (+1, 0).
            # 1 tap clockwise rotates to (0, +1). Mask 0b0011 = 3 allows ONLY 0 or 1 tap!
            if piece.has_two and args.max_taps <= 1 and (piece.dx, piece.dy) == (1, 0):
                dir_mask = 3
            else:
                dir_mask = 15
            res = solver.best_move(grid, piece.has_two, piece.val_a, piece.val_b,
                                   approx_score, max_piece, elapsed, dir_mask)
            if res is None:
                print("GAMEOVER reported by solver.")
                break
            has_two, xA, yA, xB, yB, solve_ms = res
            move_num += 1
            approx_score += 18

            orig_va, orig_vb = piece.val_a, piece.val_b
            expected = sim_check.predict_after_move(grid, has_two != 0, orig_va, orig_vb, xA, yA, xB, yB)

            if args.dry_run:
                print(f"[mv {move_num:4d}] DRY piece=({orig_va},{orig_vb}) -> A=({xA},{yA}) B=({xB},{yB}) [{solve_ms:.1f}ms]")
                if args.once: break
                time.sleep(0.5)
                continue

            # Exact tap count: compute deterministically (no redundant polling taps!)
            rot_taps = 0
            pre_tap = None
            if piece.has_two:
                want_dx = xB - xA
                want_dy = yB - yA
                # Spawned horizontal (1,0) -> tap 1=(0,1) -> tap 2=(-1,0) -> tap 3=(0,-1)
                want_dir = (0 if want_dx == 1 else (1 if want_dy == 1 else (2 if want_dx == -1 else 3)))
                rot_taps = want_dir
                if rot_taps == 1:
                    # Fuse the 1 tap + drag into ONE atomic phone-shell command (zero round-trip lag!)
                    pre_tap = vision.TRAY_CENTER
                elif rot_taps > 1:
                    for _ in range(rot_taps):
                        adb.tap(*vision.TRAY_CENTER)
                        time.sleep(0.16)

            sx, sy = int(round(piece.center[0])), int(round(piece.center[1]))
            tx, ty = compute_drag_target(has_two != 0, xA, yA, xB, yB, rot_taps, args.lift_y)
            adb.drag(sx, sy, tx, ty, duration_ms=args.drag_ms, pre_tap=pre_tap)

            after_grid, ok, img_after = wait_expected_grid(adb, expected, timeout=2.8)
            if not ok and after_grid == grid:
                # Occasional Unity drag drop when previous piece was still spawning: retry once slightly slower
                adb.drag(sx, sy, tx, ty, duration_ms=130, pre_tap=None)
                after_grid, ok, img_after = wait_expected_grid(adb, expected, timeout=2.2)
            known_grid = expected if ok else None
            total_ms = (time.time() - t_mv0) * 1000.0

            rec = {
                "mv": move_num, "piece": [orig_va, orig_vb] if has_two else [orig_va],
                "target": [xA, yA, xB, yB], "rot": rot_taps,
                "drag": [sx, sy, tx, ty], "solve_ms": round(solve_ms, 1),
                "total_ms": round(total_ms, 0), "ok": ok,
            }
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()

            status = "OK" if ok else "MISMATCH"
            if has_two:
                print(f"[mv {move_num:4d}] ({orig_va},{orig_vb}) rot={rot_taps} -> A({xA},{yA}) B({xB},{yB}) "
                      f"drag=({sx},{sy})->({tx},{ty}) [{solve_ms:.0f}ms solve / {total_ms:.0f}ms total] {status}")
            else:
                print(f"[mv {move_num:4d}] ({orig_va}) -> ({xA},{yA}) "
                      f"drag=({sx},{sy})->({tx},{ty}) [{solve_ms:.0f}ms solve / {total_ms:.0f}ms total] {status}")

            if not ok and not args.no_verify:
                print("STOPPING ON MISMATCH! Expected vs Got:")
                for r in range(5):
                    print(f"  row {r}: exp={expected[r*5:r*5+5]}  got={after_grid[r*5:r*5+5]}")
                ov = vision.draw_debug_overlay(img_before, grid, piece, (has_two, xA, yA, xB, yB))
                cv2.arrowedLine(ov, (sx, sy), (tx, ty), (0, 255, 255), 5, tipLength=0.05)
                cv2.imwrite(r"d:\Projects\DiceMerge\harness\fail_before.png", ov)
                if img_after is not None:
                    cv2.imwrite(r"d:\Projects\DiceMerge\harness\fail_after.png", img_after)
                break

            if args.once or (args.max_moves > 0 and move_num >= args.max_moves):
                break
    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        log_f.close()
        solver.close()
        adb.close()


if __name__ == "__main__":
    main()
