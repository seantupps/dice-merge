"""Exact 5x5 Dice Merge transition check to verify every live phone move cell-for-cell."""

from __future__ import annotations

GRID = 5


def _collect_component(grid: list[int], start: int, val: int) -> list[int]:
    visited = {start}
    q = [start]
    out = []
    while q:
        cur = q.pop()
        out.append(cur)
        cx, cy = cur % GRID, cur // GRID
        for nx, ny in ((cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)):
            if 0 <= nx < GRID and 0 <= ny < GRID:
                ni = ny * GRID + nx
                if ni not in visited and grid[ni] == val:
                    visited.add(ni)
                    q.append(ni)
    return out


def _resolve_at(grid: list[int], idx: int) -> None:
    while True:
        val = grid[idx]
        if val == 0:
            break
        comp = _collect_component(grid, idx, val)
        if len(comp) < 3:
            break
        for c in comp:
            if c != idx:
                grid[c] = 0
        if val == 6:
            grid[idx] = 0
            break
        grid[idx] = val + 1


def predict_after_move(grid: list[int], has_two: bool, va: int, vb: int,
                       xA: int, yA: int, xB: int, yB: int) -> list[int]:
    g = list(grid)
    iA = yA * GRID + xA
    g[iA] = va
    if has_two:
        iB = yB * GRID + xB
        g[iB] = vb
    _resolve_at(g, iA)
    if has_two and g[yB * GRID + xB] != 0:
        _resolve_at(g, yB * GRID + xB)
    return g
