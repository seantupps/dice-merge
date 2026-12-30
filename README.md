# Dice Merge AI Solver & Viewer

A high-performance **C++20 / WebAssembly** solver and pixel-accurate dark-mode web viewer for **Dice Merge** (`com.staplegames.dice`), focused on **Challenge Mode (`pd03`)**.

## Highlights
* **Exact Simulator ([sim/game.hpp](sim/game.hpp)):** `5 × 5` grid, all 5 difficulty presets (`pd01`–`pd05`) with Hermite `AnimationCurve` evaluation, exact scoring (`count × val`, `+25 × 2^(combo-2)`, `+50` clearing `6`s, `+25` dual-merge bonus), and exact `GetDieValue` RNG behavior.
* **TD-Learned N-Tuple Network ([sim/ntuple6.hpp](sim/ntuple6.hpp)):** `8 × 6`-cell tuples (`7^6 = 117,649` entries each, `3.68 MB`) with 8× dihedral symmetry, **Optimistic Initialization**, **Backward `TD(λ = 0.5)`**, and **Temporal Coherence**.
* **Expectimax Search:** Iterative deepening (`2-ply → 3-ply → 4-ply`) with Zobrist Transposition Table and unpruned exact endgame survival (`≤ 6` empty cells).
* **Browser WebAssembly Viewer ([viewer/](viewer/)):** Full `62 KB` WASM solver + `3.68 MB` model runs 100% client-side in your phone's browser — looks and plays like the real app (tap to rotate, drag with lerp + haptics, smooth animations, Play/Pause, `0.2 → MAX mv/s`).
* **Low-Latency Phone Harness ([harness/](harness/)):** Wireless ADB + `scrcpy` raw TCP control socket (`< 5 ms` touch injection) with exact color-based vision and cell-for-cell sim verification.

## Benchmark Results on Challenge Mode (`pd03`)
| Solver | Avg Moves | **Avg Score** | Max Score |
| :--- | :---: | :---: | :---: |
| Staple Games `BOTHeuristic` | `103.6` | `1,074` | `2,578` |
| 16-feature Heuristic + Expectimax | `129.0` | `1,848` | `7,929` |
| 5-cell N-Tuple — Greedy (1-ply) | `209.3` | `3,199` | `19,147` |
| 5-cell N-Tuple — Expectimax d3 (`8×4`) | `740.4` | `13,437` | `37,945` |
| **6-cell N-Tuple — Greedy (1-ply)** | **`284.5`** | **`4,650`** | `23,752` |
| **6-cell N-Tuple — TT-Ex 2-ply FULL** | **`589.6`** | **`10,543`** | **`59,990`** |
| **6-cell N-Tuple — `d3 16×8` (`50 ms`, `g#0`)** | **`2,074`** | **`38,923`** | **`38,923`** |
