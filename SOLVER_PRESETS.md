# Dice Merge (`pd03` Challenge Mode) — Solver Presets

Model: [ntuple6_pd03.bin](file:///d:/Projects/DiceMerge/sim/ntuple6_pd03.bin) (`8 × 6`-cell TD(λ=0.5)+OI N-Tuple, **1-ply: `4,650` avg**, **2-ply FULL: `10,543` avg**).

| Budget | Recommended Settings | Command (`dice_ntuple6.exe`) | Measured / Expected Stats |
| :--- | :--- | :--- | :--- |
| **`25 ms/mv`** | `max_depth=3`, `root_k=12`, `inner_k=6` *(fast, snappy)* | `eval pd03 <games> 25 3 12 6` | Measured `8×4` (18g): **`10,652` avg** (`588` mv, `5.1 ms/mv`, max `22,661`). `12×6` should push slightly higher while staying under 25 ms. |
| **`50 ms/mv`** | `max_depth=3`, `root_k=16`, `inner_k=8` *(balanced)* | `eval pd03 <games> 50 3 16 8` | Measured `g#0`: **`38,923` score** (`2,074` mv, **`47.6 ms/mv`**) — 2.2× `8×4` on the same seed. |
| **`100 ms/mv`** | `max_depth=4`, `root_k=24–32`, `inner_k=10–12` *(strongest; progressive widening recommended)* | `eval pd03 <games> 100 4 24 10` | **Estimated:** **`~15k–25k+` avg** (`~850–1,400` mv, tail `50k–100k+`). Unlocks **4-ply exact survival** on tight boards (`≤ 6` empty cells). |

*Note: All numbers are for **Challenge Mode (`pd03`)** where Staple Games' own bot averages **`1,074` score (`103.6` mv)**. For live phone play, `50–100 ms/move` is effectively instant relative to game animations.*
