# Dice Merge (`com.staplegames.dice`) — Extracted Game Mechanics

## 1. Engine & Source Layout
- **Engine:** Unity **IL2CPP** (`lib/arm64-v8a/libil2cpp.so` + unencrypted `global-metadata.dat`, metadata v31).
- **Obfuscation:** None. All gameplay classes, method names, field names, and developer tooltips are intact.
- **Key extracted files:**
  - [gameplay_types.cs](file:///d:/Projects/DiceMerge/gameplay_types.cs) — core gameplay class definitions from `dump.cs`.
  - [assets/difficulties.csv](file:///d:/Projects/DiceMerge/extracted/assets/difficulties.csv) — Staple Games' own parameter sweep CSV (2.4 MB) with simulation averages/stdevs.
  - `il2cpp_dump/` — full `Il2CppDumper` output (`dump.cs`, `script.json`, `stringliteral.json`, `DummyDll/`).

## 2. Board & Core Rules
- **Grid Size:** `5 × 5` (`GridManager.GridSize = 5`).
- **Pieces (`DicePiece`):** Either a **single die** (`hasTwoDice = false`) or a **double die** (`hasTwoDice = true`, two orthogonally adjacent dice, rotatable in 90° increments).
- **Double-piece guard:** A double piece is only spawned if `GridManager.HasTwoAdjacentSquaresAvailable()` returns `true`; otherwise it falls back to a single die.
- **Merging:** When 3 or more orthogonally adjacent dice share the same value, they merge into a single die of `value + 1` at the placed/central cell. Chain merges increment `combo`.
- **Scoring (verified in `libil2cpp.so`):**
  - **Merge base score** (`GridManager.CheckForCombinations`): `count * value` (for `count >= 3`).
  - **Combo bonus** (`GridManager.Combine`): `+25 * 2^(combo - 2)` for `combo >= 2` (`25`, `50`, `100`, `200`, ...).
  - **Clearing `6`s** (`DieDisplay.RemoveDie`): merging 3+ `6`s explodes and removes the central `6` from the board for **`+50`**.
  - **Dual-merge bonus** (`GridManager.TryPlacePiece`): placing a double piece that triggers merges on *both* dice awards **`+25`**.
- **Game Over:** No valid placement remains on the 5×5 grid.

## 3. Piece Generation & RNG (`DieSpawner` + `DifficultySetting`)

### Maximum spawnable die value
```python
def get_current_max_die(current_max_die_created: int, setting) -> int:
    v = current_max_die_created + setting["CurrentMaxDiceOffset"]
    return max(setting["MinAllowedDice"], min(setting["MaxAllowedDice"], v))
```

### Die value weights
```python
def get_value_weight(value: int, decay: float) -> float:
    return 1.0 if decay > 0.9999 else decay ** value
```

### Double-piece probability
```python
def get_double_piece_prob(score: int, elapsed_seconds: int, setting) -> float:
    p_score = eval_curve(setting["DoublePieceScoreCurve"], score)
    p_time  = eval_curve(setting["DoublePieceTimeCurve"], elapsed_seconds)
    t = max(0.0, min(1.0, setting["ScoreToTimeDoubleRatio"]))
    p = p_score + (p_time - p_score) * t
    return max(setting["MinimumDoublePieceProbability"],
               min(setting["MaximumDoublePieceProbability"], p))
```
- `elapsed_seconds` is `Mathf.RoundToInt(DieSpawner.GameTime)` (banker's rounding).
- A single random draw `r = Random.Range(0f, 1f)` is compared against `p`; if `r < p` AND `HasTwoAdjacentSquaresAvailable()`, a double piece is spawned.

### Two-die spawning & exact `GetDieValue` quirk
- Die A is sampled with `GetDieValue(grid.MaxPieceInGrid, avoidedValue=-1)`.
- Die B (for double pieces) is sampled with `GetDieValue(grid.MaxPieceInGrid, avoidedValue=dieValueA)`.
- **Observed bug in game binary (`0x10B00BC`):**
  - First loop sums `weight(i)` for `i = 1..maxVal`, skipping `i == avoidedValue`.
  - Second loop iterates `i = 0..maxVal-1`, skipping `i == avoidedValue`, checking `r < cum` (returning `i`), and then adding `weight(i + 1)`!
  - Net effect: Die B can never equal Die A, *and* its effective weights are slightly shifted relative to a naive masked categorical distribution.

## 4. Bundled `DifficultySetting` Assets (`sharedassets0.assets`)

All five presets were parsed byte-for-byte from `sharedassets0.assets` (path IDs `141`–`145`):

| Asset Name | Test Tag | MinDice | MaxDice | MaxOffset | Score↔Time Ratio | DoubleProb `[min, max]` | Value Decay |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `pd01 - Easy` | `,pd01,` | 2 | 6 | 0 | 0.0 (score only) | `[0.40, 0.95]` | `1.00` (uniform) |
| `pd02 - Hard` | `,pd02,` | 2 | 5 | -1 | 0.0 (score only) | `[0.40, 0.95]` | `1.00` (uniform) |
| `pd03 - Harder Mode` | `,pd03,` | 3 | 5 | -1 | 0.5 (50/50) | `[0.50, 0.95]` | `0.90` |
| `pd04 - Lowball Timed` | `,pd04,` | 3 | 5 | -1 | 1.0 (time only) | `[0.50, 1.00]` | `0.70` |
| `pd05 - Constant Hell` | `,pd05,` | 4 | 5 | -1 | 1.0 (time only) | `[0.50, 1.00]` | `0.75` |

*Notes from the asset fields:*
- `pd01` Score curve keyframes `(score, prob)`: `(0, 0.40)`, `(371, 0.45)`, `(440, 0.62)`, `(499, 0.47)`, `(1000, 0.80)`.
- `pd02` / `pd03` Score curve keyframes: `(0, 0.40)`, `(403, 0.54)`, `(448, 0.84)`, `(476, 0.57)`, `(940, 0.81)`, `(996, 0.94)`, `(1002, 0.83)`, `(1500, 0.95)`.
- `pd03` Time curve keyframes `(sec, prob)`: `(-0.14, 0.40)`, `(57, 0.56)`, `(59, 2.06)`, `(70, 0.64)`, `(132, 1.07)`, `(173, 2.12)` (clamped to `[0.50, 0.95]`).
- `pd04` Time curve keyframes: `(-0.14, 0.50)`, `(120, 0.95)`.
- `pd05` Time curve keyframes: `(0, 0.95)`, `(120, 1.00)`.
- `DifficultySettingsManager` also supports selecting a preset via test tag (likely Firebase Remote Config), and `level0` references a `ChallengeMode` / `pd03 Accelerated` setting.

## 5. Built-in Bot Classes (Staple Games' own simulator)
The game ships with Staple Games' internal evaluation bot used to generate `difficulties.csv`:
- `BOTGridState` — grid evaluation with `SmotheredScore` and adjacent-match bonuses.
- `BOTHeuristic` — 4 parameters (`SmotherSubtractBase`, `SmotherSubtractPower`, `HasAdjacentValueIncrease`, `MaxOccupiedCellScore`).
- `BOTHeuristicMutator` — evolutionary parameter tuner.
