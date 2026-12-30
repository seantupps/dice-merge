#pragma once
#include "game.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace dm6 {

using dm::Board;
using dm::CELLS;
using dm::GRID;
using dm::Move;
using dm::Piece;
using dm::PieceOutcome;
using dm::Preset;
using dm::Rng;

// 8 dihedral symmetries of the 5x5 grid
inline constexpr std::array<std::array<int, 25>, 8> make_symmetries() {
    std::array<std::array<int, 25>, 8> syms{};
    for (int s = 0; s < 8; ++s) {
        int rot = s & 3;
        bool flip = (s >> 2) & 1;
        for (int y = 0; y < 5; ++y) {
            for (int x = 0; x < 5; ++x) {
                int nx = flip ? (4 - x) : x;
                int ny = y;
                for (int r = 0; r < rot; ++r) {
                    int tx = 4 - ny;
                    int ty = nx;
                    nx = tx;
                    ny = ty;
                }
                syms[s][y * 5 + x] = ny * 5 + nx;
            }
        }
    }
    return syms;
}

inline constexpr auto DIHEDRAL_8 = make_symmetries();

// 6-cell N-tuples over 7 states (0..6): 7^6 = 117,649 entries (~460 KB/table)
// 8 tuples = 3.67 MB total weights -> fits in CPU L3 cache!
inline constexpr int TUPLE_LEN = 6;
inline constexpr int TABLE_SIZE = 7 * 7 * 7 * 7 * 7 * 7; // 117,649
inline constexpr int NUM_TUPLES = 8;

// Carefully engineered 6-cell shapes for Dice Merge (3+ orthogonal merge, 2-cell double pieces, 2x2 pockets):
inline constexpr int BASE_TUPLES[NUM_TUPLES][TUPLE_LEN] = {
    // 0: Corner 3x2 rectangle (captures corner merges, L-shapes, and 2x2 pockets)
    { 0,  1,  2,  5,  6,  7},
    // 1: Edge-middle 3x2 rectangle
    { 1,  2,  3,  6,  7,  8},
    // 2: Inner-corner 3x2 rectangle
    { 5,  6,  7, 10, 11, 12},
    // 3: Center 3x2 rectangle
    { 6,  7,  8, 11, 12, 13},
    // 4: Corner full row + corner neighbor (edge packing & dead-corner trap detector)
    { 0,  1,  2,  3,  4,  5},
    // 5: Inner full row + neighbor
    { 5,  6,  7,  8,  9, 12},
    // 6: Center row + top center (vertical/horizontal merge chains across center)
    {10, 11, 12, 13, 14,  7},
    // 7: Corner 5-cell L + inner diagonal (captures wrap-around trapping)
    { 0,  1,  2,  5, 10,  6},
};

struct PrecomputedTuples6 {
    int idx[NUM_TUPLES][8][TUPLE_LEN]{};
    PrecomputedTuples6() {
        for (int t = 0; t < NUM_TUPLES; ++t) {
            for (int s = 0; s < 8; ++s) {
                for (int p = 0; p < TUPLE_LEN; ++p) {
                    idx[t][s][p] = DIHEDRAL_8[s][BASE_TUPLES[t][p]];
                }
            }
        }
    }
};

inline const PrecomputedTuples6 TUPLES6;

// Global auxiliary table (board-wide counts that local 6-cell tuples cannot see)
struct GlobalTable6 {
    static constexpr int EMPTY_B = 26;
    static constexpr int VAL_B   = 16;   // 0..15 count of each value 1..6
    static constexpr int PAIR_B  = 21;   // adj_empty_pairs / 2
    static constexpr int ISO_B   = 12;   // isolated empty cells
    static constexpr int STAGE_B = 3;    // max_spawn in {3, 4, 5}
    static constexpr int OFF_EMPTY = 0;
    static constexpr int OFF_VAL   = OFF_EMPTY + EMPTY_B;
    static constexpr int OFF_PAIR  = OFF_VAL + 6 * VAL_B;
    static constexpr int OFF_ISO   = OFF_PAIR + PAIR_B;
    static constexpr int OFF_STAGE = OFF_ISO + ISO_B;
    static constexpr int SIZE      = OFF_STAGE + STAGE_B;
};

// Zobrist hash table for 5x5 board (7 values per cell) + max_spawn stage (3) + double_prob bucket (21)
struct Zobrist {
    uint64_t cell[25][7]{};
    uint64_t stage[3]{};
    uint64_t dprob[22]{};
    Zobrist() {
        Rng r(0x517CC1B727220A95ULL);
        for (int i = 0; i < 25; ++i)
            for (int v = 0; v < 7; ++v)
                cell[i][v] = r.next_u64();
        for (int s = 0; s < 3; ++s) stage[s] = r.next_u64();
        for (int p = 0; p < 22; ++p) dprob[p] = r.next_u64();
    }
    inline uint64_t hash(const Board& b, int dprob_bucket) const {
        uint64_t h = stage[(b.max_piece >= 6) ? 2 : (b.max_piece == 5 ? 1 : 0)];
        h ^= dprob[std::clamp(dprob_bucket, 0, 21)];
        for (int i = 0; i < 25; ++i) {
            uint8_t v = b.grid[i];
            if (v > 6) v = 6;
            h ^= cell[i][v];
        }
        return h;
    }
};

inline const Zobrist ZOBRIST;

// Fixed-size direct-mapped Transposition Table (zero heap churn during search!)
struct TTEntry {
    uint64_t key = 0;
    float value = 0.0f;
    int8_t depth = -1;
};

struct TranspositionTable {
    static constexpr size_t MASK = (1u << 21) - 1; // 2M entries (~32 MB)
    std::vector<TTEntry> tab;
    TranspositionTable() : tab(MASK + 1) {}
    void clear() { std::fill(tab.begin(), tab.end(), TTEntry{}); }
    inline bool probe(uint64_t key, int depth, float& out_val) const {
        const TTEntry& e = tab[key & MASK];
        if (e.key == key && e.depth >= depth) {
            out_val = e.value;
            return true;
        }
        return false;
    }
    inline void store(uint64_t key, int depth, float val) {
        TTEntry& e = tab[key & MASK];
        if (e.key != key || depth >= e.depth) {
            e.key = key;
            e.depth = static_cast<int8_t>(depth);
            e.value = val;
        }
    }
};

struct NTuple6Net {
    static constexpr int TOTAL_TUPLE_W = NUM_TUPLES * TABLE_SIZE;
    static constexpr int ACTIVE_FEATURES = NUM_TUPLES * 8 + 10; // 64 + 10 = 74

    std::vector<float> w;
    std::vector<float> tc_e;
    std::vector<float> tc_a;

    std::array<float, GlobalTable6::SIZE> gw{};
    std::array<float, GlobalTable6::SIZE> g_e{};
    std::array<float, GlobalTable6::SIZE> g_a{};

    NTuple6Net()
        : w(TOTAL_TUPLE_W, 0.0f),
          tc_e(TOTAL_TUPLE_W, 0.0f),
          tc_a(TOTAL_TUPLE_W, 0.0f) {}

    // Optimistic Initialization (Matsuzaki & Jaśkowski):
    // Spreads optimistic_total across all active features so unvisited states look attractive.
    void init_optimistic(float optimistic_total) {
        float per_w = optimistic_total / static_cast<float>(ACTIVE_FEATURES);
        std::fill(w.begin(), w.end(), per_w);
        std::fill(tc_e.begin(), tc_e.end(), 0.0f);
        std::fill(tc_a.begin(), tc_a.end(), 0.0f);
        gw.fill(per_w);
        g_e.fill(0.0f);
        g_a.fill(0.0f);
    }

    inline int encode(const std::array<uint8_t, CELLS>& g, int t, int s) const {
        const int* c = TUPLES6.idx[t][s];
        int code = g[c[0]];
        code = code * 7 + g[c[1]];
        code = code * 7 + g[c[2]];
        code = code * 7 + g[c[3]];
        code = code * 7 + g[c[4]];
        code = code * 7 + g[c[5]];
        return code;
    }

    inline void extract_globals(const Board& b, int out[10]) const {
        int empty = 0, adj_pairs = 0, iso = 0;
        int vc[7]{};
        for (int y = 0; y < GRID; ++y) {
            for (int x = 0; x < GRID; ++x) {
                int i = y * GRID + x;
                uint8_t v = b.grid[i];
                if (v == 0) {
                    ++empty;
                    int en = 0;
                    if (x > 0 && b.grid[i - 1] == 0) ++en;
                    if (x + 1 < GRID && b.grid[i + 1] == 0) { ++en; ++adj_pairs; }
                    if (y > 0 && b.grid[i - GRID] == 0) ++en;
                    if (y + 1 < GRID && b.grid[i + GRID] == 0) { ++en; ++adj_pairs; }
                    if (en == 0) ++iso;
                } else if (v <= 6) {
                    ++vc[v];
                }
            }
        }
        out[0] = GlobalTable6::OFF_EMPTY + std::clamp(empty, 0, GlobalTable6::EMPTY_B - 1);
        for (int v = 1; v <= 6; ++v) {
            out[v] = GlobalTable6::OFF_VAL + (v - 1) * GlobalTable6::VAL_B + std::min(vc[v], GlobalTable6::VAL_B - 1);
        }
        out[7] = GlobalTable6::OFF_PAIR + std::min(adj_pairs / 2, GlobalTable6::PAIR_B - 1);
        out[8] = GlobalTable6::OFF_ISO + std::min(iso, GlobalTable6::ISO_B - 1);
        int stage = (b.max_piece >= 6) ? 2 : (b.max_piece == 5 ? 1 : 0);
        out[9] = GlobalTable6::OFF_STAGE + stage;
    }

    float eval(const Board& b) const {
        if (b.is_game_over()) return 0.0f;
        float sum = 0.0f;
        const auto& g = b.grid;
        for (int t = 0; t < NUM_TUPLES; ++t) {
            const float* tbl = w.data() + t * TABLE_SIZE;
            for (int s = 0; s < 8; ++s) {
                sum += tbl[encode(g, t, s)];
            }
        }
        int gi[10];
        extract_globals(b, gi);
        for (int k = 0; k < 10; ++k) sum += gw[gi[k]];
        return sum;
    }

    void update(const Board& b, float target, float alpha) {
        if (b.is_game_over()) return;
        float pred = eval(b);
        float err = target - pred;
        float step = alpha * err / static_cast<float>(ACTIVE_FEATURES);
        const auto& g = b.grid;
        for (int t = 0; t < NUM_TUPLES; ++t) {
            int base = t * TABLE_SIZE;
            for (int s = 0; s < 8; ++s) {
                int idx = base + encode(g, t, s);
                float a = tc_a[idx];
                float beta = (a > 1e-6f) ? (std::fabs(tc_e[idx]) / a) : 1.0f;
                w[idx] += step * beta;
                tc_e[idx] += err;
                tc_a[idx] += std::fabs(err);
            }
        }
        int gi[10];
        extract_globals(b, gi);
        for (int k = 0; k < 10; ++k) {
            int idx = gi[k];
            float a = g_a[idx];
            float beta = (a > 1e-6f) ? (std::fabs(g_e[idx]) / a) : 1.0f;
            gw[idx] += step * beta;
            g_e[idx] += err;
            g_a[idx] += std::fabs(err);
        }
    }

    int pick_greedy(const Board& b, const Piece& pc, const Move* moves, int n_moves,
                    float sec_per_move, int* out_ds = nullptr) const {
        int best = 0;
        float best_val = -std::numeric_limits<float>::infinity();
        int best_ds = 0;
        for (int i = 0; i < n_moves; ++i) {
            Board nb = b;
            int ds = nb.apply_move(pc, moves[i], sec_per_move);
            float v = static_cast<float>(ds) + eval(nb);
            if (v > best_val) {
                best_val = v;
                best = i;
                best_ds = ds;
            }
        }
        if (out_ds) *out_ds = best_ds;
        return best;
    }

    // Recursive Expectimax on an AFTERSTATE (returns expected future score from this afterstate).
    // Uses Zobrist Transposition Table + probability-aware beam pruning + exact endgame unpruned search!
    float eval_afterstate_ex(const Board& nb, const Preset& preset, float sec_per_move,
                             int depth, TranspositionTable& tt,
                             std::vector<PieceOutcome>* oc_pool,
                             int beam_inner, bool exact_buggy,
                             std::chrono::steady_clock::time_point deadline, bool& timed_out) const {
        if (nb.is_game_over()) return 0.0f;
        if (depth <= 0) return eval(nb);
        if (std::chrono::steady_clock::now() >= deadline) {
            timed_out = true;
            return eval(nb);
        }

        int sec = static_cast<int>(std::nearbyint(nb.elapsed_time));
        int dprob_bucket = nb.has_two_adjacent_empty()
            ? static_cast<int>(std::lround(preset.get_double_prob(nb.score, sec) * 20.0f))
            : 21;
        uint64_t h = ZOBRIST.hash(nb, dprob_bucket);
        float cached = 0.0f;
        if (tt.probe(h, depth, cached)) return cached;

        std::vector<PieceOutcome>& outcomes = oc_pool[depth];
        nb.get_piece_outcomes(preset, outcomes, exact_buggy);

        Move mv[80];
        float total_ev = 0.0f;

        // When board is very tight, do NOT prune moves!
        int empty = nb.empty_count();
        int k_use = (empty <= 6) ? 80 : beam_inner;

        for (const auto& oc : outcomes) {
            int nm = nb.generate_moves(oc.piece, mv);
            if (nm == 0) continue; // game over -> 0

            if (depth == 1) {
                float best_m = -std::numeric_limits<float>::infinity();
                for (int i = 0; i < nm; ++i) {
                    Board nb2 = nb;
                    int ds2 = nb2.apply_move(oc.piece, mv[i], sec_per_move);
                    float v2 = static_cast<float>(ds2) + eval(nb2);
                    if (v2 > best_m) best_m = v2;
                }
                total_ev += oc.prob * best_m;
            } else {
                struct Cand { int ds; float v1; Board b; };
                Cand cands[80];
                for (int i = 0; i < nm; ++i) {
                    cands[i].b = nb;
                    cands[i].ds = cands[i].b.apply_move(oc.piece, mv[i], sec_per_move);
                    cands[i].v1 = static_cast<float>(cands[i].ds) + eval(cands[i].b);
                }
                int k = std::min(k_use, nm);
                if (k < nm) {
                    std::partial_sort(cands, cands + k, cands + nm,
                                      [](const Cand& a, const Cand& c) { return a.v1 > c.v1; });
                }
                float best_m = -std::numeric_limits<float>::infinity();
                for (int i = 0; i < k; ++i) {
                    float ev = static_cast<float>(cands[i].ds) +
                               eval_afterstate_ex(cands[i].b, preset, sec_per_move,
                                                  depth - 1, tt, oc_pool, beam_inner, exact_buggy, deadline, timed_out);
                    if (timed_out) break;
                    if (ev > best_m) best_m = ev;
                }
                total_ev += oc.prob * best_m;
            }
            if (timed_out) break;
        }

        if (!timed_out) tt.store(h, depth, total_ev);
        return total_ev;
    }

    // Time-budgeted Iterative-Deepening Expectimax (depth 1 -> 2 -> 3 -> 4) with Transposition Table!
    // allowed_dir_mask: bit 0=(+1,0), bit 1=(0,+1), bit 2=(-1,0), bit 3=(0,-1). Default 0xF allows all.
    int pick_expectimax_budget(const Board& b, const Piece& pc, const Preset& preset,
                               float sec_per_move, float budget_ms, TranspositionTable& tt,
                               int max_depth = 3, int root_k = 16, int inner_k = 4,
                               bool exact_buggy = true, int allowed_dir_mask = 0xF) const {
        Move all_moves[80];
        int n_all = b.generate_moves(pc, all_moves);
        if (n_all <= 1) return 0;

        Move moves[80];
        int nm = 0;
        if (pc.has_two && allowed_dir_mask != 0xF) {
            for (int i = 0; i < n_all; ++i) {
                int xA = all_moves[i].idx_a % 5, yA = all_moves[i].idx_a / 5;
                int xB = all_moves[i].idx_b % 5, yB = all_moves[i].idx_b / 5;
                int dx = xB - xA, dy = yB - yA;
                int bit = (dx == 1) ? 0 : (dy == 1) ? 1 : (dx == -1) ? 2 : 3;
                if ((allowed_dir_mask >> bit) & 1) moves[nm++] = all_moves[i];
            }
        }
        if (nm == 0) {
            for (int i = 0; i < n_all; ++i) moves[nm++] = all_moves[i];
        }
        if (nm == 1) {
            // Find original index in all_moves
            for (int i = 0; i < n_all; ++i) {
                if (all_moves[i].idx_a == moves[0].idx_a && all_moves[i].idx_b == moves[0].idx_b) return i;
            }
            return 0;
        }

        auto deadline = std::chrono::steady_clock::now() +
                        std::chrono::microseconds(static_cast<int64_t>(budget_ms * 1000.0f));

        struct Cand { int idx; int ds; float v; Board nb; };
        Cand cands[80];
        for (int i = 0; i < nm; ++i) {
            cands[i].idx = i;
            cands[i].nb = b;
            cands[i].ds = cands[i].nb.apply_move(pc, moves[i], sec_per_move);
            cands[i].v = static_cast<float>(cands[i].ds) + eval(cands[i].nb);
        }
        std::sort(cands, cands + nm, [](const Cand& a, const Cand& c) { return a.v > c.v; });
        int best_idx = cands[0].idx;

        std::vector<PieceOutcome> oc_pool[6];
        int empty = b.empty_count();

        // Depth 1 = 2-ply (current move -> chance -> next move -> eval)
        // Depth 2 = 3-ply (current move -> chance -> move -> chance -> move -> eval)
        for (int d = 1; d <= max_depth - 1; ++d) {
            bool timed_out = false;
            int k = (empty <= 6) ? nm : std::min((d == 1 ? nm : root_k), nm);
            float best_ev = -std::numeric_limits<float>::infinity();
            int iter_best = best_idx;

            for (int i = 0; i < k; ++i) {
                float ev = static_cast<float>(cands[i].ds) +
                           eval_afterstate_ex(cands[i].nb, preset, sec_per_move,
                                              d, tt, oc_pool, inner_k, exact_buggy, deadline, timed_out);
                if (timed_out) break;
                cands[i].v = ev;
                if (ev > best_ev) {
                    best_ev = ev;
                    iter_best = cands[i].idx;
                }
            }
            if (!timed_out) {
                best_idx = iter_best;
                std::sort(cands, cands + k, [](const Cand& a, const Cand& c) { return a.v > c.v; });
            } else {
                break;
            }
        }
        // Map back to original all_moves index
        const Move& chosen = moves[best_idx];
        for (int i = 0; i < n_all; ++i) {
            if (all_moves[i].idx_a == chosen.idx_a && all_moves[i].idx_b == chosen.idx_b) return i;
        }
        return best_idx;
    }

    bool save(const std::string& path) const {
        std::ofstream f(path, std::ios::binary);
        if (!f) return false;
        uint32_t magic = 0x444D4E36; // "DMN6"
        uint32_t ver = 1;
        f.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
        f.write(reinterpret_cast<const char*>(&ver), sizeof(ver));
        f.write(reinterpret_cast<const char*>(w.data()), w.size() * sizeof(float));
        f.write(reinterpret_cast<const char*>(gw.data()), gw.size() * sizeof(float));
        return static_cast<bool>(f);
    }

    bool load(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        uint32_t magic = 0, ver = 0;
        f.read(reinterpret_cast<char*>(&magic), sizeof(magic));
        f.read(reinterpret_cast<char*>(&ver), sizeof(ver));
        if (magic != 0x444D4E36 || ver != 1) return false;
        f.read(reinterpret_cast<char*>(w.data()), w.size() * sizeof(float));
        f.read(reinterpret_cast<char*>(gw.data()), gw.size() * sizeof(float));
        return static_cast<bool>(f);
    }
};

} // namespace dm6
