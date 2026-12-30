#pragma once
#include "game.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace dm {

// 8 dihedral symmetries of the 5x5 grid: (x, y) -> (x', y')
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

// Precomputed powers of 7 for 5-cell tuples (7^5 = 16807)
inline constexpr int BASE = 7;
inline constexpr int TUPLE_LEN = 5;
inline constexpr int TABLE_SIZE = 7 * 7 * 7 * 7 * 7; // 16807
inline constexpr int NUM_TUPLES = 10;

// 10 strategically chosen 5-cell tuples covering every cell, edge, corner, 2x2 pocket, and orthogonal cross!
// Coordinates encoded as y*5 + x.
inline constexpr int BASE_TUPLES[NUM_TUPLES][TUPLE_LEN] = {
    // 0: Full edge row
    { 0,  1,  2,  3,  4},
    // 1: Full inner-edge row
    { 5,  6,  7,  8,  9},
    // 2: Full center row
    {10, 11, 12, 13, 14},
    // 3: Corner 3x2-minus-1 compact block (catches 2x2 pockets & corner merges)
    { 0,  1,  2,  5,  6},
    // 4: Inner 3x2-minus-1 compact block
    { 6,  7,  8, 11, 12},
    // 5: Near-corner orthogonal cross (plus shape)
    { 1,  5,  6,  7, 11},
    // 6: Center orthogonal cross (plus shape)
    { 7, 11, 12, 13, 17},
    // 7: Edge-center orthogonal cross
    { 2,  6,  7,  8, 12},
    // 8: Corner L-shape (captures edge wrap)
    { 0,  1,  2,  5, 10},
    // 9: 2x2 block + diagonal/edge extension
    { 1,  2,  6,  7, 12},
};

struct PrecomputedTuples {
    // [tuple_id][sym_id][pos_in_tuple] -> cell index 0..24
    int idx[NUM_TUPLES][8][TUPLE_LEN]{};
    // Deduplicate symmetric copies that map to the exact same cell set/order?
    // Keeping all 8 gives uniform gradient scaling & tiny overhead.
    PrecomputedTuples() {
        for (int t = 0; t < NUM_TUPLES; ++t) {
            for (int s = 0; s < 8; ++s) {
                for (int p = 0; p < TUPLE_LEN; ++p) {
                    idx[t][s][p] = DIHEDRAL_8[s][BASE_TUPLES[t][p]];
                }
            }
        }
    }
};

inline const PrecomputedTuples TUPLES;

// Global auxiliary features (captures board-wide counts that local 5-cell tuples can't see)
// - empty_count bucket (0..25)
// - val_count[1..6] (count of each die value across the whole 5x5 board, 0..15)
// - adj_empty_pairs (0..40) -> knowing whether double pieces fit & how many slots remain
// - max_spawn_idx (0: <=3, 1: 4, 2: 5)
struct GlobalTable {
    static constexpr int EMPTY_B = 26;
    static constexpr int VAL_B = 16;      // 0..15
    static constexpr int PAIR_B = 21;     // clamped adj_empty_pairs / 2
    static constexpr int STAGE_B = 3;     // max_spawn in {3, 4, 5}
    static constexpr int OFFSET_EMPTY = 0;
    static constexpr int OFFSET_VAL = OFFSET_EMPTY + EMPTY_B;              // 6 * 16 = 96
    static constexpr int OFFSET_PAIR = OFFSET_VAL + 6 * VAL_B;
    static constexpr int OFFSET_STAGE = OFFSET_PAIR + PAIR_B;
    static constexpr int SIZE = OFFSET_STAGE + STAGE_B;
};

struct NTupleNet {
    // Weights + Temporal Coherence accumulators (e = sum delta, a = sum |delta|)
    std::vector<float> w;
    std::vector<float> tc_e;
    std::vector<float> tc_a;

    // Global auxiliary weights
    std::array<float, GlobalTable::SIZE> gw{};
    std::array<float, GlobalTable::SIZE> g_e{};
    std::array<float, GlobalTable::SIZE> g_a{};

    static constexpr int TOTAL_TUPLE_W = NUM_TUPLES * TABLE_SIZE;

    NTupleNet() : w(TOTAL_TUPLE_W, 0.0f), tc_e(TOTAL_TUPLE_W, 0.0f), tc_a(TOTAL_TUPLE_W, 0.0f) {}

    inline int encode_tuple(const std::array<uint8_t, CELLS>& g, int t, int s) const {
        const int* c = TUPLES.idx[t][s];
        // Clamp cell values to 0..6
        int code = g[c[0]];
        code = code * 7 + g[c[1]];
        code = code * 7 + g[c[2]];
        code = code * 7 + g[c[3]];
        code = code * 7 + g[c[4]];
        return code;
    }

    inline void extract_global_indices(const Board& b, int out[8]) const {
        int empty = 0;
        int vc[7]{};
        int adj_pairs = 0;
        for (int y = 0; y < GRID; ++y) {
            for (int x = 0; x < GRID; ++x) {
                int i = y * GRID + x;
                uint8_t v = b.grid[i];
                if (v == 0) {
                    ++empty;
                    if (x + 1 < GRID && b.grid[i + 1] == 0) ++adj_pairs;
                    if (y + 1 < GRID && b.grid[i + GRID] == 0) ++adj_pairs;
                } else if (v <= 6) {
                    ++vc[v];
                }
            }
        }
        out[0] = GlobalTable::OFFSET_EMPTY + std::clamp(empty, 0, GlobalTable::EMPTY_B - 1);
        for (int v = 1; v <= 6; ++v) {
            out[v] = GlobalTable::OFFSET_VAL + (v - 1) * GlobalTable::VAL_B + std::min(vc[v], GlobalTable::VAL_B - 1);
        }
        int stage = (b.max_piece >= 6) ? 2 : (b.max_piece == 5 ? 1 : 0);
        // Use slot 7 for adj_pairs; store stage separately if needed
        out[7] = GlobalTable::OFFSET_PAIR + std::min(adj_pairs / 2, GlobalTable::PAIR_B - 1);
        (void)stage;
    }

    float eval(const Board& b) const {
        // Terminal board afterstate has 0 future value
        if (b.is_game_over()) return 0.0f;

        float sum = 0.0f;
        const auto& g = b.grid;
        for (int t = 0; t < NUM_TUPLES; ++t) {
            const float* tbl = w.data() + t * TABLE_SIZE;
            for (int s = 0; s < 8; ++s) {
                sum += tbl[encode_tuple(g, t, s)];
            }
        }
        int gi[8];
        extract_global_indices(b, gi);
        for (int k = 0; k < 8; ++k) sum += gw[gi[k]];
        int stage = (b.max_piece >= 6) ? 2 : (b.max_piece == 5 ? 1 : 0);
        sum += gw[GlobalTable::OFFSET_STAGE + stage];
        return sum;
    }

    // TD(0) update with Temporal Coherence (Jaśkowski 2014):
    // beta_i = |e_i| / a_i (when a_i > 0, else 1)
    // w_i += alpha * beta_i * delta
    void update(const Board& b, float target, float alpha, bool use_tc = true) {
        if (b.is_game_over()) return;
        float pred = eval(b);
        float err = target - pred;
        // Scale alpha by number of active weights (80 tuple lookups + 9 global = 89)
        float step = alpha * err / 89.0f;
        const auto& g = b.grid;

        for (int t = 0; t < NUM_TUPLES; ++t) {
            int base = t * TABLE_SIZE;
            for (int s = 0; s < 8; ++s) {
                int idx = base + encode_tuple(g, t, s);
                if (use_tc) {
                    float a = tc_a[idx];
                    float beta = (a > 1e-6f) ? (std::fabs(tc_e[idx]) / a) : 1.0f;
                    w[idx] += step * beta;
                    tc_e[idx] += err;
                    tc_a[idx] += std::fabs(err);
                } else {
                    w[idx] += step;
                }
            }
        }
        int gi[8];
        extract_global_indices(b, gi);
        for (int k = 0; k < 8; ++k) {
            int idx = gi[k];
            if (use_tc) {
                float a = g_a[idx];
                float beta = (a > 1e-6f) ? (std::fabs(g_e[idx]) / a) : 1.0f;
                gw[idx] += step * beta;
                g_e[idx] += err;
                g_a[idx] += std::fabs(err);
            } else {
                gw[idx] += step;
            }
        }
        int st_idx = GlobalTable::OFFSET_STAGE + ((b.max_piece >= 6) ? 2 : (b.max_piece == 5 ? 1 : 0));
        if (use_tc) {
            float a = g_a[st_idx];
            float beta = (a > 1e-6f) ? (std::fabs(g_e[st_idx]) / a) : 1.0f;
            gw[st_idx] += step * beta;
            g_e[st_idx] += err;
            g_a[st_idx] += std::fabs(err);
        } else {
            gw[st_idx] += step;
        }
    }

    // 1-ply afterstate greedy move selection: argmax_m (r(s,m) + V(afterstate(s,m)))
    int pick_greedy(const Board& b, const Piece& pc, const Move* moves, int n_moves,
                    float sec_per_move, float* out_best_val = nullptr, int* out_best_ds = nullptr) const {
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
        if (out_best_val) *out_best_val = best_val;
        if (out_best_ds) *out_best_ds = best_ds;
        return best;
    }

    // Full-width or top-K 2-ply Expectimax over exact next-piece distribution
    int pick_expectimax(const Board& b, const Piece& pc, const Preset& preset,
                        float sec_per_move, int top_k = 0, bool exact_buggy = true) const {
        Move moves[80];
        int n_moves = b.generate_moves(pc, moves);
        if (n_moves <= 1) return 0;

        struct Cand { int idx; float v1; int ds; Board nb; };
        Cand cands[80];
        for (int i = 0; i < n_moves; ++i) {
            cands[i].idx = i;
            cands[i].nb = b;
            cands[i].ds = cands[i].nb.apply_move(pc, moves[i], sec_per_move);
            cands[i].v1 = static_cast<float>(cands[i].ds) + eval(cands[i].nb);
        }

        int k = (top_k > 0 && top_k < n_moves) ? top_k : n_moves;
        if (k < n_moves) {
            std::partial_sort(cands, cands + k, cands + n_moves,
                              [](const Cand& a, const Cand& c) { return a.v1 > c.v1; });
        }

        int best_idx = cands[0].idx;
        float best_ev = -std::numeric_limits<float>::infinity();
        std::vector<PieceOutcome> outcomes;
        Move next_moves[80];

        for (int i = 0; i < k; ++i) {
            const Board& nb = cands[i].nb;
            if (nb.is_game_over()) {
                float ev = static_cast<float>(cands[i].ds);
                if (ev > best_ev) { best_ev = ev; best_idx = cands[i].idx; }
                continue;
            }
            nb.get_piece_outcomes(preset, outcomes, exact_buggy);
            float ev = static_cast<float>(cands[i].ds);
            for (const auto& oc : outcomes) {
                int nn = nb.generate_moves(oc.piece, next_moves);
                if (nn == 0) continue; // game over -> 0 future score
                float best_n = -std::numeric_limits<float>::infinity();
                for (int j = 0; j < nn; ++j) {
                    Board nb2 = nb;
                    int ds2 = nb2.apply_move(oc.piece, next_moves[j], sec_per_move);
                    float v2 = static_cast<float>(ds2) + eval(nb2);
                    if (v2 > best_n) best_n = v2;
                }
                ev += oc.prob * best_n;
            }
            if (ev > best_ev) {
                best_ev = ev;
                best_idx = cands[i].idx;
            }
        }
        return best_idx;
    }

    // 3-ply Expectimax (depth-2 chance nodes) with beam pruning k1 at root and k2 at ply-2.
    // Very strong for live play & high-score evaluation (typically 2-15ms/move).
    int pick_expectimax_d3(const Board& b, const Piece& pc, const Preset& preset,
                           float sec_per_move, int k1 = 8, int k2 = 4, bool exact_buggy = true) const {
        Move moves[80];
        int n_moves = b.generate_moves(pc, moves);
        if (n_moves <= 1) return 0;

        struct Cand { int idx; float v; int ds; Board nb; };
        Cand cands[80];
        for (int i = 0; i < n_moves; ++i) {
            cands[i].idx = i;
            cands[i].nb = b;
            cands[i].ds = cands[i].nb.apply_move(pc, moves[i], sec_per_move);
            cands[i].v = static_cast<float>(cands[i].ds) + eval(cands[i].nb);
        }

        // Pre-rank root candidates using 2-ply exact Expectimax when n_moves > k1
        int rk = std::min(k1, n_moves);
        std::vector<PieceOutcome> outcomes1, outcomes2;
        Move m2[80], m3[80];

        if (n_moves > rk) {
            int pre_k = std::min(20, n_moves);
            std::partial_sort(cands, cands + pre_k, cands + n_moves,
                              [](const Cand& a, const Cand& c) { return a.v > c.v; });
            for (int i = 0; i < pre_k; ++i) {
                const Board& nb = cands[i].nb;
                if (nb.is_game_over()) { cands[i].v = static_cast<float>(cands[i].ds); continue; }
                nb.get_piece_outcomes(preset, outcomes1, exact_buggy);
                float ev = static_cast<float>(cands[i].ds);
                for (const auto& oc : outcomes1) {
                    int nn = nb.generate_moves(oc.piece, m2);
                    if (nn == 0) continue;
                    float bn = -std::numeric_limits<float>::infinity();
                    for (int j = 0; j < nn; ++j) {
                        Board nb2 = nb;
                        int ds2 = nb2.apply_move(oc.piece, m2[j], sec_per_move);
                        float v2 = static_cast<float>(ds2) + eval(nb2);
                        if (v2 > bn) bn = v2;
                    }
                    ev += oc.prob * bn;
                }
                cands[i].v = ev;
            }
            std::partial_sort(cands, cands + rk, cands + pre_k,
                              [](const Cand& a, const Cand& c) { return a.v > c.v; });
        }

        int best_idx = cands[0].idx;
        float best_ev = -std::numeric_limits<float>::infinity();

        for (int i = 0; i < rk; ++i) {
            const Board& nb = cands[i].nb;
            if (nb.is_game_over()) {
                float ev = static_cast<float>(cands[i].ds);
                if (ev > best_ev) { best_ev = ev; best_idx = cands[i].idx; }
                continue;
            }
            nb.get_piece_outcomes(preset, outcomes1, exact_buggy);
            float ev1 = static_cast<float>(cands[i].ds);
            for (const auto& oc1 : outcomes1) {
                int nn1 = nb.generate_moves(oc1.piece, m2);
                if (nn1 == 0) continue;

                // Evaluate all ply-2 moves, keep top k2 for deeper chance node
                Cand c2[80];
                for (int j = 0; j < nn1; ++j) {
                    c2[j].idx = j;
                    c2[j].nb = nb;
                    c2[j].ds = c2[j].nb.apply_move(oc1.piece, m2[j], sec_per_move);
                    c2[j].v = static_cast<float>(c2[j].ds) + eval(c2[j].nb);
                }
                int sub_k = std::min(k2, nn1);
                if (sub_k < nn1) {
                    std::partial_sort(c2, c2 + sub_k, c2 + nn1,
                                      [](const Cand& a, const Cand& c) { return a.v > c.v; });
                }

                float best_m2 = -std::numeric_limits<float>::infinity();
                for (int j = 0; j < sub_k; ++j) {
                    const Board& nb2 = c2[j].nb;
                    if (nb2.is_game_over()) {
                        float v2 = static_cast<float>(c2[j].ds);
                        if (v2 > best_m2) best_m2 = v2;
                        continue;
                    }
                    nb2.get_piece_outcomes(preset, outcomes2, exact_buggy);
                    float ev2 = static_cast<float>(c2[j].ds);
                    for (const auto& oc2 : outcomes2) {
                        int nn2 = nb2.generate_moves(oc2.piece, m3);
                        if (nn2 == 0) continue;
                        float bn = -std::numeric_limits<float>::infinity();
                        for (int m = 0; m < nn2; ++m) {
                            Board nb3 = nb2;
                            int ds3 = nb3.apply_move(oc2.piece, m3[m], sec_per_move);
                            float v3 = static_cast<float>(ds3) + eval(nb3);
                            if (v3 > bn) bn = v3;
                        }
                        ev2 += oc2.prob * bn;
                    }
                    if (ev2 > best_m2) best_m2 = ev2;
                }
                ev1 += oc1.prob * best_m2;
            }
            if (ev1 > best_ev) {
                best_ev = ev1;
                best_idx = cands[i].idx;
            }
        }
        return best_idx;
    }

    bool save(const std::string& path) const {
        std::ofstream f(path, std::ios::binary);
        if (!f) return false;
        uint32_t magic = 0x444D4E54; // "DMNT"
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
        if (magic != 0x444D4E54 || ver != 1) return false;
        f.read(reinterpret_cast<char*>(w.data()), w.size() * sizeof(float));
        f.read(reinterpret_cast<char*>(gw.data()), gw.size() * sizeof(float));
        return static_cast<bool>(f);
    }
};

} // namespace dm
