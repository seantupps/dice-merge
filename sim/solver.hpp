#pragma once
#include "game.hpp"
#include <array>
#include <cmath>
#include <limits>
#include <vector>

namespace dm {

// Staple Games' built-in 4-parameter BOTHeuristic (for baseline sanity check vs difficulties.csv)
struct StapleHeuristic {
    float smother_base = -0.15f;
    float smother_power = 1.6f;
    float adj_same_bonus = 0.6f;
    float max_occupied_score = 0.7f;

    float eval(const Board& b) const {
        float total = 0.0f;
        for (int y = 0; y < GRID; ++y) {
            for (int x = 0; x < GRID; ++x) {
                uint8_t v = b.grid[y * GRID + x];
                if (v == 0) {
                    total += 1.0f;
                    continue;
                }
                int smother = 0;
                bool has_same = false;
                const int dx[4] = {-1, 1, 0, 0};
                const int dy[4] = {0, 0, -1, 1};
                for (int d = 0; d < 4; ++d) {
                    int nx = x + dx[d], ny = y + dy[d];
                    if (nx < 0 || nx >= GRID || ny < 0 || ny >= GRID) {
                        ++smother;
                    } else {
                        uint8_t nv = b.grid[ny * GRID + nx];
                        if (nv != 0) ++smother;
                        if (nv == v) has_same = true;
                    }
                }
                float cell = max_occupied_score;
                if (smother > 0) {
                    cell += smother_base * std::pow(smother_power, static_cast<float>(smother - 1));
                }
                if (has_same) cell += adj_same_bonus;
                if (cell > max_occupied_score) cell = max_occupied_score;
                total += cell;
            }
        }
        return total;
    }
};

// Rich feature vector for our strong solver.
// Features are computed in O(25) operations with zero allocations.
struct Features {
    static constexpr int N = 16;
    std::array<float, N> f{};
};

inline void extract_features(const Board& b, Features& out) {
    auto& f = out.f;
    f.fill(0.0f);

    int empty = 0;
    int isolated_empty = 0;       // empty cell with 0 empty orthogonal neighbors (cannot hold double!)
    int adj_empty_pairs = 0;      // number of orthogonal pairs of empty cells
    int same_adj_pairs = 0;       // number of orthogonal pairs of equal dice (ready for 3rd die!)
    int high_same_adj = 0;        // weighted by die value (merging 5s/6s is huge!)
    int total_value = 0;
    int six_count = 0;
    int five_count = 0;
    int blocked_neighbors = 0;    // sum of occupied neighbors around occupied cells
    int trapped_single = 0;       // occupied cell with 0 empty neighbors and no same-value neighbor
    int corner_bonus = 0;         // high dice near corners/edges vs center clutter
    int val_count[7]{};
    int near_match_open = 0;      // pair of same dice that has at least 1 empty orthogonal neighbor

    // Check horizontal and vertical pairs
    for (int y = 0; y < GRID; ++y) {
        for (int x = 0; x < GRID; ++x) {
            int i = y * GRID + x;
            uint8_t v = b.grid[i];
            if (v == 0) {
                ++empty;
                int e_n = 0;
                if (x > 0 && b.grid[i - 1] == 0) ++e_n;
                if (x + 1 < GRID && b.grid[i + 1] == 0) ++e_n;
                if (y > 0 && b.grid[i - GRID] == 0) ++e_n;
                if (y + 1 < GRID && b.grid[i + GRID] == 0) ++e_n;
                if (e_n == 0) ++isolated_empty;
            } else {
                total_value += v;
                if (v <= 6) ++val_count[v];
                if (v == 6) ++six_count;
                else if (v == 5) ++five_count;

                int occ_n = 0, same_n = 0;
                if (x == 0 || x == 4) corner_bonus += (v >= 4 ? v : 0);
                if (y == 0 || y == 4) corner_bonus += (v >= 4 ? v : 0);

                if (x > 0) { uint8_t nv = b.grid[i - 1]; if (nv != 0) ++occ_n; if (nv == v) ++same_n; } else ++occ_n;
                if (x + 1 < GRID) { uint8_t nv = b.grid[i + 1]; if (nv != 0) ++occ_n; if (nv == v) ++same_n; } else ++occ_n;
                if (y > 0) { uint8_t nv = b.grid[i - GRID]; if (nv != 0) ++occ_n; if (nv == v) ++same_n; } else ++occ_n;
                if (y + 1 < GRID) { uint8_t nv = b.grid[i + GRID]; if (nv != 0) ++occ_n; if (nv == v) ++same_n; } else ++occ_n;

                blocked_neighbors += occ_n;
                if (occ_n == 4 && same_n == 0) ++trapped_single;
            }

            if (x + 1 < GRID) {
                uint8_t r = b.grid[i + 1];
                if (v == 0 && r == 0) ++adj_empty_pairs;
                else if (v != 0 && v == r) {
                    ++same_adj_pairs;
                    high_same_adj += v;
                    bool open =
                        (x > 0 && b.grid[i - 1] == 0) ||
                        (x + 2 < GRID && b.grid[i + 2] == 0) ||
                        (y > 0 && (b.grid[i - GRID] == 0 || b.grid[i + 1 - GRID] == 0)) ||
                        (y + 1 < GRID && (b.grid[i + GRID] == 0 || b.grid[i + 1 + GRID] == 0));
                    if (open) ++near_match_open;
                }
            }
            if (y + 1 < GRID) {
                uint8_t d = b.grid[i + GRID];
                if (v == 0 && d == 0) ++adj_empty_pairs;
                else if (v != 0 && v == d) {
                    ++same_adj_pairs;
                    high_same_adj += v;
                    bool open =
                        (y > 0 && b.grid[i - GRID] == 0) ||
                        (y + 2 < GRID && b.grid[i + 2 * GRID] == 0) ||
                        (x > 0 && (b.grid[i - 1] == 0 || b.grid[i + GRID - 1] == 0)) ||
                        (x + 1 < GRID && (b.grid[i + 1] == 0 || b.grid[i + GRID + 1] == 0));
                    if (open) ++near_match_open;
                }
            }
        }
    }

    // Distinct value diversity & smoothness
    int diff_sum = 0;
    int diff_cnt = 0;
    for (int y = 0; y < GRID; ++y) {
        for (int x = 0; x < GRID; ++x) {
            uint8_t v = b.grid[y * GRID + x];
            if (v == 0) continue;
            if (x + 1 < GRID && b.grid[y * GRID + x + 1] != 0) {
                diff_sum += std::abs(static_cast<int>(v) - static_cast<int>(b.grid[y * GRID + x + 1]));
                ++diff_cnt;
            }
            if (y + 1 < GRID && b.grid[(y + 1) * GRID + x] != 0) {
                diff_sum += std::abs(static_cast<int>(v) - static_cast<int>(b.grid[(y + 1) * GRID + x]));
                ++diff_cnt;
            }
        }
    }

    int ready_triples_potential = 0; // values with >=3 on board (even if separated)
    for (int v = 1; v <= 6; ++v) {
        if (val_count[v] >= 3) ++ready_triples_potential;
    }

    // Pack normalized features
    f[0] = static_cast<float>(empty);
    f[1] = static_cast<float>(empty * empty) / 25.0f;       // huge bonus for open board, cliff near full
    f[2] = static_cast<float>(isolated_empty);
    f[3] = static_cast<float>(adj_empty_pairs);
    f[4] = static_cast<float>(same_adj_pairs);
    f[5] = static_cast<float>(high_same_adj) / 4.0f;
    f[6] = static_cast<float>(near_match_open);
    f[7] = static_cast<float>(total_value) / 20.0f;
    f[8] = static_cast<float>(six_count);
    f[9] = static_cast<float>(five_count);
    f[10] = static_cast<float>(blocked_neighbors) / 10.0f;
    f[11] = static_cast<float>(trapped_single);
    f[12] = static_cast<float>(corner_bonus) / 20.0f;
    f[13] = (diff_cnt > 0) ? (static_cast<float>(diff_sum) / diff_cnt) : 0.0f;
    f[14] = static_cast<float>(ready_triples_potential);
    f[15] = (adj_empty_pairs == 0) ? 1.0f : 0.0f;          // no double-piece space flag
}

struct StrongHeuristic {
    std::array<float, Features::N> w{};
    float delta_score_w = 0.05f;
    float game_over_penalty = -1000.0f;

    static StrongHeuristic default_weights() {
        StrongHeuristic h;
        h.w = {
            /* 0 empty           */  3.6888f,
            /* 1 empty^2/25      */ -0.1290f,
            /* 2 isolated_empty  */ -0.6462f,
            /* 3 adj_empty_pairs */ -0.3279f,
            /* 4 same_adj_pairs  */  1.6780f,
            /* 5 high_same_adj/4 */  0.3304f,
            /* 6 near_match_open */  3.4115f,
            /* 7 total_value/20  */  1.4185f,
            /* 8 six_count       */ -0.4959f,
            /* 9 five_count      */ -0.5490f,
            /*10 blocked_n/10    */ -2.0986f,
            /*11 trapped_single  */ -1.3809f,
            /*12 corner_bonus/20 */  1.4310f,
            /*13 avg_adj_diff    */  0.2406f,
            /*14 ready_triples   */  1.7694f,
            /*15 no_adj_empty    */  3.6714f,
        };
        h.delta_score_w = 0.1135f;
        h.game_over_penalty = -1000.0f;
        return h;
    }

    float eval(const Board& b) const {
        if (b.is_game_over()) return game_over_penalty;
        Features ft;
        extract_features(b, ft);
        float s = 0.0f;
        for (int i = 0; i < Features::N; ++i) s += w[i] * ft.f[i];
        return s;
    }
};

// 1-ply greedy move selection (for any evaluator)
template <typename EvalFn>
inline int pick_move_greedy(const Board& b, const Piece& pc, const Move* moves, int n_moves,
                            float sec_per_move, EvalFn&& eval_fn, float delta_w = 0.0f) {
    int best = 0;
    float best_v = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < n_moves; ++i) {
        Board nb = b;
        int ds = nb.apply_move(pc, moves[i], sec_per_move);
        float v = eval_fn(nb) + delta_w * static_cast<float>(ds);
        if (v > best_v) {
            best_v = v;
            best = i;
        }
    }
    return best;
}

// Expectimax over exact next-piece distribution!
// Evaluates top_k moves from 1-ply heuristic, then for each candidate computes exact expected value
// assuming optimal response on the next piece.
inline int pick_move_expectimax(const Board& b, const Piece& pc, const Preset& preset,
                                const StrongHeuristic& h, float sec_per_move,
                                int top_k = 16, bool exact_buggy = true) {
    Move moves[80];
    int n_moves = b.generate_moves(pc, moves);
    if (n_moves <= 1) return 0;

    struct Cand { int idx; float score1; Board nb; int ds; };
    Cand cands[80];
    for (int i = 0; i < n_moves; ++i) {
        cands[i].idx = i;
        cands[i].nb = b;
        cands[i].ds = cands[i].nb.apply_move(pc, moves[i], sec_per_move);
        cands[i].score1 = h.eval(cands[i].nb) + h.delta_score_w * static_cast<float>(cands[i].ds);
    }

    int k = std::min(top_k, n_moves);
    std::partial_sort(cands, cands + k, cands + n_moves,
                      [](const Cand& a, const Cand& c) { return a.score1 > c.score1; });

    if (k == 1) return cands[0].idx;

    int best_idx = cands[0].idx;
    float best_ev = -std::numeric_limits<float>::infinity();
    std::vector<PieceOutcome> outcomes;
    Move next_moves[80];

    for (int i = 0; i < k; ++i) {
        const Board& nb = cands[i].nb;
        if (nb.is_game_over()) {
            float ev = h.game_over_penalty + h.delta_score_w * static_cast<float>(cands[i].ds);
            if (ev > best_ev) { best_ev = ev; best_idx = cands[i].idx; }
            continue;
        }
        nb.get_piece_outcomes(preset, outcomes, exact_buggy);
        float ev = h.delta_score_w * static_cast<float>(cands[i].ds);
        for (const auto& oc : outcomes) {
            int nn = nb.generate_moves(oc.piece, next_moves);
            if (nn == 0) {
                ev += oc.prob * h.game_over_penalty;
                continue;
            }
            float best_next = -std::numeric_limits<float>::infinity();
            for (int j = 0; j < nn; ++j) {
                Board nb2 = nb;
                int ds2 = nb2.apply_move(oc.piece, next_moves[j], sec_per_move);
                float v2 = h.eval(nb2) + h.delta_score_w * static_cast<float>(ds2);
                if (v2 > best_next) best_next = v2;
            }
            ev += oc.prob * best_next;
        }
        if (ev > best_ev) {
            best_ev = ev;
            best_idx = cands[i].idx;
        }
    }
    return best_idx;
}

} // namespace dm
