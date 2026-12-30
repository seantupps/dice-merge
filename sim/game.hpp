#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace dm {

constexpr int GRID = 5;
constexpr int CELLS = GRID * GRID; // 25

struct Keyframe {
    float time;
    float value;
    float inSlope;
    float outSlope;
};

struct AnimCurve {
    std::vector<Keyframe> keys;

    float evaluate(float t) const {
        if (keys.empty()) return 0.0f;
        if (keys.size() == 1 || t <= keys.front().time) return keys.front().value;
        if (t >= keys.back().time) return keys.back().value;
        for (size_t i = 0; i + 1 < keys.size(); ++i) {
            const auto& k0 = keys[i];
            const auto& k1 = keys[i + 1];
            if (t >= k0.time && t <= k1.time) {
                float dt = k1.time - k0.time;
                if (dt <= 0.0f) return k0.value;
                float u = (t - k0.time) / dt;
                float u2 = u * u;
                float u3 = u2 * u;
                float m0 = k0.outSlope * dt;
                float m1 = k1.inSlope * dt;
                return (2.0f * u3 - 3.0f * u2 + 1.0f) * k0.value +
                       (u3 - 2.0f * u2 + u) * m0 +
                       (-2.0f * u3 + 3.0f * u2) * k1.value +
                       (u3 - u2) * m1;
            }
        }
        return keys.back().value;
    }
};

struct Preset {
    std::string name;
    int min_dice;
    int max_dice;
    int max_offset;
    float score_time_ratio;
    float min_double_prob;
    float max_double_prob;
    AnimCurve score_curve;
    AnimCurve time_curve;
    float decay;

    int get_max_die(int current_max_created) const {
        int v = current_max_created + max_offset;
        return std::clamp(v, min_dice, max_dice);
    }

    float get_value_weight(int value) const {
        return (decay > 0.9999f) ? 1.0f : std::pow(decay, static_cast<float>(value));
    }

    float get_double_prob(int score, int elapsed_sec) const {
        float ps = score_curve.evaluate(static_cast<float>(score));
        float pt = time_curve.evaluate(static_cast<float>(elapsed_sec));
        float t = std::clamp(score_time_ratio, 0.0f, 1.0f);
        float p = ps + (pt - ps) * t;
        return std::clamp(p, min_double_prob, max_double_prob);
    }
};

inline Preset make_preset(const std::string& id) {
    if (id == "pd01") {
        return {
            "pd01 - Easy", 2, 6, 0, 0.0f, 0.4f, 0.95f,
            {{
                {0.0f, 0.4f, 0.0f, 0.0f},
                {370.9836f, 0.4458f, 0.0003f, 0.0003f},
                {440.1877f, 0.6178f, 0.0f, 0.0f},
                {499.1324f, 0.4737f, 0.0005f, 0.0005f},
                {1000.0f, 0.8f, 0.0005f, 0.0005f},
            }},
            {{}},
            1.0f
        };
    }
    if (id == "pd02") {
        return {
            "pd02 - Hard", 2, 5, -1, 0.0f, 0.4f, 0.95f,
            {{
                {0.0f, 0.4014f, 0.0003f, 0.0003f},
                {403.2416f, 0.5435f, 0.0004f, 0.0004f},
                {447.7779f, 0.8395f, 0.0f, 0.0f},
                {476.362f, 0.5662f, 0.0004f, 0.0004f},
                {939.5966f, 0.8119f, 0.0005f, 0.0005f},
                {996.0735f, 0.9425f, 0.0005f, 0.0005f},
                {1001.7068f, 0.8336f, 0.0005f, 0.0005f},
                {1500.0f, 0.95f, 0.0f, 0.0f},
            }},
            {{}},
            1.0f
        };
    }
    if (id == "pd03") {
        return {
            "pd03 - Harder Mode (Challenge)", 3, 5, -1, 0.5f, 0.5f, 0.95f,
            {{
                {0.0f, 0.4014f, 0.0003f, 0.0003f},
                {403.2416f, 0.5435f, 0.0004f, 0.0004f},
                {447.7779f, 0.8395f, 0.0f, 0.0f},
                {476.362f, 0.5662f, 0.0004f, 0.0004f},
                {939.5966f, 0.8119f, 0.0005f, 0.0005f},
                {996.0735f, 0.9425f, 0.0005f, 0.0005f},
                {1001.7068f, 0.8336f, 0.0005f, 0.0005f},
                {1500.0f, 0.95f, 0.0f, 0.0f},
            }},
            {{
                {-0.1447f, 0.4f, 0.0057f, 0.0057f},
                {57.1486f, 0.5645f, 0.0001f, 0.0001f},
                {59.0955f, 2.0602f, 0.0017f, 0.0017f},
                {69.6273f, 0.6437f, 0.0001f, 0.0001f},
                {132.1457f, 1.0711f, 0.0145f, 0.0145f},
                {173.2516f, 2.1218f, 0.033f, 0.033f},
            }},
            0.9f
        };
    }
    if (id == "pd04") {
        return {
            "pd04 - Lowball Timed", 3, 5, -1, 1.0f, 0.5f, 1.0f,
            {{{0.0f, 0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f, 0.0f}}},
            {{{-0.1447f, 0.5f, 0.0057f, 0.0083f}, {120.0f, 0.95f, 0.0f, 0.033f}}},
            0.7f
        };
    }
    // pd05
    return {
        "pd05 - Constant Hell", 4, 5, -1, 1.0f, 0.5f, 1.0f,
        {{{0.0f, 0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f, 0.0f}}},
        {{{0.0f, 0.95f, 0.0004f, 0.0004f}, {120.0f, 1.0f, 0.0004f, 0.0004f}}},
        0.75f
    };
}

struct Piece {
    bool has_two = false;
    uint8_t a = 1;
    uint8_t b = 0;
};

struct Move {
    uint8_t idx_a = 0; // y*5 + x
    uint8_t idx_b = 0; // unused if !has_two
    bool has_two = false;
};

struct PieceOutcome {
    Piece piece;
    float prob;
};

// Fast SplitMix/Xoshiro PRNG for high throughput simulation
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed = 0x123456789ABCDEF0ULL) : s(seed) {}
    uint64_t next_u64() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    float next_float(float lo = 0.0f, float hi = 1.0f) {
        constexpr double INV = 1.0 / 9007199254740992.0; // 2^53
        double u = static_cast<double>(next_u64() >> 11) * INV;
        return lo + static_cast<float>(u) * (hi - lo);
    }
};

// Exact distribution for GetDieValue(max_created, avoided), reproducing the binary's quirk when exact_buggy=true
inline int get_die_probabilities(const Preset& preset, int max_created, int avoided,
                                 std::array<float, 7>& out_prob, bool exact_buggy = true) {
    out_prob.fill(0.0f);
    int max_val = preset.get_max_die(max_created);
    float total = 0.0f;
    for (int i = 1; i <= max_val; ++i) {
        if (i == avoided) continue;
        total += preset.get_value_weight(i);
    }
    if (total <= 0.0f) {
        out_prob[std::clamp(max_val, 1, 6)] = 1.0f;
        return max_val;
    }

    if (!exact_buggy || avoided <= 0) {
        for (int i = 1; i <= max_val; ++i) {
            if (i == avoided) continue;
            out_prob[i] = preset.get_value_weight(i) / total;
        }
        return max_val;
    }

    // Replicate exact second loop from libil2cpp.so @ 0x10B0160:
    // float cum = 0; for (int i = 0; i < max_val; ++i) { if (i == avoided) continue; if (r < cum) return i; cum += weight(i+1); } return max_val;
    float prev = 0.0f;
    float cum = 0.0f;
    for (int i = 0; i < max_val; ++i) {
        if (i == avoided) continue;
        float lo = std::clamp(prev, 0.0f, total);
        float hi = std::clamp(cum, 0.0f, total);
        if (hi > lo && i >= 1 && i <= 6) {
            out_prob[i] += (hi - lo) / total;
        }
        prev = std::max(prev, cum);
        cum += preset.get_value_weight(i + 1);
    }
    if (total > prev) {
        out_prob[std::clamp(max_val, 1, 6)] += (total - prev) / total;
    }
    return max_val;
}

inline int sample_die(const Preset& preset, int max_created, int avoided, Rng& rng, bool exact_buggy = true) {
    std::array<float, 7> p;
    int max_val = get_die_probabilities(preset, max_created, avoided, p, exact_buggy);
    float r = rng.next_float();
    float cum = 0.0f;
    for (int i = 1; i <= max_val; ++i) {
        cum += p[i];
        if (r < cum && p[i] > 0.0f) return i;
    }
    for (int i = max_val; i >= 1; --i) {
        if (p[i] > 0.0f) return i;
    }
    return 1;
}

struct Board {
    std::array<uint8_t, CELLS> grid{};
    int score = 0;
    int max_piece = 0;
    int moves = 0;
    float elapsed_time = 0.0f;

    inline uint8_t at(int x, int y) const { return grid[y * GRID + x]; }
    inline uint8_t& at(int x, int y) { return grid[y * GRID + x]; }

    int empty_count() const {
        int c = 0;
        for (uint8_t v : grid) if (v == 0) ++c;
        return c;
    }

    bool has_two_adjacent_empty() const {
        for (int y = 0; y < GRID; ++y) {
            for (int x = 0; x < GRID; ++x) {
                if (grid[y * GRID + x] != 0) continue;
                if (x + 1 < GRID && grid[y * GRID + x + 1] == 0) return true;
                if (y + 1 < GRID && grid[(y + 1) * GRID + x] == 0) return true;
            }
        }
        return false;
    }

    bool is_game_over() const {
        return empty_count() == 0;
    }

    Piece sample_piece(const Preset& preset, Rng& rng, bool exact_buggy = true) const {
        int sec = static_cast<int>(std::nearbyint(elapsed_time));
        float p_double = preset.get_double_prob(score, sec);
        bool want_double = (rng.next_float() < p_double) && has_two_adjacent_empty();
        Piece pc;
        pc.has_two = want_double;
        pc.a = static_cast<uint8_t>(sample_die(preset, max_piece, -1, rng, exact_buggy));
        if (want_double) {
            pc.b = static_cast<uint8_t>(sample_die(preset, max_piece, pc.a, rng, exact_buggy));
        } else {
            pc.b = 0;
        }
        return pc;
    }

    // Enumerate exact next-piece distribution for Expectimax.
    // Note: unordered double pairs (a,b) and (b,a) are merged by symmetry since rotation is free!
    void get_piece_outcomes(const Preset& preset, std::vector<PieceOutcome>& out, bool exact_buggy = true) const {
        out.clear();
        int sec = static_cast<int>(std::nearbyint(elapsed_time));
        bool can_double = has_two_adjacent_empty();
        float p_double = can_double ? preset.get_double_prob(score, sec) : 0.0f;
        float p_single = 1.0f - p_double;

        std::array<float, 7> pa;
        int max_val = get_die_probabilities(preset, max_piece, -1, pa, exact_buggy);

        if (p_single > 1e-6f) {
            for (int a = 1; a <= max_val; ++a) {
                if (pa[a] > 0.0f) {
                    out.push_back({{false, static_cast<uint8_t>(a), 0}, p_single * pa[a]});
                }
            }
        }
        if (p_double > 1e-6f) {
            float pair_p[7][7]{};
            for (int a = 1; a <= max_val; ++a) {
                if (pa[a] <= 0.0f) continue;
                std::array<float, 7> pb;
                get_die_probabilities(preset, max_piece, a, pb, exact_buggy);
                for (int b = 1; b <= max_val; ++b) {
                    if (pb[b] <= 0.0f) continue;
                    int lo = std::min(a, b);
                    int hi = std::max(a, b);
                    pair_p[lo][hi] += p_double * pa[a] * pb[b];
                }
            }
            for (int lo = 1; lo <= max_val; ++lo) {
                for (int hi = lo; hi <= max_val; ++hi) {
                    if (pair_p[lo][hi] > 1e-6f) {
                        out.push_back({{true, static_cast<uint8_t>(lo), static_cast<uint8_t>(hi)}, pair_p[lo][hi]});
                    }
                }
            }
        }
    }

    int generate_moves(const Piece& pc, Move* out) const {
        int n = 0;
        if (!pc.has_two) {
            for (int i = 0; i < CELLS; ++i) {
                if (grid[i] == 0) out[n++] = {static_cast<uint8_t>(i), 0, false};
            }
            return n;
        }
        bool same = (pc.a == pc.b);
        for (int y = 0; y < GRID; ++y) {
            for (int x = 0; x < GRID; ++x) {
                int i = y * GRID + x;
                if (grid[i] != 0) continue;
                if (x + 1 < GRID && grid[i + 1] == 0) {
                    out[n++] = {static_cast<uint8_t>(i), static_cast<uint8_t>(i + 1), true};
                    if (!same) out[n++] = {static_cast<uint8_t>(i + 1), static_cast<uint8_t>(i), true};
                }
                if (y + 1 < GRID && grid[i + GRID] == 0) {
                    out[n++] = {static_cast<uint8_t>(i), static_cast<uint8_t>(i + GRID), true};
                    if (!same) out[n++] = {static_cast<uint8_t>(i + GRID), static_cast<uint8_t>(i), true};
                }
            }
        }
        return n;
    }

    // Flood-fill connected component of same value starting at idx.
    int collect_component(int start_idx, uint8_t val, uint8_t* comp) const {
        uint8_t visited[CELLS]{};
        uint8_t queue[CELLS];
        int qh = 0, qt = 0, count = 0;
        visited[start_idx] = 1;
        queue[qt++] = static_cast<uint8_t>(start_idx);
        while (qh < qt) {
            int cur = queue[qh++];
            comp[count++] = static_cast<uint8_t>(cur);
            int cx = cur % GRID;
            int cy = cur / GRID;
            if (cx > 0 && !visited[cur - 1] && grid[cur - 1] == val) { visited[cur - 1] = 1; queue[qt++] = cur - 1; }
            if (cx + 1 < GRID && !visited[cur + 1] && grid[cur + 1] == val) { visited[cur + 1] = 1; queue[qt++] = cur + 1; }
            if (cy > 0 && !visited[cur - GRID] && grid[cur - GRID] == val) { visited[cur - GRID] = 1; queue[qt++] = cur - GRID; }
            if (cy + 1 < GRID && !visited[cur + GRID] && grid[cur + GRID] == val) { visited[cur + GRID] = 1; queue[qt++] = cur + GRID; }
        }
        return count;
    }

    // Resolves chains starting at idx. Returns true if at least one merge happened.
    bool resolve_at(int idx, int& delta_score, int& merges_done, int& cleared_sixes) {
        int combo = 0;
        uint8_t comp[CELLS];
        while (true) {
            uint8_t val = grid[idx];
            if (val == 0) break;
            int count = collect_component(idx, val, comp);
            if (count < 3) break;

            ++combo;
            ++merges_done;
            delta_score += count * static_cast<int>(val);
            if (combo >= 2) {
                delta_score += 25 * (1 << (combo - 2));
            }
            for (int i = 0; i < count; ++i) {
                if (comp[i] != idx) grid[comp[i]] = 0;
            }
            if (val == 6) {
                grid[idx] = 0;
                delta_score += 50;
                ++cleared_sixes;
                break;
            } else {
                uint8_t nv = val + 1;
                grid[idx] = nv;
                if (nv > max_piece) max_piece = nv;
            }
        }
        return combo > 0;
    }

    // Applies move and updates score/max_piece/moves/elapsed_time.
    // Returns delta_score.
    int apply_move(const Piece& pc, const Move& mv, float sec_per_move = 0.0f,
                   int* out_merges = nullptr, int* out_sixes = nullptr) {
        int delta = 0, merges = 0, sixes = 0;
        grid[mv.idx_a] = pc.a;
        if (pc.a > max_piece) max_piece = pc.a;
        if (pc.has_two) {
            grid[mv.idx_b] = pc.b;
            if (pc.b > max_piece) max_piece = pc.b;
        }
        bool mA = resolve_at(mv.idx_a, delta, merges, sixes);
        bool mB = false;
        if (pc.has_two && grid[mv.idx_b] != 0) {
            mB = resolve_at(mv.idx_b, delta, merges, sixes);
        }
        if (mA && mB) {
            delta += 25;
        }
        score += delta;
        ++moves;
        elapsed_time += sec_per_move;
        if (out_merges) *out_merges = merges;
        if (out_sixes) *out_sixes = sixes;
        return delta;
    }
};

} // namespace dm
