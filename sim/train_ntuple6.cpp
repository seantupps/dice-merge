#include "game.hpp"
#include "ntuple6.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

using namespace dm6;

struct EvalStats {
    double avg_moves = 0, avg_score = 0, sd_score = 0;
    int max_moves = 0, max_score = 0;
    double elapsed = 0;
    double total_moves = 0;
};

EvalStats eval_greedy(const NTuple6Net& net, const Preset& preset, int n_games,
                      uint64_t seed, float sec_per_move) {
    int threads = std::max(1u, std::thread::hardware_concurrency());
    std::vector<int> moves(n_games), scores(n_games);
    std::atomic<int> next{0};
    auto t0 = std::chrono::steady_clock::now();

    std::vector<std::thread> workers;
    for (int t = 0; t < threads; ++t) {
        workers.emplace_back([&]() {
            Move mv[80];
            while (true) {
                int gi = next.fetch_add(1);
                if (gi >= n_games) break;
                Rng rng(seed ^ (static_cast<uint64_t>(gi + 1) * 0x9E3779B97F4A7C15ULL));
                Board b;
                while (!b.is_game_over()) {
                    Piece pc = b.sample_piece(preset, rng);
                    int nm = b.generate_moves(pc, mv);
                    if (nm == 0) break;
                    int choice = net.pick_greedy(b, pc, mv, nm, sec_per_move);
                    b.apply_move(pc, mv[choice], sec_per_move);
                }
                moves[gi] = b.moves;
                scores[gi] = b.score;
            }
        });
    }
    for (auto& w : workers) w.join();
    auto t1 = std::chrono::steady_clock::now();

    EvalStats s;
    s.elapsed = std::chrono::duration<double>(t1 - t0).count();
    s.max_moves = *std::max_element(moves.begin(), moves.end());
    s.max_score = *std::max_element(scores.begin(), scores.end());
    double sm = 0, ss = 0;
    for (int i = 0; i < n_games; ++i) { sm += moves[i]; ss += scores[i]; }
    s.total_moves = sm;
    s.avg_moves = sm / n_games;
    s.avg_score = ss / n_games;
    double v = 0;
    for (int i = 0; i < n_games; ++i) v += (scores[i] - s.avg_score) * (scores[i] - s.avg_score);
    s.sd_score = std::sqrt(v / n_games);
    return s;
}

EvalStats eval_search(const NTuple6Net& net, const Preset& preset, int n_games,
                      uint64_t seed, float sec_per_move,
                      float budget_ms, int max_depth, int root_k, int inner_k,
                      bool verbose = false) {
    int threads = std::max(1u, std::thread::hardware_concurrency());
    std::vector<int> moves(n_games), scores(n_games);
    std::atomic<int> next{0}, done{0};
    std::atomic<uint64_t> run_sum{0};
    auto t0 = std::chrono::steady_clock::now();

    std::vector<std::thread> workers;
    for (int t = 0; t < threads; ++t) {
        workers.emplace_back([&]() {
            TranspositionTable tt;
            Move mv[80];
            while (true) {
                int gi = next.fetch_add(1);
                if (gi >= n_games) break;
                tt.clear();
                Rng rng(seed ^ (static_cast<uint64_t>(gi + 1) * 0x9E3779B97F4A7C15ULL));
                Board b;
                while (!b.is_game_over()) {
                    Piece pc = b.sample_piece(preset, rng);
                    int nm = b.generate_moves(pc, mv);
                    if (nm == 0) break;
                    int choice = net.pick_expectimax_budget(b, pc, preset, sec_per_move,
                                                            budget_ms, tt, max_depth, root_k, inner_k);
                    b.apply_move(pc, mv[choice], sec_per_move);
                }
                moves[gi] = b.moves;
                scores[gi] = b.score;
                int d = done.fetch_add(1) + 1;
                uint64_t rs = run_sum.fetch_add(b.score) + b.score;
                if (verbose) {
                    std::cout << "  [" << d << "/" << n_games << "] g#" << gi
                              << " mv=" << b.moves << " sc=" << b.score
                              << " | running_avg=" << (rs / d) << std::endl;
                }
            }
        });
    }
    for (auto& w : workers) w.join();
    auto t1 = std::chrono::steady_clock::now();

    EvalStats s;
    s.elapsed = std::chrono::duration<double>(t1 - t0).count();
    s.max_moves = *std::max_element(moves.begin(), moves.end());
    s.max_score = *std::max_element(scores.begin(), scores.end());
    double sm = 0, ss = 0;
    for (int i = 0; i < n_games; ++i) { sm += moves[i]; ss += scores[i]; }
    s.total_moves = sm;
    s.avg_moves = sm / n_games;
    s.avg_score = ss / n_games;
    double v = 0;
    for (int i = 0; i < n_games; ++i) v += (scores[i] - s.avg_score) * (scores[i] - s.avg_score);
    s.sd_score = std::sqrt(v / n_games);
    return s;
}

void print_eval(const std::string& label, const EvalStats& s) {
    double ms_per_mv = (s.total_moves > 0) ? (s.elapsed * 1000.0 / s.total_moves) : 0.0;
    std::cout << std::left << std::setw(30) << label
              << " mv=" << std::fixed << std::setprecision(1) << std::setw(6) << s.avg_moves
              << " (max " << std::setw(4) << s.max_moves << ")"
              << " sc=" << std::setprecision(0) << std::setw(6) << s.avg_score
              << " (sd " << std::setw(5) << s.sd_score << ", max " << std::setw(6) << s.max_score << ")"
              << "  [" << std::setprecision(2) << s.elapsed << "s, "
              << std::setprecision(2) << ms_per_mv << " ms/mv]"
              << std::endl;
}

int main(int argc, char** argv) {
    std::string mode = (argc >= 2) ? argv[1] : "train";
    std::string preset_id = (argc >= 3) ? argv[2] : "pd03";
    std::string model_path = "d:/Projects/DiceMerge/sim/ntuple6_pd03.bin";
    float sec_per_move = 2.0f;
    Preset preset = dm::make_preset(preset_id);

    NTuple6Net net;

    if (mode == "play") {
        // Persistent low-latency stdin/stdout solver server:
        // Usage: dice_ntuple6.exe play [preset] [budget_ms] [max_depth] [root_k] [inner_k]
        // Input:  g0..g24 has_two val_a val_b score max_piece elapsed_sec
        // Output: has_two xA yA xB yB ms  (or GAMEOVER)
        float budget_ms = (argc >= 4) ? std::stof(argv[3]) : 50.0f;
        int max_depth   = (argc >= 5) ? std::stoi(argv[4]) : 3;
        int root_k      = (argc >= 6) ? std::stoi(argv[5]) : 16;
        int inner_k     = (argc >= 7) ? std::stoi(argv[6]) : 8;
        std::string pth = (argc >= 8) ? argv[7] : model_path;
        if (!net.load(pth)) {
            std::cerr << "Failed to load " << pth << std::endl;
            return 1;
        }
        TranspositionTable tt;
        Move mv[80];
        std::cout << "READY" << std::endl;
        std::string tok;
        while (std::cin >> tok) {
            if (tok == "QUIT" || tok == "quit") break;
            if (tok == "CLEAR") { tt.clear(); std::cout << "OK" << std::endl; continue; }
            Board b;
            b.grid[0] = static_cast<uint8_t>(std::stoi(tok));
            for (int i = 1; i < 25; ++i) {
                int v = 0; std::cin >> v;
                b.grid[i] = static_cast<uint8_t>(std::clamp(v, 0, 6));
            }
            int has_two = 0, va = 1, vb = 0, score = 0, max_p = 0, dir_mask = 15;
            float elapsed = 0.0f;
            std::cin >> has_two >> va >> vb >> score >> max_p >> elapsed >> dir_mask;
            b.score = score;
            b.max_piece = max_p;
            for (int i = 0; i < 25; ++i) if (b.grid[i] > b.max_piece) b.max_piece = b.grid[i];
            b.elapsed_time = elapsed;
            Piece pc{has_two != 0, static_cast<uint8_t>(va), static_cast<uint8_t>(vb)};
            int nm = b.generate_moves(pc, mv);
            if (nm == 0) {
                std::cout << "GAMEOVER" << std::endl;
                continue;
            }
            auto t0 = std::chrono::steady_clock::now();
            int idx = net.pick_expectimax_budget(b, pc, preset, sec_per_move,
                                                 budget_ms, tt, max_depth, root_k, inner_k, true, dir_mask);
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            const Move& m = mv[idx];
            int xA = m.idx_a % 5, yA = m.idx_a / 5;
            int xB = m.has_two ? (m.idx_b % 5) : -1;
            int yB = m.has_two ? (m.idx_b / 5) : -1;
            std::cout << (m.has_two ? 1 : 0) << " " << xA << " " << yA << " " << xB << " " << yB
                      << " " << std::fixed << std::setprecision(1) << ms << std::endl;
        }
        return 0;
    }

    if (mode == "eval") {
        int games = (argc >= 4) ? std::stoi(argv[3]) : 40;
        float budget_ms = (argc >= 5) ? std::stof(argv[4]) : 50.0f;
        int max_depth = (argc >= 6) ? std::stoi(argv[5]) : 3;
        int root_k = (argc >= 7) ? std::stoi(argv[6]) : 16;
        int inner_k = (argc >= 8) ? std::stoi(argv[7]) : 4;
        if (!net.load(model_path)) { std::cerr << "Load failed\n"; return 1; }
        print_eval("Greedy (1p, 300g)", eval_greedy(net, preset, 300, 2026, sec_per_move));
        print_eval("TT-Ex d" + std::to_string(max_depth) + " " + std::to_string((int)budget_ms) + "ms",
                   eval_search(net, preset, games, 2026, sec_per_move, budget_ms, max_depth, root_k, inner_k, true));
        return 0;
    }

    int max_seconds = (argc >= 4) ? std::stoi(argv[3]) : 480; // hard 8-minute wall-clock cap!
    float alpha_start = (argc >= 5) ? std::stof(argv[4]) : 0.30f;
    float alpha_end   = (argc >= 6) ? std::stof(argv[5]) : 0.05f;
    float lambda      = (argc >= 7) ? std::stof(argv[6]) : 0.50f;
    float opt_init    = (argc >= 8) ? std::stof(argv[7]) : 1000.0f;
    int chunk_games   = 50000;
    int threads = std::max(1u, std::thread::hardware_concurrency());

    net.init_optimistic(opt_init);

    std::cout << "=== 6-Cell N-Tuple Backward TD(lambda=" << lambda << ")+OI+TC on "
              << preset.name << " (" << threads << " threads, max=" << max_seconds
              << "s, opt_init=" << opt_init << ", alpha=" << alpha_start << "->" << alpha_end << ") ==="
              << std::endl;

    auto t0 = std::chrono::steady_clock::now();
    int total_done = 0;
    double best_eval = -1.0;

    while (true) {
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (elapsed >= max_seconds) break;

        float frac = static_cast<float>(std::min(1.0, elapsed / std::max(1, max_seconds)));
        float alpha = alpha_start + (alpha_end - alpha_start) * frac;

        std::atomic<int> next_ep{0};
        std::atomic<uint64_t> sum_score{0}, sum_moves{0};

        std::vector<std::thread> workers;
        for (int t = 0; t < threads; ++t) {
            workers.emplace_back([&, t]() {
                Rng rng(0xD1CE6E5EEDULL ^ (static_cast<uint64_t>(t + 1) * 0xBF58476D1CE4E5B9ULL) ^ (static_cast<uint64_t>(total_done) * 1315423911ULL));
                Move mv[80];
                std::vector<Board> afters;
                std::vector<int> rewards;
                afters.reserve(1024);
                rewards.reserve(1024);
                uint64_t ls = 0, lm = 0;

                while (true) {
                    int li = next_ep.fetch_add(1, std::memory_order_relaxed);
                    if (li >= chunk_games) break;

                    Board b;
                    afters.clear();
                    rewards.clear();

                    while (!b.is_game_over()) {
                        Piece pc = b.sample_piece(preset, rng);
                        int nm = b.generate_moves(pc, mv);
                        if (nm == 0) break;
                        int ds = 0;
                        int choice = net.pick_greedy(b, pc, mv, nm, sec_per_move, &ds);
                        b.apply_move(pc, mv[choice], sec_per_move);
                        afters.push_back(b);
                        rewards.push_back(ds);
                    }

                    // Backward TD(lambda) update from terminal state backward!
                    int T = static_cast<int>(afters.size());
                    if (T > 0) {
                        float G = 0.0f; // terminal afterstate value = 0
                        net.update(afters[T - 1], 0.0f, alpha);
                        for (int i = T - 2; i >= 0; --i) {
                            float next_v = net.eval(afters[i + 1]);
                            G = static_cast<float>(rewards[i + 1]) + lambda * G + (1.0f - lambda) * next_v;
                            net.update(afters[i], G, alpha);
                        }
                    }

                    ls += b.score;
                    lm += b.moves;
                }
                sum_score.fetch_add(ls, std::memory_order_relaxed);
                sum_moves.fetch_add(lm, std::memory_order_relaxed);
            });
        }
        for (auto& w : workers) w.join();

        total_done += chunk_games;
        double now = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        double avg_s = static_cast<double>(sum_score.load()) / chunk_games;
        double avg_m = static_cast<double>(sum_moves.load()) / chunk_games;

        std::cout << "[ep " << std::setw(7) << total_done << " | " << std::fixed << std::setprecision(1) << now << "s] "
                  << "a=" << std::setprecision(2) << alpha
                  << " tr: mv=" << std::setprecision(1) << std::setw(5) << avg_m << " sc=" << std::setprecision(0) << std::setw(5) << avg_s
                  << " | " << std::flush;
        EvalStats ev = eval_greedy(net, preset, 300, 7777, sec_per_move);
        print_eval("eval(1p)", ev);
        if (ev.avg_score > best_eval) {
            best_eval = ev.avg_score;
            net.save(model_path);
        }
    }

    net.load(model_path);
    std::cout << "\n=== Final Evaluation (best checkpoint: " << model_path << ", total_games=" << total_done << ") ===" << std::endl;
    print_eval("Greedy (1p, 500g)", eval_greedy(net, preset, 500, 2026, sec_per_move));
    print_eval("TT-Ex 2-ply FULL (100g)", eval_search(net, preset, 100, 2026, sec_per_move, 100.0f, 2, 80, 80));
    print_eval("TT-Ex 3-ply 12x5 (25g)", eval_search(net, preset, 25, 2026, sec_per_move, 100.0f, 3, 12, 5));
    return 0;
}
