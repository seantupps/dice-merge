#include "game.hpp"
#include "solver.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

using namespace dm;

struct Stats {
    double avg_moves = 0, stdev_moves = 0;
    double avg_score = 0, stdev_score = 0;
    int min_moves = 0, max_moves = 0;
    int min_score = 0, max_score = 0;
    double elapsed_sec = 0;
    double total_moves = 0;
};

template <typename Picker>
Stats run_games(const Preset& preset, int n_games, uint64_t seed, float sec_per_move,
                Picker&& picker, int threads = 0) {
    if (threads <= 0) threads = std::max(1u, std::thread::hardware_concurrency());
    std::vector<int> moves(n_games), scores(n_games);
    std::atomic<int> next_game{0};
    auto t0 = std::chrono::steady_clock::now();

    std::vector<std::thread> workers;
    for (int t = 0; t < threads; ++t) {
        workers.emplace_back([&]() {
            Move mv_buf[80];
            while (true) {
                int gi = next_game.fetch_add(1);
                if (gi >= n_games) break;
                Rng rng(seed ^ (static_cast<uint64_t>(gi + 1) * 0x9E3779B97F4A7C15ULL));
                Board b;
                while (!b.is_game_over()) {
                    Piece pc = b.sample_piece(preset, rng);
                    int nm = b.generate_moves(pc, mv_buf);
                    if (nm == 0) break;
                    int choice = picker(b, pc, mv_buf, nm);
                    b.apply_move(pc, mv_buf[choice], sec_per_move);
                }
                moves[gi] = b.moves;
                scores[gi] = b.score;
            }
        });
    }
    for (auto& w : workers) w.join();
    auto t1 = std::chrono::steady_clock::now();

    Stats s;
    s.elapsed_sec = std::chrono::duration<double>(t1 - t0).count();
    s.min_moves = *std::min_element(moves.begin(), moves.end());
    s.max_moves = *std::max_element(moves.begin(), moves.end());
    s.min_score = *std::min_element(scores.begin(), scores.end());
    s.max_score = *std::max_element(scores.begin(), scores.end());
    double sum_m = 0, sum_s = 0;
    for (int i = 0; i < n_games; ++i) { sum_m += moves[i]; sum_s += scores[i]; }
    s.total_moves = sum_m;
    s.avg_moves = sum_m / n_games;
    s.avg_score = sum_s / n_games;
    double vm = 0, vs = 0;
    for (int i = 0; i < n_games; ++i) {
        vm += (moves[i] - s.avg_moves) * (moves[i] - s.avg_moves);
        vs += (scores[i] - s.avg_score) * (scores[i] - s.avg_score);
    }
    s.stdev_moves = std::sqrt(vm / n_games);
    s.stdev_score = std::sqrt(vs / n_games);
    return s;
}

void print_stats(const std::string& label, const Stats& s) {
    std::cout << std::left << std::setw(26) << label
              << " moves=" << std::fixed << std::setprecision(1) << std::setw(7) << s.avg_moves
              << " (sd " << std::setw(6) << s.stdev_moves << ", max " << std::setw(5) << s.max_moves << ")"
              << " score=" << std::setprecision(0) << std::setw(8) << s.avg_score
              << " (sd " << std::setw(7) << s.stdev_score << ", max " << std::setw(6) << s.max_score << ")"
              << "  [" << std::setprecision(2) << s.elapsed_sec << "s, "
              << std::setprecision(0) << (s.total_moves / std::max(1e-6, s.elapsed_sec)) << " mv/s]\n";
}

void cmd_baseline(int games, float sec_per_move) {
    StapleHeuristic sh;
    std::cout << "=== Staple Games BOTHeuristic Baseline (" << games << " games/preset, "
              << sec_per_move << "s/move) ===\n";
    for (const char* pid : {"pd01", "pd02", "pd03", "pd04", "pd05"}) {
        Preset p = make_preset(pid);
        Stats s = run_games(p, games, 42, sec_per_move,
            [&](const Board& b, const Piece& pc, const Move* mv, int nm) {
                return pick_move_greedy(b, pc, mv, nm, sec_per_move,
                    [&](const Board& nb) { return sh.eval(nb); });
            });
        print_stats(p.name, s);
    }
}

StrongHeuristic cmd_train(const std::string& preset_id, int gens, int pop, int games_per_eval,
                          float sec_per_move, bool optimize_score) {
    Preset p = make_preset(preset_id);
    std::cout << "=== Training StrongHeuristic on " << p.name
              << " (gens=" << gens << ", pop=" << pop << ", games=" << games_per_eval
              << ", obj=" << (optimize_score ? "score" : "moves") << ") ===\n";

    StrongHeuristic best = StrongHeuristic::default_weights();
    Rng rng(0xC0FFEE123456789BULL);

    auto eval_h = [&](const StrongHeuristic& h, uint64_t seed) -> Stats {
        return run_games(p, games_per_eval, seed, sec_per_move,
            [&](const Board& b, const Piece& pc, const Move* mv, int nm) {
                return pick_move_greedy(b, pc, mv, nm, sec_per_move,
                    [&](const Board& nb) { return h.eval(nb); }, h.delta_score_w);
            });
    };

    float best_fit = -1e9f;
    Stats bs = eval_h(best, 100);
    best_fit = optimize_score ? static_cast<float>(bs.avg_score) : static_cast<float>(bs.avg_moves);
    print_stats("Gen 0 (default)", bs);

    for (int g = 1; g <= gens; ++g) {
        float sigma = 0.6f * std::pow(0.92f, static_cast<float>(g));
        uint64_t seed = 1000ULL + static_cast<uint64_t>(g) * 777ULL;

        std::vector<StrongHeuristic> cands(pop);
        std::vector<float> fits(pop);
        std::vector<Stats> stats(pop);
        cands[0] = best;

        std::normal_distribution<float> norm(0.0f, sigma);
        std::mt19937 mt(static_cast<uint32_t>(rng.next_u64()));

        for (int i = 1; i < pop; ++i) {
            cands[i] = best;
            for (int j = 0; j < Features::N; ++j) {
                cands[i].w[j] += norm(mt);
            }
            cands[i].delta_score_w = std::max(0.0f, cands[i].delta_score_w + norm(mt) * 0.03f);
        }

        int best_i = 0;
        float gen_best = -1e9f;
        for (int i = 0; i < pop; ++i) {
            stats[i] = eval_h(cands[i], seed);
            fits[i] = optimize_score ? static_cast<float>(stats[i].avg_score)
                                     : static_cast<float>(stats[i].avg_moves);
            if (fits[i] > gen_best) {
                gen_best = fits[i];
                best_i = i;
            }
        }
        best = cands[best_i];
        best_fit = gen_best;
        if (g % 5 == 0 || g == 1 || g == gens) {
            print_stats("Gen " + std::to_string(g) + " (s=" + std::to_string(sigma).substr(0,4) + ")", stats[best_i]);
        }
    }

    std::cout << "\nTrained weights:\n";
    for (int j = 0; j < Features::N; ++j) {
        std::cout << "  w[" << std::setw(2) << j << "] = " << std::fixed << std::setprecision(4) << best.w[j] << "\n";
    }
    std::cout << "  delta_score_w = " << best.delta_score_w << "\n";
    return best;
}

void cmd_eval(const std::string& preset_id, int games, float sec_per_move, const StrongHeuristic& h, int top_k) {
    Preset p = make_preset(preset_id);
    std::cout << "=== Evaluating on " << p.name << " (" << games << " games) ===\n";

    StapleHeuristic sh;
    Stats s_base = run_games(p, games, 2026, sec_per_move,
        [&](const Board& b, const Piece& pc, const Move* mv, int nm) {
            return pick_move_greedy(b, pc, mv, nm, sec_per_move,
                [&](const Board& nb) { return sh.eval(nb); });
        });
    print_stats("Staple BOTHeuristic (1p)", s_base);

    Stats s_1p = run_games(p, games, 2026, sec_per_move,
        [&](const Board& b, const Piece& pc, const Move* mv, int nm) {
            return pick_move_greedy(b, pc, mv, nm, sec_per_move,
                [&](const Board& nb) { return h.eval(nb); }, h.delta_score_w);
        });
    print_stats("StrongHeuristic (1p)", s_1p);

    if (top_k > 0) {
        Stats s_ex = run_games(p, std::min(games, 200), 2026, sec_per_move,
            [&](const Board& b, const Piece& pc, const Move* mv, int nm) {
                return pick_move_expectimax(b, pc, p, h, sec_per_move, top_k);
            });
        print_stats("Expectimax top-" + std::to_string(top_k) + " (2p)", s_ex);
    }
}

int main(int argc, char** argv) {
    std::string cmd = (argc >= 2) ? argv[1] : "all";
    std::string preset = (argc >= 3) ? argv[2] : "pd03";
    float sec_per_move = 2.0f;

    if (cmd == "baseline") {
        cmd_baseline(1000, sec_per_move);
    } else if (cmd == "train") {
        int gens = (argc >= 4) ? std::stoi(argv[3]) : 30;
        int pop = (argc >= 5) ? std::stoi(argv[4]) : 24;
        int gpe = (argc >= 6) ? std::stoi(argv[5]) : 120;
        bool opt_score = (argc >= 7 && std::string(argv[6]) == "score");
        auto h = cmd_train(preset, gens, pop, gpe, sec_per_move, opt_score);
        std::cout << "\n";
        cmd_eval(preset, 500, sec_per_move, h, 16);
    } else if (cmd == "eval") {
        int games = (argc >= 4) ? std::stoi(argv[3]) : 500;
        int top_k = (argc >= 5) ? std::stoi(argv[4]) : 16;
        cmd_eval(preset, games, sec_per_move, StrongHeuristic::default_weights(), top_k);
    } else {
        cmd_baseline(500, sec_per_move);
        std::cout << "\n";
        auto h = cmd_train(preset, 25, 20, 100, sec_per_move, true);
        std::cout << "\n";
        cmd_eval(preset, 300, sec_per_move, h, 16);
    }
    return 0;
}
