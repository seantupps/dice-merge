#include "game.hpp"
#include "ntuple.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

using namespace dm;

struct EvalStats {
    double avg_moves = 0, avg_score = 0, sd_score = 0;
    int max_moves = 0, max_score = 0;
    double elapsed = 0;
    double total_moves = 0;
};

// mode: -1 = greedy 1p, 0 = full 2p, >0 = top-k 2p, -3 = 3p expectimax (k1=8, k2=4)
EvalStats evaluate_net(const NTupleNet& net, const Preset& preset, int n_games,
                       uint64_t seed, float sec_per_move, int mode, int k1 = 8, int k2 = 4) {
    int threads = std::max(1u, std::thread::hardware_concurrency());
    std::vector<int> moves(n_games), scores(n_games);
    std::atomic<int> next{0};
    auto t0 = std::chrono::steady_clock::now();

    std::vector<std::thread> workers;
    for (int t = 0; t < threads; ++t) {
        workers.emplace_back([&]() {
            Move mv_buf[80];
            while (true) {
                int gi = next.fetch_add(1);
                if (gi >= n_games) break;
                Rng rng(seed ^ (static_cast<uint64_t>(gi + 1) * 0x9E3779B97F4A7C15ULL));
                Board b;
                while (!b.is_game_over()) {
                    Piece pc = b.sample_piece(preset, rng);
                    int nm = b.generate_moves(pc, mv_buf);
                    if (nm == 0) break;
                    int choice = 0;
                    if (mode == -1) choice = net.pick_greedy(b, pc, mv_buf, nm, sec_per_move);
                    else if (mode == -3) choice = net.pick_expectimax_d3(b, pc, preset, sec_per_move, k1, k2);
                    else choice = net.pick_expectimax(b, pc, preset, sec_per_move, mode);
                    b.apply_move(pc, mv_buf[choice], sec_per_move);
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

void print_eval(const std::string& label, const EvalStats& s) {
    std::cout << std::left << std::setw(28) << label
              << " moves=" << std::fixed << std::setprecision(1) << std::setw(7) << s.avg_moves
              << " (max " << std::setw(5) << s.max_moves << ")"
              << " score=" << std::setprecision(0) << std::setw(7) << s.avg_score
              << " (sd " << std::setw(6) << s.sd_score << ", max " << std::setw(6) << s.max_score << ")"
              << "  [" << std::setprecision(2) << s.elapsed << "s, "
              << std::setprecision(0) << (s.total_moves / std::max(1e-6, s.elapsed)) << " mv/s]"
              << std::endl;
}

int main(int argc, char** argv) {
    std::string mode = (argc >= 2) ? argv[1] : "train";
    std::string preset_id = (argc >= 3) ? argv[2] : "pd03";
    std::string model_path = "d:/Projects/DiceMerge/sim/ntuple_pd03_best.bin";
    std::string old_path = "d:/Projects/DiceMerge/sim/ntuple_pd03.bin";
    float sec_per_move = 2.0f;
    Preset preset = make_preset(preset_id);

    NTupleNet net;

    if (mode == "eval") {
        std::string pth = (argc >= 4) ? argv[3] : model_path;
        int games = (argc >= 5) ? std::stoi(argv[4]) : 100;
        int m = (argc >= 6) ? std::stoi(argv[5]) : 0; // -1=1p, 0=2p full, >0=2p k, -3=3p
        int k1 = (argc >= 7) ? std::stoi(argv[6]) : 8;
        int k2 = (argc >= 8) ? std::stoi(argv[7]) : 4;
        if (!net.load(pth)) {
            std::cerr << "Failed to load " << pth << "\n";
            return 1;
        }
        print_eval("eval(" + pth + " m=" + std::to_string(m) + ")",
                   evaluate_net(net, preset, games, 2026, sec_per_move, m, k1, k2));
        return 0;
    }

    int total_games = (argc >= 4) ? std::stoi(argv[3]) : 600000;
    float alpha_start = (argc >= 5) ? std::stof(argv[4]) : 0.30f;
    float alpha_end   = (argc >= 6) ? std::stof(argv[5]) : 0.08f;
    int chunk_games   = (argc >= 7) ? std::stoi(argv[6]) : 100000;
    int threads = std::max(1u, std::thread::hardware_concurrency());

    std::cout << "=== Hogwild Multithreaded TD(0)+TC N-Tuple Training on " << preset.name
              << " (" << threads << " threads, games=" << total_games
              << ", alpha=" << alpha_start << "->" << alpha_end << ") ===" << std::endl;

    auto t0 = std::chrono::steady_clock::now();
    double best_eval = -1.0;

    int done = 0;
    while (done < total_games) {
        int this_chunk = std::min(chunk_games, total_games - done);
        std::atomic<int> next_ep{0};
        std::atomic<uint64_t> sum_score{0}, sum_moves{0};

        std::vector<std::thread> workers;
        for (int t = 0; t < threads; ++t) {
            workers.emplace_back([&, t]() {
                Rng rng(0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(t + 1) * 0xBF58476D1CE4E5B9ULL) ^ (static_cast<uint64_t>(done) * 1315423911ULL));
                Move mv_buf[80];
                uint64_t ls = 0, lm = 0;
                while (true) {
                    int li = next_ep.fetch_add(1, std::memory_order_relaxed);
                    if (li >= this_chunk) break;
                    int ep = done + li;
                    float frac = static_cast<float>(ep) / static_cast<float>(std::max(1, total_games));
                    float alpha = alpha_start + (alpha_end - alpha_start) * frac;

                    Board b;
                    Board prev_after;
                    bool has_prev = false;

                    while (!b.is_game_over()) {
                        Piece pc = b.sample_piece(preset, rng);
                        int nm = b.generate_moves(pc, mv_buf);
                        if (nm == 0) {
                            if (has_prev) net.update(prev_after, 0.0f, alpha, true);
                            break;
                        }
                        float best_val = 0.0f;
                        int best_ds = 0;
                        int choice = net.pick_greedy(b, pc, mv_buf, nm, sec_per_move, &best_val, &best_ds);
                        Board after = b;
                        after.apply_move(pc, mv_buf[choice], sec_per_move);

                        if (has_prev) {
                            float target = static_cast<float>(best_ds) + (after.is_game_over() ? 0.0f : net.eval(after));
                            net.update(prev_after, target, alpha, true);
                        }
                        prev_after = after;
                        has_prev = true;
                        b = after;
                        if (b.is_game_over()) {
                            net.update(prev_after, 0.0f, alpha, true);
                            break;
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

        done += this_chunk;
        auto t1 = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double>(t1 - t0).count();
        double avg_s = static_cast<double>(sum_score.load()) / this_chunk;
        double avg_m = static_cast<double>(sum_moves.load()) / this_chunk;

        std::cout << "[ep " << std::setw(7) << done << " | " << std::fixed << std::setprecision(1) << dt << "s] "
                  << "train: mv=" << std::setw(6) << avg_m << " sc=" << std::setprecision(0) << std::setw(6) << avg_s
                  << " | " << std::flush;
        EvalStats ev = evaluate_net(net, preset, 300, 7777, sec_per_move, -1);
        print_eval("eval(1p)", ev);
        if (ev.avg_score > best_eval) {
            best_eval = ev.avg_score;
            net.save(model_path);
        }
    }

    net.load(model_path);
    std::cout << "\n=== Final Evaluation (best checkpoint: " << model_path << ") ===" << std::endl;
    print_eval("Greedy (1p, 500g)", evaluate_net(net, preset, 500, 2026, sec_per_move, -1));
    print_eval("Expectimax FULL (2p, 200g)", evaluate_net(net, preset, 200, 2026, sec_per_move, 0));
    print_eval("Expectimax d3 (8x4, 30g)", evaluate_net(net, preset, 30, 2026, sec_per_move, -3, 8, 4));
    (void)old_path;
    return 0;
}
