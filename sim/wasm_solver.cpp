#include "game.hpp"
#include "ntuple6.hpp"

#include <chrono>
#include <cstdint>
#include <cstring>
#include <emscripten/emscripten.h>
#include <string>

using namespace dm6;

static NTuple6Net g_net;
static TranspositionTable g_tt;
static bool g_loaded = false;

extern "C" {

EMSCRIPTEN_KEEPALIVE
int wasm_load_model(const uint8_t* data, int len) {
    if (!data || len < 8) return 0;
    uint32_t magic = 0, ver = 0;
    std::memcpy(&magic, data, 4);
    std::memcpy(&ver, data + 4, 4);
    if (magic != 0x444D4E36 || ver != 1) return 0;
    size_t w_bytes = g_net.w.size() * sizeof(float);
    size_t g_bytes = g_net.gw.size() * sizeof(float);
    if (static_cast<size_t>(len) < 8 + w_bytes + g_bytes) return 0;
    std::memcpy(g_net.w.data(), data + 8, w_bytes);
    std::memcpy(g_net.gw.data(), data + 8 + w_bytes, g_bytes);
    g_tt.clear();
    g_loaded = true;
    return 1;
}

EMSCRIPTEN_KEEPALIVE
void wasm_clear_tt() {
    g_tt.clear();
}

// preset_idx: 1=pd01, 2=pd02, 3=pd03, 4=pd04, 5=pd05
// out[0]=has_two, out[1]=xA, out[2]=yA, out[3]=xB, out[4]=yB, out[5]=ms*10
// returns 1 if valid move, 0 if GAMEOVER, -1 if model not loaded
EMSCRIPTEN_KEEPALIVE
int wasm_best_move(const int32_t* grid_in, int has_two, int va, int vb,
                   int score, int max_piece, float elapsed,
                   int preset_idx, float budget_ms, int max_depth,
                   int root_k, int inner_k, int32_t* out) {
    if (!g_loaded) return -1;
    std::string pid = "pd03";
    if (preset_idx == 1) pid = "pd01";
    else if (preset_idx == 2) pid = "pd02";
    else if (preset_idx == 4) pid = "pd04";
    else if (preset_idx == 5) pid = "pd05";
    Preset preset = dm::make_preset(pid);

    Board b;
    for (int i = 0; i < 25; ++i) {
        int v = grid_in[i];
        b.grid[i] = static_cast<uint8_t>(v < 0 ? 0 : (v > 6 ? 6 : v));
        if (b.grid[i] > b.max_piece) b.max_piece = b.grid[i];
    }
    if (max_piece > b.max_piece) b.max_piece = max_piece;
    b.score = score;
    b.elapsed_time = elapsed;

    Piece pc{has_two != 0, static_cast<uint8_t>(va), static_cast<uint8_t>(vb)};
    Move mv[80];
    int nm = b.generate_moves(pc, mv);
    if (nm == 0) return 0;

    auto t0 = std::chrono::steady_clock::now();
    int idx = g_net.pick_expectimax_budget(b, pc, preset, 2.0f, budget_ms, g_tt, max_depth, root_k, inner_k);
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    const Move& m = mv[idx];
    out[0] = m.has_two ? 1 : 0;
    out[1] = m.idx_a % 5;
    out[2] = m.idx_a / 5;
    out[3] = m.has_two ? (m.idx_b % 5) : -1;
    out[4] = m.has_two ? (m.idx_b / 5) : -1;
    out[5] = static_cast<int32_t>(ms * 10.0);
    return 1;
}

} // extern "C"
