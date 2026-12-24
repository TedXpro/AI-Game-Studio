/**
 * @file main.cpp
 * @brief CLI entrypoint for headless tournament benchmarking and 60 FPS Win32 visualizer.
 */

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <thread>
#include <vector>
#include "ai/replay_export.hpp"
#include "ai/squad_controller.hpp"
#include "ai/tournament.hpp"
#include "sim/simulation.hpp"
#include "view/renderer.hpp"

namespace {

/**
 * @brief Prints formatted headless tournament results across Stages 1-4 to stdout.
 */
void PrintBenchmarkTable(const std::vector<squad::ai::StageBenchmarkRow>& rows) {
    std::cout << "\n=====================================================================================\n";
    std::cout << " AI GAME STUDIO // 02: GOAP TACTICAL SQUAD - MULTI-SEED TOURNAMENT BENCHMARK\n";
    std::cout << "=====================================================================================\n";
    std::cout << std::left << std::setw(46) << "Stage"
              << std::right << std::setw(9) << "WinRate"
              << std::setw(9) << "Alive"
              << std::setw(9) << "Kills"
              << std::setw(9) << "Healing" << "\n";
    std::cout << "-------------------------------------------------------------------------------------\n";
    std::cout << std::fixed << std::setprecision(1);
    for (const squad::ai::StageBenchmarkRow& r : rows) {
        std::cout << std::left << std::setw(46) << r.stage_name
                  << std::right << std::setw(8) << r.win_rate << "%"
                  << std::setw(9) << std::setprecision(2) << r.avg_survivors
                  << std::setw(9) << r.avg_raiders_eliminated
                  << std::setw(9) << std::setprecision(1) << r.avg_healing << "\n";
    }
    std::cout << "=====================================================================================\n";
}

/**
 * @brief Runs the interactive 60 FPS endless-skirmish Win32 window loop.
 */
int RunInteractiveVisualizer(squad::ai::AIStage initial_stage) {
    squad::view::SessionStats stats{100u, 0, 0};
    squad::sim::TacticalSimulation sim(squad::sim::SimConfig{}, stats.current_seed);
    squad::ai::SquadController controller(initial_stage);
    squad::view::Win32Visualizer window(1240, 580);

    int frame_counter = 0;
    int post_match_pause = 0;

    while (window.PollEvents()) {
        if (const auto stage_req = window.ConsumeStageSelection(); stage_req.has_value()) {
            controller.SetStage(*stage_req);
        }
        if (window.ConsumeResetRequest()) {
            stats.current_seed += 37u;
            sim.Reset(stats.current_seed);
            post_match_pause = 0;
        }

        const int ticks_stride = window.IsTurbo() ? 1 : 7;
        if (!sim.IsFinished()) {
            if (frame_counter % ticks_stride == 0) {
                const auto cmds = controller.ComputeCommands(sim);
                sim.Step(cmds);
            }
        } else {
            if (post_match_pause == 0) {
                ++stats.battles_completed;
                if (sim.GetSummary().alpha_won) {
                    ++stats.alpha_victories;
                }
            }
            ++post_match_pause;
            if (post_match_pause >= (window.IsTurbo() ? 10 : 45)) {
                stats.current_seed += 37u;
                sim.Reset(stats.current_seed);
                post_match_pause = 0;
            }
        }

        window.RenderFrame(sim, controller, stats);
        ++frame_counter;
        std::this_thread::sleep_for(std::chrono::milliseconds(16));
    }
    return 0;
}

}

/**
 * @brief Application entrypoint supporting `--headless`, `--episodes N`, `--replays N`, `--out DIR`,
 * and `--stage 1..4`.
 */
int main(int argc, char* argv[]) {
    bool headless = false;
    int episodes = 500;
    int stage_num = 4;
    int replays = 0;
    std::string out_dir = "checkpoints";

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--headless") {
            headless = true;
        } else if (arg == "--episodes" && i + 1 < argc) {
            episodes = std::max(1, std::atoi(argv[++i]));
        } else if (arg == "--replays" && i + 1 < argc) {
            replays = std::max(1, std::atoi(argv[++i]));
        } else if (arg == "--stage" && i + 1 < argc) {
            stage_num = std::clamp(std::atoi(argv[++i]), 1, 4);
        } else if (arg == "--out" && i + 1 < argc) {
            out_dir = argv[++i];
        }
    }

    if (replays > 0) {
        std::vector<uint32_t> seeds;
        for (int i = 0; i < replays; ++i) {
            seeds.push_back(static_cast<uint32_t>(1000 + i * 37));
        }
        std::cout << "Wrote " << squad::ai::ExportReplays(seeds, out_dir) << "\n";
        return 0;
    }

    if (headless) {
        const auto rows = squad::ai::RunTournamentAndExportCsv(episodes, out_dir);
        PrintBenchmarkTable(rows);
        return 0;
    }

    return RunInteractiveVisualizer(static_cast<squad::ai::AIStage>(stage_num));
}
