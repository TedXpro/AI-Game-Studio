/**
 * @file tournament.hpp
 * @brief Headless multi-episode tournament evaluator and CSV telemetry exporter for Stages 1-4.
 */

#ifndef AIGAMESTUDIO_AI_TOURNAMENT_HPP
#define AIGAMESTUDIO_AI_TOURNAMENT_HPP

#include <string>
#include <vector>
#include "ai/squad_controller.hpp"

namespace squad::ai {

/**
 * @brief Aggregated battle statistics for a single evolutionary AI capability stage.
 */
struct StageBenchmarkRow {
    int stage_id{1};
    std::string stage_name{};
    int episodes{0};
    int wins{0};
    double win_rate{0.0};
    double avg_survivors{0.0};
    double avg_raiders_eliminated{0.0};
    double avg_ticks{0.0};
    double avg_damage{0.0};
    double avg_healing{0.0};
};

/**
 * @brief Runs seeded headless skirmishes across Stages 1-4 and exports CSV telemetry files.
 *
 * Writes `stage_benchmark.csv`, `episode_log.csv`, and `threat_heatmap.csv` into `output_dir`.
 *
 * @param episodes_per_stage Number of deterministic seeded battles evaluated per stage.
 * @param output_dir Target directory for CSV telemetry files (e.g., `"checkpoints"`).
 * @return Summary benchmark rows for Stages 1 through 4.
 */
std::vector<StageBenchmarkRow> RunTournamentAndExportCsv(
    int episodes_per_stage,
    const std::string& output_dir);

}

#endif
