/**
 * @file tournament.cpp
 * @brief Implementation of headless tournament evaluation and CSV telemetry serialization.
 */

#include "ai/tournament.hpp"
#include "ai/pathfinder.hpp"
#include "sim/simulation.hpp"
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>

namespace squad::ai {

namespace {

/**
 * @brief Exports initial compound wall mask, threat field, and A* path comparison to CSV.
 */
void ExportHeatmapSnapshot(const std::string& output_dir) {
    sim::TacticalSimulation sim(sim::SimConfig{}, 42u);
    const sim::TacticalMap& map = sim.Map();

    const std::vector<sim::GridPos> greedy_path =
        FindTacticalPath(map, {4, 9}, {20, 7}, {}, 0.0f);
    const std::vector<sim::GridPos> tactical_path =
        FindTacticalPath(map, {4, 9}, {20, 7}, {}, 5.0f);

    std::ofstream out(output_dir + "/threat_heatmap.csv");
    out << "x,y,walkable,cover,threat,on_greedy_path,on_tactical_path\n";
    out << std::fixed << std::setprecision(4);

    for (int y = 0; y < map.Height(); ++y) {
        for (int x = 0; x < map.Width(); ++x) {
            const sim::GridPos p{x, y};
            const bool in_greedy =
                std::find(greedy_path.begin(), greedy_path.end(), p) != greedy_path.end();
            const bool in_tactical =
                std::find(tactical_path.begin(), tactical_path.end(), p) != tactical_path.end();
            out << x << "," << y << ","
                << (map.IsWalkable(p) ? 1 : 0) << ","
                << (map.ProvidesCover(p) ? 1 : 0) << ","
                << map.ThreatAt(p) << ","
                << (in_greedy ? 1 : 0) << ","
                << (in_tactical ? 1 : 0) << "\n";
        }
    }
}

}

std::vector<StageBenchmarkRow> RunTournamentAndExportCsv(
    int episodes_per_stage,
    const std::string& output_dir) {
    std::filesystem::create_directories(output_dir);
    std::ofstream ep_csv(output_dir + "/episode_log.csv");
    ep_csv << "stage_id,episode,seed,won,ticks,alpha_alive,raiders_eliminated,damage,healing\n";

    const AIStage stages[4] = {
        AIStage::Stage1Blind,
        AIStage::Stage2Greedy,
        AIStage::Stage3SoloGoap,
        AIStage::Stage4SquadGoap};

    std::vector<StageBenchmarkRow> summary;
    sim::TacticalSimulation sim(sim::SimConfig{}, 100u);

    for (const AIStage stage : stages) {
        SquadController controller(stage);
        StageBenchmarkRow row{};
        row.stage_id = static_cast<int>(stage);
        row.stage_name = StageLabel(stage);
        row.episodes = episodes_per_stage;

        for (int ep = 0; ep < episodes_per_stage; ++ep) {
            const uint32_t seed = static_cast<uint32_t>(1000 + ep * 37);
            sim.Reset(seed);
            while (!sim.IsFinished()) {
                const std::vector<sim::Command> cmds = controller.ComputeCommands(sim);
                sim.Step(cmds);
            }
            const sim::MatchSummary m = sim.GetSummary();
            if (m.alpha_won) {
                ++row.wins;
            }
            row.avg_survivors += static_cast<double>(m.alpha_alive);
            row.avg_raiders_eliminated += static_cast<double>(m.raiders_eliminated);
            row.avg_ticks += static_cast<double>(m.ticks_elapsed);
            row.avg_damage += static_cast<double>(m.total_damage_dealt);
            row.avg_healing += static_cast<double>(m.total_healing_done);

            ep_csv << row.stage_id << "," << ep << "," << seed << ","
                   << (m.alpha_won ? 1 : 0) << "," << m.ticks_elapsed << ","
                   << m.alpha_alive << "," << m.raiders_eliminated << ","
                   << m.total_damage_dealt << "," << m.total_healing_done << "\n";
        }

        const double denom = static_cast<double>( std::max(1, episodes_per_stage) );
        row.win_rate = (100.0 * static_cast<double>(row.wins)) / denom;
        row.avg_survivors /= denom;
        row.avg_raiders_eliminated /= denom;
        row.avg_ticks /= denom;
        row.avg_damage /= denom;
        row.avg_healing /= denom;
        summary.push_back(row);
    }

    std::ofstream sum_csv(output_dir + "/stage_benchmark.csv");
    sum_csv << "stage_id,stage_name,episodes,wins,win_rate,avg_survivors,avg_raiders_eliminated,avg_ticks,avg_damage,avg_healing\n";
    sum_csv << std::fixed << std::setprecision(2);
    for (const StageBenchmarkRow& r : summary) {
        sum_csv << r.stage_id << ",\"" << r.stage_name << "\"," << r.episodes << ","
                << r.wins << "," << r.win_rate << "," << r.avg_survivors << ","
                << r.avg_raiders_eliminated << "," << r.avg_ticks << ","
                << r.avg_damage << "," << r.avg_healing << "\n";
    }

    ExportHeatmapSnapshot(output_dir);
    return summary;
}

}
