/**
 * @file replay_export.cpp
 * @brief Compact JSON writer for recorded battles.
 */

#include "ai/replay_export.hpp"
#include "ai/squad_controller.hpp"
#include "sim/simulation.hpp"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <map>

namespace squad::ai {

namespace {

/**
 * @brief Collects goal and plan texts so that every tick only stores short numbers.
 */
class TextTable {
public:
    /**
     * @brief Returns the number of a text, adding it on first use.
     *
     * @param text Text to look up.
     * @return Position of the text in the table.
     */
    int IndexOf(const std::string& text) {
        const auto [entry, added] = lookup_.try_emplace(text, static_cast<int>(texts_.size()));
        if (added) {
            texts_.push_back(text);
        }
        return entry->second;
    }

    /**
     * @brief Writes all texts as a JSON array.
     *
     * @param out Destination stream.
     */
    void Write(std::ostream& out) const {
        out << "[";
        for (size_t i = 0; i < texts_.size(); ++i) {
            out << (i ? "," : "") << "\"" << texts_[i] << "\"";
        }
        out << "]";
    }

private:
    std::map<std::string, int> lookup_{};
    std::vector<std::string> texts_{};
};

/**
 * @brief Writes the wall layout as one string of 0 and 1, row by row.
 */
void WriteWalls(std::ostream& out, const sim::TacticalMap& map) {
    out << "\"";
    for (int y = 0; y < map.Height(); ++y) {
        for (int x = 0; x < map.Width(); ++x) {
            out << (map.IsWalkable({x, y}) ? 0 : 1);
        }
    }
    out << "\"";
}

/**
 * @brief Writes the enemy danger of every tile as one digit from 0 to 9.
 */
void WriteThreat(std::ostream& out, const sim::TacticalMap& map) {
    out << "\"";
    for (int y = 0; y < map.Height(); ++y) {
        for (int x = 0; x < map.Width(); ++x) {
            out << std::clamp(static_cast<int>(std::lround(map.ThreatAt({x, y}) * 9.0f)), 0, 9);
        }
    }
    out << "\"";
}

/**
 * @brief Writes one soldier as [x, y, health, ammo, goal, plan, path...].
 */
void WriteSoldier(std::ostream& out, const sim::Soldier& soldier, TextTable& texts) {
    out << "[" << soldier.pos.x << "," << soldier.pos.y << ","
        << (soldier.alive ? soldier.hp : 0) << "," << soldier.ammo << ","
        << texts.IndexOf(soldier.active_goal) << "," << texts.IndexOf(soldier.active_plan);
    for (const sim::GridPos step : soldier.planned_path) {
        out << "," << step.x << "," << step.y;
    }
    out << "]";
}

/**
 * @brief Writes the complete state of one tick.
 */
void WriteTick(std::ostream& out, const sim::TacticalSimulation& sim, int focus, TextTable& texts) {
    out << "{\"units\":[";
    const char* separator = "";
    for (const auto* group : {&sim.AlphaSquad(), &sim.Raiders()}) {
        for (const sim::Soldier& soldier : *group) {
            out << separator;
            WriteSoldier(out, soldier, texts);
            separator = ",";
        }
    }
    out << "],\"supplies\":\"";
    for (const sim::SupplyDrop& drop : sim.Supplies()) {
        out << (drop.active ? 1 : 0);
    }
    out << "\",\"shots\":[";
    separator = "";
    for (const sim::TracerEvent& shot : sim.Tracers()) {
        out << separator << "[" << shot.from.x << "," << shot.from.y << "," << shot.to.x << ","
            << shot.to.y << "," << (shot.is_heal ? 1 : 0) << "]";
        separator = ",";
    }
    out << "],\"focus\":" << focus << ",\"threat\":";
    WriteThreat(out, sim.Map());
    out << "}";
}

/**
 * @brief Writes the soldiers' ids, roles and health limits, which never change.
 */
void WriteRoster(std::ostream& out, const sim::TacticalSimulation& sim) {
    out << "[";
    const char* separator = "";
    for (const auto* group : {&sim.AlphaSquad(), &sim.Raiders()}) {
        for (const sim::Soldier& soldier : *group) {
            out << separator << "[" << soldier.id << "," << static_cast<int>(soldier.role) << ","
                << soldier.max_hp << "," << soldier.max_ammo << "]";
            separator = ",";
        }
    }
    out << "]";
}

/**
 * @brief Fights one battle and writes its map, soldiers and all ticks.
 */
void WriteBattle(std::ostream& out, AIStage stage, uint32_t seed, TextTable& texts) {
    sim::TacticalSimulation sim(sim::SimConfig{}, seed);
    SquadController controller(stage);
    out << "{\"stage\":" << static_cast<int>(stage) << ",\"seed\":" << seed << ",\"walls\":";
    WriteWalls(out, sim.Map());
    out << ",\"roster\":";
    WriteRoster(out, sim);
    out << ",\"supplies\":[";
    const char* separator = "";
    for (const sim::SupplyDrop& drop : sim.Supplies()) {
        out << separator << "[" << drop.pos.x << "," << drop.pos.y << ","
            << (drop.is_medkit ? 1 : 0) << "]";
        separator = ",";
    }
    out << "],\"ticks\":[";
    WriteTick(out, sim, -1, texts);
    while (!sim.IsFinished()) {
        const std::vector<sim::Command> commands = controller.ComputeCommands(sim);
        sim.Step(commands);
        out << ",";
        WriteTick(out, sim, controller.Blackboard().FocusTargetId(), texts);
    }
    out << "],\"won\":" << (sim.GetSummary().alpha_won ? "true" : "false") << "}";
}

}

std::string ExportReplays(const std::vector<uint32_t>& seeds, const std::string& output_dir) {
    std::filesystem::create_directories(output_dir);
    const std::string path = output_dir + "/squad_replays.json";
    std::ofstream out(path, std::ios::binary);
    const sim::SimConfig config{};
    TextTable texts;
    out << "{\"width\":" << config.width << ",\"height\":" << config.height << ",\"battles\":[";
    const char* separator = "";
    for (const uint32_t seed : seeds) {
        for (int stage = 1; stage <= 4; ++stage) {
            out << separator;
            WriteBattle(out, static_cast<AIStage>(stage), seed, texts);
            separator = ",\n";
        }
    }
    out << "],\"texts\":";
    texts.Write(out);
    out << "}\n";
    return path;
}

}
