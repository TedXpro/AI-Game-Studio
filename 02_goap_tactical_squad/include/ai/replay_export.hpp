/**
 * @file replay_export.hpp
 * @brief Records complete battles as JSON so they can be watched in a web browser.
 */

#ifndef AIGAMESTUDIO_AI_REPLAY_EXPORT_HPP
#define AIGAMESTUDIO_AI_REPLAY_EXPORT_HPP

#include <cstdint>
#include <string>
#include <vector>

namespace squad::ai {

/**
 * @brief Plays every seed once per AI stage and writes all ticks to `squad_replays.json`.
 *
 * @param seeds Battle seeds; each one is fought by all four stages.
 * @param output_dir Folder that receives the file.
 * @return Path of the written file.
 */
std::string ExportReplays(const std::vector<uint32_t>& seeds, const std::string& output_dir);

}

#endif
