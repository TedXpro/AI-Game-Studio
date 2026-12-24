/**
 * @file compliance_checker.hpp
 * @brief Automated C++20 compliance verifier enforcing <=250 LOC, zero inline comments, and layer isolation.
 */

#ifndef AIGAMESTUDIO_TESTS_COMPLIANCE_CHECKER_HPP
#define AIGAMESTUDIO_TESTS_COMPLIANCE_CHECKER_HPP

#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace squad::tests {

/**
 * @brief Scans one line outside Doxygen headers for forbidden inline comments and updates state.
 */
[[nodiscard]] inline bool ScanLineForInlineComments(
    const std::string& line,
    bool& in_doxygen) noexcept {
    bool in_str = false;
    for (size_t i = 0; i < line.size(); ++i) {
        if (in_doxygen) {
            if (i + 1 < line.size() && line[i] == '*' && line[i + 1] == '/') {
                in_doxygen = false;
                ++i;
            }
            continue;
        }
        if (line[i] == '"' && (i == 0 || line[i - 1] != '\\')) {
            in_str = !in_str;
            continue;
        }
        if (!in_str && i + 1 < line.size() && line[i] == '/' && line[i + 1] == '/') {
            return true;
        }
        if (!in_str && i + 1 < line.size() && line[i] == '/' && line[i + 1] == '*') {
            if (i + 2 < line.size() && line[i + 2] == '*') {
                in_doxygen = true;
                i += 2;
            } else {
                return true;
            }
        }
    }
    return false;
}

/**
 * @brief Verifies line count cap, absence of inline comments, and strict header layer boundaries.
 *
 * @param root_dir Root directory of `02_goap_tactical_squad`.
 * @param out_file_count Populated with total scanned `.hpp` and `.cpp` files.
 * @return True if every source and test file passes all studio rules.
 */
[[nodiscard]] inline bool VerifyProjectCompliance(
    const std::filesystem::path& root_dir,
    int& out_file_count) {
    out_file_count = 0;
    bool all_ok = true;
    const std::vector<std::string> subdirs = {"include", "src", "tests"};

    for (const std::string& sub : subdirs) {
        const std::filesystem::path folder = root_dir / sub;
        if (!std::filesystem::exists(folder)) {
            continue;
        }
        for (const auto& entry : std::filesystem::recursive_directory_iterator(folder)) {
            if (!entry.is_regular_file()) {
                continue;
            }
            const std::string ext = entry.path().extension().string();
            if (ext != ".hpp" && ext != ".cpp") {
                continue;
            }
            ++out_file_count;

            const std::string rel = std::filesystem::relative(entry.path(), root_dir).generic_string();
            std::ifstream in(entry.path());
            std::string line;
            int line_no = 0;
            bool in_doxygen = false;
            const bool is_sim = rel.find("sim/") != std::string::npos;
            const bool is_ai = rel.find("ai/") != std::string::npos;

            while (std::getline(in, line)) {
                ++line_no;
                if (ScanLineForInlineComments(line, in_doxygen)) {
                    std::cerr << "  [FAIL] Forbidden inline comment in " << rel << ":" << line_no << "\n";
                    all_ok = false;
                }
                if (is_sim && (line.find("windows.h") != std::string::npos ||
                               line.find("\"ai/") != std::string::npos ||
                               line.find("\"view/") != std::string::npos)) {
                    std::cerr << "  [FAIL] Layer violation in sim file " << rel << ":" << line_no << "\n";
                    all_ok = false;
                }
                if (is_ai && (line.find("windows.h") != std::string::npos ||
                              line.find("\"view/") != std::string::npos)) {
                    std::cerr << "  [FAIL] Layer violation in ai file " << rel << ":" << line_no << "\n";
                    all_ok = false;
                }
            }

            if (line_no > 250) {
                std::cerr << "  [FAIL] File exceeds 250-line cap: " << rel
                          << " (" << line_no << " lines)\n";
                all_ok = false;
            }
        }
    }
    return all_ok && out_file_count > 0;
}

}

#endif
