/*
 * Copyright (c) 2025 Steve Meierotto
 *
 * Thoth — project_analyze tool implementation
 *
 * Licensed under the MIT License (see LICENSE in project root)
 */

#include "../include/project_analyze_tool.h"
#include "../include/file_handler.h"
#include "../include/config.h"
#include "../include/project_path_sandbox.h"
#include <filesystem>
#include <fstream>
#include <regex>
#include <iostream>

namespace fs = std::filesystem;

namespace {

constexpr const char* kFileIoDenied =
    "File I/O is disabled. Set allow_file_io to true in config.json to enable this operation.";

}  // namespace

ProjectAnalyzeTool::ProjectAnalyzeTool(Config* config) : config_(config) {}

nlohmann::json ProjectAnalyzeTool::input_schema() const {
    return {
        {"type", "object"},
        {"properties", {
            {"root_path", {{"type", "string"}, {"description", "The root directory to analyze (relative to project root). Defaults to ./ if not provided."}}}
        }},
        {"additionalProperties", false}
    };
}

bool ProjectAnalyzeTool::requires_confirmation() const {
    return false;
}

std::vector<std::string> ProjectAnalyzeTool::extractClasses(const std::string& content) const {
    std::vector<std::string> classes;
    std::regex class_regex(R"(class\s+([A-Za-z0-9_]+))");
    auto it = std::sregex_iterator(content.begin(), content.end(), class_regex);
    auto end = std::sregex_iterator();
    for (; it != end; ++it) {
        classes.push_back((*it)[1].str());
    }
    return classes;
}

std::vector<std::string> ProjectAnalyzeTool::extractIncludes(const std::string& content) const {
    std::vector<std::string> includes;
    std::regex include_regex(R"(#include\s+["<]([^">]+)[">])");
    auto it = std::sregex_iterator(content.begin(), content.end(), include_regex);
    auto end = std::sregex_iterator();
    for (; it != end; ++it) {
        includes.push_back((*it)[1].str());
    }
    return includes;
}

nlohmann::json ProjectAnalyzeTool::execute(const nlohmann::json& input) const {
    if (!config_ || !config_->allow_file_io) {
        return {
            {"status", "error"},
            {"data", nlohmann::json::object()},
            {"error_message", kFileIoDenied}
        };
    }

    FileHandler fh;
    std::string project_root = fh.getProjectRoot();
    std::string relative_path = input.value("root_path", "./");
    if (relative_path.empty() || relative_path == "." || relative_path == "./") {
        relative_path.clear();
    }

    fs::path project_root_resolved;
    if (!Thoth::resolveInsideProjectRoot(project_root, "", project_root_resolved, true)) {
        return {
            {"status", "error"},
            {"data", nlohmann::json::object()},
            {"error_message", "Project root is invalid."}
        };
    }

    fs::path target_path;
    if (!Thoth::resolveInsideProjectRoot(project_root, relative_path, target_path, true)) {
        return {
            {"status", "error"},
            {"data", nlohmann::json::object()},
            {"error_message", "Path is outside project root or invalid: " + input.value("root_path", "./")}
        };
    }

    if (!fs::exists(target_path) || !fs::is_directory(target_path)) {
        return {
            {"status", "error"},
            {"data", nlohmann::json::object()},
            {"error_message", "Root path does not exist or is not a directory: " + input.value("root_path", "./")}
        };
    }

    nlohmann::json files_json = nlohmann::json::array();
    nlohmann::json classes_json = nlohmann::json::object();
    nlohmann::json dependencies_json = nlohmann::json::object();

    try {
        for (const auto& entry : fs::recursive_directory_iterator(target_path)) {
            if (!entry.is_regular_file()) continue;

            std::error_code ec;
            const fs::path resolved_entry = fs::weakly_canonical(entry.path(), ec);
            if (ec || !Thoth::pathIsInsideRoot(resolved_entry, project_root_resolved)) {
                continue;
            }

            std::string path = fs::relative(entry.path(), target_path).string();
            std::string ext = resolved_entry.extension().string();
            size_t size = fs::file_size(resolved_entry, ec);
            if (ec) {
                continue;
            }

            files_json.push_back({
                {"path", path},
                {"size", size}
            });

            if (ext == ".h" || ext == ".hpp" || ext == ".cpp" || ext == ".cc") {
                std::ifstream in(resolved_entry);
                if (in.is_open()) {
                    std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
                    
                    if (ext == ".h" || ext == ".hpp") {
                        auto classes = extractClasses(content);
                        if (!classes.empty()) {
                            classes_json[path] = classes;
                        }
                    }

                    auto includes = extractIncludes(content);
                    if (!includes.empty()) {
                        dependencies_json[path] = includes;
                    }
                }
            }
        }
    } catch (const std::exception& e) {
        return {
            {"status", "error"},
            {"data", nlohmann::json::object()},
            {"error_message", "Exception during analysis: " + std::string(e.what())}
        };
    }

    return {
        {"status", "success"},
        {"data", {
            {"files", files_json},
            {"classes", classes_json},
            {"dependencies", dependencies_json}
        }},
        {"error_message", nullptr}
    };
}
