/*
 * Copyright (c) 2025 Steve Meierotto
 *
 * Thoth — project_analyze tool implementation
 *
 * Licensed under the MIT License (see LICENSE in project root)
 */
#ifndef THOTH_PROJECT_ANALYZE_TOOL_H
#define THOTH_PROJECT_ANALYZE_TOOL_H

#include "itool.h"
#include <vector>

class Config;

/**
 * @class ProjectAnalyzeTool
 * @brief Scans the Thoth source directory and returns a structured project graph.
 *
 * Implemented according to TOOLS.md v1.0.
 */
class ProjectAnalyzeTool : public ITool {
public:
    explicit ProjectAnalyzeTool(Config* config = nullptr);

    std::string name() const override { return "project_analyze"; }

    std::string description() const override {
        return "Scans the source directory and returns a structured project graph including files, classes, and dependencies.";
    }

    nlohmann::json input_schema() const override;
    bool requires_confirmation() const override;
    nlohmann::json execute(const nlohmann::json& input) const override;

private:
    std::vector<std::string> extractClasses(const std::string& content) const;
    std::vector<std::string> extractIncludes(const std::string& content) const;
    Config* config_ = nullptr;
};

#endif // THOTH_PROJECT_ANALYZE_TOOL_H
