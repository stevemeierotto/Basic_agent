/*
 * Copyright (c) 2025 Steve Meierotto
 *
 * Thoth — Goal text normalization for planner and UI display
 *
 * Licensed under the MIT License (see LICENSE in project root)
 */
#ifndef THOTH_GOAL_TEXT_UTILS_H
#define THOTH_GOAL_TEXT_UTILS_H

#include "json.hpp"
#include "plan.h"
#include "plan_reuse_config.h"
#include <optional>
#include <sstream>
#include <string>
#include <utility>

namespace Thoth {

/**
 * Retrieval-time lesson role for a stored trajectory, derived from mechanical
 * success_score only. Does not encode verified diagnostic correctness.
 */
enum class TrajectoryLessonRole {
    MechanicallySuccessfulAttempt,
    MechanicallyUnsuccessfulCaution
};

/** Same floor as plan-reuse eligibility (PlanReuse::kMinSuccessScore). */
inline TrajectoryLessonRole classifyTrajectoryLessonRole(float success_score) {
    return success_score >= PlanReuse::kMinSuccessScore
               ? TrajectoryLessonRole::MechanicallySuccessfulAttempt
               : TrajectoryLessonRole::MechanicallyUnsuccessfulCaution;
}

inline const char* trajectoryLessonRoleName(TrajectoryLessonRole role) {
    switch (role) {
        case TrajectoryLessonRole::MechanicallySuccessfulAttempt:
            return "mechanically_successful_attempt";
        case TrajectoryLessonRole::MechanicallyUnsuccessfulCaution:
            return "mechanically_unsuccessful_caution";
    }
    return "mechanically_unsuccessful_caution";
}

inline bool trajectoryLessonRoleIsCaution(TrajectoryLessonRole role) {
    return role == TrajectoryLessonRole::MechanicallyUnsuccessfulCaution;
}

/** Splits user goal from ExecutiveController plan-reuse injection block. */
inline std::pair<std::string, std::string> splitPlanReuseInjection(const std::string& goal) {
    static const char* kMarker = "[RELEVANT PAST APPROACHES";
    const std::size_t pos = goal.find(kMarker);
    if (pos == std::string::npos) {
        return {goal, ""};
    }

    std::string userGoal = goal.substr(0, pos);
    while (!userGoal.empty() && (userGoal.back() == '\n' || userGoal.back() == '\r' || userGoal.back() == ' ')) {
        userGoal.pop_back();
    }
    return {userGoal, goal.substr(pos)};
}

/** Strip nested plan-reuse markers for persistence (prevents recursive pollution). */
inline std::string cleanGoalForStorage(const std::string& goal) {
    auto [clean, _] = splitPlanReuseInjection(goal);
    return clean;
}

inline bool isAsciiSpace(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

/** A line whose trimmed text is exactly "Problem:", not a longer line that contains it. */
inline bool isStandaloneProblemLine(const std::string& line) {
    std::size_t begin = 0;
    std::size_t end = line.size();
    while (begin < end && (line[begin] == ' ' || line[begin] == '\t')) {
        ++begin;
    }
    while (end > begin && (line[end - 1] == ' ' || line[end - 1] == '\t' || line[end - 1] == '\r')) {
        --end;
    }
    static const char kMarker[] = "Problem:";
    constexpr std::size_t kLen = sizeof(kMarker) - 1;
    return (end - begin) == kLen && line.compare(begin, kLen, kMarker) == 0;
}

/**
 * Text after the first standalone Problem: line.
 * Empty or whitespace-only sections are not a case excerpt.
 */
inline std::optional<std::string> standaloneProblemSection(const std::string& text) {
    std::size_t lineStart = 0;
    while (lineStart <= text.size()) {
        const std::size_t newline = text.find('\n', lineStart);
        const std::size_t lineEnd = newline == std::string::npos ? text.size() : newline;
        if (isStandaloneProblemLine(text.substr(lineStart, lineEnd - lineStart))) {
            const std::size_t contentStart = newline == std::string::npos ? text.size() : newline + 1;
            const std::string rest = text.substr(contentStart);
            std::size_t begin = 0;
            std::size_t end = rest.size();
            while (begin < end && isAsciiSpace(rest[begin])) {
                ++begin;
            }
            while (end > begin && isAsciiSpace(rest[end - 1])) {
                --end;
            }
            if (begin >= end) {
                return std::nullopt;
            }
            return rest.substr(begin, end - begin);
        }
        if (newline == std::string::npos) {
            break;
        }
        lineStart = newline + 1;
    }
    return std::nullopt;
}

/** Truncate injection text with an explicit marker (never silent cut). */
inline std::string capInjectionText(const std::string& text, std::size_t maxChars) {
    if (maxChars == 0) {
        return "";
    }
    if (text.empty()) {
        return text;
    }
    if (text.size() <= maxChars) {
        return text;
    }
    return text.substr(0, maxChars) + "\n...(truncated)...";
}

/**
 * Pull the last LLM step's result.data.response from a stored trajectory JSON.
 * Returns empty when the record is missing, malformed, or has no synthesis text.
 */
inline std::string extractPriorSynthesisExcerpt(const std::string& trajectory_json,
                                                std::size_t maxChars) {
    if (trajectory_json.empty() || maxChars == 0) {
        return "";
    }
    try {
        const nlohmann::json root = nlohmann::json::parse(trajectory_json);
        if (!root.contains("steps") || !root["steps"].is_array()) {
            return "";
        }
        std::string response;
        for (const auto& step : root["steps"]) {
            if (!step.is_object()) {
                continue;
            }
            const bool isLlm = (step.contains("type") && step["type"].is_number_integer()
                                && step["type"].get<int>() == static_cast<int>(StepType::LLM))
                               || (step.contains("type") && step["type"].is_string()
                                   && step["type"].get<std::string>() == "LLM")
                               || (step.contains("step_type") && step["step_type"].is_string()
                                   && step["step_type"].get<std::string>() == "LLM");
            if (!isLlm) {
                continue;
            }
            if (!step.contains("result") || !step["result"].is_object()) {
                continue;
            }
            const auto& result = step["result"];
            if (!result.contains("data") || !result["data"].is_object()) {
                continue;
            }
            const auto& data = result["data"];
            if (!data.contains("response") || !data["response"].is_string()) {
                continue;
            }
            const std::string candidate = data["response"].get<std::string>();
            if (!candidate.empty()) {
                response = candidate;
            }
        }
        if (response.empty()) {
            return "";
        }
        return capInjectionText(response, maxChars);
    } catch (...) {
        return "";
    }
}

/**
 * Collect nonempty RecordedStep::error fields for caution presentation.
 * Caps total length; empty when json is missing, malformed, or error-free.
 */
inline std::string extractRecordedStepErrors(const std::string& trajectory_json,
                                             std::size_t maxChars) {
    if (trajectory_json.empty() || maxChars == 0) {
        return "";
    }
    try {
        const auto root = nlohmann::json::parse(trajectory_json);
        if (!root.contains("steps") || !root["steps"].is_array()) {
            return "";
        }
        std::ostringstream joined;
        bool first = true;
        for (const auto& step : root["steps"]) {
            if (!step.is_object()) {
                continue;
            }
            if (!step.contains("error") || !step["error"].is_string()) {
                continue;
            }
            const std::string err = step["error"].get<std::string>();
            if (err.empty()) {
                continue;
            }
            if (!first) {
                joined << "; ";
            }
            first = false;
            const std::string id = step.value("step_id", "?");
            joined << id << ": " << err;
        }
        if (first) {
            return "";
        }
        return capInjectionText(joined.str(), maxChars);
    } catch (...) {
        return "";
    }
}

inline const char* trajectoryLessonHeader(TrajectoryLessonRole role) {
    switch (role) {
        case TrajectoryLessonRole::MechanicallySuccessfulAttempt:
            return "[PAST EXPERIENCE — MECHANICALLY SUCCESSFUL ATTEMPT]\n";
        case TrajectoryLessonRole::MechanicallyUnsuccessfulCaution:
            return "[PAST EXPERIENCE — CAUTION: MECHANICALLY UNSUCCESSFUL ATTEMPT]\n";
    }
    return "[PAST EXPERIENCE — CAUTION: MECHANICALLY UNSUCCESSFUL ATTEMPT]\n";
}

inline void appendTrajectoryLessonScoreLines(std::ostringstream& oss,
                                             float success_score,
                                             const std::string& recorded_errors) {
    const TrajectoryLessonRole role = classifyTrajectoryLessonRole(success_score);
    if (role == TrajectoryLessonRole::MechanicallySuccessfulAttempt) {
        oss << "  Mechanical success: " << success_score
            << " (plan execution completed; not proof of diagnostic correctness)\n";
    } else {
        oss << "  Mechanical success: " << success_score
            << " (plan execution did not complete successfully; not proof the approach "
               "was technically wrong)\n";
    }
    oss << "  Verified diagnostic outcome: not recorded\n";
    if (trajectoryLessonRoleIsCaution(role) && !recorded_errors.empty()) {
        oss << "  Recorded step errors: " << recorded_errors << "\n";
    }
}

/**
 * Planner trajectory block without prior synthesis.
 * Classifies by mechanical success_score. A nonempty standalone Problem: section
 * is placed after score lines so front truncation keeps classification labels.
 * Every other goal keeps Goal-then-score layout. Optional recorded_errors appear
 * only on caution (mechanically unsuccessful) trajectories.
 */
inline std::string formatTrajectoryInjectionLegacy(const std::string& goal,
                                                   float success_score,
                                                   const std::string& recorded_errors = "") {
    const TrajectoryLessonRole role = classifyTrajectoryLessonRole(success_score);
    const std::string cleaned = cleanGoalForStorage(goal);
    std::ostringstream oss;
    oss << trajectoryLessonHeader(role);
    const std::optional<std::string> problem = standaloneProblemSection(cleaned);
    if (problem.has_value()) {
        appendTrajectoryLessonScoreLines(oss, success_score, recorded_errors);
        oss << "- Case: " << *problem << "\n";
    } else {
        oss << "- Goal: " << cleaned << "\n";
        appendTrajectoryLessonScoreLines(oss, success_score, recorded_errors);
    }
    return oss.str();
}

/**
 * Planner trajectory block.
 * When include_prior_synthesis is true and trajectory_json yields an excerpt,
 * appends labeled prior unverified synthesis text. Otherwise uses the classified
 * legacy layout (mechanical success or caution). Recorded step errors surface
 * on caution trajectories when present in trajectory_json.
 */
inline std::string formatTrajectoryInjection(const std::string& goal,
                                             float success_score,
                                             const std::string& trajectory_json,
                                             bool include_prior_synthesis,
                                             std::size_t maxSynthesisChars) {
    constexpr std::size_t kMaxRecordedErrorChars = 256;
    const std::string recorded_errors =
        extractRecordedStepErrors(trajectory_json, kMaxRecordedErrorChars);

    if (!include_prior_synthesis) {
        return formatTrajectoryInjectionLegacy(goal, success_score, recorded_errors);
    }
    const std::string excerpt =
        extractPriorSynthesisExcerpt(trajectory_json, maxSynthesisChars);
    if (excerpt.empty()) {
        return formatTrajectoryInjectionLegacy(goal, success_score, recorded_errors);
    }

    const TrajectoryLessonRole role = classifyTrajectoryLessonRole(success_score);
    const std::string cleaned = cleanGoalForStorage(goal);
    std::ostringstream oss;
    oss << trajectoryLessonHeader(role);
    const std::optional<std::string> problem = standaloneProblemSection(cleaned);
    if (problem.has_value()) {
        appendTrajectoryLessonScoreLines(oss, success_score, recorded_errors);
        oss << "- Case: " << *problem << "\n";
    } else {
        oss << "- Goal: " << cleaned << "\n";
        appendTrajectoryLessonScoreLines(oss, success_score, recorded_errors);
    }
    oss << "  Prior synthesis (unverified experience, excerpt): " << excerpt << "\n";
    return oss.str();
}

inline std::string formatTrajectoryInjection(const std::string& goal, float success_score) {
    return formatTrajectoryInjectionLegacy(goal, success_score);
}

inline const char* stepTypeLabel(StepType type) {
    switch (type) {
        case StepType::RETRIEVAL: return "RETRIEVAL";
        case StepType::LLM: return "LLM";
        case StepType::TOOL: return "TOOL";
        case StepType::NODE: return "NODE";
    }
    return "UNKNOWN";
}

inline std::string stepTypeLabelFromJson(const nlohmann::json& step) {
    if (step.contains("step_type") && step["step_type"].is_string()) {
        return step["step_type"].get<std::string>();
    }
    if (step.contains("type")) {
        if (step["type"].is_string()) {
            return step["type"].get<std::string>();
        }
        if (step["type"].is_number_integer()) {
            return stepTypeLabel(static_cast<StepType>(step["type"].get<int>()));
        }
    }
    return "UNKNOWN";
}

/** Step-type summary only — no tool payloads or full JSON. */
inline std::string sanitizePlanOutline(const std::string& outline) {
    try {
        const auto j = nlohmann::json::parse(outline);
        const nlohmann::json* steps = nullptr;
        if (j.contains("steps") && j["steps"].is_array()) {
            steps = &j["steps"];
        } else if (j.contains("plan") && j["plan"].is_array()) {
            steps = &j["plan"];
        }
        if (!steps) {
            return "(no steps)";
        }

        std::ostringstream oss;
        bool first = true;
        for (const auto& step : *steps) {
            if (!first) {
                oss << " → ";
            }
            first = false;
            const std::string type = stepTypeLabelFromJson(step);
            const std::string id = step.value("step_id", "?");
            oss << type << "(" << id << ")";
        }
        return oss.str();
    } catch (...) {
        return "(unparseable outline)";
    }
}

} // namespace Thoth

#endif // THOTH_GOAL_TEXT_UTILS_H
