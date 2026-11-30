/*
 * Copyright (c) 2026 Steve Meierotto
 *
 * Thoth — EGAR Slice C assessment-guided continuation policy
 *
 * Pure helpers over durable Stage 2 evaluation JSON. Confidence is provisional
 * (uncalibrated). further_reasoning_productive is never a sole gate.
 * unresolved_reason alone never authorizes continuation.
 *
 * Authorization uses structured next_capability (+ next_tool when required),
 * validated against CapabilityContext. Narrative next_action_or_blocker is
 * continuation context only — never a keyword authorization oracle.
 * Missing, malformed, unknown, or unauthorized capabilities fail closed.
 * A valid capability never overrides goal-satisfaction or access boundaries.
 *
 * Licensed under the MIT License (see LICENSE in the project root)
 */
#pragma once

#include "json.hpp"

#include <algorithm>
#include <cctype>
#include <sstream>
#include <string>
#include <vector>

namespace Thoth {
namespace AssessmentContinuation {

inline constexpr const char* kReasonNone = "";
inline constexpr const char* kReasonMechanical = "mechanical_reflection";
inline constexpr const char* kReasonAssessment = "assessment_guided";

/** Closed Stage 2 capability identifiers (planner step kinds + tool / external). */
inline constexpr const char* kCapabilityRetrieval = "retrieval";
inline constexpr const char* kCapabilityLlm = "llm";
inline constexpr const char* kCapabilityTool = "tool";
inline constexpr const char* kCapabilityExternal = "external";
inline constexpr const char* kCapabilityNone = "none";

enum class ObjectiveClass {
    Satisfied,
    Actionable,
    Blocked
};

struct CapabilityContext {
    bool enable_tools = true;
    bool allow_shell_exec = false;
    bool allow_network = true;
    bool allow_web = true;
    bool allow_file_io = true;
    /** Fixed-plan / experimental spine: never authorize assessment continuation. */
    bool fixed_plan_restricted = false;
    std::vector<std::string> registered_tool_names;
};

struct Classification {
    ObjectiveClass clas = ObjectiveClass::Blocked;
    std::string skip_reason;
    std::string next_action;
    std::string next_capability;
    std::string next_tool;
    std::string unresolved_reason;
    std::string gs_polarity;
    std::string gs_confidence;  // provisional model claim only
    std::string productive;     // soft signal only
};

inline std::string toLower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

inline std::string trim(std::string s) {
    auto notSpace = [](unsigned char c) { return !std::isspace(c); };
    s.erase(s.begin(), std::find_if(s.begin(), s.end(), notSpace));
    s.erase(std::find_if(s.rbegin(), s.rend(), notSpace).base(), s.end());
    return s;
}

inline bool hasRegisteredTool(const CapabilityContext& caps, const std::string& name) {
    const std::string want = toLower(name);
    if (want.empty()) return false;
    for (const auto& t : caps.registered_tool_names) {
        if (toLower(t) == want) return true;
    }
    return false;
}

/** True when raw is one of the closed capability identifiers. */
inline bool isKnownCapability(const std::string& raw) {
    return raw == kCapabilityRetrieval || raw == kCapabilityLlm || raw == kCapabilityTool
        || raw == kCapabilityExternal || raw == kCapabilityNone;
}

/**
 * Permission gate for a registered tool name. Shell/network/file boundaries are
 * never bypassed by a valid capability identifier.
 */
inline bool toolPermitted(const std::string& tool_name,
                          const CapabilityContext& caps,
                          std::string* detail) {
    if (!caps.enable_tools) {
        if (detail) *detail = "tools_disabled";
        return false;
    }
    const std::string name = toLower(trim(tool_name));
    if (name.empty()) {
        if (detail) *detail = "tool_name_required";
        return false;
    }
    if (!hasRegisteredTool(caps, name)) {
        if (detail) *detail = "tool_not_registered";
        return false;
    }
    if (name == "run_tests" || name == "code_modify") {
        if (!caps.allow_shell_exec) {
            if (detail) *detail = "shell_exec_denied";
            return false;
        }
    } else if (name == "web_scrape") {
        if (!(caps.allow_web && caps.allow_network)) {
            if (detail) *detail = "web_or_network_denied";
            return false;
        }
    } else if (name == "gmail_read_labels" || name == "gmail_read_messages") {
        if (!caps.allow_network) {
            if (detail) *detail = "network_denied";
            return false;
        }
    } else if (name == "store_fact" || name == "project_analyze") {
        if (!caps.allow_file_io) {
            if (detail) *detail = "file_io_denied";
            return false;
        }
    }
    if (detail) *detail = name;
    return true;
}

/**
 * Deterministic feasibility from structured Stage 2 capability fields.
 * Does not inspect narrative next_action_or_blocker for authorization.
 */
inline bool nextCapabilityFeasible(const std::string& next_capability,
                                   const std::string& next_tool,
                                   const CapabilityContext& caps,
                                   std::string* detail) {
    if (caps.fixed_plan_restricted) {
        if (detail) *detail = "fixed_plan_restricted";
        return false;
    }
    const std::string cap = toLower(trim(next_capability));
    if (cap.empty()) {
        if (detail) *detail = "capability_missing";
        return false;
    }
    if (!isKnownCapability(cap)) {
        if (detail) *detail = "capability_unknown";
        return false;
    }
    if (cap == kCapabilityNone) {
        if (detail) *detail = "capability_none";
        return false;
    }
    if (cap == kCapabilityExternal) {
        if (detail) *detail = "external_or_user_blocker";
        return false;
    }
    if (cap == kCapabilityRetrieval) {
        if (detail) *detail = "retrieval_step";
        return true;
    }
    if (cap == kCapabilityLlm) {
        if (detail) *detail = "llm_step";
        return true;
    }
    // tool
    return toolPermitted(next_tool, caps, detail);
}

inline std::string normalizeActionKey(const std::string& next_action) {
    std::string s = toLower(trim(next_action));
    std::string out;
    out.reserve(s.size());
    bool prevSpace = false;
    for (char c : s) {
        if (std::isalnum(static_cast<unsigned char>(c))) {
            out.push_back(c);
            prevSpace = false;
        } else if (std::isspace(static_cast<unsigned char>(c))) {
            if (!prevSpace && !out.empty()) {
                out.push_back(' ');
                prevSpace = true;
            }
        }
    }
    while (!out.empty() && out.back() == ' ') out.pop_back();
    return out;
}

inline bool repeatedApproach(const std::string& next_action,
                             const std::vector<std::string>& prior_actions,
                             int max_repeats = 2) {
    const std::string key = normalizeActionKey(next_action);
    if (key.empty()) return false;
    int hits = 0;
    for (const auto& prior : prior_actions) {
        if (normalizeActionKey(prior) == key) ++hits;
    }
    return hits >= max_repeats;
}

/**
 * Classify durable capture.evaluation. Confidence is recorded but not used as a
 * calibrated authorization threshold. Goal satisfaction and access boundaries
 * always outrank a claimed capability.
 */
inline Classification classify(const nlohmann::json& evaluation,
                               const CapabilityContext& caps,
                               int reflection_count,
                               int max_reflections,
                               const std::vector<std::string>& prior_next_actions) {
    Classification out;
    if (caps.fixed_plan_restricted) {
        out.skip_reason = "fixed_plan_restricted";
        return out;
    }
    if (!evaluation.is_object()) {
        out.skip_reason = "evaluation_missing";
        return out;
    }
    if (max_reflections <= 0 || reflection_count >= max_reflections) {
        out.skip_reason = "max_reflections_exhausted";
        return out;
    }

    const auto gs = evaluation.contains("goal_satisfaction") && evaluation["goal_satisfaction"].is_object()
        ? evaluation["goal_satisfaction"]
        : nlohmann::json::object();
    const auto progress = evaluation.contains("goal_progress") && evaluation["goal_progress"].is_object()
        ? evaluation["goal_progress"]
        : nlohmann::json::object();

    out.gs_polarity = gs.value("polarity", "unknown");
    out.gs_confidence = gs.value("confidence", "none");  // provisional
    out.unresolved_reason = progress.value("unresolved_reason", "");
    out.productive = progress.value("further_reasoning_productive", "unknown");
    out.next_action = progress.value("next_action_or_blocker", "");
    out.next_capability = progress.value("next_capability", "");
    out.next_tool = progress.value("next_tool", "");

    const std::string gs_status = gs.value("status", "unevaluated");
    if (gs_status == "unevaluated" || out.gs_polarity == "unknown" || out.gs_polarity.empty()) {
        out.skip_reason = "goal_satisfaction_unavailable";
        return out;
    }

    // Goal constraints outrank any capability claim.
    if (out.gs_polarity == "positive") {
        out.clas = ObjectiveClass::Satisfied;
        out.skip_reason = "goal_satisfied";
        return out;
    }

    // GS negative/mixed — require narrative next action (context) and structured capability.
    if (trim(out.next_action).empty()) {
        out.skip_reason = "unresolved_without_next_action";
        return out;
    }

    std::string feas_detail;
    if (!nextCapabilityFeasible(out.next_capability, out.next_tool, caps, &feas_detail)) {
        out.skip_reason = "next_action_infeasible:" + feas_detail;
        return out;
    }

    if (repeatedApproach(out.next_action, prior_next_actions)) {
        out.skip_reason = "repeated_approach";
        return out;
    }

    // productive=no is soft only — feasible structured capability already established.
    // productive alone never authorizes (handled by empty next_action / GS / capability gates).

    out.clas = ObjectiveClass::Actionable;
    out.skip_reason.clear();
    return out;
}

/**
 * True when a durable assessment brief still carries the mandatory Stage 2
 * fields required for planner delivery. Used at latch and continue; never a
 * substitute for classify() authorization.
 */
inline bool authorizingAssessmentBriefComplete(const std::string& brief) {
    if (trim(brief).empty()) return false;
    auto valueAfter = [&](const char* key) -> std::string {
        const auto pos = brief.find(key);
        if (pos == std::string::npos) return {};
        std::size_t i = pos + std::char_traits<char>::length(key);
        while (i < brief.size() && (brief[i] == ' ' || brief[i] == '\t')) ++i;
        std::size_t end = i;
        while (end < brief.size() && brief[end] != '\n' && brief[end] != '\r') ++end;
        return trim(brief.substr(i, end - i));
    };
    return !valueAfter("goal_satisfaction.polarity:").empty()
        && !valueAfter("next_capability:").empty()
        && !valueAfter("next_action_or_blocker:").empty();
}

inline std::string formatContinuationBrief(const Classification& c,
                                           const std::string& predecessor_plan_id,
                                           const std::string& predecessor_traj_id,
                                           const std::string& continuation_reason,
                                           int reflection_count,
                                           int max_reflections) {
    std::ostringstream oss;
    oss << "Assessment-guided continuation (provisional model assessments; "
           "confidence is not calibrated):\n"
        << "- continuation_reason: " << continuation_reason << "\n"
        << "- cycle: " << reflection_count << " / max " << max_reflections << "\n"
        << "- predecessor_plan_id: " << predecessor_plan_id << "\n"
        << "- predecessor_trajectory_id: " << predecessor_traj_id << "\n"
        << "- goal_satisfaction.polarity: " << c.gs_polarity << "\n"
        << "- goal_satisfaction.confidence (provisional): " << c.gs_confidence << "\n"
        << "- unresolved_reason: " << c.unresolved_reason << "\n"
        << "- next_capability: " << c.next_capability << "\n"
        << "- next_tool: " << c.next_tool << "\n"
        << "- next_action_or_blocker: " << c.next_action << "\n"
        << "- further_reasoning_productive (soft): " << c.productive << "\n"
        << "Preserve the original goal and constraints. Prefer the feasible next "
           "action above when planning the successor attempt.";
    return oss.str();
}

/** Strip mechanical reflection goal suffix; preserve original objective text. */
inline std::string rootGoalFromPlanGoal(const std::string& goal) {
    const std::string marker = " (Reflection:";
    const auto pos = goal.find(marker);
    if (pos != std::string::npos) {
        return trim(goal.substr(0, pos));
    }
    return trim(goal);
}

}  // namespace AssessmentContinuation
}  // namespace Thoth
