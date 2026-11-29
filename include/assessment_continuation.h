/*
 * Copyright (c) 2026 Steve Meierotto
 *
 * Thoth — EGAR Slice C assessment-guided continuation policy
 *
 * Pure helpers over durable Stage 2 evaluation JSON. Confidence is provisional
 * (uncalibrated). further_reasoning_productive is never a sole gate.
 * unresolved_reason alone never authorizes continuation.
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

inline bool containsToken(const std::string& haystackLower, const char* token) {
    return haystackLower.find(token) != std::string::npos;
}

inline bool hasRegisteredTool(const CapabilityContext& caps, const char* name) {
    for (const auto& t : caps.registered_tool_names) {
        if (toLower(t) == name) return true;
    }
    return false;
}

/**
 * Feasibility against current execution capabilities / permissions / planner
 * restrictions — not merely string equality with a tool registry name.
 */
inline bool nextActionFeasible(const std::string& next_action,
                               const CapabilityContext& caps,
                               std::string* detail) {
    const std::string action = trim(next_action);
    if (action.empty()) {
        if (detail) *detail = "empty_next_action";
        return false;
    }
    if (caps.fixed_plan_restricted) {
        if (detail) *detail = "fixed_plan_restricted";
        return false;
    }

    const std::string lower = toLower(action);

    // Explicit external / human / wait blockers — not executable by the agent alone.
    if (containsToken(lower, "wait for user") || containsToken(lower, "ask the user")
        || containsToken(lower, "human intervention") || containsToken(lower, "external blocker")
        || containsToken(lower, "cannot proceed") || containsToken(lower, "blocked by")) {
        if (detail) *detail = "external_or_user_blocker";
        return false;
    }

    // Retrieval / synthesis are always within planner step kinds.
    if (containsToken(lower, "retriev") || containsToken(lower, "search")
        || containsToken(lower, "look up") || containsToken(lower, "rag")
        || containsToken(lower, "re-read") || containsToken(lower, "reread")) {
        if (detail) *detail = "retrieval_step";
        return true;
    }
    if (containsToken(lower, "synthes") || containsToken(lower, "re-answer")
        || containsToken(lower, "reanswer") || containsToken(lower, "rewrite")
        || containsToken(lower, "reason") || containsToken(lower, "llm")) {
        if (detail) *detail = "llm_step";
        return true;
    }

    // Tool-backed actions: require tools enabled + registration + permission gates.
    if (!caps.enable_tools) {
        if (detail) *detail = "tools_disabled";
        return false;
    }

    auto toolOk = [&](const char* name, bool permitted, const char* deny_reason) {
        if (!hasRegisteredTool(caps, name) && !containsToken(lower, name)) {
            return false;
        }
        if (!hasRegisteredTool(caps, name)) {
            // Mentioned in text but not registered in this runtime.
            if (detail) *detail = "tool_not_registered";
            return false;
        }
        if (!permitted) {
            if (detail) *detail = deny_reason;
            return false;
        }
        if (detail) *detail = name;
        return true;
    };

    if (containsToken(lower, "run_tests") || containsToken(lower, "run tests")) {
        return toolOk("run_tests", caps.allow_shell_exec, "shell_exec_denied");
    }
    if (containsToken(lower, "code_modify") || containsToken(lower, "apply_diff")
        || containsToken(lower, "build ")) {
        return toolOk("code_modify", caps.allow_shell_exec, "shell_exec_denied");
    }
    if (containsToken(lower, "web_scrape") || containsToken(lower, "scrape")) {
        return toolOk("web_scrape", caps.allow_web && caps.allow_network, "web_or_network_denied");
    }
    if (containsToken(lower, "gmail")) {
        const bool net = caps.allow_network;
        if (containsToken(lower, "label")) {
            return toolOk("gmail_read_labels", net, "network_denied");
        }
        return toolOk("gmail_read_messages", net, "network_denied");
    }
    if (containsToken(lower, "store_fact") || containsToken(lower, "store fact")) {
        return toolOk("store_fact", caps.allow_file_io, "file_io_denied");
    }
    if (containsToken(lower, "project_analyze") || containsToken(lower, "analyze project")) {
        return toolOk("project_analyze", caps.allow_file_io, "file_io_denied");
    }
    if (containsToken(lower, "summarize")) {
        return toolOk("summarize_text", true, "tools_disabled");
    }
    if (containsToken(lower, "self_correct") || containsToken(lower, "self-correct")) {
        return toolOk("self_correct", true, "tools_disabled");
    }

    // Generic "use tool X" with a registered name substring.
    for (const auto& name : caps.registered_tool_names) {
        const std::string n = toLower(name);
        if (!n.empty() && containsToken(lower, n.c_str())) {
            if (n == "run_tests" || n == "code_modify") {
                if (!caps.allow_shell_exec) {
                    if (detail) *detail = "shell_exec_denied";
                    return false;
                }
            }
            if (n == "web_scrape" && !(caps.allow_web && caps.allow_network)) {
                if (detail) *detail = "web_or_network_denied";
                return false;
            }
            if (detail) *detail = name;
            return true;
        }
    }

    if (detail) *detail = "no_identifiable_capability";
    return false;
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
 * calibrated authorization threshold.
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

    const std::string gs_status = gs.value("status", "unevaluated");
    if (gs_status == "unevaluated" || out.gs_polarity == "unknown" || out.gs_polarity.empty()) {
        out.skip_reason = "goal_satisfaction_unavailable";
        return out;
    }

    if (out.gs_polarity == "positive") {
        out.clas = ObjectiveClass::Satisfied;
        out.skip_reason = "goal_satisfied";
        return out;
    }

    // GS negative/mixed — require feasible next action (unresolved alone is insufficient).
    if (trim(out.next_action).empty()) {
        out.skip_reason = "unresolved_without_next_action";
        return out;
    }

    std::string feas_detail;
    if (!nextActionFeasible(out.next_action, caps, &feas_detail)) {
        out.skip_reason = "next_action_infeasible:" + feas_detail;
        return out;
    }

    if (repeatedApproach(out.next_action, prior_next_actions)) {
        out.skip_reason = "repeated_approach";
        return out;
    }

    // productive=no biases toward blocked only when it adds no executable path —
    // feasible next action already established, so allow Actionable. productive
    // alone never authorizes (handled by empty next_action / GS gates above).

    out.clas = ObjectiveClass::Actionable;
    out.skip_reason.clear();
    return out;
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
