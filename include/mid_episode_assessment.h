/*
 * Copyright (c) 2026 Steve Meierotto
 *
 * Thoth — Trajectory-native mid-episode reasoning checkpoint (Option A)
 *
 * Provisional in-episode assessment stored on the active trajectory capture.
 * Observational context only: does not authorize continuation, revise plans,
 * write Stage 2 evaluation, or project information_requirements.
 *
 * Licensed under the MIT License (see LICENSE in the project root)
 */
#pragma once

#include "experience_evaluation.h"
#include "json.hpp"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace Thoth {
namespace MidEpisodeAssessment {

inline constexpr const char* kScopeInEpisode = "in_episode_reasoning_checkpoint_only";
inline constexpr const char* kEnvelopeKey = "mid_episode_assessment";
inline constexpr const char* kProvenanceKind = "mid_episode_reasoning_checkpoint";
inline constexpr int kSchemaVersion = 1;
/** Soft cap on retained accepted records (tip always kept). */
inline constexpr std::size_t kMaxRetainedRecords = 8;
/** Truncation applies only to StepExecutionContext / synthesis delivery. */
inline constexpr std::size_t kDefaultDeliveryBriefChars = 768;
/** Compact traj body budget for the single assessor prompt. */
inline constexpr std::size_t kDefaultPromptBodyChars = 4096;

inline std::string trimCopy(std::string s) {
    while (!s.empty()
           && (s.back() == ' ' || s.back() == '\n' || s.back() == '\r' || s.back() == '\t')) {
        s.pop_back();
    }
    std::size_t i = 0;
    while (i < s.size()
           && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) {
        ++i;
    }
    return s.substr(i);
}

inline std::string toLowerCopy(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

inline void ensureEnvelope(nlohmann::json& capture) {
    if (!capture.is_object()) {
        capture = nlohmann::json::object();
    }
    if (!capture.contains(kEnvelopeKey) || !capture[kEnvelopeKey].is_object()) {
        capture[kEnvelopeKey] = {
            {"schema_version", kSchemaVersion},
            {"scope", kScopeInEpisode},
            {"note",
             "Provisional in-episode reasoning checkpoint only; not Stage 2; "
             "not continuation authority; not IRREC."},
            {"attempts", 0},
            {"records", nlohmann::json::array()},
        };
        return;
    }
    auto& env = capture[kEnvelopeKey];
    if (!env.contains("schema_version")) env["schema_version"] = kSchemaVersion;
    if (!env.contains("scope")) env["scope"] = kScopeInEpisode;
    if (!env.contains("note")) {
        env["note"] =
            "Provisional in-episode reasoning checkpoint only; not Stage 2; "
            "not continuation authority; not IRREC.";
    }
    if (!env.contains("attempts") || !env["attempts"].is_number_integer()) {
        env["attempts"] = 0;
    }
    if (!env.contains("records") || !env["records"].is_array()) {
        env["records"] = nlohmann::json::array();
    }
}

inline nlohmann::json& envelope(nlohmann::json& capture) {
    ensureEnvelope(capture);
    return capture[kEnvelopeKey];
}

inline const nlohmann::json* envelopeIfPresent(const nlohmann::json& capture) {
    if (!capture.is_object()) return nullptr;
    if (!capture.contains(kEnvelopeKey) || !capture[kEnvelopeKey].is_object()) return nullptr;
    return &capture[kEnvelopeKey];
}

inline int attemptCount(const nlohmann::json& capture) {
    const auto* env = envelopeIfPresent(capture);
    if (!env) return 0;
    return env->value("attempts", 0);
}

inline bool recordsContainEvidenceKey(const nlohmann::json& capture, const std::string& key) {
    if (key.empty()) return false;
    const auto* env = envelopeIfPresent(capture);
    if (!env || !env->contains("records") || !(*env)["records"].is_array()) return false;
    for (const auto& rec : (*env)["records"]) {
        if (rec.is_object() && rec.value("evidence_key", "") == key) return true;
    }
    return false;
}

inline bool hasAcceptedForStep(const nlohmann::json& capture, const std::string& after_step_id) {
    if (after_step_id.empty()) return false;
    const auto* env = envelopeIfPresent(capture);
    if (!env || !env->contains("records") || !(*env)["records"].is_array()) return false;
    for (const auto& rec : (*env)["records"]) {
        if (!rec.is_object()) continue;
        if (rec.value("status", "") != "accepted") continue;
        if (rec.value("after_step_id", "") == after_step_id) return true;
    }
    return false;
}

/** Last accepted record, or nullptr. */
inline const nlohmann::json* latestAccepted(const nlohmann::json& capture) {
    const auto* env = envelopeIfPresent(capture);
    if (!env || !env->contains("records") || !(*env)["records"].is_array()) return nullptr;
    const auto& records = (*env)["records"];
    for (auto it = records.rbegin(); it != records.rend(); ++it) {
        if (it->is_object() && it->value("status", "") == "accepted") {
            return &(*it);
        }
    }
    return nullptr;
}

inline std::string latestAcceptedBriefText(const nlohmann::json& capture) {
    const auto* rec = latestAccepted(capture);
    if (!rec) return {};
    return rec->value("brief_text", "");
}

inline std::string truncateForDelivery(const std::string& full_brief,
                                       std::size_t max_chars = kDefaultDeliveryBriefChars) {
    if (max_chars == 0 || full_brief.size() <= max_chars) return full_brief;
    if (max_chars <= 3) return full_brief.substr(0, max_chars);
    return full_brief.substr(0, max_chars - 3) + "...";
}

inline std::string makeEvidenceKey(const std::string& traj_id,
                                   const std::string& after_step_id,
                                   int attempt_index) {
    return "mid_episode_assess:" + traj_id + ":" + after_step_id + ":"
           + std::to_string(attempt_index);
}

/**
 * Reserve an attempt slot (counts failures and recoveries). Returns false when
 * the configured max attempts is exhausted. Increments envelope.attempts.
 */
inline bool beginAttempt(nlohmann::json& capture, int max_attempts, int* attempt_index_out) {
    if (max_attempts <= 0) return false;
    auto& env = envelope(capture);
    const int prior = env.value("attempts", 0);
    if (prior >= max_attempts) return false;
    const int next = prior + 1;
    env["attempts"] = next;
    if (attempt_index_out) *attempt_index_out = next;
    return true;
}

inline std::string normalizeGoalAccomplished(const std::string& raw) {
    const std::string v = toLowerCopy(trimCopy(raw));
    if (v == "yes" || v == "no" || v == "unclear") return v;
    return {};
}

struct ParsedCheckpoint {
    bool ok = false;
    std::string error;
    std::string discovered;
    std::string goal_accomplished;  // yes|no|unclear
    std::string unresolved;
    std::string next_if_any;
    std::string next_capability;  // closed set or empty
    std::string next_tool;
};

inline ParsedCheckpoint parseModelResponse(const std::string& raw_text) {
    ParsedCheckpoint out;
    std::string text = trimCopy(raw_text);
    if (text.empty()) {
        out.error = "empty_response";
        return out;
    }
    // Strip optional markdown fences without requiring them.
    if (text.size() >= 3 && text.substr(0, 3) == "```") {
        auto first_nl = text.find('\n');
        if (first_nl != std::string::npos) {
            text = text.substr(first_nl + 1);
        }
        auto fence = text.rfind("```");
        if (fence != std::string::npos) {
            text = text.substr(0, fence);
        }
        text = trimCopy(text);
    }
    nlohmann::json parsed;
    try {
        parsed = nlohmann::json::parse(text);
    } catch (...) {
        out.error = "json_parse_failed";
        return out;
    }
    if (!parsed.is_object()) {
        out.error = "not_object";
        return out;
    }
    auto requireString = [&](const char* key, std::string& dest, bool allow_empty) -> bool {
        if (!parsed.contains(key) || !parsed[key].is_string()) {
            out.error = std::string("missing_or_non_string:") + key;
            return false;
        }
        dest = parsed[key].get<std::string>();
        if (!allow_empty && trimCopy(dest).empty()) {
            out.error = std::string("empty:") + key;
            return false;
        }
        return true;
    };
    if (!requireString("discovered", out.discovered, true)) return out;
    if (!requireString("goal_accomplished", out.goal_accomplished, false)) return out;
    out.goal_accomplished = normalizeGoalAccomplished(out.goal_accomplished);
    if (out.goal_accomplished.empty()) {
        out.error = "invalid_goal_accomplished";
        return out;
    }
    if (!requireString("unresolved", out.unresolved, true)) return out;
    if (!requireString("next_if_any", out.next_if_any, true)) return out;
    if (parsed.contains("next_capability")) {
        if (!parsed["next_capability"].is_string()) {
            out.error = "next_capability_not_string";
            return out;
        }
        const std::string raw_cap = trimCopy(parsed["next_capability"].get<std::string>());
        if (!raw_cap.empty()) {
            std::string normalized;
            if (!ExperienceEvaluation::normalizeNextCapability(raw_cap, normalized)) {
                out.error = "invalid_next_capability";
                return out;
            }
            out.next_capability = normalized;
        }
    }
    if (parsed.contains("next_tool")) {
        if (!parsed["next_tool"].is_string()) {
            out.error = "next_tool_not_string";
            return out;
        }
        out.next_tool = trimCopy(parsed["next_tool"].get<std::string>());
    }
    if (out.next_capability != "tool") {
        out.next_tool.clear();
    }
    out.discovered = trimCopy(out.discovered);
    out.unresolved = trimCopy(out.unresolved);
    out.next_if_any = trimCopy(out.next_if_any);
    out.ok = true;
    return out;
}

/** Full brief retained on the trajectory (not delivery-truncated). */
inline std::string formatBriefText(const std::string& goal_from_state,
                                   const ParsedCheckpoint& parsed) {
    std::ostringstream oss;
    oss << "[In-episode reasoning checkpoint — provisional]\n";
    oss << "Goal: " << goal_from_state << "\n";
    oss << "Discovered: " << parsed.discovered << "\n";
    oss << "Goal accomplished: " << parsed.goal_accomplished << "\n";
    oss << "Unresolved: " << parsed.unresolved << "\n";
    oss << "Next: " << parsed.next_if_any << "\n";
    if (!parsed.next_capability.empty()) {
        oss << "Next capability: " << parsed.next_capability;
        if (!parsed.next_tool.empty()) {
            oss << " (" << parsed.next_tool << ")";
        }
        oss << "\n";
    }
    return oss.str();
}

inline nlohmann::json makeAcceptedRecord(const std::string& evidence_key,
                                         std::int64_t at_ms,
                                         const std::string& after_step_id,
                                         const std::string& plan_id,
                                         const std::string& trajectory_id,
                                         int tip_step_count,
                                         const std::string& goal_from_state,
                                         const ParsedCheckpoint& parsed) {
    return {
        {"status", "accepted"},
        {"evidence_key", evidence_key},
        {"at_ms", at_ms},
        {"after_step_id", after_step_id},
        {"plan_id", plan_id},
        {"trajectory_id", trajectory_id},
        {"tip_step_count", tip_step_count},
        {"goal", goal_from_state},
        {"discovered", parsed.discovered},
        {"goal_accomplished", parsed.goal_accomplished},
        {"unresolved", parsed.unresolved},
        {"next_if_any", parsed.next_if_any},
        {"next_capability", parsed.next_capability},
        {"next_tool", parsed.next_tool},
        {"brief_text", formatBriefText(goal_from_state, parsed)},
        {"provenance", {{"kind", kProvenanceKind}, {"refs", nlohmann::json::array()}}},
    };
}

inline void appendAcceptedRecord(nlohmann::json& capture, nlohmann::json record) {
    auto& env = envelope(capture);
    auto& records = env["records"];
    const std::string key = record.value("evidence_key", "");
    if (!key.empty()) {
        for (const auto& existing : records) {
            if (existing.is_object() && existing.value("evidence_key", "") == key) {
                return;
            }
        }
    }
    records.push_back(std::move(record));
    while (records.size() > kMaxRetainedRecords) {
        records.erase(records.begin());
    }
}

/** Compact in-episode body for the assessor (conclusions preferred). */
inline std::string buildCompactTrajectoryBody(const nlohmann::json& trajectory_json,
                                              std::size_t budget_chars = kDefaultPromptBodyChars) {
    std::ostringstream oss;
    if (trajectory_json.contains("steps") && trajectory_json["steps"].is_array()) {
        for (const auto& step : trajectory_json["steps"]) {
            if (!step.is_object()) continue;
            oss << "- step_id=" << step.value("step_id", "")
                << " desc=" << step.value("description", "");
            if (step.contains("result")) {
                const auto& result = step["result"];
                if (result.is_object()) {
                    if (result.contains("response") && result["response"].is_string()) {
                        oss << " response=" << result["response"].get<std::string>();
                    } else if (result.contains("data")) {
                        oss << " data=" << result["data"].dump();
                    } else {
                        oss << " result=" << result.dump();
                    }
                } else if (result.is_string()) {
                    oss << " result=" << result.get<std::string>();
                } else {
                    oss << " result=" << result.dump();
                }
            }
            if (step.contains("error") && step["error"].is_string()
                && !step["error"].get<std::string>().empty()) {
                oss << " error=" << step["error"].get<std::string>();
            }
            oss << "\n";
        }
    }
    std::string body = oss.str();
    if (budget_chars > 0 && body.size() > budget_chars) {
        body = body.substr(body.size() - budget_chars);
    }
    return body;
}

inline std::string buildCheckpointPrompt(const std::string& goal_from_state,
                                         const std::string& trajectory_body) {
    std::ostringstream core;
    core << "You are recording a provisional mid-episode reasoning checkpoint for Thoth.\n"
            "The original goal is supplied below — do NOT restate or rewrite it.\n"
            "Answer from the episode evidence only. Be concise.\n"
            "This checkpoint does not authorize another attempt or change the plan.\n"
            "Respond with JSON ONLY:\n"
            "{\"discovered\":\"string\","
            "\"goal_accomplished\":\"yes|no|unclear\","
            "\"unresolved\":\"string\","
            "\"next_if_any\":\"string\","
            "\"next_capability\":\"retrieval|llm|tool|external|none\","
            "\"next_tool\":\"string\"}\n"
            "Rules:\n"
            "- discovered: what has been learned or retrieved so far (may be empty).\n"
            "- goal_accomplished: whether the supplied goal is already satisfied.\n"
            "- unresolved: remaining information gap (empty if accomplished).\n"
            "- next_if_any: what should happen next, if anything (empty if none).\n"
            "- next_capability: closed identifier; empty string allowed if none.\n"
            "- next_tool: registered tool name only when next_capability is tool; else empty.\n"
            "Do not invent verification. Do not emit rationale/confidence/metadata fields.\n\n";
    core << "[Goal — supplied; do not restate]\n" << goal_from_state << "\n\n";
    core << "[Episode so far]\n" << trajectory_body << "\n";
    return core.str();
}

/** Tip identity snapshot for post-unlock stale checks. */
struct TipIdentity {
    std::string plan_id;
    std::string trajectory_id;
    std::string after_step_id;
    int tip_step_count = 0;
    int controller_state = 0;
};

inline bool tipIdentityMatches(const TipIdentity& expected,
                               const TipIdentity& actual,
                               std::string* reason) {
    if (expected.plan_id != actual.plan_id) {
        if (reason) *reason = "plan_id_mismatch";
        return false;
    }
    if (expected.trajectory_id != actual.trajectory_id) {
        if (reason) *reason = "trajectory_id_mismatch";
        return false;
    }
    if (expected.after_step_id != actual.after_step_id) {
        if (reason) *reason = "after_step_id_mismatch";
        return false;
    }
    if (expected.tip_step_count != actual.tip_step_count) {
        if (reason) *reason = "tip_step_count_mismatch";
        return false;
    }
    if (expected.controller_state != actual.controller_state) {
        if (reason) *reason = "controller_state_mismatch";
        return false;
    }
    return true;
}

}  // namespace MidEpisodeAssessment
}  // namespace Thoth
