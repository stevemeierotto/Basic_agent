/*
 * Copyright (c) 2026 Steve Meierotto
 *
 * Thoth — Observe-only information requirement projection from Stage 2
 *
 * Records post-attempt Stage 2 assessment projections into trajectory
 * capture. Does NOT capture spontaneous in-episode recognition, change
 * execution, retrieval, continuation latching, or EGAR promotion.
 *
 * Licensed under the MIT License (see LICENSE in the project root)
 */
#pragma once

#include "alp_sha256.h"
#include "json.hpp"

#include <cstdint>
#include <string>

namespace Thoth {
namespace InformationRequirement {

/** Capture envelope documents post-attempt Stage 2 projection only. */
inline constexpr const char* kScopePostAttemptStage2 = "post_attempt_stage2_assessment_only";
inline constexpr int kSchemaVersion = 1;

inline std::string trimCopy(std::string s) {
    while (!s.empty() && (s.back() == ' ' || s.back() == '\n' || s.back() == '\r' || s.back() == '\t')) {
        s.pop_back();
    }
    std::size_t i = 0;
    while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) {
        ++i;
    }
    return s.substr(i);
}

inline std::string makeRequirementId(const std::string& trajectory_id,
                                     const std::string& statement,
                                     const std::string& next_action) {
    return Thoth::sha256Hex(trajectory_id + "\n" + statement + "\n" + next_action);
}

inline bool envelopeHasRequirementId(const nlohmann::json& envelope, const std::string& id) {
    if (id.empty() || !envelope.is_object()) return false;
    if (!envelope.contains("items") || !envelope["items"].is_array()) return false;
    for (const auto& item : envelope["items"]) {
        if (item.is_object() && item.value("requirement_id", "") == id) return true;
    }
    return false;
}

/**
 * Ensure capture.information_requirements object exists (additive).
 * Does not invent requirements.
 */
inline void ensureEnvelope(nlohmann::json& capture) {
    if (!capture.is_object()) {
        capture = nlohmann::json::object();
    }
    if (!capture.contains("information_requirements")
        || !capture["information_requirements"].is_object()) {
        capture["information_requirements"] = {
            {"schema_version", kSchemaVersion},
            {"scope", kScopePostAttemptStage2},
            {"note",
             "Post-attempt Stage 2 assessment projection only; not in-episode "
             "spontaneous recognition."},
            {"items", nlohmann::json::array()},
        };
        return;
    }
    auto& env = capture["information_requirements"];
    if (!env.contains("schema_version")) env["schema_version"] = kSchemaVersion;
    if (!env.contains("scope")) env["scope"] = kScopePostAttemptStage2;
    if (!env.contains("note")) {
        env["note"] =
            "Post-attempt Stage 2 assessment projection only; not in-episode "
            "spontaneous recognition.";
    }
    if (!env.contains("items") || !env["items"].is_array()) {
        env["items"] = nlohmann::json::array();
    }
}

/**
 * Project faithfully from Stage 2 goal_progress already on capture.
 *
 * Emits at most one item when unresolved_reason is nonempty. Copies only
 * source fields that exist — does not invent justification, affected_decision,
 * or epistemic_class. Status is always provisional.
 *
 * Satisfied controls (empty unresolved_reason) → no new items.
 * Idempotent on requirement_id.
 *
 * @return true if a new item was appended
 */
inline bool mergeProjectedFromStage2(nlohmann::json& capture,
                                     const std::string& trajectory_id,
                                     std::int64_t at_ms = 0) {
    if (!capture.is_object()) return false;
    if (!capture.contains("evaluation") || !capture["evaluation"].is_object()) {
        return false;
    }
    const auto& ev = capture["evaluation"];
    if (!ev.contains("goal_progress") || !ev["goal_progress"].is_object()) {
        return false;
    }
    const auto& gp = ev["goal_progress"];
    if (gp.value("status", "") != "provisional") {
        return false;
    }

    const std::string statement = trimCopy(gp.value("unresolved_reason", ""));
    // Faithful: no statement ⇒ no invented requirement (satisfied / empty controls).
    if (statement.empty()) {
        return false;
    }

    const std::string next_action = trimCopy(gp.value("next_action_or_blocker", ""));
    const std::string next_capability = trimCopy(gp.value("next_capability", ""));
    const std::string further = trimCopy(gp.value("further_reasoning_productive", ""));
    std::int64_t captured_at = gp.value("updated_at_ms", static_cast<std::int64_t>(0));
    if (captured_at <= 0) captured_at = at_ms;

    const std::string req_id = makeRequirementId(trajectory_id, statement, next_action);
    ensureEnvelope(capture);
    auto& env = capture["information_requirements"];
    if (envelopeHasRequirementId(env, req_id)) {
        return false;
    }

    nlohmann::json item = {
        {"schema_version", kSchemaVersion},
        {"requirement_id", req_id},
        {"statement", statement},
        {"status", "provisional"},
        {"source",
         {{"kind", "stage2_assessment"},
          {"trajectory_id", trajectory_id},
          {"captured_at_ms", captured_at}}},
        {"provenance",
         {{"kind", "projected_from_goal_progress"}, {"refs", nlohmann::json::array()}}},
    };
    // Optional verbatim Stage 2 fields only — never invented justification/decision/class.
    if (!next_action.empty()) {
        item["next_action_or_blocker"] = next_action;
    }
    if (!next_capability.empty()) {
        item["next_capability"] = next_capability;
    }
    if (!further.empty()) {
        item["further_reasoning_productive"] = further;
    }

    env["items"].push_back(std::move(item));
    return true;
}

}  // namespace InformationRequirement
}  // namespace Thoth
