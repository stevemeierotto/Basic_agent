/*
 * Copyright (c) 2026 Steve Meierotto
 *
 * Thoth — Bounded in-plan information-gap recovery helpers
 *
 * Default OFF. Authorization requires an explicitly recognized unresolved
 * assessment: parsed schema, goal_accomplished=="no", nonempty unresolved
 * requirement, and next_capability=="retrieval". Ambiguous or malformed
 * assessments fail closed. Option A checkpoint observation is unchanged.
 *
 * Licensed under the MIT License (see LICENSE in the project root)
 */
#pragma once

#include "alp_sha256.h"
#include "goal_text_utils.h"
#include "mid_episode_assessment.h"
#include "plan.h"
#include "predecessor_lineage.h"

#include <algorithm>
#include <cstddef>
#include <functional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace Thoth {
namespace InformationGapRecovery {

inline constexpr const char* kEnvelopeKey = "information_gap_assessment";
inline constexpr const char* kProvenanceKind = "in_plan_information_gap_recovery";
inline constexpr const char* kPayloadMarker = "information_gap_recovery";
inline constexpr int kSchemaVersion = 1;
inline constexpr int kMaxRecoveriesPerPlan = 1;
inline constexpr std::size_t kMaxRequirementChars = Thoth::PredecessorLineage::kMaxUnresolvedChars;
inline constexpr std::size_t kMaxRetainedRecords = 8;

inline std::string boundRequirement(const std::string& unresolved) {
    const std::string trimmed = MidEpisodeAssessment::trimCopy(unresolved);
    if (trimmed.size() <= kMaxRequirementChars) {
        return trimmed;
    }
    return trimmed.substr(0, kMaxRequirementChars);
}

inline std::string normalizeQuery(const std::string& query) {
    return MidEpisodeAssessment::toLowerCopy(MidEpisodeAssessment::trimCopy(query));
}

inline bool queriesRepeat(const std::string& a, const std::string& b) {
    const std::string na = normalizeQuery(a);
    const std::string nb = normalizeQuery(b);
    return !na.empty() && na == nb;
}

struct Authorization {
    bool authorized = false;
    std::string skip_reason;
    std::string requirement_query;
};

/**
 * Explicit unresolved state only. `unclear`, `yes`, empty unresolved,
 * non-retrieval capabilities, and malformed parses all fail closed.
 * Does not authorize from next_if_any alone.
 */
inline Authorization authorize(const MidEpisodeAssessment::ParsedCheckpoint& parsed) {
    Authorization out;
    if (!parsed.ok) {
        out.skip_reason = parsed.error.empty() ? "malformed_assessment" : parsed.error;
        return out;
    }
    if (parsed.goal_accomplished != "no") {
        out.skip_reason = parsed.goal_accomplished == "unclear"
                              ? "ambiguous_goal_accomplished"
                              : "goal_accomplished_not_unresolved";
        return out;
    }
    if (MidEpisodeAssessment::trimCopy(parsed.unresolved).empty()) {
        out.skip_reason = "empty_unresolved";
        return out;
    }
    if (parsed.next_capability != "retrieval") {
        out.skip_reason = parsed.next_capability.empty() ? "missing_retrieval_capability"
                                                         : "non_retrieval_capability";
        return out;
    }
    out.requirement_query = boundRequirement(parsed.unresolved);
    if (out.requirement_query.empty()) {
        out.skip_reason = "empty_unresolved";
        return out;
    }
    out.authorized = true;
    return out;
}

inline MidEpisodeAssessment::ParsedCheckpoint parsedFromRecord(const nlohmann::json& rec) {
    MidEpisodeAssessment::ParsedCheckpoint parsed;
    if (!rec.is_object()) {
        parsed.error = "record_not_object";
        return parsed;
    }
    parsed.discovered = rec.value("discovered", "");
    parsed.goal_accomplished =
        MidEpisodeAssessment::normalizeGoalAccomplished(rec.value("goal_accomplished", ""));
    parsed.unresolved = MidEpisodeAssessment::trimCopy(rec.value("unresolved", ""));
    parsed.next_if_any = MidEpisodeAssessment::trimCopy(rec.value("next_if_any", ""));
    parsed.next_capability = MidEpisodeAssessment::trimCopy(rec.value("next_capability", ""));
    parsed.next_tool = MidEpisodeAssessment::trimCopy(rec.value("next_tool", ""));
    if (parsed.goal_accomplished.empty()) {
        parsed.error = "invalid_goal_accomplished";
        return parsed;
    }
    parsed.ok = true;
    return parsed;
}

inline void ensureEnvelope(nlohmann::json& capture) {
    if (!capture.is_object()) {
        capture = nlohmann::json::object();
    }
    if (!capture.contains(kEnvelopeKey) || !capture[kEnvelopeKey].is_object()) {
        capture[kEnvelopeKey] = {
            {"schema_version", kSchemaVersion},
            {"kind", kProvenanceKind},
            {"attempts", 0},
            {"considered_step_ids", nlohmann::json::array()},
            {"records", nlohmann::json::array()},
        };
        return;
    }
    auto& env = capture[kEnvelopeKey];
    if (!env.contains("schema_version"))
        env["schema_version"] = kSchemaVersion;
    if (!env.contains("kind"))
        env["kind"] = kProvenanceKind;
    if (!env.contains("attempts") || !env["attempts"].is_number_integer()) {
        env["attempts"] = 0;
    }
    if (!env.contains("considered_step_ids") || !env["considered_step_ids"].is_array()) {
        env["considered_step_ids"] = nlohmann::json::array();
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
    if (!capture.is_object())
        return nullptr;
    if (!capture.contains(kEnvelopeKey) || !capture[kEnvelopeKey].is_object()) {
        return nullptr;
    }
    return &capture[kEnvelopeKey];
}

inline int attemptCount(const nlohmann::json& capture) {
    const auto* env = envelopeIfPresent(capture);
    if (!env)
        return 0;
    return env->value("attempts", 0);
}

inline bool beginAttempt(nlohmann::json& capture, int max_attempts, int* attempt_index_out) {
    if (max_attempts <= 0)
        return false;
    auto& env = envelope(capture);
    const int prior = env.value("attempts", 0);
    if (prior >= max_attempts)
        return false;
    const int next = prior + 1;
    env["attempts"] = next;
    if (attempt_index_out)
        *attempt_index_out = next;
    return true;
}

inline bool isConsidered(const nlohmann::json& capture, const std::string& step_id) {
    if (step_id.empty())
        return false;
    const auto* env = envelopeIfPresent(capture);
    if (!env || !env->contains("considered_step_ids") ||
        !(*env)["considered_step_ids"].is_array()) {
        return false;
    }
    for (const auto& id : (*env)["considered_step_ids"]) {
        if (id.is_string() && id.get<std::string>() == step_id)
            return true;
    }
    return false;
}

inline void markConsidered(nlohmann::json& capture, const std::string& step_id) {
    if (step_id.empty())
        return;
    if (isConsidered(capture, step_id))
        return;
    envelope(capture)["considered_step_ids"].push_back(step_id);
}

inline const nlohmann::json* acceptedRecordForStep(const nlohmann::json& capture,
                                                   const std::string& after_step_id) {
    if (after_step_id.empty())
        return nullptr;
    const auto* env = envelopeIfPresent(capture);
    if (!env || !env->contains("records") || !(*env)["records"].is_array()) {
        return nullptr;
    }
    const auto& records = (*env)["records"];
    for (auto it = records.rbegin(); it != records.rend(); ++it) {
        if (!it->is_object())
            continue;
        if (it->value("status", "") != "accepted")
            continue;
        if (it->value("after_step_id", "") == after_step_id)
            return &(*it);
    }
    return nullptr;
}

inline const nlohmann::json* latestAccepted(const nlohmann::json& capture) {
    const auto* env = envelopeIfPresent(capture);
    if (!env || !env->contains("records") || !(*env)["records"].is_array()) {
        return nullptr;
    }
    const auto& records = (*env)["records"];
    for (auto it = records.rbegin(); it != records.rend(); ++it) {
        if (it->is_object() && it->value("status", "") == "accepted") {
            return &(*it);
        }
    }
    return nullptr;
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

inline bool planHasStepId(const Plan& plan, const std::string& step_id) {
    for (const auto& step : plan.steps) {
        if (step.step_id == step_id)
            return true;
    }
    return false;
}

inline bool queryRepeatsExistingRetrieval(const Plan& plan, const std::string& query) {
    for (const auto& step : plan.steps) {
        if (step.type != StepType::RETRIEVAL)
            continue;
        std::string existing;
        if (step.payload.is_object()) {
            existing = step.payload.value("query", "");
        }
        if (existing.empty())
            existing = step.description;
        if (queriesRepeat(existing, query))
            return true;
    }
    if (!plan.information_gap_recovery_query.empty() &&
        queriesRepeat(plan.information_gap_recovery_query, query)) {
        return true;
    }
    return false;
}

inline bool hasPendingLlm(const Plan& plan) {
    for (const auto& step : plan.steps) {
        if (step.type == StepType::LLM && step.status == StepStatus::PENDING) {
            return true;
        }
    }
    return false;
}

inline bool uniqueIdsKnownDepsAcyclic(const Plan& plan, std::string* reason) {
    std::unordered_set<std::string> ids;
    for (const auto& step : plan.steps) {
        if (step.step_id.empty() || !ids.insert(step.step_id).second) {
            if (reason)
                *reason = "duplicate_or_empty_step_id";
            return false;
        }
    }
    std::unordered_map<std::string, std::vector<std::string>> deps;
    for (const auto& step : plan.steps) {
        for (const auto& dep : step.depends_on) {
            if (!ids.count(dep)) {
                if (reason)
                    *reason = "unknown_dependency";
                return false;
            }
        }
        deps[step.step_id] = step.depends_on;
    }
    std::unordered_set<std::string> visiting;
    std::unordered_set<std::string> visited;
    std::function<bool(const std::string&)> dfs = [&](const std::string& id) {
        if (visited.count(id))
            return true;
        if (!visiting.insert(id).second)
            return false;
        for (const auto& dep : deps[id]) {
            if (!dfs(dep))
                return false;
        }
        visiting.erase(id);
        visited.insert(id);
        return true;
    };
    for (const auto& step : plan.steps) {
        if (!dfs(step.step_id)) {
            if (reason)
                *reason = "dependency_cycle";
            return false;
        }
    }
    return true;
}

inline bool firstRetrievalIntact(const Plan& plan, std::string* reason) {
    const auto firstNonTool =
        std::find_if(plan.steps.begin(), plan.steps.end(),
                     [](const PlanStep& s) { return s.type != StepType::TOOL; });
    if (firstNonTool == plan.steps.end() || firstNonTool->type != StepType::RETRIEVAL) {
        if (reason)
            *reason = "first_executable_not_retrieval";
        return false;
    }
    if (!firstNonTool->depends_on.empty()) {
        if (reason)
            *reason = "first_retrieval_depends_on";
        return false;
    }
    return true;
}

struct MutationResult {
    bool applied = false;
    std::string skip_reason;
    std::string retrieval_step_id;
    std::string recovery_llm_step_id;
    bool appended_recovery_llm = false;
    std::vector<std::string> rewired_llm_step_ids;
};

inline std::string uniqueStepId(const Plan& plan, const std::string& base) {
    if (!planHasStepId(plan, base))
        return base;
    for (int i = 2; i < 100; ++i) {
        const std::string candidate = base + "-" + std::to_string(i);
        if (!planHasStepId(plan, candidate))
            return candidate;
    }
    return base + "-x";
}

/**
 * Append-only recovery mutation. Completed steps keep SUCCESS and stored
 * results. Pending LLM consumers are rewired onto the recovery retrieval.
 * A recovery LLM is appended only when no pending LLM remains.
 */
inline MutationResult applyAppendOnlyRecovery(Plan& plan, const std::string& assess_step_id,
                                              const std::string& requirement_query) {
    MutationResult out;
    if (plan.information_gap_recovery_count >= kMaxRecoveriesPerPlan) {
        out.skip_reason = "recovery_bound";
        return out;
    }
    if (assess_step_id.empty() || !planHasStepId(plan, assess_step_id)) {
        out.skip_reason = "missing_assess_step";
        return out;
    }
    const std::string query = boundRequirement(requirement_query);
    if (query.empty()) {
        out.skip_reason = "empty_unresolved";
        return out;
    }
    if (queryRepeatsExistingRetrieval(plan, query)) {
        out.skip_reason = "repeated_query";
        return out;
    }

    Plan mutated = plan;
    PlanStep retrieval;
    retrieval.step_id = uniqueStepId(mutated, "igap-ret-" + assess_step_id);
    retrieval.description = "In-plan information-gap retrieval";
    retrieval.type = StepType::RETRIEVAL;
    retrieval.payload = {
        {"query", query},
        {"top_k", 5},
        {kPayloadMarker, true},
    };
    retrieval.status = StepStatus::PENDING;
    retrieval.depends_on = {assess_step_id};
    retrieval.failure_policy.revise_plan_on_failure = false;
    retrieval.reasoning = "Authorized unresolved information-gap recovery retrieval";
    mutated.steps.push_back(retrieval);
    out.retrieval_step_id = retrieval.step_id;

    for (auto& step : mutated.steps) {
        if (step.type != StepType::LLM || step.status != StepStatus::PENDING) {
            continue;
        }
        if (std::find(step.depends_on.begin(), step.depends_on.end(), retrieval.step_id) ==
            step.depends_on.end()) {
            step.depends_on.push_back(retrieval.step_id);
            out.rewired_llm_step_ids.push_back(step.step_id);
        }
    }

    if (!hasPendingLlm(mutated)) {
        PlanStep llm;
        llm.step_id = uniqueStepId(mutated, "igap-llm-" + assess_step_id);
        llm.description = "Reconsider the goal using newly retrieved information-gap evidence.";
        llm.type = StepType::LLM;
        llm.payload = nlohmann::json::object();
        llm.status = StepStatus::PENDING;
        llm.failure_policy.max_retries = 0;
        llm.failure_policy.revise_plan_on_failure = false;
        llm.reasoning = "Recovery synthesis after information-gap retrieval";
        for (const auto& step : mutated.steps) {
            if (step.status == StepStatus::SUCCESS) {
                llm.depends_on.push_back(step.step_id);
            }
        }
        llm.depends_on.push_back(retrieval.step_id);
        mutated.steps.push_back(std::move(llm));
        out.recovery_llm_step_id = mutated.steps.back().step_id;
        out.appended_recovery_llm = true;
    }

    std::string reason;
    if (!firstRetrievalIntact(mutated, &reason) || !uniqueIdsKnownDepsAcyclic(mutated, &reason)) {
        out.skip_reason = reason.empty() ? "dependency_integrity" : reason;
        return out;
    }

    mutated.information_gap_recovery_count = kMaxRecoveriesPerPlan;
    mutated.information_gap_recovery_query = query;
    mutated.information_gap_assess_step_id = assess_step_id;
    mutated.information_gap_recovery_retrieval_step_id = out.retrieval_step_id;
    mutated.information_gap_recovery_llm_step_id = out.recovery_llm_step_id;
    plan = std::move(mutated);
    out.applied = true;
    return out;
}

inline bool isRecoveryRetrievalConsumer(const PlanStep& step,
                                        const std::string& recovery_retrieval_step_id) {
    if (recovery_retrieval_step_id.empty())
        return false;
    return std::find(step.depends_on.begin(), step.depends_on.end(), recovery_retrieval_step_id) !=
           step.depends_on.end();
}

inline void collectRetrievalContentHashes(const PlanStep& step,
                                          std::unordered_set<std::string>& out) {
    if (step.type != StepType::RETRIEVAL || step.status != StepStatus::SUCCESS) {
        return;
    }
    if (!step.result.is_object() || !step.result.contains("data") ||
        !step.result["data"].is_object()) {
        return;
    }
    const auto& data = step.result["data"];
    if (!data.contains("chunks") || !data["chunks"].is_array()) {
        return;
    }
    for (const auto& chunk : data["chunks"]) {
        if (!chunk.is_object())
            continue;
        const std::string content = chunk.value("content", "");
        if (content.empty())
            continue;
        out.insert(Thoth::sha256Hex(content));
    }
}

/**
 * True when the recovery retrieval retained at least one content hash that
 * was not already present on an earlier successful retrieval.
 */
inline bool recoveryRetrievalAddsNewContent(const Plan& plan) {
    const std::string recovery_id = plan.information_gap_recovery_retrieval_step_id;
    if (recovery_id.empty())
        return false;
    std::unordered_set<std::string> prior;
    std::unordered_set<std::string> recovered;
    for (const auto& step : plan.steps) {
        if (step.step_id == recovery_id) {
            collectRetrievalContentHashes(step, recovered);
        } else {
            collectRetrievalContentHashes(step, prior);
        }
    }
    for (const auto& hash : recovered) {
        if (!prior.count(hash))
            return true;
    }
    return false;
}

inline bool recoveryAddedNewContentRecordedFalse(const nlohmann::json& capture) {
    const auto* env = envelopeIfPresent(capture);
    if (!env || !env->contains("recovery_added_new_content"))
        return false;
    return (*env)["recovery_added_new_content"].is_boolean() &&
           !(*env)["recovery_added_new_content"].get<bool>();
}

} // namespace InformationGapRecovery
} // namespace Thoth
