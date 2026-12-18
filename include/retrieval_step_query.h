/*
 * Copyright (c) 2026 Steve Meierotto
 *
 * Thoth — RETRIEVAL payload helpers for dense / goal- / requirement-directed
 * modes and optional query resolution from explicitly listed LLM dependencies.
 *
 * Licensed under the MIT License (see LICENSE in the project root)
 */
#pragma once

#include "json.hpp"
#include "plan.h"
#include "retrieval_config.h"

#include <algorithm>
#include <cctype>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace Thoth {
namespace RetrievalStepQuery {

inline constexpr const char* kModeDenseQuery = "dense_query";
inline constexpr const char* kModeGoalDirected = "goal_directed";
inline constexpr const char* kModeRequirementDirected = "requirement_directed";

inline constexpr const char* kProvenancePayload = "payload";
inline constexpr const char* kProvenanceDependsOn = "depends_on";
inline constexpr const char* kProvenanceDependsOnFallback = "depends_on_fallback_payload";

enum class RetrievalMode {
    /** Payload omitted retrieval_mode — resolve via pipeline config, then dense. */
    Unspecified,
    DenseQuery,
    GoalDirected,
    RequirementDirected
};

/** Minimal prior-step view for dependency query resolution (matches PriorStepContext). */
struct PriorStepView {
    std::string step_id;
    int step_type = 0;
    nlohmann::json result;
};

struct EffectiveQuery {
    std::string query;
    RetrievalMode mode = RetrievalMode::Unspecified;
    /** Empty when mode is Unspecified (missing payload field). */
    std::string mode_string;
    bool query_from_depends_on = false;
    std::string provenance = kProvenancePayload;
    std::string source_dependency;  // LLM step_id when provenance is depends_on
    bool suppress_directional = false;
    /**
     * Unspecified when payload omits retrieval_mode (config then dense).
     * Explicit dense_query / goal_directed / requirement_directed override config.
     */
    RetrievalRankingKind ranking_kind = RetrievalRankingKind::Unspecified;
};

inline std::string trimCopy(std::string s) {
    auto notSpace = [](unsigned char c) { return !std::isspace(c); };
    s.erase(s.begin(), std::find_if(s.begin(), s.end(), notSpace));
    s.erase(std::find_if(s.rbegin(), s.rend(), notSpace).base(), s.end());
    return s;
}

inline bool payloadQueryFromDependsOn(const nlohmann::json& payload) {
    if (!payload.is_object() || !payload.contains("query_from_depends_on")) {
        return false;
    }
    const auto& v = payload["query_from_depends_on"];
    if (v.is_boolean()) {
        return v.get<bool>();
    }
    if (v.is_string()) {
        const std::string s = trimCopy(v.get<std::string>());
        return s == "true" || s == "1";
    }
    return false;
}

/** True when prefetch would race dependency-authored query text. */
inline bool blocksRetrievalPrefetch(const PlanStep& step) {
    return step.type == StepType::RETRIEVAL && payloadQueryFromDependsOn(step.payload);
}

inline RetrievalRankingKind rankingKindFromMode(RetrievalMode mode) {
    switch (mode) {
        case RetrievalMode::GoalDirected:
            return RetrievalRankingKind::GoalDirected;
        case RetrievalMode::RequirementDirected:
            return RetrievalRankingKind::RequirementDirected;
        case RetrievalMode::DenseQuery:
            return RetrievalRankingKind::DenseQuery;
        case RetrievalMode::Unspecified:
        default:
            return RetrievalRankingKind::Unspecified;
    }
}

/**
 * Parse retrieval_mode from payload.
 * Missing or empty field → Unspecified (config then dense; not the same as
 * explicit dense_query).
 * Unknown strings fail validation (plan time) / runtime → Unspecified.
 */
inline bool parseRetrievalMode(const nlohmann::json& payload,
                               RetrievalMode& mode_out,
                               std::string& mode_string_out,
                               std::string& error_out) {
    mode_out = RetrievalMode::Unspecified;
    mode_string_out.clear();
    error_out.clear();
    if (!payload.is_object() || !payload.contains("retrieval_mode")) {
        return true;
    }
    if (!payload["retrieval_mode"].is_string()) {
        error_out = "retrieval_mode must be a string";
        return false;
    }
    const std::string raw = trimCopy(payload["retrieval_mode"].get<std::string>());
    if (raw.empty()) {
        // Empty string ≡ omitted for resolution purposes.
        mode_out = RetrievalMode::Unspecified;
        mode_string_out.clear();
        return true;
    }
    if (raw == kModeDenseQuery) {
        mode_out = RetrievalMode::DenseQuery;
        mode_string_out = kModeDenseQuery;
        return true;
    }
    if (raw == kModeGoalDirected) {
        mode_out = RetrievalMode::GoalDirected;
        mode_string_out = kModeGoalDirected;
        return true;
    }
    if (raw == kModeRequirementDirected) {
        mode_out = RetrievalMode::RequirementDirected;
        mode_string_out = kModeRequirementDirected;
        return true;
    }
    error_out = "Unknown retrieval_mode '" + raw + "'";
    return false;
}

inline std::string payloadStaticQuery(const PlanStep& step) {
    if (step.payload.is_object()) {
        const std::string q = trimCopy(step.payload.value("query", ""));
        if (!q.empty()) {
            return q;
        }
    }
    return trimCopy(step.description);
}

inline std::string extractLlmResponseText(const PriorStepView& prior) {
    if (static_cast<StepType>(prior.step_type) != StepType::LLM) {
        return {};
    }
    if (!prior.result.contains("data") || !prior.result["data"].is_object()) {
        return {};
    }
    const auto& data = prior.result["data"];
    if (!data.contains("response") || !data["response"].is_string()) {
        return {};
    }
    return trimCopy(data["response"].get<std::string>());
}

/**
 * Resolve the runtime retrieval query. Dynamic text comes only from successful
 * LLM steps that appear in this step's depends_on (explicit reference). No
 * heuristic rewriting of the LLM response text.
 */
inline EffectiveQuery resolveEffectiveQuery(
    const PlanStep& step,
    const std::vector<PriorStepView>& prior_steps) {
    EffectiveQuery out;
    out.query = payloadStaticQuery(step);
    out.query_from_depends_on = payloadQueryFromDependsOn(step.payload);

    std::string mode_err;
    if (!parseRetrievalMode(step.payload, out.mode, out.mode_string, mode_err)) {
        // Runtime: unknown mode → Unspecified (config then dense; validator rejects
        // at plan time).
        out.mode = RetrievalMode::Unspecified;
        out.mode_string.clear();
    }
    // Only explicit modes force suppress here; Unspecified defers to resolved kind.
    out.suppress_directional = (out.mode == RetrievalMode::RequirementDirected
                                || out.mode == RetrievalMode::DenseQuery);
    out.ranking_kind = rankingKindFromMode(out.mode);
    out.provenance = kProvenancePayload;

    if (!out.query_from_depends_on || step.depends_on.empty()) {
        return out;
    }

    std::unordered_map<std::string, const PriorStepView*> by_id;
    for (const auto& prior : prior_steps) {
        by_id[prior.step_id] = &prior;
    }

    // Dependency order: last successful referenced LLM response wins (planner
    // may chain formulate-requirement as the final listed LLM dependency).
    std::string chosen_text;
    std::string chosen_id;
    for (const auto& dep_id : step.depends_on) {
        const auto it = by_id.find(dep_id);
        if (it == by_id.end()) {
            continue;
        }
        const PriorStepView& prior = *it->second;
        const std::string text = extractLlmResponseText(prior);
        if (text.empty()) {
            continue;
        }
        chosen_text = text;
        chosen_id = prior.step_id;
    }

    if (!chosen_text.empty()) {
        out.query = chosen_text;
        out.provenance = kProvenanceDependsOn;
        out.source_dependency = chosen_id;
    } else {
        out.provenance = kProvenanceDependsOnFallback;
    }
    return out;
}

inline nlohmann::json provenanceToJson(const EffectiveQuery& eq) {
    return nlohmann::json{
        {"retrieval_mode", eq.mode_string},
        {"effective_query", eq.query},
        {"query_from_depends_on", eq.query_from_depends_on},
        {"query_provenance", eq.provenance},
        {"query_source_dependency", eq.source_dependency}};
}

/**
 * Plan-time validation for optional retrieval payload fields.
 * Returns false and sets reason on failure. Missing optional fields are OK.
 */
inline bool validateRetrievalPayloadFields(const Plan& plan, std::string& reason) {
    std::unordered_map<std::string, const PlanStep*> by_id;
    for (const auto& step : plan.steps) {
        if (!step.step_id.empty()) {
            by_id[step.step_id] = &step;
        }
    }

    for (const auto& step : plan.steps) {
        if (step.type != StepType::RETRIEVAL) {
            continue;
        }
        if (!step.payload.is_object()) {
            continue;
        }

        RetrievalMode mode = RetrievalMode::Unspecified;
        std::string mode_string;
        std::string mode_err;
        if (!parseRetrievalMode(step.payload, mode, mode_string, mode_err)) {
            reason = "RETRIEVAL step '" + step.step_id + "': " + mode_err;
            return false;
        }

        if (step.payload.contains("query_from_depends_on")
            && !step.payload["query_from_depends_on"].is_boolean()
            && !step.payload["query_from_depends_on"].is_string()) {
            reason = "RETRIEVAL step '" + step.step_id
                + "': query_from_depends_on must be a boolean";
            return false;
        }

        if (!payloadQueryFromDependsOn(step.payload)) {
            continue;
        }
        if (step.depends_on.empty()) {
            reason = "RETRIEVAL step '" + step.step_id
                + "': query_from_depends_on requires nonempty depends_on";
            return false;
        }

        bool has_llm_dep = false;
        for (const auto& dep_id : step.depends_on) {
            const auto it = by_id.find(dep_id);
            if (it == by_id.end()) {
                reason = "RETRIEVAL step '" + step.step_id
                    + "': query_from_depends_on references unknown depends_on '"
                    + dep_id + "'";
                return false;
            }
            if (it->second->type == StepType::LLM) {
                has_llm_dep = true;
            }
        }
        if (!has_llm_dep) {
            reason = "RETRIEVAL step '" + step.step_id
                + "': query_from_depends_on requires at least one LLM dependency";
            return false;
        }
        (void)mode;
    }
    return true;
}

}  // namespace RetrievalStepQuery
}  // namespace Thoth
