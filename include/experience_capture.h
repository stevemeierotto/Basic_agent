/*
 * Copyright (c) 2026 Steve Meierotto
 *
 * Thoth — EGAR Stage 1 experience capture helpers
 *
 * Additive observed-capture helpers for Trajectory / Plan JSON envelopes.
 * Does not create a parallel episode store or schema migration.
 *
 * Licensed under the MIT License (see LICENSE in project root)
 */

#pragma once

#include "alp_sha256.h"
#include "json.hpp"
#include "plan.h"
#include "planner_injection_config.h"
#include "plan_reuse_config.h"
#include "trajectory.h"

#include <optional>
#include <string>

namespace Thoth {
namespace ExperienceCapture {

/** One prompt-delivered evidence reference into a prior RETRIEVAL RecordedStep. */
inline nlohmann::json makeIncludedEvidenceRef(const std::string& source_step_id,
                                              const std::string& content_sha256,
                                              const std::string& file,
                                              int chunk_index) {
    nlohmann::json ref = {
        {"source_step_id", source_step_id},
        {"content_sha256", content_sha256},
        {"chunk_index", chunk_index},
    };
    if (!file.empty()) {
        ref["file"] = file;
    }
    return ref;
}

/**
 * Resolve an included_evidence ref against trajectory_json alone.
 * Returns matching chunk content when source_step_id + sha256 (and optional
 * chunk_index) locate a RETRIEVAL step chunk. Empty optional on miss.
 */
inline std::optional<std::string> resolveIncludedEvidenceContent(
    const nlohmann::json& trajectory_json,
    const nlohmann::json& evidence_ref) {
    if (!trajectory_json.is_object() || !evidence_ref.is_object()) {
        return std::nullopt;
    }
    const std::string source_step_id = evidence_ref.value("source_step_id", "");
    const std::string want_sha = evidence_ref.value("content_sha256", "");
    if (source_step_id.empty() || want_sha.empty()) {
        return std::nullopt;
    }
    const bool has_index = evidence_ref.contains("chunk_index")
        && evidence_ref["chunk_index"].is_number_integer();
    const int want_index = has_index ? evidence_ref["chunk_index"].get<int>() : -1;

    if (!trajectory_json.contains("steps") || !trajectory_json["steps"].is_array()) {
        return std::nullopt;
    }
    for (const auto& step_j : trajectory_json["steps"]) {
        if (!step_j.is_object()) {
            continue;
        }
        if (step_j.value("step_id", "") != source_step_id) {
            continue;
        }
        if (!step_j.contains("result") || !step_j["result"].is_object()) {
            return std::nullopt;
        }
        const auto& result = step_j["result"];
        if (!result.contains("data") || !result["data"].is_object()) {
            return std::nullopt;
        }
        const auto& data = result["data"];
        if (!data.contains("chunks") || !data["chunks"].is_array()) {
            return std::nullopt;
        }
        const auto& chunks = data["chunks"];
        if (has_index) {
            if (want_index < 0 || static_cast<std::size_t>(want_index) >= chunks.size()) {
                return std::nullopt;
            }
            const auto& chunk = chunks[static_cast<std::size_t>(want_index)];
            if (!chunk.is_object()) {
                return std::nullopt;
            }
            const std::string content = chunk.value("content", "");
            if (content.empty() || Thoth::sha256Hex(content) != want_sha) {
                return std::nullopt;
            }
            return content;
        }
        for (const auto& chunk : chunks) {
            if (!chunk.is_object()) {
                continue;
            }
            const std::string content = chunk.value("content", "");
            if (!content.empty() && Thoth::sha256Hex(content) == want_sha) {
                return content;
            }
        }
        return std::nullopt;
    }
    return std::nullopt;
}

struct PlannerSelectionSnapshot {
    bool strategy_selected = false;
    std::string strategy_id;
    float strategy_similarity = 0.0f;
    std::size_t strategy_selected_bytes = 0;

    bool trajectory_selected = false;
    std::string trajectory_id;
    bool include_prior_synthesis = false;
    std::string lesson_role;
    float trajectory_success_score = 0.0f;
    std::size_t trajectory_selected_bytes = 0;

    bool plan_reuse_selected = false;
    std::size_t plan_reuse_selected_bytes = 0;
};

/**
 * Observed planner context: selected vs delivered, plus inference delivery.
 * Assembled experience (present in final prompt) is distinct from successful
 * model inference (plan_origin == model).
 */
inline nlohmann::json buildObservedPlannerContext(
    const PlannerSelectionSnapshot& selected,
    const PlannerPromptMetrics& metrics,
    const std::string& plan_origin) {
    const bool experience_dropped = metrics.experience_dropped || metrics.core_exceeds_budget;
    const bool strategy_delivered = selected.strategy_selected && !experience_dropped;
    const bool trajectory_delivered = selected.trajectory_selected && !experience_dropped;
    const bool plan_reuse_delivered = selected.plan_reuse_selected && !experience_dropped;
    const bool experience_assembled =
        (selected.strategy_selected || selected.trajectory_selected || selected.plan_reuse_selected)
        && !experience_dropped;
    const bool model_inference_succeeded = (plan_origin == "model");

    nlohmann::json selected_j = {
        {"strategy_selected", selected.strategy_selected},
        {"trajectory_selected", selected.trajectory_selected},
        {"plan_reuse_selected", selected.plan_reuse_selected},
        {"strategy_selected_bytes", selected.strategy_selected_bytes},
        {"trajectory_selected_bytes", selected.trajectory_selected_bytes},
        {"plan_reuse_selected_bytes", selected.plan_reuse_selected_bytes},
    };
    if (selected.strategy_selected) {
        selected_j["strategy_id"] = selected.strategy_id;
        selected_j["strategy_similarity"] = selected.strategy_similarity;
    }
    if (selected.trajectory_selected) {
        selected_j["trajectory_id"] = selected.trajectory_id;
        selected_j["include_prior_synthesis"] = selected.include_prior_synthesis;
        selected_j["lesson_role"] = selected.lesson_role;
        selected_j["trajectory_success_score"] = selected.trajectory_success_score;
    }

    nlohmann::json delivered_j = {
        {"experience_dropped", metrics.experience_dropped},
        {"core_exceeds_budget", metrics.core_exceeds_budget},
        {"strategy_delivered", strategy_delivered},
        {"trajectory_delivered", trajectory_delivered},
        {"plan_reuse_delivered", plan_reuse_delivered},
        {"strategy_bytes", metrics.strategy_bytes},
        {"trajectory_bytes", metrics.trajectory_bytes},
        {"plan_reuse_bytes", metrics.plan_reuse_bytes},
        {"total_bytes", metrics.total_bytes},
        {"rules_bytes", metrics.rules_bytes},
        {"schema_bytes", metrics.schema_bytes},
        {"goal_bytes", metrics.goal_bytes},
    };

    nlohmann::json inference_j = {
        {"experience_assembled_into_prompt", experience_assembled},
        {"model_inference_succeeded", model_inference_succeeded},
        {"plan_origin", plan_origin},
    };

    return {
        {"selected", std::move(selected_j)},
        {"delivered", std::move(delivered_j)},
        {"inference_delivery", std::move(inference_j)},
    };
}

inline void attachObservedPlannerContext(Plan& plan,
                                         const PlannerSelectionSnapshot& selected,
                                         const PlannerPromptMetrics& metrics) {
    nlohmann::json cap = plan.experience_capture.is_object()
        ? plan.experience_capture
        : nlohmann::json::object();
    cap["observed_planner_context"] =
        buildObservedPlannerContext(selected, metrics, plan.plan_origin);
    plan.experience_capture = std::move(cap);
    plan.experience_capture_present = true;
}

inline nlohmann::json buildReflectionObserved(float trigger_score,
                                              int cycle,
                                              const std::string& predecessor_plan_id) {
    return {
        {"triggered", true},
        {"trigger_score", trigger_score},
        {"threshold", Thoth::Reflection::kScoreThreshold},
        {"cycle", cycle},
        {"predecessor_plan_id", predecessor_plan_id},
        // successor_plan_id intentionally absent (forward-only linkage)
    };
}

inline nlohmann::json buildMechanicalCompletion(PlanStatus final_status, float success_score) {
    return {
        {"kind", "mechanical"},
        {"final_status", static_cast<int>(final_status)},
        {"success_score", success_score},
        // verified_outcome omitted — no verifier in Stage 1
    };
}

inline void stampTrajectoryHistoryCapture(Trajectory& trajectory,
                                          const Plan& plan,
                                          float success_score,
                                          bool reflection_handoff,
                                          int reflection_cycle) {
    nlohmann::json cap = trajectory.capture.is_object() ? trajectory.capture
                                                        : nlohmann::json::object();
    if (plan.experience_capture_present && plan.experience_capture.is_object()) {
        for (auto it = plan.experience_capture.begin(); it != plan.experience_capture.end(); ++it) {
            cap[it.key()] = it.value();
        }
    }
    // Stage 2: durable intent-scaffold provenance on the final trajectory capture
    // envelope (also retained on plan_initial / plan_json via Plan serde).
    if (plan.intent_scaffold_present && plan.intent_scaffold.is_object()) {
        cap["intent_scaffold"] = plan.intent_scaffold;
    }
    cap["mechanical_completion"] =
        buildMechanicalCompletion(plan.status, success_score);
    if (reflection_handoff) {
        cap["reflection_observed"] =
            buildReflectionObserved(success_score, reflection_cycle, plan.plan_id);
    }
    trajectory.capture = std::move(cap);
    trajectory.capture_present = true;
}

inline void attachSuccessorPredecessorLinks(Plan& successor_plan,
                                            Trajectory& successor_trajectory,
                                            const std::string& predecessor_plan_id,
                                            const std::string& predecessor_trajectory_id) {
    nlohmann::json cap = successor_plan.experience_capture.is_object()
        ? successor_plan.experience_capture
        : nlohmann::json::object();
    cap["predecessor_plan_id"] = predecessor_plan_id;
    cap["predecessor_trajectory_id"] = predecessor_trajectory_id;
    successor_plan.experience_capture = cap;
    successor_plan.experience_capture_present = true;

    nlohmann::json tcap = successor_trajectory.capture.is_object()
        ? successor_trajectory.capture
        : nlohmann::json::object();
    if (successor_plan.experience_capture.contains("observed_planner_context")) {
        tcap["observed_planner_context"] =
            successor_plan.experience_capture["observed_planner_context"];
    }
    tcap["predecessor_plan_id"] = predecessor_plan_id;
    tcap["predecessor_trajectory_id"] = predecessor_trajectory_id;
    successor_trajectory.capture = std::move(tcap);
    successor_trajectory.capture_present = true;
    successor_trajectory.plan_initial = successor_plan;
}

} // namespace ExperienceCapture
} // namespace Thoth
