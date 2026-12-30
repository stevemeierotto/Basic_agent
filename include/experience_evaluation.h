/*
 * Copyright (c) 2026 Steve Meierotto
 *
 * Thoth — EGAR Stage 2 experience evaluation helpers
 *
 * Additive capture.evaluation on Trajectory envelopes.
 *
 * Four distinct judgments (do not conflate):
 *   - mechanical completion (Stage 1 stamp / success_score) — not written here
 *   - outcome_quality — quality of the episode result artifact
 *   - learning_value — reuse value for future episodes
 *   - goal_satisfaction — whether the original goal is satisfied
 * Positive outcome_quality does not imply goal_satisfaction.
 * Negative outcome_quality / goal_satisfaction do not imply executive action here
 * (Slice A: evaluation only; no lifecycle / reflection / strategy changes).
 *
 * Provisional goal_progress (same infer call): unresolved_reason,
 * further_reasoning_productive, next_action_or_blocker, next_capability,
 * next_tool — model assessments only. next_capability is a closed identifier
 * (retrieval|llm|tool|external|none); next_tool is required when capability is
 * tool. Progress fields are read only from the top-level infer JSON object;
 * misplaced nested copies must not become affirmative continuation signals.
 *
 * Observe-only: after a successful autonomous infer merge, nonempty
 * unresolved_reason may be projected into capture.information_requirements
 * (see information_requirement.h). That envelope records post-attempt Stage 2
 * assessment only — not spontaneous in-episode recognition. No lifecycle
 * transitions beyond provisional; no invented justification / decisions /
 * epistemic_class. Projection does not change continuation, retrieval, or
 * EGAR promotion.
 *
 * Deferred: active answer-time / goal-confidence estimator (CM1 remains
 * estimator_status=none_active). No CM2. Surprise learning from prior
 * confidence awaits a durable prior signal.
 *
 * Licensed under the MIT License (see LICENSE in project root)
 */

#pragma once

#include "alp_sha256.h"
#include "cm1_telemetry.h"
#include "config.h"
#include "experience_capture.h"
#include "generation_call.h"
#include "information_requirement.h"
#include "json.hpp"
#include "trajectory.h"

#include <chrono>
#include <cstdint>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

namespace Thoth {
namespace ExperienceEvaluation {

inline constexpr int kSchemaVersion = 3;

/**
 * Application character budget for autonomous evaluation prompts.
 * Reuses the synthesis fill-until-budget floor (Config::synthesis_max_context_chars
 * when provided; otherwise this minimum). Core is never truncated; optional
 * body competes for the remainder (planner/synthesis pattern).
 */
inline constexpr std::size_t kEvalMinBudgetChars = 8192;

inline std::int64_t nowMs() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

inline std::size_t resolveEvalBudgetChars(const Config* config) {
    if (config && config->synthesis_max_context_chars > 0) {
        return static_cast<std::size_t>(config->synthesis_max_context_chars);
    }
    return kEvalMinBudgetChars;
}

inline nlohmann::json makeUnevaluatedAxis() {
    return {
        {"status", "unevaluated"},
        {"polarity", "unknown"},
        {"confidence", "none"},
        {"verified", false},
        {"verified_conflict", false},
        {"provenance", {{"kind", "none"}, {"refs", nlohmann::json::array()}}},
        {"updated_at_ms", 0},
    };
}

/** Closed next_capability values (must match AssessmentContinuation allowlist). */
inline bool normalizeNextCapability(const std::string& raw, std::string& out) {
    if (raw == "retrieval" || raw == "llm" || raw == "tool" || raw == "external"
        || raw == "none") {
        out = raw;
        return true;
    }
    return false;
}

/** Provisional narrative + structured capability fields for unresolved goals. */
inline nlohmann::json makeUnevaluatedGoalProgress() {
    return {
        {"status", "unevaluated"},
        {"unresolved_reason", ""},
        {"further_reasoning_productive", "unknown"},
        {"next_action_or_blocker", ""},
        {"next_capability", ""},
        {"next_tool", ""},
        {"provenance", {{"kind", "none"}, {"refs", nlohmann::json::array()}}},
        {"updated_at_ms", 0},
    };
}

inline nlohmann::json snapshotAxis(const nlohmann::json& axis) {
    return axis.is_object() ? axis : makeUnevaluatedAxis();
}

inline nlohmann::json snapshotGoalProgress(const nlohmann::json& progress) {
    return progress.is_object() ? progress : makeUnevaluatedGoalProgress();
}

inline bool historyHasEvidenceKey(const nlohmann::json& evaluation, const std::string& key) {
    if (key.empty() || !evaluation.is_object()) return false;
    if (!evaluation.contains("history") || !evaluation["history"].is_array()) return false;
    for (const auto& entry : evaluation["history"]) {
        if (entry.is_object() && entry.value("evidence_key", "") == key) return true;
    }
    return false;
}

inline nlohmann::json ensureEvaluationObject(nlohmann::json capture) {
    if (!capture.is_object()) capture = nlohmann::json::object();
    if (!capture.contains("evaluation") || !capture["evaluation"].is_object()) {
        capture["evaluation"] = {
            {"schema_version", kSchemaVersion},
            {"outcome_quality", makeUnevaluatedAxis()},
            {"learning_value", makeUnevaluatedAxis()},
            {"goal_satisfaction", makeUnevaluatedAxis()},
            {"goal_progress", makeUnevaluatedGoalProgress()},
            {"history", nlohmann::json::array()},
        };
    } else {
        auto& ev = capture["evaluation"];
        // Keep legacy schema_version if present; bump only when missing.
        if (!ev.contains("schema_version")) ev["schema_version"] = kSchemaVersion;
        if (!ev.contains("outcome_quality") || !ev["outcome_quality"].is_object()) {
            ev["outcome_quality"] = makeUnevaluatedAxis();
        }
        if (!ev.contains("learning_value") || !ev["learning_value"].is_object()) {
            ev["learning_value"] = makeUnevaluatedAxis();
        }
        if (!ev.contains("goal_satisfaction") || !ev["goal_satisfaction"].is_object()) {
            ev["goal_satisfaction"] = makeUnevaluatedAxis();
        }
        if (!ev.contains("goal_progress") || !ev["goal_progress"].is_object()) {
            ev["goal_progress"] = makeUnevaluatedGoalProgress();
        }
        if (!ev.contains("history") || !ev["history"].is_array()) {
            ev["history"] = nlohmann::json::array();
        }
    }
    return capture;
}

/** Initial envelope: axes unevaluated. Does not use mechanical success. */
inline void stampInitialUnevaluated(Trajectory& trajectory, std::int64_t at_ms = 0) {
    if (at_ms <= 0) at_ms = nowMs();
    nlohmann::json capture =
        trajectory.capture_present && trajectory.capture.is_object() ? trajectory.capture
                                                                     : nlohmann::json::object();
    capture = ensureEvaluationObject(std::move(capture));
    auto& ev = capture["evaluation"];
    const std::string evidence_key =
        "history_store:" + (trajectory.trajectory_id.empty() ? std::string("unknown")
                                                             : trajectory.trajectory_id);
    if (!historyHasEvidenceKey(ev, evidence_key)) {
        ev["history"].push_back({
            {"at_ms", at_ms},
            {"trigger", "history_store"},
            {"evidence_key", evidence_key},
            {"actor", "executive"},
            {"outcome_quality", snapshotAxis(ev["outcome_quality"])},
            {"learning_value", snapshotAxis(ev["learning_value"])},
            {"goal_satisfaction", snapshotAxis(ev["goal_satisfaction"])},
            {"goal_progress", snapshotGoalProgress(ev["goal_progress"])},
            {"evidence_refs", nlohmann::json::array()},
        });
    }
    trajectory.capture = std::move(capture);
    trajectory.capture_present = true;
}

inline bool normalizePolarity(const std::string& raw, std::string& out) {
    if (raw == "positive" || raw == "negative" || raw == "mixed" || raw == "unknown") {
        out = raw;
        return true;
    }
    return false;
}

inline bool normalizeConfidence(const std::string& raw, std::string& out) {
    if (raw == "none" || raw == "low" || raw == "medium" || raw == "high") {
        out = raw;
        return true;
    }
    return false;
}

inline bool normalizeFurtherReasoningProductive(const std::string& raw, std::string& out) {
    if (raw == "yes" || raw == "no" || raw == "unclear" || raw == "unknown") {
        out = raw;
        return true;
    }
    return false;
}

/** factual_bin is CM1 1..10. Mid-range bins are a genuine mixed outcome (one assessment). */
inline std::string polarityFromFactualBin(int factual_bin) {
    if (factual_bin >= 7) return "positive";
    if (factual_bin >= 4) return "mixed";
    if (factual_bin >= 1) return "negative";
    return "unknown";
}

inline std::string polarityFromUserFeedback(const Cm1UserFeedback& fb) {
    if (fb.thumbs_status == "up") return "positive";
    if (fb.thumbs_status == "down") return "negative";
    if (fb.quality_rating_status == "present") {
        if (fb.quality_rating >= 7) return "positive";
        if (fb.quality_rating <= 4) return "negative";
        return "mixed";
    }
    return "unknown";
}

inline bool userFeedbackHasLearningSignal(const Cm1UserFeedback& fb) {
    if (fb.thumbs_status == "up" || fb.thumbs_status == "down") return true;
    if (fb.quality_rating_status == "present") return true;
    return !fb.explanation.empty();
}

struct AxisUpdate {
    bool apply = false;
    nlohmann::json axis = makeUnevaluatedAxis();
};

inline nlohmann::json collectProvenanceRefIds(const nlohmann::json& axis, const std::string& type) {
    nlohmann::json ids = nlohmann::json::array();
    if (!axis.is_object() || !axis.contains("provenance")) return ids;
    const auto& prov = axis["provenance"];
    if (!prov.is_object() || !prov.contains("refs") || !prov["refs"].is_array()) return ids;
    for (const auto& ref : prov["refs"]) {
        if (ref.is_object() && ref.value("type", "") == type) {
            ids.push_back(ref.value("id", ""));
        }
    }
    return ids;
}

/**
 * Merge one evidence-driven update. Idempotent on evidence_key.
 * Preserves verified outcome_quality latest when incoming is non-verified.
 * Contradictory verified assessments: latest = most recent verified polarity;
 * sets verified_conflict (does NOT invent polarity=mixed for the conflict).
 * Genuine mixed remains polarity=mixed from a single assessment.
 */
inline bool mergeEvaluationUpdate(nlohmann::json& capture,
                                  const std::string& trigger,
                                  const std::string& evidence_key,
                                  const std::string& actor,
                                  const AxisUpdate& outcome,
                                  const AxisUpdate& learning,
                                  const nlohmann::json& evidence_refs,
                                  std::int64_t at_ms = 0,
                                  const AxisUpdate& goal_satisfaction = {},
                                  const nlohmann::json& goal_progress = nlohmann::json()) {
    if (evidence_key.empty()) return false;
    if (at_ms <= 0) at_ms = nowMs();
    capture = ensureEvaluationObject(std::move(capture));
    auto& ev = capture["evaluation"];
    if (historyHasEvidenceKey(ev, evidence_key)) {
        return false;
    }

    nlohmann::json history_outcome = snapshotAxis(ev["outcome_quality"]);
    nlohmann::json history_learning = snapshotAxis(ev["learning_value"]);
    nlohmann::json history_goal = snapshotAxis(ev["goal_satisfaction"]);
    nlohmann::json history_progress = snapshotGoalProgress(ev["goal_progress"]);

    if (outcome.apply) {
        history_outcome = outcome.axis;
        const bool incoming_verified =
            outcome.axis.value("verified", false) && outcome.axis.value("status", "") != "unevaluated";
        const bool current_verified = ev["outcome_quality"].value("verified", false);
        if (incoming_verified && current_verified) {
            const std::string cur_pol = ev["outcome_quality"].value("polarity", "unknown");
            const std::string in_pol = outcome.axis.value("polarity", "unknown");
            nlohmann::json latest = outcome.axis;
            if (cur_pol != in_pol && cur_pol != "unknown" && in_pol != "unknown") {
                latest["verified_conflict"] = true;
                nlohmann::json conflict_keys = nlohmann::json::array();
                // Prefer explicit evidence keys when present on provenance refs.
                for (const auto& id : collectProvenanceRefIds(ev["outcome_quality"], "label_id")) {
                    if (id.is_string() && !id.get<std::string>().empty()) {
                        conflict_keys.push_back("label:" + id.get<std::string>());
                    }
                }
                conflict_keys.push_back(evidence_key);
                latest["conflicting_evidence_keys"] = conflict_keys;
            } else {
                latest["verified_conflict"] = false;
                latest.erase("conflicting_evidence_keys");
            }
            ev["outcome_quality"] = std::move(latest);
        } else if (incoming_verified || !current_verified) {
            nlohmann::json latest = outcome.axis;
            if (!latest.contains("verified_conflict")) latest["verified_conflict"] = false;
            ev["outcome_quality"] = std::move(latest);
        }
        // else: keep verified latest; history still records conflicting non-verified
    }
    if (learning.apply) {
        history_learning = learning.axis;
        ev["learning_value"] = learning.axis;
    }
    if (goal_satisfaction.apply) {
        // Model / provisional only in Slice A — never treat as verified executive truth.
        history_goal = goal_satisfaction.axis;
        ev["goal_satisfaction"] = goal_satisfaction.axis;
    }
    if (goal_progress.is_object() && goal_progress.value("status", "") == "provisional") {
        history_progress = goal_progress;
        ev["goal_progress"] = goal_progress;
    }

    ev["history"].push_back({
        {"at_ms", at_ms},
        {"trigger", trigger},
        {"evidence_key", evidence_key},
        {"actor", actor},
        {"outcome_quality", history_outcome},
        {"learning_value", history_learning},
        {"goal_satisfaction", history_goal},
        {"goal_progress", history_progress},
        {"evidence_refs", evidence_refs.is_array() ? evidence_refs : nlohmann::json::array()},
    });
    return true;
}

inline AxisUpdate axisFromModelAssessment(const nlohmann::json& piece, std::int64_t at_ms) {
    AxisUpdate out;
    if (!piece.is_object()) return out;
    std::string polarity;
    std::string confidence;
    if (!normalizePolarity(piece.value("polarity", ""), polarity)) return out;
    if (!normalizeConfidence(piece.value("confidence", ""), confidence)) return out;
    if (confidence == "none") confidence = "low";
    out.apply = true;
    out.axis = {
        {"status", "provisional"},
        {"polarity", polarity},
        {"confidence", confidence},
        {"verified", false},
        {"verified_conflict", false},
        {"provenance",
         {{"kind", "model_assessment"},
          {"refs", nlohmann::json::array()},
          {"rationale", piece.value("rationale", "")}}},
        {"updated_at_ms", at_ms},
    };
    return out;
}

/**
 * Parse provisional goal_progress from the same autonomous-infer JSON object.
 * Returns empty object when no usable fields are present (caller must not merge).
 *
 * Top-level only: unresolved_reason, further_reasoning_productive,
 * next_action_or_blocker, next_capability, and next_tool are read exclusively
 * from the root object. Nested copies (e.g. under goal_satisfaction) are ignored
 * so misplaced or malformed progress fields cannot become affirmative
 * continuation signals. Malformed (non-string) capability/tool/productive values
 * reject the entire progress object (fail closed).
 */
inline nlohmann::json goalProgressFromModelAssessment(const nlohmann::json& parsed,
                                                      std::int64_t at_ms) {
    if (!parsed.is_object()) return nlohmann::json();
    // Reject non-string top-level productive / capability / tool values.
    auto rejectNonString = [&](const char* key) {
        return parsed.contains(key) && !parsed[key].is_string() && !parsed[key].is_null();
    };
    if (rejectNonString("further_reasoning_productive")
        || rejectNonString("next_capability") || rejectNonString("next_tool")
        || rejectNonString("next_action_or_blocker")
        || rejectNonString("unresolved_reason")) {
        return nlohmann::json();
    }
    const std::string unresolved =
        parsed.contains("unresolved_reason") && parsed["unresolved_reason"].is_string()
            ? parsed["unresolved_reason"].get<std::string>()
            : "";
    const std::string next_action =
        parsed.contains("next_action_or_blocker") && parsed["next_action_or_blocker"].is_string()
            ? parsed["next_action_or_blocker"].get<std::string>()
            : "";
    std::string productive = "unknown";
    const bool has_productive_key = parsed.contains("further_reasoning_productive")
        && parsed["further_reasoning_productive"].is_string();
    if (has_productive_key) {
        if (!normalizeFurtherReasoningProductive(
                parsed["further_reasoning_productive"].get<std::string>(), productive)) {
            return nlohmann::json();
        }
    }
    std::string next_capability;
    const bool has_capability_key =
        parsed.contains("next_capability") && parsed["next_capability"].is_string();
    if (has_capability_key) {
        const std::string raw = parsed["next_capability"].get<std::string>();
        if (!raw.empty() && !normalizeNextCapability(raw, next_capability)) {
            // Unknown enum: persist raw for readability; Executive fails closed.
            next_capability = raw;
        } else if (raw.empty()) {
            next_capability.clear();
        }
    }
    const std::string next_tool =
        parsed.contains("next_tool") && parsed["next_tool"].is_string()
            ? parsed["next_tool"].get<std::string>()
            : "";
    if (unresolved.empty() && next_action.empty() && !has_productive_key
        && !has_capability_key && next_tool.empty()) {
        return nlohmann::json();
    }
    return {
        {"status", "provisional"},
        {"unresolved_reason", unresolved},
        {"further_reasoning_productive", productive},
        {"next_action_or_blocker", next_action},
        {"next_capability", next_capability},
        {"next_tool", next_tool},
        {"provenance",
         {{"kind", "model_assessment"}, {"refs", nlohmann::json::array()}}},
        {"updated_at_ms", at_ms},
    };
}

inline bool appendOptional(std::string& body,
                           std::size_t& used,
                           std::size_t body_budget,
                           const std::string& piece,
                           bool& truncated) {
    if (piece.empty()) return true;
    if (used + piece.size() > body_budget) {
        truncated = true;
        return false;
    }
    body += piece;
    used += piece.size();
    return true;
}

struct EvalPromptBuildResult {
    std::string prompt;
    bool core_exceeds_budget = false;
    bool truncated = false;
    std::size_t budget_chars = 0;
    std::size_t core_chars = 0;
    std::size_t body_chars = 0;
};

/**
 * Budgeted autonomous evaluation prompt.
 * Core (instructions, goal, mechanical, schema, prior assessments, CM1 evidence
 * summary) is mandatory. Optional episode body fills remaining budget.
 * If core alone exceeds budget, core_exceeds_budget=true and prompt is still
 * core-only (fail-soft for the caller: skip inference or record failure).
 */
inline EvalPromptBuildResult buildBudgetedEvaluationPrompt(
    const nlohmann::json& trajectory_json,
    std::size_t budget_chars,
    bool learning_reeval_only,
    const nlohmann::json& cm1_evidence_bundle = nlohmann::json::array()) {
    EvalPromptBuildResult result;
    result.budget_chars = budget_chars == 0 ? kEvalMinBudgetChars : budget_chars;

    std::ostringstream core;
    if (learning_reeval_only) {
        core << "You are reevaluating LEARNING VALUE for a Thoth experience episode "
                "given CM1 external evidence and prior assessments.\n"
                "CM1 feedback/labels are EVIDENCE, not the learning_value answer.\n"
                "Consider previous outcome_quality / learning_value / goal_satisfaction "
                "assessments and all listed CM1 evidence, not only the newest event.\n"
                "Mechanical success is NOT learning value.\n"
                "Respond with JSON ONLY:\n"
                "{\"learning_value\":{\"polarity\":\"positive|negative|mixed|unknown\","
                "\"confidence\":\"low|medium|high\",\"rationale\":\"string\"}}\n"
                "Do not claim verification. Do not emit a verified field. "
                "Do not change outcome_quality, goal_satisfaction, or goal_progress fields.\n\n";
    } else {
        core << "You are evaluating a completed Thoth experience episode.\n"
                "Assess these judgments SEPARATELY (do not conflate them):\n"
                "- OUTCOME QUALITY: quality of the produced result as an episode artifact.\n"
                "- LEARNING VALUE: whether this episode teaches something reusable.\n"
                "- GOAL SATISFACTION: whether the ORIGINAL GOAL is satisfied.\n"
                "Mechanical execution success is NOT outcome quality and NOT goal satisfaction.\n"
                "Positive outcome quality does NOT imply goal satisfaction.\n"
                "Also provide provisional progress fields (model assessment only):\n"
                "- unresolved_reason: why the goal remains unresolved (empty if satisfied).\n"
                "- further_reasoning_productive: yes|no|unclear|unknown.\n"
                "- next_action_or_blocker: short narrative next action or blocker "
                "(may be empty when satisfied).\n"
                "- next_capability: closed identifier retrieval|llm|tool|external|none "
                "(empty when satisfied / no next step).\n"
                "- next_tool: registered tool name when next_capability is tool; else empty.\n"
                "These progress fields are provisional; they do not authorize another attempt.\n"
                "next_capability must name the cognitive step kind, not paraphrase "
                "next_action_or_blocker.\n"
                "Respond with JSON ONLY:\n"
                "{\"outcome_quality\":{\"polarity\":\"positive|negative|mixed|unknown\","
                "\"confidence\":\"low|medium|high\",\"rationale\":\"string\"},"
                "\"learning_value\":{\"polarity\":\"positive|negative|mixed|unknown\","
                "\"confidence\":\"low|medium|high\",\"rationale\":\"string\"},"
                "\"goal_satisfaction\":{\"polarity\":\"positive|negative|mixed|unknown\","
                "\"confidence\":\"low|medium|high\",\"rationale\":\"string\"},"
                "\"unresolved_reason\":\"string\","
                "\"further_reasoning_productive\":\"yes|no|unclear|unknown\","
                "\"next_action_or_blocker\":\"string\","
                "\"next_capability\":\"retrieval|llm|tool|external|none\","
                "\"next_tool\":\"string\"}\n"
                "Do not claim verification. Do not emit a verified field.\n"
                "Positive goal_satisfaction requires compliance with the original goal's "
                "requirements and constraints.\n"
                "Judge goal_satisfaction against the actual requested objective; lack of "
                "independent verification alone does not imply an unsatisfied goal.\n"
                "further_reasoning_productive is yes only when additional cognitive work "
                "within available capabilities could meaningfully advance an unresolved "
                "objective (executing already-proposed external checks is not further "
                "reasoning).\n"
                "Use next_capability=retrieval for corpus re-query / gather evidence; "
                "llm for further reasoning/synthesis without new retrieval; tool only "
                "with a real registered tool name in next_tool; external when a human "
                "or out-of-agent action is required; none when no next step applies.\n\n";
    }

    core << "[Goal]\n" << trajectory_json.value("goal", "") << "\n\n";

    if (trajectory_json.contains("capture") && trajectory_json["capture"].is_object()) {
        const auto& cap = trajectory_json["capture"];
        if (cap.contains("mechanical_completion")) {
            core << "[Mechanical completion — heuristic only, not truth]\n"
                 << cap["mechanical_completion"].dump() << "\n\n";
        }
        if (cap.contains("evaluation") && cap["evaluation"].is_object()) {
            core << "[Prior evaluation assessments]\n";
            core << "outcome_quality=" << cap["evaluation"].value("outcome_quality", nlohmann::json{})
                 << "\n";
            core << "learning_value=" << cap["evaluation"].value("learning_value", nlohmann::json{})
                 << "\n";
            core << "goal_satisfaction="
                 << cap["evaluation"].value("goal_satisfaction", nlohmann::json{}) << "\n";
            core << "goal_progress=" << cap["evaluation"].value("goal_progress", nlohmann::json{})
                 << "\n\n";
        }
        if (cap.contains("reflection_observed")) {
            core << "[Reflection observed]\n" << cap["reflection_observed"].dump() << "\n\n";
        }
    }

    if (cm1_evidence_bundle.is_array() && !cm1_evidence_bundle.empty()) {
        core << "[CM1 evidence — external; not automatic learning_value]\n";
        core << cm1_evidence_bundle.dump() << "\n\n";
    }

    const std::string core_text = core.str();
    result.core_chars = core_text.size();
    if (result.core_chars >= result.budget_chars) {
        result.core_exceeds_budget = true;
        result.prompt = core_text;
        return result;
    }

    const std::size_t body_budget = result.budget_chars - result.core_chars;
    std::string body;
    std::size_t used = 0;
    bool truncated = false;

    // Priority: conclusions / responses → resolved evidence → step summaries.
    if (trajectory_json.contains("steps") && trajectory_json["steps"].is_array()) {
        std::ostringstream conclusions;
        conclusions << "[Conclusions / responses]\n";
        for (const auto& step : trajectory_json["steps"]) {
            if (!step.is_object()) continue;
            if (!step.contains("result") || !step["result"].is_object()) continue;
            const auto& result_j = step["result"];
            if (result_j.contains("data") && result_j["data"].is_object()
                && result_j["data"].contains("response")
                && result_j["data"]["response"].is_string()) {
                conclusions << "- step=" << step.value("step_id", "") << " "
                            << result_j["data"]["response"].get<std::string>() << "\n";
            }
        }
        conclusions << "\n";
        appendOptional(body, used, body_budget, conclusions.str(), truncated);

        if (!truncated) {
            appendOptional(body, used, body_budget, std::string("[Resolved included evidence]\n"), truncated);
            for (const auto& step : trajectory_json["steps"]) {
                if (truncated) break;
                if (!step.is_object() || !step.contains("result") || !step["result"].is_object()) {
                    continue;
                }
                const auto& result_j = step["result"];
                if (!result_j.contains("included_evidence")
                    || !result_j["included_evidence"].is_array()) {
                    continue;
                }
                for (const auto& ref : result_j["included_evidence"]) {
                    if (!ref.is_object()) continue;
                    const auto content =
                        ExperienceCapture::resolveIncludedEvidenceContent(trajectory_json, ref);
                    if (!content) continue;
                    const std::string piece = "- " + *content + "\n";
                    if (!appendOptional(body, used, body_budget, piece, truncated)) break;
                }
            }
        }

        if (!truncated) {
            appendOptional(body, used, body_budget, std::string("[Steps]\n"), truncated);
            for (const auto& step : trajectory_json["steps"]) {
                if (truncated) break;
                if (!step.is_object()) continue;
                std::ostringstream line;
                line << "- id=" << step.value("step_id", "")
                     << " desc=" << step.value("description", "");
                if (step.contains("error") && step["error"].is_string()
                    && !step["error"].get<std::string>().empty()) {
                    line << " error=" << step["error"].get<std::string>();
                }
                line << "\n";
                if (!appendOptional(body, used, body_budget, line.str(), truncated)) break;
            }
        }
    }

    if (trajectory_json.contains("capture") && trajectory_json["capture"].is_object()
        && !truncated) {
        const auto& cap = trajectory_json["capture"];
        if (cap.contains("observed_planner_context")) {
            appendOptional(body,
                           used,
                           body_budget,
                           std::string("[Planner capture]\n") + cap["observed_planner_context"].dump()
                               + "\n\n",
                           truncated);
        }
    }

    result.truncated = truncated;
    result.body_chars = used;
    result.prompt = core_text + body;
    if (truncated) {
        result.prompt += "\n[eval_context_truncated=true]\n";
    }
    return result;
}

/** @deprecated Prefer buildBudgetedEvaluationPrompt — kept as thin wrapper. */
inline std::string buildAutonomousEvaluationPrompt(const nlohmann::json& trajectory_json) {
    return buildBudgetedEvaluationPrompt(trajectory_json, kEvalMinBudgetChars, false).prompt;
}

inline std::string reevalEvidenceKeyForCm1(const std::string& cm1_evidence_key) {
    return "autonomous_reeval:" + cm1_evidence_key;
}

inline std::string reevalFailedKeyForCm1(const std::string& cm1_evidence_key) {
    return "autonomous_reeval_failed:" + cm1_evidence_key;
}

inline bool cm1EvidenceNeedsLearningReeval(const nlohmann::json& evaluation,
                                           const std::string& cm1_evidence_key) {
    if (cm1_evidence_key.empty()) return false;
    if (!historyHasEvidenceKey(evaluation, cm1_evidence_key)) return false;
    if (historyHasEvidenceKey(evaluation, reevalEvidenceKeyForCm1(cm1_evidence_key))) return false;
    if (historyHasEvidenceKey(evaluation, reevalFailedKeyForCm1(cm1_evidence_key))) return false;
    return true;
}

/** Outermost `{...}` object used by Stage 2 and CM-1 evaluation apply. */
struct EvaluationModelParse {
    bool parse_ok = false;
    nlohmann::json object = nlohmann::json::object();
};

inline EvaluationModelParse parseEvaluationModelJson(const std::string& model_text) {
    EvaluationModelParse out;
    std::string json_text = model_text;
    const auto start = json_text.find('{');
    const auto end = json_text.rfind('}');
    if (start == std::string::npos || end == std::string::npos || end <= start) {
        return out;
    }
    json_text = json_text.substr(start, end - start + 1);
    try {
        out.object = nlohmann::json::parse(json_text);
    } catch (...) {
        out.object = nlohmann::json::object();
        return out;
    }
    if (!out.object.is_object()) {
        out.object = nlohmann::json::object();
        return out;
    }
    out.parse_ok = true;
    return out;
}

/**
 * Classify an experience_eval generateCall using the same parse the apply
 * helpers use. Does not change acceptance, merge, or retry.
 */
inline void fillEvaluationGenerationFields(GenerationRecordFields& fields,
                                           const GenerationOutcome& generated,
                                           bool applied,
                                           const std::string& evidence_id) {
    fields.associated_generation_id = generated.generation_id;
    fields.completion_sha256 = sha256Hex(generated.text);
    if (!evidence_id.empty()) {
        fields.step_ids.push_back(evidence_id);
    }
    if (!generated.ok) {
        fields.failure_class = "provider";
        return;
    }
    const EvaluationModelParse parsed = parseEvaluationModelJson(generated.text);
    fields.has_parse_ok = true;
    fields.parse_ok = parsed.parse_ok;
    fields.has_validation_ok = true;
    fields.validation_ok = applied;
    if (applied) {
        fields.failure_class = "none";
        fields.attempt_disposition = "accepted";
        return;
    }
    if (generated.finish_reason == "length") {
        fields.failure_class = "length";
        return;
    }
    fields.failure_class = parsed.parse_ok ? "schema" : "parse";
}

/** Parse initial autonomous infer (outcome / learning / goal axes + progress). */
inline bool applyAutonomousInferResult(nlohmann::json& capture,
                                       const std::string& trajectory_id,
                                       const std::string& model_text,
                                       std::int64_t at_ms = 0,
                                       bool truncated = false,
                                       bool core_exceeds_budget = false) {
    if (at_ms <= 0) at_ms = nowMs();
    const EvaluationModelParse parsed_eval = parseEvaluationModelJson(model_text);
    if (!parsed_eval.parse_ok) return false;
    const nlohmann::json& parsed = parsed_eval.object;
    const auto outcome = axisFromModelAssessment(
        parsed.contains("outcome_quality") ? parsed["outcome_quality"] : nlohmann::json{}, at_ms);
    const auto learning = axisFromModelAssessment(
        parsed.contains("learning_value") ? parsed["learning_value"] : nlohmann::json{}, at_ms);
    const auto goal = axisFromModelAssessment(
        parsed.contains("goal_satisfaction") ? parsed["goal_satisfaction"] : nlohmann::json{},
        at_ms);
    const nlohmann::json progress = goalProgressFromModelAssessment(parsed, at_ms);
    // Backward compatible: legacy responses with only outcome/learning still apply.
    if (!outcome.apply && !learning.apply && !goal.apply) return false;
    const std::string evidence_key = "autonomous_infer:" + trajectory_id + ":0";
    nlohmann::json refs = nlohmann::json::array();
    if (truncated) refs.push_back({{"type", "flag"}, {"id", "eval_context_truncated"}});
    if (core_exceeds_budget) refs.push_back({{"type", "flag"}, {"id", "eval_core_exceeds_budget"}});
    const bool merged = mergeEvaluationUpdate(capture,
                                              "autonomous_infer",
                                              evidence_key,
                                              "experience_eval",
                                              outcome,
                                              learning,
                                              refs,
                                              at_ms,
                                              goal,
                                              progress);
    // Observe-only post-attempt projection; never invents fields; provisional only.
    if (merged) {
        (void)Thoth::InformationRequirement::mergeProjectedFromStage2(
            capture, trajectory_id, at_ms);
    }
    return merged;
}

inline void recordAutonomousInferFailed(nlohmann::json& capture,
                                        const std::string& trajectory_id,
                                        std::int64_t at_ms = 0,
                                        bool core_exceeds_budget = false) {
    if (at_ms <= 0) at_ms = nowMs();
    const std::string evidence_key = "autonomous_infer_failed:" + trajectory_id + ":0";
    AxisUpdate none;
    nlohmann::json refs = nlohmann::json::array();
    if (core_exceeds_budget) refs.push_back({{"type", "flag"}, {"id", "eval_core_exceeds_budget"}});
    mergeEvaluationUpdate(capture,
                          "autonomous_infer_failed",
                          evidence_key,
                          "experience_eval",
                          none,
                          none,
                          refs,
                          at_ms);
}

/** Learning-only reeval result; never sets verified; never auto-maps CM1. */
inline bool applyLearningReevalResult(nlohmann::json& capture,
                                      const std::string& cm1_evidence_key,
                                      const std::string& model_text,
                                      const nlohmann::json& cm1_refs,
                                      std::int64_t at_ms = 0) {
    if (at_ms <= 0) at_ms = nowMs();
    const EvaluationModelParse parsed_eval = parseEvaluationModelJson(model_text);
    if (!parsed_eval.parse_ok) return false;
    const nlohmann::json& parsed = parsed_eval.object;
    const auto learning = axisFromModelAssessment(
        parsed.contains("learning_value") ? parsed["learning_value"] : nlohmann::json{}, at_ms);
    if (!learning.apply) return false;
    AxisUpdate none;
    return mergeEvaluationUpdate(capture,
                                 "autonomous_reeval",
                                 reevalEvidenceKeyForCm1(cm1_evidence_key),
                                 "experience_eval",
                                 none,
                                 learning,
                                 cm1_refs.is_array() ? cm1_refs : nlohmann::json::array(),
                                 at_ms);
}

inline void recordLearningReevalFailed(nlohmann::json& capture,
                                       const std::string& cm1_evidence_key,
                                       std::int64_t at_ms = 0) {
    if (at_ms <= 0) at_ms = nowMs();
    AxisUpdate none;
    mergeEvaluationUpdate(capture,
                          "autonomous_reeval_failed",
                          reevalFailedKeyForCm1(cm1_evidence_key),
                          "experience_eval",
                          none,
                          none,
                          nlohmann::json::array(),
                          at_ms);
}

inline AxisUpdate outcomeFromUserFeedback(const Cm1UserFeedback& fb, std::int64_t at_ms) {
    AxisUpdate out;
    const std::string polarity = polarityFromUserFeedback(fb);
    if (polarity == "unknown" && fb.thumbs_status == "absent"
        && fb.quality_rating_status != "present") {
        return out;
    }
    out.apply = true;
    out.axis = {
        {"status", "provisional"},
        {"polarity", polarity == "unknown" ? "mixed" : polarity},
        {"confidence", "medium"},
        {"verified", false},
        {"verified_conflict", false},
        {"provenance",
         {{"kind", "cm1_user_feedback"},
          {"refs",
           nlohmann::json::array({{{"type", "feedback_id"}, {"id", fb.feedback_id}},
                                  {{"type", "answer_id"}, {"id", fb.answer_id}}})}}},
        {"updated_at_ms", at_ms},
    };
    return out;
}

/** Learning is not auto-assigned from CM1; use autonomous reevaluation. */
inline AxisUpdate learningFromUserFeedback(const Cm1UserFeedback&, std::int64_t) {
    return {};
}

inline AxisUpdate outcomeFromVerifiedLabel(const Cm1VerifiedLabel& label, std::int64_t at_ms) {
    AxisUpdate out;
    out.apply = true;
    out.axis = {
        {"status", "assessed"},
        {"polarity", polarityFromFactualBin(label.factual_bin)},
        {"confidence", "high"},
        {"verified", true},
        {"verified_conflict", false},
        {"provenance",
         {{"kind", "cm1_verified_label"},
          {"refs",
           nlohmann::json::array({{{"type", "label_id"}, {"id", label.label_id}},
                                  {{"type", "protocol_id"}, {"id", label.protocol_id}},
                                  {{"type", "reviewer_id"}, {"id", label.reviewer_id}},
                                  {{"type", "answer_id"}, {"id", label.answer_id}}})}}},
        {"updated_at_ms", at_ms},
    };
    return out;
}

/** Learning is not auto-assigned from CM1; use autonomous reevaluation. */
inline AxisUpdate learningFromVerifiedLabel(const Cm1VerifiedLabel&, std::int64_t) {
    return {};
}

inline nlohmann::json cm1FeedbackEvidenceJson(const Cm1UserFeedback& fb) {
    return {
        {"kind", "cm1_user_feedback"},
        {"feedback_id", fb.feedback_id},
        {"answer_id", fb.answer_id},
        {"thumbs_status", fb.thumbs_status},
        {"quality_rating_status", fb.quality_rating_status},
        {"quality_rating", fb.quality_rating},
        {"explanation", fb.explanation},
        {"evidence_key", "feedback:" + fb.feedback_id},
    };
}

inline nlohmann::json cm1LabelEvidenceJson(const Cm1VerifiedLabel& label) {
    return {
        {"kind", "cm1_verified_label"},
        {"label_id", label.label_id},
        {"answer_id", label.answer_id},
        {"protocol_id", label.protocol_id},
        {"reviewer_id", label.reviewer_id},
        {"factual_bin", label.factual_bin},
        {"polarity", polarityFromFactualBin(label.factual_bin)},
        {"evidence_key", "label:" + label.label_id},
    };
}

} // namespace ExperienceEvaluation
} // namespace Thoth
