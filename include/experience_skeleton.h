/*
 * Copyright (c) 2026 Steve Meierotto
 *
 * Thoth — EGAR Stage 3 Increment 1: episode-local reasoning skeleton extraction
 *
 * Additive capture.reasoning_skeletons on Trajectory envelopes. Separate from
 * Stage 2 assessment axes. Semantic grounding of extracted reasoning is
 * provisional; only evidence-reference resolvability is enforced mechanically.
 * No StrategyEngine / promotion / injection / Scientific Mode coupling.
 *
 * Licensed under the MIT License (see LICENSE in project root)
 */

#pragma once

#include "experience_capture.h"
#include "experience_evaluation.h"
#include "json.hpp"
#include "trajectory.h"

#include <cctype>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

namespace Thoth {
namespace ExperienceSkeleton {

inline constexpr int kSchemaVersion = 1;

inline std::string skeletonExtractKey(const std::string& trajectory_id) {
    return "skeleton_extract:" + trajectory_id + ":0";
}

inline std::string skeletonExtractFailedKey(const std::string& trajectory_id) {
    return "skeleton_extract_failed:" + trajectory_id + ":0";
}

inline nlohmann::json makeAbsentSkeletonsObject() {
    return {
        {"schema_version", kSchemaVersion},
        {"status", "absent"},
        {"verified", false},
        {"skeletons", nlohmann::json::array()},
        {"updated_at_ms", 0},
        {"provenance", {{"kind", "none"}, {"refs", nlohmann::json::array()}}},
    };
}

inline nlohmann::json ensureReasoningSkeletonsObject(nlohmann::json capture) {
    if (!capture.is_object()) capture = nlohmann::json::object();
    if (!capture.contains("reasoning_skeletons") || !capture["reasoning_skeletons"].is_object()) {
        capture["reasoning_skeletons"] = makeAbsentSkeletonsObject();
    } else {
        auto& rs = capture["reasoning_skeletons"];
        if (!rs.contains("schema_version")) rs["schema_version"] = kSchemaVersion;
        if (!rs.contains("status") || !rs["status"].is_string()) rs["status"] = "absent";
        if (!rs.contains("verified")) rs["verified"] = false;
        rs["verified"] = false; // Stage 3.1 never verifies
        if (!rs.contains("skeletons") || !rs["skeletons"].is_array()) {
            rs["skeletons"] = nlohmann::json::array();
        }
        if (!rs.contains("provenance") || !rs["provenance"].is_object()) {
            rs["provenance"] = {{"kind", "none"}, {"refs", nlohmann::json::array()}};
        }
    }
    return capture;
}

/** True when a durable extract success or failure marker is already recorded. */
inline bool skeletonExtractionAlreadyAttempted(const nlohmann::json& capture,
                                               const std::string& trajectory_id) {
    const auto& ev = (capture.contains("evaluation") && capture["evaluation"].is_object())
                         ? capture["evaluation"]
                         : nlohmann::json::object();
    return ExperienceEvaluation::historyHasEvidenceKey(ev, skeletonExtractKey(trajectory_id))
        || ExperienceEvaluation::historyHasEvidenceKey(ev, skeletonExtractFailedKey(trajectory_id));
}

inline bool stepIdExists(const nlohmann::json& trajectory_json, const std::string& step_id) {
    if (step_id.empty() || !trajectory_json.contains("steps")
        || !trajectory_json["steps"].is_array()) {
        return false;
    }
    for (const auto& step : trajectory_json["steps"]) {
        if (step.is_object() && step.value("step_id", "") == step_id) return true;
    }
    return false;
}

/**
 * Mechanical evidence-ref check only. Does not judge semantic grounding.
 * Accepted ref shapes:
 *  - {type:step_id, id:<step_id>} or {step_id:<id>}
 *  - included_evidence-style {source_step_id, content_sha256, ...} resolvable via Stage 1
 *  - {type:capture_field, id:mechanical_completion|reflection_observed|evaluation}
 */
inline bool evidenceRefResolves(const nlohmann::json& trajectory_json,
                                const nlohmann::json& ref) {
    if (!ref.is_object()) return false;

    if (ref.contains("source_step_id") && ref.contains("content_sha256")) {
        return ExperienceCapture::resolveIncludedEvidenceContent(trajectory_json, ref).has_value();
    }

    const std::string type = ref.value("type", "");
    const std::string id = ref.value("id", "");
    if (type == "step_id" || ref.contains("step_id")) {
        const std::string sid = ref.contains("step_id") ? ref.value("step_id", "") : id;
        return stepIdExists(trajectory_json, sid);
    }
    if (type == "capture_field") {
        if (!trajectory_json.contains("capture") || !trajectory_json["capture"].is_object()) {
            return false;
        }
        const auto& cap = trajectory_json["capture"];
        return !id.empty() && cap.contains(id);
    }
    if (type == "flag") {
        // Observability flags (truncation etc.) are not episode grounding.
        return false;
    }
    return false;
}

inline bool normalizeUncertainty(const std::string& raw, std::string& out) {
    std::string lower;
    lower.reserve(raw.size());
    for (char c : raw) {
        lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    if (lower == "low" || lower == "medium" || lower == "high") {
        out = lower;
        return true;
    }
    return false;
}

inline nlohmann::json stringArrayOrEmpty(const nlohmann::json& v) {
    nlohmann::json out = nlohmann::json::array();
    if (!v.is_array()) return out;
    for (const auto& item : v) {
        if (item.is_string()) out.push_back(item.get<std::string>());
    }
    return out;
}

/**
 * Validate one skeleton candidate. Drops non-resolvable supporting refs.
 * Requires at least one resolvable supporting evidence ref (anti-invention).
 * Does not invent missing optional dimensions — omitted fields become empty arrays.
 */
inline std::optional<nlohmann::json> sanitizeSkeleton(const nlohmann::json& trajectory_json,
                                                      const nlohmann::json& raw,
                                                      const std::string& skeleton_id) {
    if (!raw.is_object()) return std::nullopt;

    std::string uncertainty = "medium";
    if (raw.contains("uncertainty")) {
        if (!raw["uncertainty"].is_string()
            || !normalizeUncertainty(raw["uncertainty"].get<std::string>(), uncertainty)) {
            return std::nullopt;
        }
    }

    nlohmann::json supporting = nlohmann::json::array();
    if (raw.contains("supporting_evidence") && raw["supporting_evidence"].is_array()) {
        for (const auto& ref : raw["supporting_evidence"]) {
            if (evidenceRefResolves(trajectory_json, ref)) supporting.push_back(ref);
        }
    }
    if (supporting.empty()) return std::nullopt;

    std::string summary;
    if (raw.contains("summary") && raw["summary"].is_string()) {
        summary = raw["summary"].get<std::string>();
    }
    // Open-ended structure: preserve object/array/string as provided; default {}.
    nlohmann::json structure = nlohmann::json::object();
    if (raw.contains("structure")) {
        if (raw["structure"].is_object() || raw["structure"].is_array()
            || raw["structure"].is_string()) {
            structure = raw["structure"];
        }
    }

    nlohmann::json out = {
        {"skeleton_id", skeleton_id},
        {"summary", summary},
        {"structure", structure},
        {"assumptions", stringArrayOrEmpty(raw.value("assumptions", nlohmann::json::array()))},
        {"supporting_evidence", supporting},
        {"contradictions", stringArrayOrEmpty(raw.value("contradictions", nlohmann::json::array()))},
        {"strengths", stringArrayOrEmpty(raw.value("strengths", nlohmann::json::array()))},
        {"weaknesses", stringArrayOrEmpty(raw.value("weaknesses", nlohmann::json::array()))},
        {"constraints", stringArrayOrEmpty(raw.value("constraints", nlohmann::json::array()))},
        {"unknowns", stringArrayOrEmpty(raw.value("unknowns", nlohmann::json::array()))},
        {"uncertainty", uncertainty},
        {"verified", false},
        {"provenance",
         {{"kind", "model_extraction"},
          {"refs", supporting},
          {"semantic_grounding", "provisional"}}},
    };
    return out;
}

/** Skeleton-only prompt; reuses Stage 2 budgeted fill-until-budget assembly. */
inline ExperienceEvaluation::EvalPromptBuildResult buildBudgetedSkeletonExtractionPrompt(
    const nlohmann::json& trajectory_json,
    std::size_t budget_chars) {
    // Reuse budgeted body fill by building a learning_reeval_only-style core, then
    // replace via a dedicated core: call the same optional filler through a thin
    // wrapper — construct core then append body from a secondary build.
    ExperienceEvaluation::EvalPromptBuildResult result;
    result.budget_chars =
        budget_chars == 0 ? ExperienceEvaluation::kEvalMinBudgetChars : budget_chars;

    std::ostringstream core;
    core << "You extract EVIDENCE-GROUNDED reasoning skeletons from a completed "
            "Thoth experience episode (success OR failure).\n"
            "Do NOT invent reasoning, steps, tools, or conclusions absent from the "
            "captured episode.\n"
            "Do NOT assess outcome_quality or learning_value.\n"
            "Do NOT use a predefined method vocabulary — describe structures in open "
            "language as supported by the episode.\n"
            "Every skeleton MUST cite supporting_evidence refs that point at captured "
            "steps, included evidence, or capture fields using these JSON object shapes:\n"
            "  step: {\"type\":\"step_id\",\"id\":\"<step_id>\"}\n"
            "  included evidence: {\"source_step_id\":\"<step_id>\","
            "\"content_sha256\":\"<hex>\"} "
            "(optional chunk_index/file allowed; must match a resolved included-evidence "
            "ref)\n"
            "  capture field: {\"type\":\"capture_field\",\"id\":\"mechanical_completion\"|"
            "\"reflection_observed\"|\"evaluation\"}\n"
            "Both step_id and included-evidence object refs are valid; neither format is "
            "preferred over the other.\n"
            "Do NOT emit concatenated type or id strings such as "
            "\"type\":\"source_step_id+content_sha256\" or "
            "\"id\":\"retrieve-context+<sha>\" — use separate JSON fields.\n"
            "Included-evidence lines expose a citable ref JSON beside the resolved content.\n"
            "The conclusions section is model-generated terminal step output, not retrieved "
            "evidence.\n"
            "If nothing is grounded, return {\"reasoning_skeletons\":[]}.\n"
            "Respond with JSON ONLY:\n"
            "{\"reasoning_skeletons\":[{\"summary\":\"string\",\"structure\":{},"
            "\"assumptions\":[],\"supporting_evidence\":["
            "{\"type\":\"step_id\",\"id\":\"...\"},"
            "{\"source_step_id\":\"...\",\"content_sha256\":\"...\"}"
            "],"
            "\"contradictions\":[],\"strengths\":[],\"weaknesses\":[],\"constraints\":[],"
            "\"unknowns\":[],\"uncertainty\":\"low|medium|high\"}]}\n"
            "Omit dimensions you cannot ground — do not fabricate empty-claim filler.\n"
            "Do not claim verification. Do not emit verified=true.\n\n";

    core << "[Goal]\n" << trajectory_json.value("goal", "") << "\n\n";
    if (trajectory_json.contains("capture") && trajectory_json["capture"].is_object()) {
        const auto& cap = trajectory_json["capture"];
        if (cap.contains("mechanical_completion")) {
            core << "[Mechanical completion — heuristic only]\n"
                 << cap["mechanical_completion"].dump() << "\n\n";
        }
        if (cap.contains("evaluation") && cap["evaluation"].is_object()) {
            const auto& evaluation = cap["evaluation"];
            core << "[Prior Stage 2 evaluation — context only; do not rewrite]\n"
                 << evaluation.value("outcome_quality", nlohmann::json{}) << "\n"
                 << evaluation.value("learning_value", nlohmann::json{}) << "\n";
            if (evaluation.contains("goal_satisfaction")) {
                core << evaluation["goal_satisfaction"] << "\n";
            }
            if (evaluation.contains("goal_progress")) {
                core << evaluation["goal_progress"] << "\n";
            }
            core << "\n";
        }
        if (cap.contains("reflection_observed")) {
            core << "[Reflection observed]\n" << cap["reflection_observed"].dump() << "\n\n";
        }
    }

    const std::string core_text = core.str();
    result.core_chars = core_text.size();
    if (result.core_chars >= result.budget_chars) {
        result.core_exceeds_budget = true;
        result.prompt = core_text;
        return result;
    }

    std::string body;
    const std::size_t body_budget = result.budget_chars - result.core_chars;
    std::size_t used = 0;
    bool truncated = false;
    auto append = [&](const std::string& piece) {
        return ExperienceEvaluation::appendOptional(body, used, body_budget, piece, truncated);
    };

    if (trajectory_json.contains("steps") && trajectory_json["steps"].is_array()) {
        std::ostringstream conclusions;
        conclusions << "[Model-generated conclusions / responses]\n";
        for (const auto& step : trajectory_json["steps"]) {
            if (!step.is_object() || !step.contains("result") || !step["result"].is_object()) {
                continue;
            }
            const auto& result_j = step["result"];
            if (result_j.contains("data") && result_j["data"].is_object()
                && result_j["data"].contains("response")
                && result_j["data"]["response"].is_string()) {
                conclusions << "- step=" << step.value("step_id", "") << " "
                            << result_j["data"]["response"].get<std::string>() << "\n";
            }
        }
        conclusions << "\n";
        append(conclusions.str());

        if (!truncated) {
            append("[Resolved included evidence]\n");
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
                    // Atomic piece: citable ref + content stay together under budgeting.
                    std::ostringstream piece;
                    piece << "- ref=" << ref.dump() << "\n"
                          << "  content=" << *content << "\n";
                    if (!append(piece.str())) break;
                }
            }
        }

        if (!truncated) {
            append("[Steps]\n");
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
                if (!append(line.str())) break;
            }
        }
    }

    result.truncated = truncated;
    result.body_chars = used;
    result.prompt = core_text + body;
    if (truncated) result.prompt += "\n[eval_context_truncated=true]\n";
    return result;
}

inline void recordSkeletonExtractHistory(nlohmann::json& capture,
                                         const std::string& evidence_key,
                                         const std::string& trigger,
                                         const nlohmann::json& evidence_refs,
                                         std::int64_t at_ms) {
    capture = ExperienceEvaluation::ensureEvaluationObject(std::move(capture));
    ExperienceEvaluation::AxisUpdate none;
    ExperienceEvaluation::mergeEvaluationUpdate(capture,
                                                trigger,
                                                evidence_key,
                                                "experience_skeleton",
                                                none,
                                                none,
                                                evidence_refs.is_array() ? evidence_refs
                                                                        : nlohmann::json::array(),
                                                at_ms);
}

/**
 * Apply skeleton extraction JSON. Independent of Stage 2 axis success.
 * Honest empty list → status provisional, skeletons [].
 * Returns true when a durable extract success marker was recorded.
 */
inline bool applySkeletonExtractionResult(nlohmann::json& capture,
                                          const nlohmann::json& trajectory_json,
                                          const std::string& trajectory_id,
                                          const std::string& model_text,
                                          std::int64_t at_ms = 0,
                                          bool truncated = false) {
    if (at_ms <= 0) at_ms = ExperienceEvaluation::nowMs();
    if (skeletonExtractionAlreadyAttempted(capture, trajectory_id)) return false;

    std::string json_text = model_text;
    const auto start = json_text.find('{');
    const auto end = json_text.rfind('}');
    if (start == std::string::npos || end == std::string::npos || end <= start) {
        return false;
    }
    json_text = json_text.substr(start, end - start + 1);
    nlohmann::json parsed;
    try {
        parsed = nlohmann::json::parse(json_text);
    } catch (...) {
        return false;
    }
    if (!parsed.is_object()) return false;

    nlohmann::json raw_list = nlohmann::json::array();
    if (parsed.contains("reasoning_skeletons") && parsed["reasoning_skeletons"].is_array()) {
        raw_list = parsed["reasoning_skeletons"];
    } else if (parsed.contains("skeletons") && parsed["skeletons"].is_array()) {
        raw_list = parsed["skeletons"];
    } else {
        return false; // schema miss — caller may record failed
    }

    // Work on a traj view that includes current capture for capture_field refs.
    nlohmann::json traj_view = trajectory_json.is_object() ? trajectory_json
                                                           : nlohmann::json::object();
    traj_view["capture"] = capture;

    nlohmann::json cleaned = nlohmann::json::array();
    int idx = 0;
    for (const auto& raw : raw_list) {
        const std::string sid = "skel-" + std::to_string(idx++);
        if (auto sk = sanitizeSkeleton(traj_view, raw, sid)) {
            cleaned.push_back(*sk);
        }
    }

    capture = ensureReasoningSkeletonsObject(std::move(capture));
    capture["reasoning_skeletons"] = {
        {"schema_version", kSchemaVersion},
        {"status", "provisional"},
        {"verified", false},
        {"skeletons", cleaned},
        {"updated_at_ms", at_ms},
        {"provenance",
         {{"kind", "model_extraction"},
          {"refs", nlohmann::json::array()},
          {"semantic_grounding", "provisional"}}},
    };
    nlohmann::json refs = nlohmann::json::array();
    if (truncated) refs.push_back({{"type", "flag"}, {"id", "eval_context_truncated"}});
    refs.push_back({{"type", "skeleton_count"}, {"id", std::to_string(cleaned.size())}});
    recordSkeletonExtractHistory(capture,
                                 skeletonExtractKey(trajectory_id),
                                 "skeleton_extract",
                                 refs,
                                 at_ms);
    return true;
}

inline void recordSkeletonExtractFailed(nlohmann::json& capture,
                                        const std::string& trajectory_id,
                                        std::int64_t at_ms = 0,
                                        bool core_exceeds_budget = false) {
    if (at_ms <= 0) at_ms = ExperienceEvaluation::nowMs();
    if (skeletonExtractionAlreadyAttempted(capture, trajectory_id)) return;
    capture = ensureReasoningSkeletonsObject(std::move(capture));
    // Do not invent skeletons; mark extract_failed without fabricating dimensions.
    capture["reasoning_skeletons"]["status"] = "extract_failed";
    capture["reasoning_skeletons"]["verified"] = false;
    capture["reasoning_skeletons"]["updated_at_ms"] = at_ms;
    if (!capture["reasoning_skeletons"].contains("skeletons")
        || !capture["reasoning_skeletons"]["skeletons"].is_array()) {
        capture["reasoning_skeletons"]["skeletons"] = nlohmann::json::array();
    }
    nlohmann::json refs = nlohmann::json::array();
    if (core_exceeds_budget) {
        refs.push_back({{"type", "flag"}, {"id", "eval_core_exceeds_budget"}});
    }
    recordSkeletonExtractHistory(capture,
                                 skeletonExtractFailedKey(trajectory_id),
                                 "skeleton_extract_failed",
                                 refs,
                                 at_ms);
}

} // namespace ExperienceSkeleton
} // namespace Thoth
