/*
 * Copyright (c) 2026 Steve Meierotto
 *
 * Thoth — EGAR Stage 3.2: provisional methodology abstraction
 *
 * Additive capture.methodologies on Trajectory envelopes. Consumes the original
 * trajectory and included evidence. Does not read or rewrite Stage 3.1
 * reasoning skeletons. Semantic grounding is provisional; only evidence-
 * reference resolvability is enforced mechanically. No StrategyEngine /
 * promotion / injection coupling.
 *
 * Licensed under the MIT License (see LICENSE in project root)
 */

#pragma once

#include "experience_capture.h"
#include "experience_evaluation.h"
#include "experience_skeleton.h"
#include "json.hpp"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

namespace Thoth {
namespace ExperienceMethodology {

inline constexpr int kSchemaVersion = 1;
/** Isolated Stage 3.2 generation ceiling. Does not change Config::max_tokens. */
inline constexpr int kMethodologyMaxTokens = 1024;

inline std::string methodologyExtractKey(const std::string& trajectory_id) {
    return "methodology_extract:" + trajectory_id + ":0";
}

inline std::string methodologyExtractFailedKey(const std::string& trajectory_id) {
    return "methodology_extract_failed:" + trajectory_id + ":0";
}

inline nlohmann::json makeAbsentMethodologiesObject() {
    return {
        {"schema_version", kSchemaVersion},
        {"status", "absent"},
        {"verified", false},
        {"methods", nlohmann::json::array()},
        {"updated_at_ms", 0},
        {"provenance", {{"kind", "none"}, {"refs", nlohmann::json::array()}}},
    };
}

inline nlohmann::json ensureMethodologiesObject(nlohmann::json capture) {
    if (!capture.is_object())
        capture = nlohmann::json::object();
    if (!capture.contains("methodologies") || !capture["methodologies"].is_object()) {
        capture["methodologies"] = makeAbsentMethodologiesObject();
    } else {
        auto& methods = capture["methodologies"];
        if (!methods.contains("schema_version"))
            methods["schema_version"] = kSchemaVersion;
        if (!methods.contains("status") || !methods["status"].is_string()) {
            methods["status"] = "absent";
        }
        methods["verified"] = false;
        if (!methods.contains("methods") || !methods["methods"].is_array()) {
            methods["methods"] = nlohmann::json::array();
        }
        if (!methods.contains("provenance") || !methods["provenance"].is_object()) {
            methods["provenance"] = {{"kind", "none"}, {"refs", nlohmann::json::array()}};
        }
    }
    return capture;
}

inline bool methodologyExtractionAlreadyAttempted(const nlohmann::json& capture,
                                                  const std::string& trajectory_id) {
    const auto& ev = (capture.contains("evaluation") && capture["evaluation"].is_object())
                         ? capture["evaluation"]
                         : nlohmann::json::object();
    return ExperienceEvaluation::historyHasEvidenceKey(ev, methodologyExtractKey(trajectory_id)) ||
           ExperienceEvaluation::historyHasEvidenceKey(ev,
                                                       methodologyExtractFailedKey(trajectory_id));
}

inline nlohmann::json stringArrayOrEmpty(const nlohmann::json& v) {
    nlohmann::json out = nlohmann::json::array();
    if (!v.is_array())
        return out;
    for (const auto& item : v) {
        if (item.is_string())
            out.push_back(item.get<std::string>());
    }
    return out;
}

/**
 * Mechanical evidence-ref check only. Reuses Stage 3.1 resolvers.
 * Does not judge semantic grounding or leakage.
 */
inline std::optional<nlohmann::json> sanitizeMethodology(const nlohmann::json& trajectory_json,
                                                         const nlohmann::json& raw,
                                                         const std::string& method_id) {
    if (!raw.is_object())
        return std::nullopt;

    std::string uncertainty = "medium";
    if (raw.contains("uncertainty")) {
        if (!raw["uncertainty"].is_string() ||
            !ExperienceSkeleton::normalizeUncertainty(raw["uncertainty"].get<std::string>(),
                                                      uncertainty)) {
            return std::nullopt;
        }
    }

    nlohmann::json supporting = nlohmann::json::array();
    if (raw.contains("supporting_evidence") && raw["supporting_evidence"].is_array()) {
        for (const auto& ref : raw["supporting_evidence"]) {
            if (ExperienceSkeleton::evidenceRefResolves(trajectory_json, ref)) {
                supporting.push_back(ref);
            }
        }
    }
    if (supporting.empty())
        return std::nullopt;

    const std::string name =
        raw.contains("name") && raw["name"].is_string() ? raw["name"].get<std::string>() : "";
    const std::string procedure = raw.contains("procedure") && raw["procedure"].is_string()
                                      ? raw["procedure"].get<std::string>()
                                      : "";

    nlohmann::json out = {
        {"method_id", method_id},
        {"name", name},
        {"procedure", procedure},
        {"applicability_conditions",
         stringArrayOrEmpty(raw.value("applicability_conditions", nlohmann::json::array()))},
        {"assumptions", stringArrayOrEmpty(raw.value("assumptions", nlohmann::json::array()))},
        {"decision_criteria",
         stringArrayOrEmpty(raw.value("decision_criteria", nlohmann::json::array()))},
        {"verification_procedures",
         stringArrayOrEmpty(raw.value("verification_procedures", nlohmann::json::array()))},
        {"supporting_evidence", supporting},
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

inline std::vector<std::string> collectConclusionPieces(const nlohmann::json& trajectory_json) {
    std::vector<std::string> pieces;
    if (!trajectory_json.contains("steps") || !trajectory_json["steps"].is_array()) {
        return pieces;
    }
    for (const auto& step : trajectory_json["steps"]) {
        if (!step.is_object() || !step.contains("result") || !step["result"].is_object()) {
            continue;
        }
        const auto& result_j = step["result"];
        if (result_j.contains("data") && result_j["data"].is_object() &&
            result_j["data"].contains("response") && result_j["data"]["response"].is_string()) {
            pieces.push_back("- step=" + step.value("step_id", "") + " " +
                             result_j["data"]["response"].get<std::string>() + "\n");
        }
    }
    return pieces;
}

inline std::vector<std::string> collectEvidencePieces(const nlohmann::json& trajectory_json) {
    std::vector<std::string> pieces;
    if (!trajectory_json.contains("steps") || !trajectory_json["steps"].is_array()) {
        return pieces;
    }
    for (const auto& step : trajectory_json["steps"]) {
        if (!step.is_object() || !step.contains("result") || !step["result"].is_object()) {
            continue;
        }
        const auto& result_j = step["result"];
        if (!result_j.contains("included_evidence") || !result_j["included_evidence"].is_array()) {
            continue;
        }
        for (const auto& ref : result_j["included_evidence"]) {
            if (!ref.is_object())
                continue;
            const auto content =
                ExperienceCapture::resolveIncludedEvidenceContent(trajectory_json, ref);
            if (!content)
                continue;
            pieces.push_back("- ref=" + ref.dump() + "\n  content=" + *content + "\n");
        }
    }
    return pieces;
}

inline std::vector<std::string> collectStepPieces(const nlohmann::json& trajectory_json) {
    std::vector<std::string> pieces;
    if (!trajectory_json.contains("steps") || !trajectory_json["steps"].is_array()) {
        return pieces;
    }
    for (const auto& step : trajectory_json["steps"]) {
        if (!step.is_object())
            continue;
        std::string line =
            "- id=" + step.value("step_id", "") + " desc=" + step.value("description", "");
        if (step.contains("error") && step["error"].is_string() &&
            !step["error"].get<std::string>().empty()) {
            line += " error=" + step["error"].get<std::string>();
        }
        line += "\n";
        pieces.push_back(std::move(line));
    }
    return pieces;
}

/**
 * Fill optional body so performed reasoning and supporting evidence both keep
 * a reserved first piece whenever both can fit. Evidence-first filling is not
 * used: a long evidence body must not systematically drop the reasoning being
 * extracted. Leftover from a short side is donated after both first pieces.
 */
inline void appendReasoningAndEvidence(std::string& body, std::size_t& used,
                                       std::size_t body_budget,
                                       const std::vector<std::string>& conclusions,
                                       const std::vector<std::string>& evidence, bool& truncated) {
    const std::string conclusions_hdr =
        "[Model-generated conclusions / responses — reasoning actually performed; "
        "do not copy as the method]\n";
    const std::string evidence_hdr = "[Resolved included evidence]\n";

    std::size_t reasoning_cap = body_budget;
    if (!conclusions.empty() && !evidence.empty() && body_budget > 0) {
        const std::size_t first_reasoning = conclusions_hdr.size() + conclusions.front().size();
        const std::size_t first_evidence = evidence_hdr.size() + evidence.front().size();
        if (first_reasoning + first_evidence <= body_budget) {
            // Reserve the first evidence piece so later conclusions cannot crowd
            // it out, while still giving reasoning its reserved remainder.
            reasoning_cap = body_budget - first_evidence;
        } else if (first_reasoning <= body_budget) {
            // Both first pieces cannot fit; keep the performed reasoning rather
            // than letting evidence consume the body.
            reasoning_cap = body_budget;
        } else {
            reasoning_cap = 0;
        }
    }

    std::size_t conclusion_index = 0;
    if (!conclusions.empty() && reasoning_cap > 0) {
        if (!ExperienceEvaluation::appendOptional(body, used, reasoning_cap, conclusions_hdr,
                                                  truncated)) {
            truncated = true;
        } else {
            for (; conclusion_index < conclusions.size(); ++conclusion_index) {
                if (!ExperienceEvaluation::appendOptional(
                        body, used, reasoning_cap, conclusions[conclusion_index], truncated)) {
                    truncated = true;
                    break;
                }
            }
        }
    }

    if (!evidence.empty()) {
        if (ExperienceEvaluation::appendOptional(body, used, body_budget, evidence_hdr,
                                                 truncated)) {
            for (const auto& piece : evidence) {
                if (!ExperienceEvaluation::appendOptional(body, used, body_budget, piece,
                                                          truncated)) {
                    truncated = true;
                    break;
                }
            }
        } else {
            truncated = true;
        }
    }

    if (conclusion_index < conclusions.size()) {
        truncated = true;
        if (conclusion_index == 0 && !conclusions.empty() &&
            body.find(conclusions_hdr) == std::string::npos) {
            if (!ExperienceEvaluation::appendOptional(body, used, body_budget, conclusions_hdr,
                                                      truncated)) {
                return;
            }
        }
        for (; conclusion_index < conclusions.size(); ++conclusion_index) {
            if (!ExperienceEvaluation::appendOptional(body, used, body_budget,
                                                      conclusions[conclusion_index], truncated)) {
                break;
            }
        }
    }
}

/**
 * Methodology prompt. Reuses Stage 2 budgeted fill. Does not include
 * capture.reasoning_skeletons. Canonical evidence refs only.
 */
inline ExperienceEvaluation::EvalPromptBuildResult
buildBudgetedMethodologyExtractionPrompt(const nlohmann::json& trajectory_json,
                                         std::size_t budget_chars) {
    ExperienceEvaluation::EvalPromptBuildResult result;
    result.budget_chars =
        budget_chars == 0 ? ExperienceEvaluation::kEvalMinBudgetChars : budget_chars;

    std::ostringstream core;
    core << "You extract reusable METHODOLOGIES from a completed Thoth experience "
            "episode (success OR failure).\n"
            "A methodology is how the episode reasoned: procedure, applicability, "
            "assumptions, decision criteria, and verification.\n"
            "Do NOT copy the episode conclusion, named case identity, dates, or "
            "source measurements as the method.\n"
            "Do NOT invent methods, steps, tools, or conclusions absent from the "
            "captured episode.\n"
            "Do NOT assess outcome_quality or learning_value.\n"
            "Do NOT use a predefined domain vocabulary — describe methods in open "
            "language as supported by the episode.\n"
            "Every method MUST cite supporting_evidence refs that point at captured "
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
            "The conclusions section is the model-generated reasoning actually performed "
            "in the episode. It is not retrieved evidence and is not itself a reusable "
            "methodology.\n"
            "If nothing reusable is grounded, return {\"methodologies\":[]}.\n"
            "Respond with JSON ONLY:\n"
            "{\"methodologies\":[{\"name\":\"string\",\"procedure\":\"string\","
            "\"applicability_conditions\":[],\"assumptions\":[],\"decision_criteria\":[],"
            "\"verification_procedures\":[],\"supporting_evidence\":["
            "{\"type\":\"step_id\",\"id\":\"...\"},"
            "{\"source_step_id\":\"...\",\"content_sha256\":\"...\"}],"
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

    const auto conclusions = collectConclusionPieces(trajectory_json);
    const auto evidence = collectEvidencePieces(trajectory_json);
    appendReasoningAndEvidence(body, used, body_budget, conclusions, evidence, truncated);

    const auto steps = collectStepPieces(trajectory_json);
    if (!steps.empty()) {
        if (ExperienceEvaluation::appendOptional(body, used, body_budget, std::string("[Steps]\n"),
                                                 truncated)) {
            for (const auto& line : steps) {
                if (!ExperienceEvaluation::appendOptional(body, used, body_budget, line,
                                                          truncated)) {
                    truncated = true;
                    break;
                }
            }
        } else {
            truncated = true;
        }
    }

    result.truncated = truncated;
    result.body_chars = used;
    result.prompt = core_text + body;
    if (truncated)
        result.prompt += "\n[eval_context_truncated=true]\n";
    return result;
}

inline void recordMethodologyExtractHistory(nlohmann::json& capture,
                                            const std::string& evidence_key,
                                            const std::string& trigger,
                                            const nlohmann::json& evidence_refs,
                                            std::int64_t at_ms) {
    capture = ExperienceEvaluation::ensureEvaluationObject(std::move(capture));
    ExperienceEvaluation::AxisUpdate none;
    ExperienceEvaluation::mergeEvaluationUpdate(
        capture, trigger, evidence_key, "experience_methodology", none, none,
        evidence_refs.is_array() ? evidence_refs : nlohmann::json::array(), at_ms);
}

struct MethodologyExtractParse {
    bool parse_ok = false;
    bool schema_ok = false;
    nlohmann::json object = nlohmann::json::object();
    nlohmann::json raw_list = nlohmann::json::array();
};

/** Same outermost-object parse and schema keys used by applyMethodologyExtractionResult. */
inline MethodologyExtractParse parseMethodologyExtractionJson(const std::string& model_text) {
    MethodologyExtractParse out;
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
    if (out.object.contains("methodologies") && out.object["methodologies"].is_array()) {
        out.raw_list = out.object["methodologies"];
        out.schema_ok = true;
    } else if (out.object.contains("methods") && out.object["methods"].is_array()) {
        out.raw_list = out.object["methods"];
        out.schema_ok = true;
    }
    return out;
}

/**
 * Classify an experience_methodology generateCall using the same parse apply uses.
 * When the provider failed, parse and validation stay unmeasured.
 */
inline void fillMethodologyGenerationFields(GenerationRecordFields& fields,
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
    const MethodologyExtractParse parsed = parseMethodologyExtractionJson(generated.text);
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

inline bool applyMethodologyExtractionResult(nlohmann::json& capture,
                                             const nlohmann::json& trajectory_json,
                                             const std::string& trajectory_id,
                                             const std::string& model_text, std::int64_t at_ms = 0,
                                             bool truncated = false) {
    if (at_ms <= 0)
        at_ms = ExperienceEvaluation::nowMs();
    if (methodologyExtractionAlreadyAttempted(capture, trajectory_id))
        return false;

    const MethodologyExtractParse parsed_extract = parseMethodologyExtractionJson(model_text);
    if (!parsed_extract.parse_ok || !parsed_extract.schema_ok)
        return false;
    const nlohmann::json raw_list = parsed_extract.raw_list;

    nlohmann::json traj_view =
        trajectory_json.is_object() ? trajectory_json : nlohmann::json::object();
    traj_view["capture"] = capture;

    nlohmann::json cleaned = nlohmann::json::array();
    int idx = 0;
    for (const auto& raw : raw_list) {
        const std::string mid = "method-" + std::to_string(idx++);
        if (auto method = sanitizeMethodology(traj_view, raw, mid)) {
            cleaned.push_back(*method);
        }
    }

    capture = ensureMethodologiesObject(std::move(capture));
    capture["methodologies"] = {
        {"schema_version", kSchemaVersion},
        {"status", "provisional"},
        {"verified", false},
        {"methods", cleaned},
        {"updated_at_ms", at_ms},
        {"provenance",
         {{"kind", "model_extraction"},
          {"refs", nlohmann::json::array()},
          {"semantic_grounding", "provisional"}}},
    };
    nlohmann::json refs = nlohmann::json::array();
    if (truncated)
        refs.push_back({{"type", "flag"}, {"id", "eval_context_truncated"}});
    refs.push_back({{"type", "method_count"}, {"id", std::to_string(cleaned.size())}});
    recordMethodologyExtractHistory(capture, methodologyExtractKey(trajectory_id),
                                    "methodology_extract", refs, at_ms);
    return true;
}

inline void recordMethodologyExtractFailed(nlohmann::json& capture,
                                           const std::string& trajectory_id, std::int64_t at_ms = 0,
                                           bool core_exceeds_budget = false) {
    if (at_ms <= 0)
        at_ms = ExperienceEvaluation::nowMs();
    if (methodologyExtractionAlreadyAttempted(capture, trajectory_id))
        return;
    capture = ensureMethodologiesObject(std::move(capture));
    capture["methodologies"]["status"] = "extract_failed";
    capture["methodologies"]["verified"] = false;
    capture["methodologies"]["updated_at_ms"] = at_ms;
    if (!capture["methodologies"].contains("methods") ||
        !capture["methodologies"]["methods"].is_array()) {
        capture["methodologies"]["methods"] = nlohmann::json::array();
    }
    nlohmann::json refs = nlohmann::json::array();
    if (core_exceeds_budget) {
        refs.push_back({{"type", "flag"}, {"id", "eval_core_exceeds_budget"}});
    }
    recordMethodologyExtractHistory(capture, methodologyExtractFailedKey(trajectory_id),
                                    "methodology_extract_failed", refs, at_ms);
}

} // namespace ExperienceMethodology
} // namespace Thoth
