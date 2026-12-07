/*
 * Copyright (c) 2026 Steve Meierotto
 *
 * Thoth — Stage 2 deterministic plan scaffolding from computational intent
 *
 * Licensed under the MIT License (see LICENSE in the project root)
 */

#pragma once

#include "goal_text_utils.h"
#include "plan.h"

#include "json.hpp"

#include <optional>
#include <string>

namespace Thoth {
namespace EvaluateIntentScaffold {

inline constexpr const char* kStepRetrieve = "retrieve-context";
inline constexpr const char* kStepEvaluate = "evaluate-intent";
inline constexpr const char* kStepSynthesize = "synthesize";

inline constexpr const char* kDispositionCompute = "compute";
inline constexpr const char* kDispositionAbstain = "abstain";
inline constexpr const char* kDispositionInvalidFallback = "invalid_fallback";

inline constexpr const char* kOperationsSourceModel = "model";
inline constexpr const char* kOperationsSourceNone = "none";
inline constexpr const char* kStructureSourceFramework = "framework";

struct EnvelopeParseResult {
    bool ok = false;
    bool abstain = false;
    nlohmann::json operations = nlohmann::json::array();
    std::string error;
};

inline void stampIntentScaffold(Plan& plan,
                                const std::string& disposition,
                                const std::string& operations_source) {
    plan.intent_scaffold_present = true;
    plan.intent_scaffold = {
        {"enabled", true},
        {"disposition", disposition},
        {"structure_source", kStructureSourceFramework},
        {"operations_source", operations_source},
    };
    if (disposition == kDispositionCompute) {
        plan.intent_scaffold["evaluate_step_id"] = kStepEvaluate;
    }
}

inline std::optional<std::string> balancedObjectSlice(const std::string& raw,
                                                      std::size_t open_brace,
                                                      std::size_t end) {
    if (open_brace >= end || raw[open_brace] != '{') {
        return std::nullopt;
    }
    int depth = 0;
    bool in_string = false;
    bool escape = false;
    for (std::size_t i = open_brace; i < end; ++i) {
        const char ch = raw[i];
        if (in_string) {
            if (escape) {
                escape = false;
            } else if (ch == '\\') {
                escape = true;
            } else if (ch == '"') {
                in_string = false;
            }
            continue;
        }
        if (ch == '"') {
            in_string = true;
            continue;
        }
        if (ch == '{') {
            ++depth;
        } else if (ch == '}') {
            --depth;
            if (depth == 0) {
                return raw.substr(open_brace, i - open_brace + 1);
            }
        }
    }
    return std::nullopt;
}

/** Extract a JSON object that looks like a Bid envelope (has boolean abstain). */
inline EnvelopeParseResult parseEnvelope(const std::string& raw_llm_output) {
    EnvelopeParseResult out;
    std::size_t begin = 0;
    std::size_t end = raw_llm_output.size();
    const std::size_t fence = raw_llm_output.find("```json");
    if (fence != std::string::npos) {
        begin = fence + std::string("```json").size();
        const std::size_t close = raw_llm_output.find("```", begin);
        if (close != std::string::npos) {
            end = close;
        }
    }

    nlohmann::json parsed;
    bool found = false;
    for (std::size_t i = begin; i < end; ++i) {
        if (raw_llm_output[i] != '{') {
            continue;
        }
        const auto slice = balancedObjectSlice(raw_llm_output, i, end);
        if (!slice.has_value()) {
            continue;
        }
        try {
            const nlohmann::json candidate = nlohmann::json::parse(*slice);
            if (candidate.is_object() && candidate.contains("abstain")
                && candidate["abstain"].is_boolean()) {
                parsed = candidate;
                found = true;
                break;
            }
        } catch (const nlohmann::json::exception&) {
        }
    }

    if (!found) {
        // Fallback: first JSON object via fence/brace heuristics.
        std::string json_str = raw_llm_output;
        const std::size_t fence2 = raw_llm_output.find("```json");
        std::size_t start = (fence2 == std::string::npos)
                                ? raw_llm_output.find('{')
                                : raw_llm_output.find('{', fence2);
        const std::size_t last = raw_llm_output.rfind('}');
        if (start != std::string::npos && last != std::string::npos && last >= start) {
            json_str = raw_llm_output.substr(start, last - start + 1);
        }
        try {
            parsed = nlohmann::json::parse(json_str);
            found = parsed.is_object();
        } catch (const nlohmann::json::exception&) {
            out.error = "intent envelope parse failed";
            return out;
        }
    }

    if (!parsed.is_object()) {
        out.error = "intent envelope must be a JSON object";
        return out;
    }
    if (!parsed.contains("abstain") || !parsed["abstain"].is_boolean()) {
        out.error = "intent envelope missing boolean abstain";
        return out;
    }

    // Reject full-plan objects so intent mode cannot silently accept plan[] topology.
    if (parsed.contains("plan")) {
        out.error = "intent envelope must not contain a plan array";
        return out;
    }

    out.abstain = parsed["abstain"].get<bool>();
    if (out.abstain) {
        if (parsed.contains("operations")) {
            out.error = "intent envelope abstain:true must not include operations";
            return out;
        }
        out.ok = true;
        return out;
    }

    if (!parsed.contains("operations") || !parsed["operations"].is_array()) {
        out.error = "intent envelope abstain:false requires operations array";
        return out;
    }
    if (parsed["operations"].empty()) {
        out.error = "intent envelope operations must be non-empty";
        return out;
    }

    // Copy ops verbatim — no rewrite / invention.
    out.operations = parsed["operations"];
    out.ok = true;
    return out;
}

/**
 * Assemble RETRIEVAL→(evaluate)→LLM from a parsed envelope.
 * Does not invent operations. Caller must run validateAndRepair.
 */
inline bool buildPlanFromEnvelope(Plan& plan_out,
                                  const std::string& plan_id,
                                  const std::string& goal,
                                  const EnvelopeParseResult& envelope,
                                  std::string& error_out) {
    error_out.clear();
    if (!envelope.ok) {
        error_out = envelope.error.empty() ? "intent envelope invalid" : envelope.error;
        return false;
    }

    const std::string cleanGoal = cleanGoalForStorage(goal);
    plan_out = Plan{};
    plan_out.plan_id = plan_id;
    plan_out.goal = cleanGoal;
    plan_out.status = PlanStatus::ACTIVE;

    PlanStep retrieval;
    retrieval.step_id = kStepRetrieve;
    retrieval.description = "Retrieve relevant corpus context";
    retrieval.type = StepType::RETRIEVAL;
    retrieval.payload = {{"query", cleanGoal}, {"top_k", 5}};

    PlanStep synthesis;
    synthesis.step_id = kStepSynthesize;
    synthesis.description = envelope.abstain
                                ? "Summarize findings from retrieved context"
                                : "Reason over retrieved context and verified computations";
    synthesis.type = StepType::LLM;
    synthesis.payload = nlohmann::json::object();
    synthesis.failure_policy.max_retries = 0;

    if (envelope.abstain) {
        synthesis.depends_on = {kStepRetrieve};
        plan_out.steps = {retrieval, synthesis};
        stampIntentScaffold(plan_out, kDispositionAbstain, kOperationsSourceNone);
        return true;
    }

    PlanStep evaluate;
    evaluate.step_id = kStepEvaluate;
    evaluate.description = "Deterministic arithmetic from model computational intent";
    evaluate.type = StepType::TOOL;
    evaluate.depends_on = {kStepRetrieve};
    // Verbatim model operations — framework supplies only mechanical structure.
    evaluate.payload = {{"tool", "evaluate"}, {"operations", envelope.operations}};

    synthesis.depends_on = {kStepRetrieve, kStepEvaluate};
    plan_out.steps = {retrieval, evaluate, synthesis};
    stampIntentScaffold(plan_out, kDispositionCompute, kOperationsSourceModel);
    return true;
}

}  // namespace EvaluateIntentScaffold
}  // namespace Thoth
