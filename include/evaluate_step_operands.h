/*
 * Copyright (c) 2026 Steve Meierotto
 *
 * Thoth — Stage 4b.1 evaluate operand resolution
 * (literals + cross-step framework_op + named intra-batch batch_op pass-through)
 *
 * Licensed under the MIT License (see LICENSE in the project root)
 */
#pragma once

#include "json.hpp"
#include "plan.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace Thoth {
namespace EvaluateStepOperands {

inline constexpr const char* kKindGoalLiteral = "goal_literal";
inline constexpr const char* kKindFrameworkVerified = "framework_verified";
inline constexpr const char* kKindIntraBatch = "intra_batch";
inline constexpr const char* kKindModelExtracted = "model_extracted";  // 4b.2 reserved
inline constexpr const char* kRefKindFrameworkOp = "framework_op";
inline constexpr const char* kRefKindBatchOp = "batch_op";
inline constexpr const char* kRefKindLlmExtract = "llm_extract";  // rejected in 4b.1

/** Minimal prior-step view for evaluate operand resolution. */
struct PriorStepView {
    std::string step_id;
    int step_type = 0;
    nlohmann::json result;
    std::string tool_name;
};

struct EffectiveOperations {
    nlohmann::json operations = nlohmann::json::array();
    nlohmann::json operand_resolution = nlohmann::json::array();
    bool inputs_include_model_extracted = false;
    bool used_binding = false;
};

inline std::string trimCopy(std::string s) {
    auto notSpace = [](unsigned char c) { return !std::isspace(c); };
    s.erase(s.begin(), std::find_if(s.begin(), s.end(), notSpace));
    s.erase(std::find_if(s.rbegin(), s.rend(), notSpace).base(), s.end());
    return s;
}

inline bool isEvaluateToolStep(const PlanStep& step) {
    if (step.type != StepType::TOOL || !step.payload.is_object()) {
        return false;
    }
    std::string name;
    if (step.payload.contains("tool") && step.payload["tool"].is_string()) {
        name = step.payload["tool"].get<std::string>();
    } else if (step.payload.contains("tool_name") && step.payload["tool_name"].is_string()) {
        name = step.payload["tool_name"].get<std::string>();
    }
    return name == "evaluate";
}

inline const nlohmann::json* operationsArray(const nlohmann::json& payload) {
    if (!payload.is_object()) {
        return nullptr;
    }
    if (payload.contains("operations") && payload["operations"].is_array()) {
        return &payload["operations"];
    }
    if (payload.contains("args") && payload["args"].is_object()
        && payload["args"].contains("operations")
        && payload["args"]["operations"].is_array()) {
        return &payload["args"]["operations"];
    }
    return nullptr;
}

inline bool isOperandRef(const nlohmann::json& arg) {
    return arg.is_object();
}

inline bool isLiteralOperand(const nlohmann::json& arg) {
    if (arg.is_boolean()) {
        return true;
    }
    if (!arg.is_number()) {
        return false;
    }
    if (arg.is_number_float()) {
        const double v = arg.get<double>();
        return std::isfinite(v);
    }
    return true;
}

inline bool planContainsOperandRefs(const Plan& plan) {
    for (const auto& step : plan.steps) {
        if (!isEvaluateToolStep(step)) {
            continue;
        }
        const auto* ops = operationsArray(step.payload);
        if (!ops) {
            continue;
        }
        for (const auto& op : *ops) {
            if (!op.is_object() || !op.contains("args") || !op["args"].is_array()) {
                continue;
            }
            for (const auto& arg : op["args"]) {
                if (isOperandRef(arg)) {
                    return true;
                }
            }
        }
    }
    return false;
}

inline bool validateUniqueOpIds(const nlohmann::json& ops,
                                const std::string& step_id,
                                std::string& reason) {
    std::unordered_set<std::string> seen;
    for (std::size_t i = 0; i < ops.size(); ++i) {
        const auto& op = ops[i];
        if (!op.is_object()) {
            reason = "evaluate TOOL step '" + step_id + "' operations[" + std::to_string(i)
                + "] must be an object";
            return false;
        }
        if (!op.contains("id") || !op["id"].is_string()
            || trimCopy(op["id"].get<std::string>()).empty()) {
            reason = "evaluate TOOL step '" + step_id
                + "' requires a nonempty unique string id on every operation "
                  "when operand binding is enabled";
            return false;
        }
        const std::string id = trimCopy(op["id"].get<std::string>());
        if (!seen.insert(id).second) {
            reason = "evaluate TOOL step '" + step_id
                + "' has duplicate operation id '" + id + "'";
            return false;
        }
    }
    return true;
}

inline const PlanStep* findPlanStepById(const Plan& plan, const std::string& step_id) {
    for (const auto& s : plan.steps) {
        if (s.step_id == step_id) {
            return &s;
        }
    }
    return nullptr;
}

/** Locate a unique operation object by id within an operations array (payload or result). */
inline const nlohmann::json* findOpById(const nlohmann::json& ops,
                                        const std::string& op_id,
                                        std::string& err,
                                        const std::string& source_step) {
    const nlohmann::json* found = nullptr;
    for (const auto& op : ops) {
        if (!op.is_object() || !op.contains("id") || !op["id"].is_string()) {
            continue;
        }
        if (trimCopy(op["id"].get<std::string>()) != op_id) {
            continue;
        }
        if (found) {
            err = "ambiguous op_id '" + op_id + "' in source '" + source_step + "'";
            return nullptr;
        }
        found = &op;
    }
    if (!found) {
        err = "op_id '" + op_id + "' not found in source '" + source_step + "'";
        return nullptr;
    }
    return found;
}

/**
 * Plan-time operand validation.
 * allow_binding=false: Stage 4a literal-only (objects rejected).
 * allow_binding=true: literals XOR framework_op XOR batch_op refs; unique op ids;
 * framework_op from_step must be an evaluate TOOL whose payload declares the op_id;
 * batch_op op_id must name an earlier op in the same operations array.
 */
inline bool validateEvaluateOperandFields(const Plan& plan,
                                          bool allow_binding,
                                          std::string& reason) {
    for (const auto& step : plan.steps) {
        if (!isEvaluateToolStep(step)) {
            continue;
        }
        if (!step.payload.is_object()) {
            reason = "evaluate TOOL step '" + step.step_id
                + "' requires payload.operations array with literal operands";
            return false;
        }
        const auto* operations = operationsArray(step.payload);
        if (!operations) {
            reason = "evaluate TOOL step '" + step.step_id
                + "' requires payload.operations array with literal operands";
            return false;
        }
        if (allow_binding) {
            if (!validateUniqueOpIds(*operations, step.step_id, reason)) {
                return false;
            }
        }
        std::unordered_map<std::string, std::size_t> id_to_index;
        for (std::size_t oi = 0; oi < operations->size(); ++oi) {
            const auto& op = (*operations)[oi];
            if (!op.is_object() || !op.contains("args") || !op["args"].is_array()) {
                reason = "evaluate TOOL step '" + step.step_id
                    + "' operations require an args array of literal JSON numbers or "
                      "booleans";
                return false;
            }
            if (allow_binding && op.contains("id") && op["id"].is_string()) {
                id_to_index[trimCopy(op["id"].get<std::string>())] = oi;
            }
            for (const auto& arg : op["args"]) {
                if (isLiteralOperand(arg)) {
                    continue;
                }
                if (!allow_binding) {
                    reason = "evaluate TOOL step '" + step.step_id
                        + "' operands must be JSON numbers or booleans "
                          "(literal goal-supplied values only)";
                    return false;
                }
                if (!isOperandRef(arg)) {
                    reason = "evaluate TOOL step '" + step.step_id
                        + "' operands must be JSON numbers/booleans or "
                          "framework_op/batch_op refs";
                    return false;
                }
                if (!arg.contains("kind") || !arg["kind"].is_string()) {
                    reason = "evaluate TOOL step '" + step.step_id
                        + "' operand ref requires kind";
                    return false;
                }
                const std::string kind = arg["kind"].get<std::string>();
                if (kind == kRefKindLlmExtract) {
                    reason = "evaluate TOOL step '" + step.step_id
                        + "' llm_extract operand refs are not enabled (Stage 4b.2)";
                    return false;
                }
                if (kind == kRefKindBatchOp) {
                    for (auto it = arg.begin(); it != arg.end(); ++it) {
                        if (it.key() != "kind" && it.key() != "op_id" && it.key() != "field") {
                            reason = "evaluate TOOL step '" + step.step_id
                                + "' batch_op ref has unsupported field '" + it.key() + "'";
                            return false;
                        }
                    }
                    if (!arg.contains("op_id") || !arg["op_id"].is_string()
                        || trimCopy(arg["op_id"].get<std::string>()).empty()) {
                        reason = "evaluate TOOL step '" + step.step_id
                            + "' batch_op ref requires nonempty op_id";
                        return false;
                    }
                    if (arg.contains("field")) {
                        if (!arg["field"].is_string()
                            || arg["field"].get<std::string>() != "result") {
                            reason = "evaluate TOOL step '" + step.step_id
                                + "' batch_op field must be \"result\"";
                            return false;
                        }
                    }
                    const std::string op_id = trimCopy(arg["op_id"].get<std::string>());
                    const auto it = id_to_index.find(op_id);
                    if (it == id_to_index.end()) {
                        reason = "evaluate TOOL step '" + step.step_id
                            + "' batch_op op_id '" + op_id
                            + "' does not name an earlier operation in the same batch";
                        return false;
                    }
                    if (it->second >= oi) {
                        reason = "evaluate TOOL step '" + step.step_id
                            + "' batch_op op_id '" + op_id
                            + "' must reference a strictly earlier operation";
                        return false;
                    }
                    continue;
                }
                if (kind != kRefKindFrameworkOp) {
                    reason = "evaluate TOOL step '" + step.step_id
                        + "' unsupported operand ref kind '" + kind + "'";
                    return false;
                }
                for (auto it = arg.begin(); it != arg.end(); ++it) {
                    if (it.key() != "from_step" && it.key() != "kind" && it.key() != "op_id"
                        && it.key() != "field") {
                        reason = "evaluate TOOL step '" + step.step_id
                            + "' operand ref has unsupported field '" + it.key() + "'";
                        return false;
                    }
                }
                if (!arg.contains("from_step") || !arg["from_step"].is_string()
                    || trimCopy(arg["from_step"].get<std::string>()).empty()) {
                    reason = "evaluate TOOL step '" + step.step_id
                        + "' framework_op ref requires nonempty from_step";
                    return false;
                }
                if (!arg.contains("op_id") || !arg["op_id"].is_string()
                    || trimCopy(arg["op_id"].get<std::string>()).empty()) {
                    reason = "evaluate TOOL step '" + step.step_id
                        + "' framework_op ref requires nonempty op_id";
                    return false;
                }
                if (arg.contains("field")) {
                    if (!arg["field"].is_string()
                        || arg["field"].get<std::string>() != "result") {
                        reason = "evaluate TOOL step '" + step.step_id
                            + "' framework_op field must be \"result\"";
                        return false;
                    }
                }
                const std::string from = trimCopy(arg["from_step"].get<std::string>());
                if (std::find(step.depends_on.begin(), step.depends_on.end(), from)
                    == step.depends_on.end()) {
                    reason = "evaluate TOOL step '" + step.step_id
                        + "' operand ref from_step '" + from
                        + "' must appear in depends_on";
                    return false;
                }
                const PlanStep* source = findPlanStepById(plan, from);
                if (!source) {
                    reason = "evaluate TOOL step '" + step.step_id
                        + "' framework_op from_step '" + from + "' does not exist in the plan";
                    return false;
                }
                if (!isEvaluateToolStep(*source)) {
                    reason = "evaluate TOOL step '" + step.step_id
                        + "' framework_op from_step '" + from + "' is not an evaluate TOOL";
                    return false;
                }
                const auto* source_ops = operationsArray(source->payload);
                if (!source_ops) {
                    reason = "evaluate TOOL step '" + step.step_id
                        + "' framework_op source '" + from
                        + "' requires payload.operations";
                    return false;
                }
                const std::string op_id = trimCopy(arg["op_id"].get<std::string>());
                std::string id_err;
                if (!findOpById(*source_ops, op_id, id_err, from)) {
                    reason = "evaluate TOOL step '" + step.step_id + "' " + id_err;
                    return false;
                }
            }
        }
    }
    return true;
}

inline const PriorStepView* findPrior(const std::vector<PriorStepView>& prior,
                                      const std::string& step_id) {
    for (const auto& p : prior) {
        if (p.step_id == step_id) {
            return &p;
        }
    }
    return nullptr;
}

inline bool authorizedFrameworkComputation(const PriorStepView& prior, std::string& err) {
    if (static_cast<StepType>(prior.step_type) != StepType::TOOL
        || prior.tool_name != "evaluate") {
        err = "framework_op source '" + prior.step_id + "' is not an evaluate TOOL";
        return false;
    }
    if (!prior.result.is_object() || prior.result.value("status", "") != "success") {
        err = "framework_op source '" + prior.step_id + "' is not a successful result";
        return false;
    }
    if (!prior.result.contains("goal_plan_authorization")
        || !prior.result["goal_plan_authorization"].is_object()
        || !prior.result["goal_plan_authorization"].value("authorized", false)
        || prior.result["goal_plan_authorization"].value("policy", "") != "evaluate_only") {
        err = "framework_op source '" + prior.step_id
            + "' lacks evaluate_only goal_plan_authorization";
        return false;
    }
    if (!prior.result.contains("data") || !prior.result["data"].is_object()
        || prior.result["data"].value("kind", "") != "framework_computation"
        || !prior.result["data"].contains("ops")
        || !prior.result["data"]["ops"].is_array()) {
        err = "framework_op source '" + prior.step_id
            + "' is not a framework_computation result";
        return false;
    }
    return true;
}

inline nlohmann::json lineageFromPriorOp(const PriorStepView& prior,
                                         const std::string& op_id) {
    nlohmann::json lineage = nlohmann::json::array();
    if (prior.result.contains("operand_resolution")
        && prior.result["operand_resolution"].is_array()) {
        for (const auto& entry : prior.result["operand_resolution"]) {
            if (!entry.is_object()) {
                continue;
            }
            if (entry.contains("op_id") && entry["op_id"].is_string()
                && trimCopy(entry["op_id"].get<std::string>()) == op_id) {
                if (entry.contains("lineage") && entry["lineage"].is_array()) {
                    for (const auto& hop : entry["lineage"]) {
                        lineage.push_back(hop);
                    }
                }
            }
        }
    }
    return lineage;
}

/**
 * Resolve evaluate payload operations for EvaluateTool.
 * - Literals pass through.
 * - framework_op → literal from authorized prior evaluate (cross-step).
 * - batch_op → pass-through ref; EvaluateTool resolves in the same left-to-right
 *   arithmetic pass (no duplicated math / no double execution).
 * When allow_binding is false, any ref fails closed.
 */
inline EffectiveOperations resolveEffectiveOperations(
    const PlanStep& evaluate_step,
    const std::vector<PriorStepView>& prior_steps,
    bool allow_binding,
    std::string& error_out) {
    EffectiveOperations out;
    error_out.clear();
    if (!isEvaluateToolStep(evaluate_step)) {
        error_out = "not an evaluate TOOL step";
        return out;
    }
    const auto* ops_in = operationsArray(evaluate_step.payload);
    if (!ops_in) {
        error_out = "evaluate payload missing operations array";
        return out;
    }

    std::unordered_set<std::string> dep_set(evaluate_step.depends_on.begin(),
                                            evaluate_step.depends_on.end());

    for (std::size_t oi = 0; oi < ops_in->size(); ++oi) {
        const auto& op_in = (*ops_in)[oi];
        if (!op_in.is_object() || !op_in.contains("op") || !op_in["op"].is_string()
            || !op_in.contains("args") || !op_in["args"].is_array()) {
            error_out = "operations[" + std::to_string(oi) + "] invalid";
            return EffectiveOperations{};
        }
        nlohmann::json op_out = nlohmann::json::object();
        op_out["op"] = op_in["op"];
        if (op_in.contains("id")) {
            op_out["id"] = op_in["id"];
        }
        const std::string this_op_id =
            (op_in.contains("id") && op_in["id"].is_string())
                ? trimCopy(op_in["id"].get<std::string>())
                : std::string{};
        nlohmann::json args_out = nlohmann::json::array();

        for (std::size_t ai = 0; ai < op_in["args"].size(); ++ai) {
            const auto& arg = op_in["args"][ai];
            nlohmann::json resolution = nlohmann::json::object();
            resolution["op_index"] = static_cast<int>(oi);
            resolution["arg_index"] = static_cast<int>(ai);
            if (!this_op_id.empty()) {
                resolution["op_id"] = this_op_id;
            }

            if (isLiteralOperand(arg)) {
                args_out.push_back(arg);
                resolution["value"] = arg;
                resolution["source_kind"] = kKindGoalLiteral;
                resolution["source_step_id"] = "";
                resolution["selector"] = nlohmann::json::object();
                resolution["lineage"] = nlohmann::json::array(
                    {nlohmann::json{{"source_kind", kKindGoalLiteral}}});
                out.operand_resolution.push_back(resolution);
                continue;
            }

            if (!isOperandRef(arg)) {
                error_out = "operations[" + std::to_string(oi) + "].args["
                    + std::to_string(ai) + "] is not a literal or ref";
                return EffectiveOperations{};
            }
            if (!allow_binding) {
                error_out = "operand binding is disabled";
                return EffectiveOperations{};
            }
            if (!arg.contains("kind") || !arg["kind"].is_string()) {
                error_out = "operand ref missing kind";
                return EffectiveOperations{};
            }
            const std::string kind = arg["kind"].get<std::string>();
            out.used_binding = true;

            if (kind == kRefKindBatchOp) {
                for (auto it = arg.begin(); it != arg.end(); ++it) {
                    if (it.key() != "kind" && it.key() != "op_id" && it.key() != "field") {
                        error_out = "batch_op ref has unsupported field '" + it.key() + "'";
                        return EffectiveOperations{};
                    }
                }
                if (!arg.contains("op_id") || !arg["op_id"].is_string()
                    || trimCopy(arg["op_id"].get<std::string>()).empty()) {
                    error_out = "batch_op ref requires nonempty op_id";
                    return EffectiveOperations{};
                }
                if (arg.contains("field") && arg["field"].is_string()
                    && arg["field"].get<std::string>() != "result") {
                    error_out = "batch_op field must be result";
                    return EffectiveOperations{};
                }
                const std::string op_id = trimCopy(arg["op_id"].get<std::string>());
                // Pass through for single-pass resolution inside EvaluateTool.
                nlohmann::json passed = {
                    {"kind", kRefKindBatchOp},
                    {"op_id", op_id},
                    {"field", "result"},
                };
                args_out.push_back(passed);
                resolution["source_kind"] = kKindIntraBatch;
                resolution["source_step_id"] = evaluate_step.step_id;
                resolution["selector"] = {
                    {"kind", kRefKindBatchOp},
                    {"op_id", op_id},
                    {"field", "result"},
                };
                resolution["lineage"] = nlohmann::json::array({
                    {{"source_kind", kKindIntraBatch},
                     {"op_id", op_id},
                     {"source_step_id", evaluate_step.step_id}},
                });
                // value filled after EvaluateTool succeeds (see fillIntraBatchResolutionValues)
                out.operand_resolution.push_back(resolution);
                continue;
            }

            if (kind != kRefKindFrameworkOp) {
                error_out = "unsupported operand ref kind '" + kind + "'";
                return EffectiveOperations{};
            }
            if (!arg.contains("from_step") || !arg["from_step"].is_string()) {
                error_out = "framework_op ref missing from_step";
                return EffectiveOperations{};
            }
            const std::string from = trimCopy(arg["from_step"].get<std::string>());
            if (dep_set.find(from) == dep_set.end()) {
                error_out = "from_step '" + from + "' not in depends_on";
                return EffectiveOperations{};
            }
            if (!arg.contains("op_id") || !arg["op_id"].is_string()
                || trimCopy(arg["op_id"].get<std::string>()).empty()) {
                error_out = "framework_op ref requires nonempty op_id";
                return EffectiveOperations{};
            }
            const std::string op_id = trimCopy(arg["op_id"].get<std::string>());
            if (arg.contains("field") && arg["field"].is_string()
                && arg["field"].get<std::string>() != "result") {
                error_out = "framework_op field must be result";
                return EffectiveOperations{};
            }

            const PriorStepView* prior = findPrior(prior_steps, from);
            if (!prior) {
                error_out = "dependency '" + from + "' has no successful prior result";
                return EffectiveOperations{};
            }
            std::string auth_err;
            if (!authorizedFrameworkComputation(*prior, auth_err)) {
                error_out = auth_err;
                return EffectiveOperations{};
            }
            const auto& source_ops = prior->result["data"]["ops"];
            const nlohmann::json* source_op =
                findOpById(source_ops, op_id, auth_err, from);
            if (!source_op) {
                error_out = auth_err;
                return EffectiveOperations{};
            }
            if (!source_op->contains("result")) {
                error_out = "source op '" + op_id + "' missing result";
                return EffectiveOperations{};
            }
            const auto& value = (*source_op)["result"];
            if (!isLiteralOperand(value)) {
                error_out = "source op '" + op_id + "' result is not a number or boolean";
                return EffectiveOperations{};
            }

            args_out.push_back(value);
            resolution["value"] = value;
            resolution["source_kind"] = kKindFrameworkVerified;
            resolution["source_step_id"] = from;
            resolution["selector"] = {
                {"kind", kRefKindFrameworkOp},
                {"op_id", op_id},
                {"field", "result"},
            };
            nlohmann::json lineage = lineageFromPriorOp(*prior, op_id);
            lineage.push_back({
                {"source_kind", kKindFrameworkVerified},
                {"source_step_id", from},
                {"op_id", op_id},
            });
            resolution["lineage"] = lineage;
            if (prior->result.value("inputs_include_model_extracted", false)) {
                out.inputs_include_model_extracted = true;
            }
            for (const auto& hop : lineage) {
                if (hop.is_object()
                    && hop.value("source_kind", "") == kKindModelExtracted) {
                    out.inputs_include_model_extracted = true;
                }
            }
            out.operand_resolution.push_back(resolution);
        }

        op_out["args"] = args_out;
        out.operations.push_back(op_out);
    }
    return out;
}

/** After EvaluateTool success, fill operand_resolution.value for intra-batch refs. */
inline void fillIntraBatchResolutionValues(nlohmann::json& operand_resolution,
                                           const nlohmann::json& tool_output) {
    if (!operand_resolution.is_array() || !tool_output.is_object()) {
        return;
    }
    if (!tool_output.contains("data") || !tool_output["data"].is_object()
        || !tool_output["data"].contains("ops") || !tool_output["data"]["ops"].is_array()) {
        return;
    }
    const auto& ops = tool_output["data"]["ops"];
    for (auto& entry : operand_resolution) {
        if (!entry.is_object()) {
            continue;
        }
        if (entry.value("source_kind", "") != kKindIntraBatch) {
            continue;
        }
        if (!entry.contains("selector") || !entry["selector"].is_object()) {
            continue;
        }
        const auto& sel = entry["selector"];
        if (sel.value("kind", "") != kRefKindBatchOp || !sel.contains("op_id")
            || !sel["op_id"].is_string()) {
            continue;
        }
        const std::string want = trimCopy(sel["op_id"].get<std::string>());
        for (const auto& op : ops) {
            if (!op.is_object() || !op.contains("id") || !op["id"].is_string()) {
                continue;
            }
            if (trimCopy(op["id"].get<std::string>()) != want) {
                continue;
            }
            if (op.contains("result")) {
                entry["value"] = op["result"];
            }
            break;
        }
    }
}

inline nlohmann::json provenanceToJson(const EffectiveOperations& eff) {
    return {
        {"operand_resolution", eff.operand_resolution},
        {"inputs_include_model_extracted", eff.inputs_include_model_extracted},
        {"used_binding", eff.used_binding},
    };
}

}  // namespace EvaluateStepOperands
}  // namespace Thoth
