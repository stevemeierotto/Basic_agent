/*
 * Copyright (c) 2025 Steve Meierotto
 *
 * Thoth — PlanValidator implementation
 *
 * Licensed under the MIT License (see LICENSE in project root)
 */

#include "../include/plan_validator.h"
#include "../include/evaluate_tool.h"
#include "../include/goal_text_utils.h"
#include "../include/retrieval_step_query.h"
#include "../include/json.hpp"
#include <algorithm>
#include <functional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace Thoth {

namespace {

bool stepHasToolPayload(const PlanStep& step) {
    if (step.type == StepType::TOOL) {
        return true;
    }
    if (!step.payload.is_object()) {
        return false;
    }
    return step.payload.contains("tool") || step.payload.contains("tool_name");
}

std::string resolveToolName(const PlanStep& step) {
    if (step.payload.is_object()) {
        if (step.payload.contains("tool") && step.payload["tool"].is_string()) {
            return step.payload["tool"].get<std::string>();
        }
        if (step.payload.contains("tool_name") && step.payload["tool_name"].is_string()) {
            return step.payload["tool_name"].get<std::string>();
        }
    }
    if (step.tool.is_string()) {
        return step.tool.get<std::string>();
    }
    if (step.tool.is_object()) {
        if (step.tool.contains("tool") && step.tool["tool"].is_string()) {
            return step.tool["tool"].get<std::string>();
        }
        if (step.tool.contains("tool_name") && step.tool["tool_name"].is_string()) {
            return step.tool["tool_name"].get<std::string>();
        }
    }
    return {};
}

bool isEvaluateToolStep(const PlanStep& step) {
    return (step.type == StepType::TOOL || stepHasToolPayload(step))
        && resolveToolName(step) == EvaluateTool::kName;
}

/** Empty LLM depends_on → wait for every preceding step (preserves explicit lists). */
void wirePrecedingLlmDependencies(Plan& plan, bool& repaired) {
    for (std::size_t i = 0; i < plan.steps.size(); ++i) {
        auto& step = plan.steps[i];
        if (step.type != StepType::LLM || !step.depends_on.empty() || i == 0) {
            continue;
        }
        step.depends_on.clear();
        step.depends_on.reserve(i);
        for (std::size_t j = 0; j < i; ++j) {
            step.depends_on.push_back(plan.steps[j].step_id);
        }
        repaired = true;
    }
}

/**
 * Stage 4a: each evaluate TOOL must be listed in a subsequent LLM depends_on so
 * Stage 3 delivery can include it. If missing, append to the nearest later LLM.
 */
bool wireEvaluateIntoConsumingLlm(Plan& plan, bool& repaired, std::string& reason) {
    for (std::size_t i = 0; i < plan.steps.size(); ++i) {
        const auto& step = plan.steps[i];
        if (!isEvaluateToolStep(step)) {
            continue;
        }

        bool consumed = false;
        std::size_t nearest_llm = plan.steps.size();
        for (std::size_t j = i + 1; j < plan.steps.size(); ++j) {
            if (plan.steps[j].type != StepType::LLM) {
                continue;
            }
            if (nearest_llm == plan.steps.size()) {
                nearest_llm = j;
            }
            const auto& deps = plan.steps[j].depends_on;
            if (std::find(deps.begin(), deps.end(), step.step_id) != deps.end()) {
                consumed = true;
                break;
            }
        }
        if (consumed) {
            continue;
        }
        if (nearest_llm == plan.steps.size()) {
            reason = "evaluate TOOL step '" + step.step_id
                + "' must precede a consuming LLM step";
            return false;
        }
        plan.steps[nearest_llm].depends_on.push_back(step.step_id);
        repaired = true;
    }
    return true;
}

/** Stage 4a: evaluate payloads must carry literal JSON number/boolean operands. */
bool validateEvaluateLiteralOperands(const Plan& plan, std::string& reason) {
    for (const auto& step : plan.steps) {
        if (!isEvaluateToolStep(step)) {
            continue;
        }
        if (!step.payload.is_object()) {
            reason = "evaluate TOOL step '" + step.step_id
                + "' requires payload.operations array with literal operands";
            return false;
        }
        // Accept top-level operations or nested args.operations (WorkflowEngine extractToolArgs).
        const nlohmann::json* operations = nullptr;
        if (step.payload.contains("operations") && step.payload["operations"].is_array()) {
            operations = &step.payload["operations"];
        } else if (step.payload.contains("args") && step.payload["args"].is_object()
                   && step.payload["args"].contains("operations")
                   && step.payload["args"]["operations"].is_array()) {
            operations = &step.payload["args"]["operations"];
        }
        if (!operations) {
            reason = "evaluate TOOL step '" + step.step_id
                + "' requires payload.operations array with literal operands";
            return false;
        }
        for (const auto& op : *operations) {
            if (!op.is_object() || !op.contains("args") || !op["args"].is_array()) {
                reason = "evaluate TOOL step '" + step.step_id
                    + "' operations require an args array of literal JSON numbers or booleans";
                return false;
            }
            for (const auto& arg : op["args"]) {
                if (!arg.is_number() && !arg.is_boolean()) {
                    reason = "evaluate TOOL step '" + step.step_id
                        + "' operands must be JSON numbers or booleans "
                          "(literal goal-supplied values only)";
                    return false;
                }
            }
        }
    }
    return true;
}

bool hasDuplicateStepIds(const Plan& plan, std::string& reason) {
    std::unordered_set<std::string> seen;
    for (const auto& step : plan.steps) {
        if (step.step_id.empty()) {
            continue;
        }
        if (!seen.insert(step.step_id).second) {
            reason = "Duplicate step_id '" + step.step_id + "'";
            return true;
        }
    }
    return false;
}

bool hasUnknownDependencies(const Plan& plan, std::string& reason) {
    std::unordered_set<std::string> ids;
    for (const auto& step : plan.steps) {
        if (!step.step_id.empty()) {
            ids.insert(step.step_id);
        }
    }
    for (const auto& step : plan.steps) {
        for (const auto& dep : step.depends_on) {
            if (ids.find(dep) == ids.end()) {
                reason = "Unknown depends_on '" + dep + "' on step '" + step.step_id + "'";
                return true;
            }
        }
    }
    return false;
}

bool hasDependencyCycle(const Plan& plan, std::string& reason) {
    std::unordered_map<std::string, std::vector<std::string>> adj;
    adj.reserve(plan.steps.size());
    for (const auto& step : plan.steps) {
        adj[step.step_id] = step.depends_on;
    }

    enum class Color { White, Gray, Black };
    std::unordered_map<std::string, Color> color;
    for (const auto& step : plan.steps) {
        color[step.step_id] = Color::White;
    }

    std::function<bool(const std::string&)> dfs = [&](const std::string& id) -> bool {
        color[id] = Color::Gray;
        const auto it = adj.find(id);
        if (it != adj.end()) {
            for (const auto& dep : it->second) {
                const auto cit = color.find(dep);
                if (cit == color.end()) {
                    continue;
                }
                if (cit->second == Color::Gray) {
                    reason = "Dependency cycle involving step '" + id + "'";
                    return true;
                }
                if (cit->second == Color::White && dfs(dep)) {
                    return true;
                }
            }
        }
        color[id] = Color::Black;
        return false;
    };

    for (const auto& step : plan.steps) {
        if (color[step.step_id] == Color::White && dfs(step.step_id)) {
            return true;
        }
    }
    return false;
}

bool rejectToolAndNodePolicy(const Plan& plan, ToolPlanPolicy policy, std::string& reason) {
    if (policy == ToolPlanPolicy::None) {
        for (const auto& step : plan.steps) {
            if (step.type == StepType::TOOL || stepHasToolPayload(step)) {
                reason = "TOOL steps are not allowed for corpus Q&A plans";
                return true;
            }
            if (step.type == StepType::NODE) {
                reason = "NODE steps are not allowed for corpus Q&A plans";
                return true;
            }
        }
        return false;
    }

    // EvaluateOnly: NODE forbidden; TOOL only when name is exactly evaluate;
    // evaluate must not precede the first RETRIEVAL.
    bool sawRetrieval = false;
    for (const auto& step : plan.steps) {
        if (step.type == StepType::NODE) {
            reason = "NODE steps are not allowed for corpus Q&A plans";
            return true;
        }
        if (step.type == StepType::RETRIEVAL) {
            sawRetrieval = true;
        }
        if (step.type == StepType::TOOL || stepHasToolPayload(step)) {
            const std::string name = resolveToolName(step);
            if (name.empty()) {
                reason = "TOOL step missing tool name";
                return true;
            }
            if (name != EvaluateTool::kName) {
                reason = "Only the evaluate tool is allowed for corpus Q&A plans";
                return true;
            }
            if (!sawRetrieval) {
                reason = "evaluate TOOL steps must appear after the first RETRIEVAL";
                return true;
            }
        }
    }
    return false;
}

} // namespace

Plan PlanValidator::createFallbackPlan(const std::string& plan_id, const std::string& goal) {
    const std::string cleanGoal = cleanGoalForStorage(goal);

    Plan plan;
    plan.plan_id = plan_id;
    plan.goal = cleanGoal;
    plan.status = PlanStatus::ACTIVE;

    PlanStep retrieval;
    retrieval.step_id = "retrieve-context";
    retrieval.description = "Retrieve relevant corpus context";
    retrieval.type = StepType::RETRIEVAL;
    retrieval.payload = {{"query", cleanGoal}, {"top_k", 5}};

    PlanStep synthesis;
    synthesis.step_id = "synthesize";
    synthesis.description = "Summarize findings from retrieved context";
    synthesis.type = StepType::LLM;
    synthesis.depends_on = {"retrieve-context"};
    synthesis.payload = nlohmann::json::object();
    // Phase A: disable synthesis retries until Phase B cancellation semantics.
    synthesis.failure_policy.max_retries = 0;

    plan.steps = {retrieval, synthesis};
    return plan;
}

PlanValidationResult PlanValidator::validateAndRepair(Plan& plan, bool allow_tool_steps) {
    return validateAndRepair(
        plan, allow_tool_steps ? ToolPlanPolicy::EvaluateOnly : ToolPlanPolicy::None);
}

PlanValidationResult PlanValidator::validateAndRepair(Plan& plan, ToolPlanPolicy policy) {
    PlanValidationResult result;

    if (plan.steps.empty()) {
        result.reason = "Plan has no steps";
        return result;
    }

    if (rejectToolAndNodePolicy(plan, policy, result.reason)) {
        return result;
    }

    bool hasRetrieval = false;
    bool hasLlm = false;
    for (const auto& step : plan.steps) {
        if (step.type == StepType::RETRIEVAL) {
            hasRetrieval = true;
        }
        if (step.type == StepType::LLM) {
            hasLlm = true;
        }
    }

    // Corpus Q&A structural rules apply for None and EvaluateOnly (never unrestricted).
    if (!hasRetrieval) {
        result.reason = "Corpus Q&A plan requires a RETRIEVAL step";
        return result;
    }
    if (!hasLlm) {
        result.reason = "Corpus Q&A plan requires an LLM step";
        return result;
    }

    const auto firstNonTool = std::find_if(plan.steps.begin(), plan.steps.end(), [](const PlanStep& s) {
        return s.type != StepType::TOOL;
    });
    if (firstNonTool != plan.steps.end() && firstNonTool->type != StepType::RETRIEVAL) {
        result.reason = "First executable step must be RETRIEVAL";
        return result;
    }
    if (firstNonTool != plan.steps.end() && !firstNonTool->depends_on.empty()) {
        result.reason = "First RETRIEVAL step must have empty depends_on";
        return result;
    }

    if (plan.steps.size() < 2) {
        result.reason = "Plan must contain at least 2 steps";
        return result;
    }

    for (const auto& step : plan.steps) {
        if (step.type != StepType::RETRIEVAL) {
            continue;
        }
        const bool queryOk = step.payload.is_object() && step.payload.contains("query")
            && step.payload["query"].is_string()
            && step.payload["query"].get<std::string>().find_first_not_of(" \t\n\r")
                   != std::string::npos;
        if (!queryOk) {
            result.reason = "RETRIEVAL step requires a nonempty query";
            return result;
        }
    }

    if (!RetrievalStepQuery::validateRetrievalPayloadFields(plan, result.reason)) {
        return result;
    }

    if (hasDuplicateStepIds(plan, result.reason)) {
        return result;
    }
    if (hasUnknownDependencies(plan, result.reason)) {
        return result;
    }
    if (hasDependencyCycle(plan, result.reason)) {
        return result;
    }

    wirePrecedingLlmDependencies(plan, result.depends_on_repaired);

    if (policy == ToolPlanPolicy::EvaluateOnly) {
        if (!validateEvaluateLiteralOperands(plan, result.reason)) {
            return result;
        }
        if (!wireEvaluateIntoConsumingLlm(plan, result.depends_on_repaired, result.reason)) {
            return result;
        }
    }

    // Re-check after automatic wiring: repairs may introduce unknown ids or cycles
    // (e.g. forward depends_on into an empty-LLM / evaluate consumer that then
    // gets the earlier step appended). Forward-dependency semantics are unchanged;
    // cycles simply fail closed.
    if (hasUnknownDependencies(plan, result.reason)) {
        return result;
    }
    if (hasDependencyCycle(plan, result.reason)) {
        return result;
    }

    // Phase A: LLM/synthesis steps do not retry under the shared step deadline.
    for (auto& step : plan.steps) {
        if (step.type == StepType::LLM) {
            step.failure_policy.max_retries = 0;
        }
    }

    result.valid = true;
    return result;
}

} // namespace Thoth
