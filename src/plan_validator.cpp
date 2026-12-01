/*
 * Copyright (c) 2025 Steve Meierotto
 *
 * Thoth — PlanValidator implementation
 *
 * Licensed under the MIT License (see LICENSE in project root)
 */

#include "../include/plan_validator.h"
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
    PlanValidationResult result;

    if (plan.steps.empty()) {
        result.reason = "Plan has no steps";
        return result;
    }

    if (!allow_tool_steps) {
        for (const auto& step : plan.steps) {
            if (step.type == StepType::TOOL || stepHasToolPayload(step)) {
                result.reason = "TOOL steps are not allowed for corpus Q&A plans";
                return result;
            }
            if (step.type == StepType::NODE) {
                result.reason = "NODE steps are not allowed for corpus Q&A plans";
                return result;
            }
        }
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

    if (!allow_tool_steps) {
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
    }

    if (plan.steps.size() < 2) {
        result.reason = "Plan must contain at least 2 steps";
        return result;
    }

    if (!allow_tool_steps) {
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
