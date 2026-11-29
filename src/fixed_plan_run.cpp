/*
 * Copyright (c) 2026 Steve Meierotto
 *
 * Thoth — experimental fixed-plan load/validate for EGAR-LX pilots
 *
 * Licensed under the MIT License (see LICENSE in project root)
 */

#include "../include/fixed_plan_run.h"
#include "../include/alp_sha256.h"

#include <cctype>
#include <fstream>
#include <sstream>

namespace Thoth {
namespace {

bool isPendingUnstarted(const PlanStep& step) {
    if (step.status != StepStatus::PENDING) {
        return false;
    }
    if (step.retry_count != 0) {
        return false;
    }
    if (step.started_at_ms != 0 || step.completed_at_ms != 0) {
        return false;
    }
    if (!step.result.is_null() && !(step.result.is_object() && step.result.empty())) {
        return false;
    }
    return true;
}

} // namespace

std::string normalizeFixedPlanGoalText(const std::string& text) {
    std::size_t begin = 0;
    while (begin < text.size()
           && std::isspace(static_cast<unsigned char>(text[begin]))) {
        ++begin;
    }
    std::size_t end = text.size();
    while (end > begin
           && std::isspace(static_cast<unsigned char>(text[end - 1]))) {
        --end;
    }
    return text.substr(begin, end - begin);
}

bool validateFixedExperimentalPlan(const Plan& plan,
                                   const std::string& expected_goal,
                                   std::string& error) {
    error.clear();
    const std::string want = normalizeFixedPlanGoalText(expected_goal);
    const std::string got = normalizeFixedPlanGoalText(plan.goal);
    if (want.empty()) {
        error = "expected goal text is empty";
        return false;
    }
    if (got != want) {
        error = "fixed plan goal does not match expected goal";
        return false;
    }
    if (plan.status != PlanStatus::ACTIVE) {
        error = "fixed plan status must be ACTIVE";
        return false;
    }
    if (plan.reflection_pending) {
        error = "fixed plan must not be reflection_pending";
        return false;
    }
    if (plan.steps.size() != 2) {
        error = "fixed plan must contain exactly two steps (RETRIEVAL then LLM)";
        return false;
    }
    const PlanStep& retrieval = plan.steps[0];
    const PlanStep& llm = plan.steps[1];
    if (retrieval.type != StepType::RETRIEVAL) {
        error = "fixed plan step 0 must be RETRIEVAL";
        return false;
    }
    if (llm.type != StepType::LLM) {
        error = "fixed plan step 1 must be LLM";
        return false;
    }
    if (retrieval.step_id.empty() || llm.step_id.empty()) {
        error = "fixed plan steps require nonempty step_id";
        return false;
    }
    if (retrieval.step_id == llm.step_id) {
        error = "fixed plan step_ids must be distinct";
        return false;
    }
    if (!isPendingUnstarted(retrieval) || !isPendingUnstarted(llm)) {
        error = "fixed plan steps must be PENDING and unstarted";
        return false;
    }
    if (!retrieval.depends_on.empty()) {
        error = "RETRIEVAL step must not declare depends_on";
        return false;
    }
    if (llm.depends_on.size() != 1 || llm.depends_on[0] != retrieval.step_id) {
        error = "LLM step depends_on must list only the RETRIEVAL step_id";
        return false;
    }
    if (!retrieval.payload.is_object()
        || !retrieval.payload.contains("query")
        || !retrieval.payload["query"].is_string()
        || retrieval.payload["query"].get<std::string>().empty()) {
        error = "RETRIEVAL payload.query must be a nonempty string";
        return false;
    }
    if (!retrieval.payload.contains("top_k")
        || !retrieval.payload["top_k"].is_number_integer()
        || retrieval.payload["top_k"].get<int>() <= 0) {
        error = "RETRIEVAL payload.top_k must be a positive integer";
        return false;
    }
    const std::string task = fixedExperimentalSynthesisTask(plan);
    if (task.empty()) {
        error = "LLM step requires nonempty description or payload.prompt";
        return false;
    }
    if (retrieval.failure_policy.revise_plan_on_failure
        || llm.failure_policy.revise_plan_on_failure) {
        error = "fixed plan steps must set revise_plan_on_failure=false";
        return false;
    }
    return true;
}

bool loadFixedExperimentalPlanFile(const std::string& path,
                                   const std::string& expected_goal,
                                   Plan& out,
                                   std::string& error) {
    out = Plan();
    error.clear();
    if (path.empty()) {
        error = "fixed plan path is empty";
        return false;
    }
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        error = "fixed plan file could not be read: " + path;
        return false;
    }
    std::ostringstream buffer;
    buffer << in.rdbuf();
    if (in.bad()) {
        error = "fixed plan file could not be read: " + path;
        return false;
    }
    const std::string text = buffer.str();
    if (text.find('\0') != std::string::npos) {
        error = "fixed plan file is not valid text: " + path;
        return false;
    }
    nlohmann::json root;
    try {
        root = nlohmann::json::parse(text);
    } catch (const std::exception& ex) {
        error = std::string("fixed plan JSON parse failed: ") + ex.what();
        return false;
    } catch (...) {
        error = "fixed plan JSON parse failed";
        return false;
    }
    try {
        out = Plan::from_json(root);
    } catch (const std::exception& ex) {
        error = std::string("fixed plan from_json failed: ") + ex.what();
        out = Plan();
        return false;
    } catch (...) {
        error = "fixed plan from_json failed";
        out = Plan();
        return false;
    }
    // Normalize stored goal to the expected goal text when identity matches.
    if (!validateFixedExperimentalPlan(out, expected_goal, error)) {
        out = Plan();
        return false;
    }
    out.goal = normalizeFixedPlanGoalText(expected_goal);
    if (out.plan_id.empty()) {
        out.plan_id = "fixed-plan-experimental";
    }
    out.status = PlanStatus::ACTIVE;
    out.current_index = 0;
    out.reflection_pending = false;
    out.reflection_count = 0;
    return true;
}

std::string fixedExperimentalPlanSha256(const Plan& plan) {
    return sha256Hex(plan.to_json().dump());
}

std::string fixedExperimentalRetrievalQuery(const Plan& plan) {
    if (plan.steps.empty()) {
        return {};
    }
    const auto& step = plan.steps[0];
    if (step.type != StepType::RETRIEVAL || !step.payload.is_object()) {
        return {};
    }
    if (!step.payload.contains("query") || !step.payload["query"].is_string()) {
        return {};
    }
    return step.payload["query"].get<std::string>();
}

std::string fixedExperimentalSynthesisTask(const Plan& plan) {
    if (plan.steps.size() < 2) {
        return {};
    }
    const auto& step = plan.steps[1];
    if (step.type != StepType::LLM) {
        return {};
    }
    if (step.payload.is_object() && step.payload.contains("prompt")
        && step.payload["prompt"].is_string()) {
        const std::string prompt = step.payload["prompt"].get<std::string>();
        if (!prompt.empty()) {
            return prompt;
        }
    }
    return step.description;
}

} // namespace Thoth
