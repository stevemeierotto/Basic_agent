/*
 * Copyright (c) 2025 Steve Meierotto
 * 
 * Thoth — Cognate Phase 1.2
 *
 * Licensed under the MIT License (see LICENSE in project root)
 */

#pragma once

#include "iplanner.h"
#include "memory.h"
#include "rag.h"
#include "llm_interface.h"
#include "prompt_factory.h"
#include "generation_call.h"
#include "plan_validator.h"

#include <optional>
#include <string>
#include <vector>

class Config;

namespace Thoth {

struct GeneratedPlanAssessment {
    std::optional<Plan> plan;
    std::string reason;
    bool depends_on_repaired = false;
};

enum class PlannerFailureClass {
    None,
    Length,
    Parse,
    Schema,
    Provider
};

const char* plannerFailureClassLabel(PlannerFailureClass failure);

GeneratedPlanAssessment assessGeneratedPlan(const std::string& llm_response,
                                            const std::string& plan_id,
                                            const std::string& prompt_goal,
                                            ToolPlanPolicy policy = ToolPlanPolicy::None,
                                            bool allow_operand_binding = false);

GeneratedPlanAssessment assessGeneratedPlan(const std::string& llm_response,
                                            const std::string& plan_id,
                                            const std::string& prompt_goal,
                                            bool allow_tool_steps);

/** Stage 2 Path A: Bid envelope → scaffold → validateAndRepair(EvaluateOnly). */
GeneratedPlanAssessment assessIntentEnvelope(const std::string& llm_response,
                                             const std::string& plan_id,
                                             const std::string& prompt_goal,
                                             bool allow_operand_binding);

PlannerFailureClass classifyPlannerFailure(bool provider_ok,
                                           const std::string& finish_reason,
                                           const std::string& assessment_reason,
                                           bool plan_accepted);

std::string buildPlannerRetryPrompt(const std::string& prompt,
                                    const std::string& validation_reason,
                                    const std::string& previous_response,
                                    PlannerFailureClass failure,
                                    ToolPlanPolicy tool_policy = ToolPlanPolicy::None,
                                    bool allow_operand_binding = false,
                                    bool allow_intent_scaffold = false);

struct LibraryProvenance {
    std::string path;
    std::string sha256;
    std::string build_id;
};

/** Provenance of the loaded libbasic_agent.so. Does not substitute a build-tree path. */
LibraryProvenance loadedLibraryProvenance();

}  // namespace Thoth

/**
 * @brief Concrete implementation of IPlanner that generates plans using an LLM.
 */
class LLMPlanner : public IPlanner {
public:
    explicit LLMPlanner(std::shared_ptr<Memory> memory, 
                        std::shared_ptr<RAGPipeline> rag, 
                        std::shared_ptr<PromptFactory> prompt_factory,
                        LLMInterface* llm);
    ~LLMPlanner() override = default;

    /** Runtime config for Stage 2 evaluate-only plan policy (optional). */
    void setConfig(Config* cfg) { config_ = cfg; }

    Plan create_plan(const std::string& goal) override;
    Plan create_plan(const std::string& goal,
                     const std::string& continuation_core_context) override;
    Plan create_plan(const std::string& goal,
                     const std::string& continuation_core_context,
                     const std::string& predecessor_lineage_context) override;
    Plan revise_plan(const Plan& existing_plan,
                     const nlohmann::json& step_result) override;

    /** Production revision prompt, hashed. Does not call the model. */
    std::string revisionWrapperSha256(const Plan& existing_plan,
                                      const nlohmann::json& step_result) const;

private:
    std::shared_ptr<Memory> memory_;
    std::shared_ptr<RAGPipeline> rag_;
    std::shared_ptr<PromptFactory> prompt_factory_;
    LLMInterface* llm_;
    Config* config_ = nullptr;

    Thoth::ToolPlanPolicy activeToolPlanPolicy() const;
    bool allowOperandBinding() const;
    /** True when evaluate-in-plans and operator-selected intent scaffold are ON. */
    bool allowIntentScaffold() const;

    std::string generate_uuid();
    /** Accepted raw-goal vector and the exact text it was embedded from. */
    struct GoalEmbedding {
        std::string text;
        std::vector<float> vector;
    };
    /**
     * Persists the plan row. Reuses `goal` only when its vector is nonempty and its
     * text equals the goal text this call would embed. Otherwise embeds here.
     */
    void save_plan(const Plan& plan, const GoalEmbedding& goal = {});
    std::string buildRevisionPromptText(const Plan& existing_plan,
                                        const nlohmann::json& step_result) const;
    void logGeneration(const Thoth::GenerationOutcome& outcome,
                       bool validation_ok,
                       bool fallback_used,
                       bool kept_existing_plan,
                       bool depends_on_repaired,
                       Thoth::PlannerFailureClass failure,
                       const std::string& attempt_disposition,
                       const Plan& recorded_plan) const;
};
