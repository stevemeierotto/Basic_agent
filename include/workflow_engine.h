/*
 * Copyright (c) 2025 Steve Meierotto
 * 
 * Thoth — WorkflowEngine Phase 1
 *
 * Licensed under the MIT License (see LICENSE in project root)
 */

#pragma once

#include <future>
#include <mutex>
#include <memory>
#include "plan.h"
#include "json.hpp"
#include "episodic_learning_eval.h"

// Forward declarations
class ToolRegistry;
class RAGPipeline;
class Memory;
class LLMInterface;
class Config;
class IndexManager;
class EmbeddingEngine;

namespace Thoth {

class StepMetricsRepository;
struct E2EvalConfig;
class SealedEpisodeInjectionLog;

/**
 * @brief Represents the outcome of a single PlanStep execution.
 */
struct StepResult {
    std::string step_id;            // ID of the step that produced this result
    bool success = false;
    nlohmann::json data;            // The structured output of the step
    std::string error_message;      // Human-readable error if failed
    int final_retry_count = 0;      // How many retries were actually performed
    int64_t latency_ms = 0;         // Execution duration
    /** B2 observation transport — semantically frozen after B2; default NONE = no event. */
    E2RunBlockReason run_block_reason = E2RunBlockReason::NONE;
};

/**
 * @brief Prior completed steps passed into LLM synthesis.
 */
struct PriorStepContext {
    std::string step_id;
    int step_type = 0;
    std::string description;
    nlohmann::json result;
    /** Declared dependencies from the source plan; used for transitive delivery scope. */
    std::vector<std::string> depends_on;
    /** Resolved TOOL name; empty for non-TOOL steps. */
    std::string tool_name;
};

struct StepExecutionContext {
    std::string goal;
    std::string task_id;
    std::string session_id;
    std::vector<PriorStepContext> prior_steps;
    /**
     * Bounded predecessor lineage digest (four epistemic sections). Empty when
     * the plan has no predecessor_trajectory_id or the load yields nothing.
     * Truncatable; never shrinks fresh [Retrieved Context].
     */
    std::string predecessor_lineage;
    nlohmann::json predecessor_lineage_provenance = nlohmann::json::object();
    /**
     * Option A: delivery-truncated mid-episode reasoning checkpoint brief.
     * Full accepted assessment remains on trajectory capture; this string is
     * truncatable synthesis context only (not protected Continuation core).
     */
    std::string in_episode_progress_brief;
    /** C7 Phase 3: snapshot G/C/T at dispatch — safe for parallel RETRIEVAL. */
    std::vector<float> goal_embedding;
    std::vector<float> current_embedding;
    std::vector<float> trajectory_embedding;
    /** E2 A4: evaluation-only STRICT kernel context (injected by harness; null in production). */
    const SealedEpisodeInjectionLog* e2_strict_episode_log = nullptr;
    const E2EvalConfig* e2_eval_config = nullptr;
    /** Resolved evidence directory for one fixed-evidence goal. Empty for production retrieval. */
    std::vector<std::string> fixed_evidence_roots;
    /**
     * When nonempty, LLM consumers that depend on this recovery retrieval pack
     * those chunks first. Empty on ordinary plans; packing stays plan-order.
     */
    std::string information_gap_recovery_retrieval_step_id;
};

/**
 * @brief The WorkflowEngine is the execution harness for Thoth.
 */
class WorkflowEngine {
public:
    WorkflowEngine(
        std::shared_ptr<ToolRegistry> toolRegistry,
        std::shared_ptr<RAGPipeline> ragPipeline,
        std::shared_ptr<Memory> memory,
        std::shared_ptr<StepMetricsRepository> metricsRepo,
        LLMInterface* llm = nullptr);

    void setLLMInterface(LLMInterface* llm) { llm_ = llm; }
    void setConfig(Config* cfg) { config_ = cfg; }

    virtual ~WorkflowEngine() = default;

    /**
     * @brief Executes a single PlanStep synchronously.
     */
    virtual StepResult executeStep(const PlanStep& step,
                                   const std::string& planId = "",
                                   const StepExecutionContext& context = {});

    /**
     * @brief Executes a single PlanStep asynchronously with timeout.
     */
    virtual std::future<StepResult> executeStepAsync(const PlanStep& step,
                                                     const std::string& planId = "",
                                                     const StepExecutionContext& context = {});

private:
    StepResult executeTool(const PlanStep& step,
                           const StepExecutionContext& context = {});
    StepResult executeRetrieval(const PlanStep& step,
                                const std::string& planId,
                                const StepExecutionContext& context);
    StepResult executeNode(const PlanStep& step);
    StepResult executeLLM(const PlanStep& step,
                          const std::string& planId,
                          const StepExecutionContext& context);

    bool validateInput(const nlohmann::json& input, const nlohmann::json& schema, std::string& error);

    std::shared_ptr<ToolRegistry> toolRegistry_;
    std::shared_ptr<RAGPipeline> ragPipeline_;
    std::shared_ptr<Memory> memory_;
    std::shared_ptr<StepMetricsRepository> metricsRepo_;
    LLMInterface* llm_ = nullptr;
    Config* config_ = nullptr;
};

} // namespace Thoth
