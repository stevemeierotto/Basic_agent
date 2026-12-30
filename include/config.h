#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <mutex>

class Config {
public:
    Config();
    // Core LLM parameters
    double temperature = 0.7;
    double top_p = 1.0;
    
    int max_tokens = 512;
    /**
     * Chat prompt assembly budget (characters). Independent of max_tokens /
     * generation ceiling. Default 16384 — see ChatPrompt::kDefaultChatMaxContextChars.
     */
    int chat_max_context_chars = 16384;
    int max_results = 5;
    double similarity_threshold =0.6;
    std::string similarity_metric = "cosine";  // "cosine", "dot", "euclidean", "jaccard"

    std::string llm_model = "chat-model";
    std::string embedding_model = "nomic-embed-text:v1.5";

    /** Inference service origins (env vars take precedence over these). */
    std::string inference_base_url;
    std::string embed_base_url;

    // Runtime parameters
    int verbosity = 1;  // 0 = silent, 1 = normal, 2 = debug
    bool grag_directional = true; // Phase 7 toggle
    int max_retries = 3;
    std::string log_level = "INFO";
    bool log_to_console = false;
    size_t log_rotate_max_bytes = 4 * 1024 * 1024;
    size_t log_rotate_max_files = 5;
    size_t log_max_string_length = 512;

    // Resource controls
    size_t memory_limit_mb = 256;   // soft cap for memory
    size_t disk_quota_mb = 512;     // max RAG/index size
    std::string database_path = ""; // Path to SQLite database

    // Tool flags
    bool enable_tools = true;
    bool allow_network = true;
    bool allow_shell_exec = false;
    bool allow_web = true;
    bool allow_file_io = true;
    /**
     * Stage 2/4a: permit evaluate-only TOOL steps on goal plans (default OFF).
     * Env: THOTH_ALLOW_EVALUATE_TOOL_IN_PLANS=1.
     * When ON, planner generation/revision/retry may emit evaluate with goal-literal
     * operands (Stage 4a). Still not advertised in chat or Slice C capability lists.
     * Dispatch-time enforcement still required for resumed/manual plans.
     */
    bool allow_evaluate_tool_in_plans = false;
    /**
     * Stage 4b.1: permit framework_op and named intra-batch batch_op operand refs
     * on evaluate plans (default OFF). Env: THOTH_ALLOW_EVALUATE_OPERAND_BINDING=1.
     * Requires allow_evaluate_tool_in_plans for planner advertising; dispatch still
     * resolves/fail-closes at runtime. Stage 4a literal-only when OFF.
     */
    bool allow_evaluate_operand_binding = false;
    /**
     * Stage 2: computational intent scaffold (default OFF). Operator-selected.
     * Env: THOTH_ALLOW_EVALUATE_INTENT_SCAFFOLD=1.
     * When ON with allow_evaluate_tool_in_plans, planner asks for a Bid envelope
     * and the framework builds RETRIEVAL→evaluate→LLM (or abstain RETRIEVAL→LLM).
     * When OFF, full-plan EvaluateOnly / RETRIEVAL–LLM planning is unchanged.
     * batch_op still requires allow_evaluate_operand_binding.
     */
    bool allow_evaluate_intent_scaffold = false;

    // Phase 5.1: Retrieval Weights
    float wq = 0.4f;
    float wd = 0.4f;
    float wt = -0.05f;
    float keyword_weight = 0.3f;
    float graph_weight = 0.3f;

    // Cognate V2 — Scientific Reasoning Settings
    float convergence_epsilon = 0.05f;
    int stability_window = 2;
    int max_scientific_iterations = 5;

    /** Reflection replan cycles allowed per goal (0 = disabled). Env: THOTH_MAX_REFLECTIONS. */
    int max_reflections = 2;

    /**
     * Goal wall-clock scheduling budget in milliseconds (0 = disabled).
     * Env: THOTH_GOAL_WALL_CLOCK_BUDGET_SECONDS (positive seconds → ms).
     * Gates new work after deadline; does not cancel in-flight calls.
     */
    std::int64_t goal_wall_clock_budget_ms = 0;

    /** C7: cap retrieved context chars for LLM synthesis steps. */
    int synthesis_max_context_chars = 8192;
    /** C7: Ollama num_predict for synthesis steps (planner uses max_tokens). */
    int synthesis_num_predict = 512;
    /** C7 Phase 3: cap concurrent RETRIEVAL steps (dispatch + prefetch). */
    int max_parallel_retrieval = 4;
    /** C7 Phase 3: start RETRIEVAL when only one RUNNING dependency remains. */
    bool enable_retrieval_prefetch = true;

    /**
     * EGAR Slice C: assessment-guided continuation after durable Stage 2
     * (default OFF). Env: THOTH_ASSESSMENT_GUIDED_CONTINUATION=1.
     */
    bool enable_assessment_guided_continuation = false;

    /**
     * Option A: mid-episode reasoning checkpoint after successful LLM steps
     * (default OFF). Env: THOTH_MID_EPISODE_REASONING_CHECKPOINT=1.
     * Observational context only — does not revise plans or latch Slice C.
     */
    bool enable_mid_episode_reasoning_checkpoint = false;
    /**
     * Bounded in-plan information-gap recovery after an explicitly unresolved
     * assessment (default OFF). Env: THOTH_IN_PLAN_INFORMATION_GAP_RECOVERY=1.
     * Independent of the observational mid-episode checkpoint and Slice C.
     */
    bool enable_in_plan_information_gap_recovery = false;
    /**
     * EGAR Stage 3.1: reasoning skeleton extraction after Stage 2 evaluation
     * (default OFF). Env: THOTH_SKELETON_EXTRACTION=1.
     * Does not promote, inject, or enable production reuse. Historical
     * capture.reasoning_skeletons remain readable when the flag is off.
     */
    bool enable_skeleton_extraction = false;
    /**
     * EGAR Stage 3.2: provisional methodology extraction after skeleton capture
     * (default OFF). Env: THOTH_METHODOLOGY_EXTRACTION=1.
     * Independent of skeleton extraction. Does not promote, inject, or enable
     * production reuse.
     */
    bool enable_methodology_extraction = false;
    /**
     * Bound on attempted mid-episode assessment generateCall invocations
     * (including parse/provider failures), per active trajectory.
     */
    int max_mid_episode_assessment_attempts = 2;
    /** Truncation for synthesis delivery only; full brief retained on traj. */
    int mid_episode_assessment_delivery_chars = 768;

    /** E2-C2: publish EpisodeCompleted to event channel (default OFF). */
    bool enable_episodic_evaluation_publication = false;

    /** E2-C4: emit pipeline telemetry JSONL from EvaluationSubscriber (default OFF). */
    bool enable_episodic_pipeline_telemetry = false;

    /** E2-D2: register ReplaySubscriber on episode channel (default OFF). */
    bool enable_episode_replay_subscriber = false;

    /** E2-D3: register MetricsSubscriber on episode channel (default OFF). */
    bool enable_metrics_subscriber = false;

    /** E2-D3: register TraceSubscriber on episode channel (default OFF). */
    bool enable_trace_subscriber = false;

    /** M2: memory consolidation policy (`config.json` → `memory` section). */
    std::size_t memory_max_hot_messages = 50;
    int memory_max_hot_age_days = 30;
    std::size_t memory_prune_batch_size = 10;

    // Load/Save from JSON or ENV
    bool loadFromJson(const std::string& path);
    bool saveToJson(const std::string& path) const;

    /** Apply model-name overrides from environment (after loadFromJson). */
    void applyEnvironmentOverrides();

    // Phase 5.1: Separate Retrieval Config
    bool loadRetrievalConfig(const std::string& path);
    bool saveRetrievalConfig(const std::string& path) const;

    // Query/Update at runtime
    std::string get(const std::string& key) const;
    bool set(const std::string& key, const std::string& value);

    // Utility
    void printConfig() const;

private:
    mutable std::mutex mtx; // to keep thread-safe if needed
};
