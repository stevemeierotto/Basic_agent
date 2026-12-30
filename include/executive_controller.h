/*
 * Copyright (c) 2025 Steve Meierotto
 * 
 * Thoth — ExecutiveController Phase 2
 *
 * Licensed under the MIT License (see LICENSE in project root)
 */

#pragma once

#include <memory>
#include <string>
#include <vector>
#include <future>
#include "plan.h"
#include "trajectory.h"
#include "problem_state.h"
#include "iplanner.h"
#include "strategy_engine.h"
#include "iexecution_mode.h"
#include "controller_event.h"
#include "tools.h"
#include "rag.h"
#include "workflow_engine.h"
#include "standard_execution_mode.h"
#include "json.hpp"
#include "decision_trace.h"
#include "constraint_checker.h"
#include "trajectory_builder.h"
#include "reflection_utils.h"
#include "assessment_continuation.h"
#include "benchmark_environment.h"
#include "episode_events.h"
#include "episodic_learning_eval.h"
#include "cm1_foreground.h"

class LLMInterface;
#include <thread>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <unordered_map>

class Memory;
class LLMInterface;
class Config;

namespace Thoth {

class GraphRefiner;

enum class ControllerState {
    IDLE,
    PLANNING,
    EXECUTING_STEP,
    OBSERVING_RESULT,
    REVISING_PLAN,
    SCIENTIFIC_MODE,
    COMPLETED,
    ABORTED,
    FAILED
};

class ExecutiveController {
public:
    explicit ExecutiveController(
        std::shared_ptr<IPlanner> planner,
        std::shared_ptr<ToolRegistry> tool_registry,
        std::shared_ptr<RAGPipeline> rag,
        std::shared_ptr<Memory> memory
    );
    ~ExecutiveController();

    // Primary entry point — drives the full goal to completion
    std::string execute_goal(const std::string& goal,
                             const BenchmarkAttribution& benchmark = {},
                             const std::string& mtcp_task_id = {},
                             const std::vector<std::string>& fixed_evidence_roots = {},
                             const Plan* fixed_experimental_plan = nullptr);

    /** EGAR-LX fixed-evidence entry. Requires an existing evidence directory.
     *  Enables containment, then execute_goal with that directory's retrieval scope.
     *  Production Run, /goal, and chat do not use this entry.
     *  Optional fixed_experimental_plan skips live create_plan (experimental). */
    std::string execute_fixed_evidence_goal(const std::string& goal,
                                            const std::string& evidence_directory,
                                            const BenchmarkAttribution& benchmark = {},
                                            const std::string& mtcp_task_id = {},
                                            const Plan* fixed_experimental_plan = nullptr);

    /** E2 evaluation harness only — inject STRICT kernel context for RETRIEVAL dispatch (A4). */
    void set_e2_strict_eval_context(const SealedEpisodeInjectionLog* episode_log,
                                    const E2EvalConfig* eval_config);
    void clear_e2_strict_eval_context();

    // Pause/resume/abort support
    void pause();
    void resume();
    /**
     * Abort the active goal. Optional durable reason is recorded on PLAN_ABORTED
     * metadata and cognitive metrics (e.g. goal wall-clock budget exhaustion).
     * Does not cancel in-flight inference or retrieval workers.
     */
    void abort(const std::string& reason = "");
    bool is_running() const;

    /**
     * Goal context for chat routing and chat goal detection. True for any
     * non-IDLE state (terminal states included), a running loop, or synchronous
     * goal work on a caller thread. IDLE alone does not mean "no goal": the
     * controller reports IDLE between steps and during finalization.
     */
    bool has_active_goal() const;
    /**
     * Goal processing in progress (manual consolidation / rehydrate guard).
     * Terminal states count only while a loop or synchronous goal work is still
     * running. A durable reflection_pending latch alone is not processing.
     */
    bool is_goal_processing() const;

    // Resume from a persisted plan (loaded from SQLite or JSON)
    void resume_from_plan(const Plan& plan);

    // Check for an interrupted plan in SQLite (Step 1.6)
    std::optional<Plan> get_resumable_plan() const;

    // Observability — subscribe to lifecycle events
    void set_event_callback(EventCallback callback);
    void set_session_id(const std::string& session_id) { 
        std::lock_guard<std::mutex> lock(mutex_);
        session_id_ = session_id; 
    }

    /** E2-C2: optional episode publication channel (execution domain only). */
    void set_episode_event_channel(Thoth::IEpisodeEventChannel* channel);

    // Mode switching (called internally, but exposed for testing)
    void set_execution_mode(std::unique_ptr<IExecutionMode> mode);
    void set_workflow_engine(std::shared_ptr<WorkflowEngine> engine) { 
        std::lock_guard<std::mutex> lock(mutex_);
        workflow_engine_ = engine; 
    }
    void set_llm_interface(LLMInterface* llm);
    void set_config(Config* cfg);

    /** C3: reflection replan limit (0 disables). Overrides default and env when set explicitly. */
    void set_max_reflections(int value);
    int get_max_reflections() const;
    int get_reflection_count() const;

    // State inspection (for UI highlighting and trace logging)
    ControllerState get_state() const;
    Plan get_current_plan() const;
    std::string get_current_plan_id() const;
    std::string get_session_id() const { 
        std::lock_guard<std::mutex> lock(mutex_); 
        return session_id_; 
    }
    int get_current_step_index() const;

    // Helpers exposed for ExecutionModes
    nlohmann::json dispatch_step(PlanStep& step);
    void transition_to(ControllerState new_state);
    void emit_event(EventType type, const std::string& step_id = "", const nlohmann::json& metadata = nlohmann::json::object());
    void handle_step_completion(const Thoth::StepResult& result);
    void decide_transition();
    
    // Wiring Requirement: Update embeddings
    void update_goal_embedding(const std::string& goal);
    void update_current_embedding();
    void update_trajectory_embedding();
    void clear_embeddings();

    // Problem State (Cognate V2)
    void update_problem_state(const ProblemState& state);
    ProblemState get_problem_state() const;

    // Getters for GRAG integration
    std::vector<float> get_goal_embedding() const { 
        std::lock_guard<std::mutex> lock(mutex_); 
        return goal_embedding_; 
    }
    std::vector<float> get_current_embedding() const { 
        std::lock_guard<std::mutex> lock(mutex_); 
        return current_embedding_; 
    }
    std::vector<float> get_trajectory_embedding() const { 
        std::lock_guard<std::mutex> lock(mutex_); 
        return trajectory_embedding_; 
    }

protected:
    friend class StandardExecutionMode;
    friend class ScientificExecutionMode;
    friend struct ExecutiveControllerP0TestAccess;
    friend struct ExecutiveControllerSliceBTestAccess;
    friend struct ExecutiveControllerSliceCTestAccess;
    friend struct ExecutiveControllerMidEpisodeTestAccess;
    friend struct ExecutiveControllerInformationGapTestAccess;
    std::string state_to_name(ControllerState state) const;
    void transition_to_unlocked(ControllerState new_state);

    /** Deferred EMBEDDING_FAILED payload; emit only while mutex_ is not held. */
    struct EmbeddingFailureNotice {
        std::string type;   // "goal" or "state"
        std::string input;
    };
    void emit_embedding_failure_events(const std::vector<EmbeddingFailureNotice>& failures);
    void update_goal_embedding_unlocked(const std::string& goal,
                                        std::vector<EmbeddingFailureNotice>* failures);
    void update_current_embedding_unlocked(std::vector<EmbeddingFailureNotice>* failures);
    /** C7: single embedBatch call for goal G and current-state C vectors. */
    void refresh_goal_state_embeddings_unlocked(std::vector<EmbeddingFailureNotice>* failures);
    void update_trajectory_embedding_unlocked();
    void clear_embeddings_unlocked();
    /** Drop T here and in the RAGPipeline slot. Revisions and successors keep it. */
    void clear_trajectory_embedding_unlocked();
    nlohmann::json store_plan_history(float success_score);
    /**
     * EGAR Stage 2 autonomous content evaluation. Must not run while mutex_
     * is held (generateCall must not nest under the controller lock).
     * Fail-closed: never clears mechanical score or completed execution.
     */
    void run_autonomous_experience_evaluation();

    /** Slice B: Stage 2 initial infer only (no Stage 3.1 / CM1). Mutex must not be held. */
    struct Stage2EvalBoundaryResult {
        bool trajectory_found = false;
        /** Durable success or failure evidence key already present. */
        bool already_durable = false;
        bool inference_attempted = false;
        bool durable_save_ok = false;
        /** True only when a Stage 2 attempt is durable in the trajectory table. */
        bool assessment_available = false;
    };
    Stage2EvalBoundaryResult ensure_stage2_evaluation_durable();
    /** Stage 3.1 skeleton + CM1 learning reeval. Mutex must not be held. */
    void run_post_disposition_experience_enrichment();
    /** Prefer durable traj-table row over stale checkpoint working_trajectory. */
    void reconcile_trajectory_from_durable_unlocked();
    /**
     * Publish EpisodeCompleted at most once per plan attempt; persist marker.
     * Returns true when the publication marker is durable on the active-plan
     * checkpoint (or was already durable). False means publish may have
     * occurred but marker persist failed — caller must not assume exactly-once.
     */
    bool publish_terminal_episode_once_unlocked(bool goal_succeeded, float trajectory_score);
    bool reinforce_plan_graph();
    bool commit_history_aging_unlocked();
    /**
     * One accepted goal. The loop thread drops the count when it exits.
     * handToLoop gives the loop that duty. Any return before that drops it here.
     */
    class ForegroundAdmission {
    public:
        ForegroundAdmission() {
            cm1ForegroundGoalCount().fetch_add(1, std::memory_order_acq_rel);
        }
        ~ForegroundAdmission() {
            if (armed_) {
                cm1ForegroundGoalCount().fetch_sub(1, std::memory_order_acq_rel);
            }
        }
        ForegroundAdmission(const ForegroundAdmission&) = delete;
        ForegroundAdmission& operator=(const ForegroundAdmission&) = delete;
        void handToLoop() { armed_ = false; }

    private:
        bool armed_ = true;
    };

    void continue_pending_reflection(ForegroundAdmission* admission = nullptr);
    /** Slice C: classify durable Stage 2; latch assessment continuation if actionable. */
    bool try_begin_assessment_continuation_unlocked(float score, nlohmann::json* replan_meta);
    /** Clear continuation latch and fail the attempt without leaving a pending loop. */
    void fail_continuation_cleanly_unlocked(const std::string& reason, float score);
    Thoth::AssessmentContinuation::CapabilityContext assessment_capability_context_unlocked() const;
    Thoth::AssessmentContinuation::Classification
    classify_assessment_continuation_unlocked() const;
    std::string build_continuation_brief_unlocked(
        const Thoth::AssessmentContinuation::Classification& classification) const;
    bool assessment_continuation_enabled_unlocked() const;
    bool defer_history_aging_for_assessment_unlocked() const;
    /** Caller holds mutex_. The new loop drops the admission count on exit. */
    bool start_admitted_loop_unlocked(ForegroundAdmission& admission,
                                      bool honor_stop,
                                      bool mark_running);
    void run_idle_discovery();
    void wait_for_discovery_stop(std::chrono::milliseconds budget);
    void capture_working_trajectory_unlocked(Plan& plan) const;
    void bind_active_sets_to_plan_unlocked(const std::string& plan_id);
    void clear_owned_active_sets_unlocked();
    void sync_retrieval_sets_into_plan_unlocked();
    void adopt_resumed_retrieval_sets_unlocked();
    void record_trajectory_step(const PlanStep& step, const Thoth::StepResult& result);
    float calculate_trajectory_score(bool plan_completed_successfully);
    bool persist_current_plan_unlocked();
    bool commit_completed_step_unlocked(int episode_index);
    void backfill_durable_episode_steps_unlocked(const std::vector<int>& durable_indices);
    /** Resume-only. Terminal plans are left unchanged. Returns true when an
     *  orphaned RUNNING step on an unfinished plan must fail closed. */
    bool reconcileOrphanedRunningSteps_unlocked(std::vector<std::string>& requeued_step_ids,
                                                nlohmann::json& failure_metadata);
    void persist_problem_state_unlocked();

    // The main loop — runs until COMPLETED, ABORTED, or FAILED
    void run_loop();

    // Called each iteration — updates C embedding when GRAG is integrated
    void evaluate_state();

    void log_to_trace(const ControllerEvent& event);

    std::string build_plan_reuse_context(const std::vector<Memory::PastPlanRecord>& plans) const;
    nlohmann::json log_plan_reuse_injection(const std::vector<Memory::PastPlanRecord>& plans, const std::string& source);
    nlohmann::json log_plan_history_persisted(float success_score, const Memory::PastPlanRecord& past_record);
    nlohmann::json log_reflection_replan(float score, int reflection_cycle);

    void reset_goal_metrics_unlocked();
    void sync_goal_metrics_checkpoint_unlocked();
    void restore_goal_metrics_unlocked();
    void record_step_metrics_unlocked(const PlanStep& step, const StepResult& result);
    void sync_planning_tokens_unlocked();
    /** Configured budget ms, or 0 when disabled / no config. */
    std::int64_t goal_wall_clock_budget_ms_unlocked() const;
    /**
     * Empty when new work may start. Otherwise a durable abort_reason:
     * exhausted vs timing_unavailable. Does not cancel in-flight calls.
     */
    std::string goal_wall_clock_budget_block_reason_unlocked() const;
    /**
     * If the scheduling budget blocks new work, transition to ABORTED and
     * record metrics. Returns true when this call aborted (caller emits
     * PLAN_ABORTED after releasing mutex_).
     */
    bool abort_if_goal_wall_clock_budget_blocked_unlocked();
    /**
     * Option A: after a successful LLM commit, optionally run one provisional
     * reasoning checkpoint (generateCall outside the mutex). Does not revise
     * plans, latch Slice C, or write Stage 2 evaluation.
     * Caller holds mutex_ via lock on entry and exit; may unlock around generateCall.
     */
    void maybe_run_mid_episode_reasoning_checkpoint(std::unique_lock<std::mutex>& lock,
                                                    const PlanStep& completed_llm_step);
    void attach_mid_episode_progress_brief_unlocked(StepExecutionContext& ctx) const;
    bool information_gap_recovery_enabled_unlocked() const;
    bool information_gap_quiescent_unlocked() const;
    bool information_gap_consideration_pending_unlocked() const;
    /**
     * Assess / authorize / append-only recover when quiescent. Caller holds
     * mutex_ on entry and exit; may unlock around generateCall. Returns true
     * when a recovery mutation was durably persisted.
     */
    bool maybe_run_information_gap_recovery(std::unique_lock<std::mutex>& lock,
                                            nlohmann::json* revised_meta);
    bool apply_information_gap_recovery_unlocked(const std::string& assess_step_id,
                                                 const std::string& requirement_query,
                                                 nlohmann::json* revised_meta);
    /** Shared ABORTED transition used by abort() and the budget gate. */
    bool begin_abort_unlocked(const std::string& reason);
    nlohmann::json goal_cognitive_metrics_payload_unlocked(const std::string& outcome,
                                                           float trajectory_score);
    bool flush_cognitive_metrics_outbox_unlocked();
    void emit_goal_cognitive_metrics_unlocked(const std::string& outcome, float trajectory_score);
    void publish_episode_completed_unlocked(bool goal_succeeded, float trajectory_score);

    int countActiveRetrievals_unlocked() const;
    const PlanStep* findStepById_unlocked(const std::string& step_id) const;
    PlanStep* findStepById_unlocked(const std::string& step_id);
    void attachEmbeddingSnapshot_unlocked(StepExecutionContext& ctx) const;
    bool isRetrievalPrefetchCandidate_unlocked(const PlanStep& step) const;
    bool isPrefetchStillValid_unlocked(const PlanStep& step) const;
    void invalidatePrefetchForStep_unlocked(const std::string& failed_step_id);
    void collectPrefetchResults_unlocked();
    /**
     * Detach running steps and prefetches from the plan being replaced. Results are
     * matched by step_id, which independent plans share. Running work is not cancelled.
     */
    void retire_in_flight_work_unlocked();
    /** Detach running prefetches and drop finished ones. Dispatched steps are not touched. */
    void retire_prefetch_unlocked();
    /** Discard retired results that have finished. Never waits for a running one. */
    void reap_retired_work_unlocked();
    int maxParallelRetrieval_unlocked() const;
    bool retrievalPrefetchEnabled_unlocked() const;

    std::shared_ptr<IPlanner> planner_;
    std::shared_ptr<ToolRegistry> tool_registry_;
    std::shared_ptr<RAGPipeline> rag_;
    std::shared_ptr<Memory> memory_;
    std::shared_ptr<WorkflowEngine> workflow_engine_;
    std::shared_ptr<StrategyEngine> strategy_engine_;
    std::shared_ptr<StepMetricsRepository> metrics_repo_;
    std::shared_ptr<TrajectoryBuilder> trajectory_builder_;
    std::shared_ptr<GraphRefiner> graph_refiner_;
    std::unique_ptr<IExecutionMode> execution_mode_;
    ConstraintChecker constraint_checker_;
    EventCallback event_callback_;
    LLMInterface* llm_interface_ = nullptr;
    std::string mtcp_task_id_;

    Plan current_plan_;
    Trajectory current_trajectory_;
    ProblemState current_problem_state_;
    
    // Phase 5.6: Track active chunks per step for causal linking
    struct ActiveStepSet {
        std::string step_id;
        std::vector<std::string> chunk_hashes;
    };
    std::vector<ActiveStepSet> active_sets_;
    // Plan id that owns active_sets_. Empty means the vector is not owned.
    std::string active_sets_plan_id_;
    // When false, persist must not replace the plan's retrieval_sets from memory.
    // Set for a consumed, terminal, or legacy finished plan whose sets must not
    // be rewritten from an empty in-memory list.
    bool retrieval_sets_memory_authoritative_ = true;

    struct RetrievalCaptureResult {
        ActiveStepSet set;
        bool unusable = false;
    };
    RetrievalCaptureResult capture_retrieval_set_unlocked(const std::string& step_id,
                                                          const nlohmann::json& result,
                                                          bool register_nodes);
    bool plan_has_unfinished_steps_unlocked() const;
    void restore_legacy_retrieval_sets_unlocked();
    void log_retrieval_set_diagnostic(const char* event, const std::string& detail) const;

    int revisions_count_ = 0;
    int reflection_count_ = 0;
    bool reflection_handoff_ = false;
    int max_reflections_ = Reflection::kMaxReflections;
    std::string reflection_skip_reason_;
    std::string abort_reason_;
    std::string session_id_;
    /** Set only for the fixed-evidence goal in this loop. Cleared when the loop exits. */
    std::vector<std::string> fixed_evidence_roots_;
    bool plan_reused_ = false;
    BenchmarkAttribution benchmark_attribution_;
    Thoth::IEpisodeEventChannel* episode_event_channel_ = nullptr;

    std::int64_t goal_started_at_ms_ = 0;
    std::string c64_window_id_;
    std::string c64_protocol_version_;
    std::string c64_metric_schema_version_;
    std::string c64_environment_schema_version_;
    std::string c64_cohort_fingerprint_;
    std::int64_t planning_time_ms_ = 0;
    std::int64_t retrieval_time_ms_ = 0;
    std::int64_t llm_synthesis_time_ms_ = 0;
    int retrieved_chunk_count_ = 0;
    int synthesis_prompt_chars_ = 0;
    bool synthesis_context_truncated_ = false;
    bool synthesis_output_incomplete_ = false;
    std::int64_t planning_tokens_ = 0;
    std::int64_t planning_tokens_at_resume_ = 0;
    std::int64_t token_base_prompt_ = 0;
    std::int64_t token_base_completion_ = 0;
    std::int64_t token_base_total_ = 0;
    bool metrics_checkpoint_gap_ = false;
    bool metrics_legacy_resume_ = false;
    bool cognitive_metrics_emitted_ = false;
    float last_grag_alpha_ = 0.0f;
    std::string last_grag_routing_mode_;
    float final_trajectory_score_ = 0.0f;

    ControllerState state_ = ControllerState::IDLE;
    bool paused_ = false;
    bool running_ = false;
    std::atomic<bool> stop_requested_{false};
    std::unique_ptr<std::thread> loop_thread_;
    mutable std::mutex mutex_;
    DecisionTraceLogger trace_logger_;
    std::vector<std::future<StepResult>> active_step_futures_;
    std::vector<std::string> active_step_ids_;

    Config* config_ = nullptr;
    /**
     * Finished prefetches by step_id. A failed one stays until its step is dispatched, so
     * that the step is not prefetched again. Dispatch then ignores it and runs the step.
     */
    std::unordered_map<std::string, StepResult> prefetch_cache_;
    std::vector<std::future<StepResult>> prefetch_futures_;
    std::vector<std::string> prefetch_step_ids_;
    /** When a step stops waiting for its prefetch: the step's own timeout from the start. */
    std::vector<std::chrono::steady_clock::time_point> prefetch_deadlines_;
    /** Replaced or overdue work. Its results are discarded; the destructor waits for it. */
    std::vector<std::future<StepResult>> retired_step_futures_;
    int retrieval_prefetch_hits_ = 0;
    /** Live-run latch after a recovery persist failure; resume may retry. */
    bool information_gap_persist_blocked_ = false;

    // GRAG embeddings
    std::vector<float> goal_embedding_;    // G

    // Checked after each STEP_COMPLETED. Represents where the plan
    // currently is in semantic space relative to the goal.
    // NOT updated on STEP_FAILED — state is unchanged on failure.
    std::vector<float> current_embedding_; // C
    // Text current_embedding_ was embedded from. A step re-embeds C only when
    // this text changed or C has no accepted vector.
    std::string current_embedding_text_;

    // Phase 5.5: Trajectory embedding (T)
    std::vector<float> trajectory_embedding_;

    /** E2 A4: arm-scoped STRICT eval context (null outside eval harness). */
    const SealedEpisodeInjectionLog* e2_strict_episode_log_ = nullptr;
    const E2EvalConfig* e2_eval_config_ = nullptr;

    /** Idle corroboration. Started only when THOTH_CM1_CORROBORATION is on. */
    std::atomic<bool> discovery_stop_{false};
    std::mutex discovery_wait_mutex_;
    std::condition_variable discovery_cv_;
    std::unique_ptr<std::thread> discovery_thread_;

private:
    /**
     * Synchronous goal work running on a caller thread (resume, reflection,
     * Stage 2 evaluation, enrichment, continuation, goal admission). Nests.
     * Construct and destroy only while mutex_ is not held.
     */
    class GoalActivityScope {
    public:
        explicit GoalActivityScope(ExecutiveController& controller) : controller_(controller) {
            std::lock_guard<std::mutex> lock(controller_.mutex_);
            ++controller_.goal_activity_depth_;
        }
        ~GoalActivityScope() {
            std::lock_guard<std::mutex> lock(controller_.mutex_);
            --controller_.goal_activity_depth_;
        }
        GoalActivityScope(const GoalActivityScope&) = delete;
        GoalActivityScope& operator=(const GoalActivityScope&) = delete;

    private:
        ExecutiveController& controller_;
    };

    /** Guarded by mutex_. Open GoalActivityScope count. */
    int goal_activity_depth_ = 0;
};

} // namespace Thoth
