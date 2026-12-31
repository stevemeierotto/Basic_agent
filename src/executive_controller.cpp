/*
 * Copyright (c) 2025 Steve Meierotto
 * 
 * Thoth — ExecutiveController Implementation (Parallel Engine v1.0)
 *
 * Licensed under the MIT License (see LICENSE in project root)
 */

#include "../include/executive_controller.h"
#include "../include/experience_capture.h"
#include "../include/experience_evaluation.h"
#include "../include/experience_skeleton.h"
#include "../include/experience_methodology.h"
#include "../include/experience_provenance.h"
#include "../include/agent_context_retrieval.h"
#include "../include/fixed_evidence_containment.h"
#include "../include/fixed_plan_run.h"
#include "../include/generation_call.h"
#include "../include/embedding_call.h"
#include "../include/llm_interface.h"
#include "../include/llm_planner.h"
#include "../include/logger.h"
#include "../include/grag_scorer.h"
#include "../include/memory.h"
#include "../include/plan_reuse_config.h"
#include "../include/grag_metrics.h"
#include "../include/step_metrics_repository.h"
#include "../include/file_handler.h"
#include "../include/goal_text_utils.h"
#include "../include/c64_window_attribution.h"
#include "../include/cognitive_metrics.h"
#include "../include/cm1_telemetry.h"
#include "../include/alp_sha256.h"
#include "../include/generation_call_log.h"
#include "../include/runtime_latency_config.h"
#include "../include/config.h"
#include "../include/reflection_utils.h"
#include "../include/assessment_continuation.h"
#include "../include/mid_episode_assessment.h"
#include "../include/information_gap_recovery.h"
#include "../include/predecessor_lineage.h"
#include "../include/llm_timeout_policy.h"
#include "../include/graph_refiner.h"
#include "../include/grag_diagnostics.h"
#include "../include/index_manager.h"
#include "../include/rag.h"
#include "../include/tools.h"
#include "../include/retrieval_step_query.h"
#include <chrono>
#include <thread>
#include <iostream>
#include <fstream>
#include <algorithm>
#include <sstream>
#include <iomanip>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <csignal>
#include <filesystem>
#include <unistd.h>

namespace Thoth {

static int64_t nowMs() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

static void appendReturnedGenerationCall(const Thoth::GenerationOutcome& generated,
                                         const Thoth::GenerationRecordFields& fields) {
    if (generated.generation_id.empty()) {
        return;
    }
    try {
        Thoth::GenerationCallLog::append(generated, fields);
    } catch (...) {
    }
}

static bool payloadNamesTool(const nlohmann::json& payload) {
    if (!payload.is_object()) {
        return false;
    }
    if (!payload.value("tool", std::string()).empty()) {
        return true;
    }
    return !payload.value("tool_name", std::string()).empty();
}

static bool isOrdinaryReadOnlyRetrieval(const PlanStep& step) {
    if (step.type != StepType::RETRIEVAL) {
        return false;
    }
    if (step.result.is_object() || step.result.is_array()) {
        if (!step.result.empty()) {
            return false;
        }
    } else if (step.result.is_string()) {
        if (!step.result.get<std::string>().empty()) {
            return false;
        }
    } else if (!step.result.is_null()) {
        return false;
    }
    if (!step.payload.is_null() && !step.payload.is_object()) {
        return false;
    }
    if (payloadNamesTool(step.payload)) {
        return false;
    }
    if (step.tool.is_object()) {
        if (!step.tool.empty()) {
            return false;
        }
    } else if (!step.tool.is_null()) {
        return false;
    }
    return true;
}

static bool stepIsInFlight(const std::string& step_id,
                    const std::vector<std::string>& active_ids,
                    const std::vector<std::string>& prefetch_ids) {
    return std::find(active_ids.begin(), active_ids.end(), step_id) != active_ids.end()
        || std::find(prefetch_ids.begin(), prefetch_ids.end(), step_id) != prefetch_ids.end();
}

static void rememberPriorRunning(PlanStep& step) {
    constexpr const char* kMarker = "[resume_prior_status=RUNNING]";
    if (step.reasoning.find(kMarker) == std::string::npos) {
        if (!step.reasoning.empty()) {
            step.reasoning += " ";
        }
        step.reasoning += kMarker;
    }
}

static bool planStatusIsTerminal(PlanStatus status) {
    return status == PlanStatus::COMPLETED
        || status == PlanStatus::FAILED
        || status == PlanStatus::ABORTED;
}

static std::optional<Memory::EpisodeStepRecord> episodeFromDurableStep(const Plan& plan, int index) {
    if (plan.plan_id.empty() || index < 0 ||
        static_cast<std::size_t>(index) >= plan.steps.size()) {
        return std::nullopt;
    }
    const PlanStep& step = plan.steps[static_cast<std::size_t>(index)];
    if (step.status != StepStatus::SUCCESS && step.status != StepStatus::FAILED) {
        return std::nullopt;
    }
    Memory::EpisodeStepRecord episode;
    episode.episode_id = "traj-" + plan.plan_id;
    episode.goal_id = plan.plan_id;
    episode.step_index = index;
    episode.state_summary = step.description;
    episode.action_taken = step.tool.dump();
    episode.result_status = step.status == StepStatus::SUCCESS ? "SUCCESS" : "FAILED";
    episode.timestamp_ms = step.completed_at_ms;
    return episode;
}

static void cognatePlanRecordFromPlan(const Plan& plan, MemoryRepository::CognatePlanRecord& record) {
    record.plan_id = plan.plan_id;
    record.goal = plan.goal;
    record.plan_json = plan.to_json().dump();
    record.status = static_cast<int>(plan.status);
    record.success_score = 0.0f;
    record.created_at = plan.created_at_ms;
    record.updated_at = plan.updated_at_ms;
}

static std::string planStepToolName(const PlanStep& step) {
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

static StepExecutionContext buildStepExecutionContext(const Plan& plan, Memory* memory) {
    StepExecutionContext ctx;
    auto [cleanGoal, _] = splitPlanReuseInjection(plan.goal);
    ctx.goal = cleanGoal;
    for (const auto& step : plan.steps) {
        if (step.status != StepStatus::SUCCESS || step.result.is_null()) {
            continue;
        }
        ctx.prior_steps.push_back({
            step.step_id,
            static_cast<int>(step.type),
            step.description,
            step.result,
            step.depends_on,
            planStepToolName(step)
        });
    }
    ctx.information_gap_recovery_retrieval_step_id =
        plan.information_gap_recovery_retrieval_step_id;
    if (memory && plan.experience_capture_present
        && plan.experience_capture.contains("predecessor_trajectory_id")) {
        const std::string pred =
            plan.experience_capture.value("predecessor_trajectory_id", "");
        if (!pred.empty()) {
            auto digest = Thoth::PredecessorLineage::buildDigest(
                pred,
                Thoth::PredecessorLineage::loaderFromMemory(memory),
                Thoth::PredecessorLineage::kMaxLineageChars);
            ctx.predecessor_lineage = std::move(digest.text);
            ctx.predecessor_lineage_provenance = std::move(digest.provenance);
            if (digest.truncated) {
                ctx.predecessor_lineage_provenance["build_truncated"] = true;
            }
        }
    }
    return ctx;
}

PlanStep* ExecutiveController::findStepById_unlocked(const std::string& step_id) {
    for (auto& step : current_plan_.steps) {
        if (step.step_id == step_id) {
            return &step;
        }
    }
    return nullptr;
}

const PlanStep* ExecutiveController::findStepById_unlocked(const std::string& step_id) const {
    for (const auto& step : current_plan_.steps) {
        if (step.step_id == step_id) {
            return &step;
        }
    }
    return nullptr;
}

void ExecutiveController::attachEmbeddingSnapshot_unlocked(StepExecutionContext& ctx) const {
    ctx.goal_embedding = goal_embedding_;
    ctx.current_embedding = current_embedding_;
    ctx.trajectory_embedding = trajectory_embedding_;
}

int ExecutiveController::maxParallelRetrieval_unlocked() const {
    if (config_ && config_->max_parallel_retrieval > 0) {
        return config_->max_parallel_retrieval;
    }
    return Thoth::RuntimeLatency::kDefaultMaxParallelRetrieval;
}

bool ExecutiveController::retrievalPrefetchEnabled_unlocked() const {
    if (config_) {
        return config_->enable_retrieval_prefetch;
    }
    return Thoth::RuntimeLatency::kDefaultEnableRetrievalPrefetch;
}

int ExecutiveController::countActiveRetrievals_unlocked() const {
    int count = 0;
    for (const auto& step_id : active_step_ids_) {
        if (const PlanStep* step = findStepById_unlocked(step_id)) {
            if (step->type == StepType::RETRIEVAL) {
                ++count;
            }
        }
    }
    count += static_cast<int>(prefetch_step_ids_.size());
    return count;
}

bool ExecutiveController::isRetrievalPrefetchCandidate_unlocked(const PlanStep& step) const {
    // A retrieval payload can name a tool. That must not run before its dependency, or twice.
    if (step.status != StepStatus::PENDING || !isOrdinaryReadOnlyRetrieval(step)) {
        return false;
    }
    // Query text may depend on a still-running LLM dependency.
    if (RetrievalStepQuery::blocksRetrievalPrefetch(step)) {
        return false;
    }
    if (prefetch_cache_.count(step.step_id) > 0) {
        return false;
    }
    if (stepIsInFlight(step.step_id, active_step_ids_, prefetch_step_ids_)) {
        return false;
    }
    if (step.depends_on.empty()) {
        return false;
    }
    // Its result would be dropped on arrival, and the step prefetched again.
    if (!isPrefetchStillValid_unlocked(step)) {
        return false;
    }

    int running_unmet = 0;
    for (const auto& dep_id : step.depends_on) {
        const PlanStep* dep = findStepById_unlocked(dep_id);
        if (!dep) {
            continue;
        }
        if (dep->status == StepStatus::SUCCESS || dep->status == StepStatus::FAILED) {
            continue;
        }
        if (dep->status == StepStatus::RUNNING) {
            ++running_unmet;
            continue;
        }
        return false;
    }
    return running_unmet == 1;
}

bool ExecutiveController::isPrefetchStillValid_unlocked(const PlanStep& step) const {
    for (const auto& dep_id : step.depends_on) {
        const PlanStep* dep = findStepById_unlocked(dep_id);
        if (!dep) {
            continue;
        }
        if (dep->status == StepStatus::FAILED) {
            return false;
        }
    }
    return true;
}

void ExecutiveController::invalidatePrefetchForStep_unlocked(const std::string& failed_step_id) {
    for (auto it = prefetch_cache_.begin(); it != prefetch_cache_.end();) {
        const PlanStep* step = findStepById_unlocked(it->first);
        if (!step) {
            it = prefetch_cache_.erase(it);
            continue;
        }
        const auto& deps = step->depends_on;
        if (std::find(deps.begin(), deps.end(), failed_step_id) != deps.end()) {
            it = prefetch_cache_.erase(it);
        } else {
            ++it;
        }
    }
}

void ExecutiveController::collectPrefetchResults_unlocked() {
    const auto now = std::chrono::steady_clock::now();
    auto fut_it = prefetch_futures_.begin();
    auto id_it = prefetch_step_ids_.begin();
    auto deadline_it = prefetch_deadlines_.begin();

    while (fut_it != prefetch_futures_.end()) {
        const bool ready = fut_it->valid() && fut_it->wait_for(std::chrono::milliseconds(0)) ==
                                                  std::future_status::ready;
        if (!ready && now < *deadline_it) {
            ++fut_it;
            ++id_it;
            ++deadline_it;
            continue;
        }

        StepResult result;
        if (ready) {
            try {
                result = fut_it->get();
            } catch (const std::exception& e) {
                result.step_id = *id_it;
                result.success = false;
                result.error_message = std::string("Prefetch future exception: ") + e.what();
            }
        } else {
            // A timed-out step still runs to its end, which can be much later.
            result.step_id = *id_it;
            result.success = false;
            result.error_message = "Prefetch exceeded the step timeout";
            retired_step_futures_.push_back(std::move(*fut_it));
        }

        const PlanStep* step = findStepById_unlocked(result.step_id);
        if (step && isPrefetchStillValid_unlocked(*step)) {
            prefetch_cache_[result.step_id] = result;
        }

        fut_it = prefetch_futures_.erase(fut_it);
        id_it = prefetch_step_ids_.erase(id_it);
        deadline_it = prefetch_deadlines_.erase(deadline_it);
    }
}

void ExecutiveController::retire_in_flight_work_unlocked() {
    reap_retired_work_unlocked();
    for (auto& fut : active_step_futures_) {
        retired_step_futures_.push_back(std::move(fut));
    }
    active_step_futures_.clear();
    active_step_ids_.clear();
    retire_prefetch_unlocked();
}

void ExecutiveController::retire_prefetch_unlocked() {
    for (auto& fut : prefetch_futures_) {
        retired_step_futures_.push_back(std::move(fut));
    }
    prefetch_futures_.clear();
    prefetch_step_ids_.clear();
    prefetch_deadlines_.clear();
    prefetch_cache_.clear();
}

void ExecutiveController::reap_retired_work_unlocked() {
    std::erase_if(retired_step_futures_, [](const std::future<StepResult>& fut) {
        return !fut.valid() ||
               fut.wait_for(std::chrono::milliseconds(0)) == std::future_status::ready;
    });
}

ExecutiveController::ExecutiveController(
    std::shared_ptr<IPlanner> planner,
    std::shared_ptr<ToolRegistry> tool_registry,
    std::shared_ptr<RAGPipeline> rag,
    std::shared_ptr<Memory> memory
) : planner_(planner), tool_registry_(tool_registry), rag_(rag), memory_(memory) {
    if (const char* envMax = std::getenv("THOTH_MAX_REFLECTIONS")) {
        try {
            max_reflections_ = std::max(0, std::stoi(envMax));
        } catch (...) {
        }
    }
    metrics_repo_ = std::make_shared<Thoth::StepMetricsRepository>("");
    workflow_engine_ = std::make_shared<Thoth::WorkflowEngine>(tool_registry, rag, memory, metrics_repo_);
    strategy_engine_ = std::make_shared<Thoth::StrategyEngine>(memory);
    if (rag && memory) {
        trajectory_builder_ = std::make_shared<Thoth::TrajectoryBuilder>(memory->getRepo(), rag->engine.get());
        graph_refiner_ = std::make_shared<Thoth::GraphRefiner>(memory);
    }
    execution_mode_ = std::make_unique<Thoth::StandardExecutionMode>();
    transition_to_unlocked(ControllerState::IDLE);
    if (Thoth::cm1CorroborationEnabled()) {
        discovery_thread_ = std::make_unique<std::thread>([this]() { run_idle_discovery(); });
    }
}

ExecutiveController::~ExecutiveController() {
    discovery_stop_.store(true, std::memory_order_release);
    discovery_cv_.notify_all();
    std::unique_ptr<std::thread> thread_to_join;
    std::unique_ptr<std::thread> discovery_to_join;
    std::vector<std::future<StepResult>> outstanding;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_requested_ = true;
        thread_to_join = std::move(loop_thread_);
        discovery_to_join = std::move(discovery_thread_);
        retire_in_flight_work_unlocked();
    }
    if (thread_to_join && thread_to_join->joinable()) {
        thread_to_join->join();
    }
    if (discovery_to_join && discovery_to_join->joinable()) {
        discovery_to_join->join();
    }
    {
        // The loop may have dispatched once more before it exited.
        std::lock_guard<std::mutex> lock(mutex_);
        retire_in_flight_work_unlocked();
        outstanding = std::move(retired_step_futures_);
    }
    for (auto& fut : outstanding) {
        if (fut.valid()) {
            try {
                fut.wait();
            } catch (...) {
            }
        }
    }
}

void ExecutiveController::set_llm_interface(LLMInterface* llm) {
    std::lock_guard<std::mutex> lock(mutex_);
    llm_interface_ = llm;
    if (workflow_engine_) {
        workflow_engine_->setLLMInterface(llm);
    }
}

void ExecutiveController::set_config(Config* cfg) {
    std::lock_guard<std::mutex> lock(mutex_);
    config_ = cfg;
    if (workflow_engine_) {
        workflow_engine_->setConfig(cfg);
    }
    if (auto llm_planner = std::dynamic_pointer_cast<LLMPlanner>(planner_)) {
        llm_planner->setConfig(cfg);
    }
}

void ExecutiveController::set_episode_event_channel(Thoth::IEpisodeEventChannel* channel) {
    std::lock_guard<std::mutex> lock(mutex_);
    episode_event_channel_ = channel;
}

void ExecutiveController::publish_episode_completed_unlocked(bool goal_succeeded,
                                                             float trajectory_score) {
    if (!config_ || !config_->enable_episodic_evaluation_publication) {
        return;
    }
    if (!episode_event_channel_) {
        return;
    }
    Thoth::EpisodeCompleted event;
    event.plan_id = current_plan_.plan_id;
    event.goal = current_plan_.goal;
    event.terminal_state = goal_succeeded ? "COMPLETED" : "FAILED";
    event.final_success_score = trajectory_score;
    event.completed_at_ms = nowMs();
    event.run_id = benchmark_attribution_.run_id;
    event.env_hash = benchmark_attribution_.env_hash;
    event.plan_snapshot = current_plan_.to_json();
    event.trajectory_snapshot = current_trajectory_.to_json();
    try {
        episode_event_channel_->publish(event);
    } catch (...) {
        // Best-effort publication — must not affect execution outcome.
    }
}

bool ExecutiveController::publish_terminal_episode_once_unlocked(bool goal_succeeded,
                                                                 float trajectory_score) {
    if (current_plan_.episode_completed_published) {
        // Marker already set for this process (durable on a prior persist, or
        // retained after a failed persist). Callers may delete when true.
        return true;
    }
    publish_episode_completed_unlocked(goal_succeeded, trajectory_score);
    current_plan_.episode_completed_published = true;
    current_plan_.updated_at_ms = nowMs();
    // At-least-once: publish may have occurred even when marker persist fails.
    return persist_current_plan_unlocked();
}

void ExecutiveController::reconcile_trajectory_from_durable_unlocked() {
    if (!memory_ || current_plan_.plan_id.empty()) {
        return;
    }
    const std::string traj_id = current_trajectory_.trajectory_id.empty()
        ? ("traj-" + current_plan_.plan_id)
        : current_trajectory_.trajectory_id;
    const auto loaded = memory_->loadTrajectory(traj_id);
    if (!loaded) {
        return;
    }
    try {
        // Durable trajectory table is source of truth. Never let a stale
        // checkpoint working_trajectory overwrite a saved Stage 2 assessment.
        current_trajectory_ =
            Thoth::Trajectory::from_json(nlohmann::json::parse(loaded->trajectory_json));
    } catch (...) {
    }
}

void ExecutiveController::set_max_reflections(int value) {
    std::lock_guard<std::mutex> lock(mutex_);
    max_reflections_ = std::max(0, value);
}

int ExecutiveController::get_max_reflections() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return max_reflections_;
}

int ExecutiveController::get_reflection_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return reflection_count_;
}

void ExecutiveController::set_e2_strict_eval_context(const SealedEpisodeInjectionLog* episode_log,
                                                   const E2EvalConfig* eval_config) {
    std::lock_guard<std::mutex> lock(mutex_);
    e2_strict_episode_log_ = episode_log;
    e2_eval_config_ = eval_config;
    if (rag_) {
        rag_->setActiveE2EvalConfig(eval_config);
    }
}

void ExecutiveController::clear_e2_strict_eval_context() {
    std::lock_guard<std::mutex> lock(mutex_);
    e2_strict_episode_log_ = nullptr;
    e2_eval_config_ = nullptr;
    if (rag_) {
        rag_->setActiveE2EvalConfig(nullptr);
    }
}

/** Stamp the goal session onto planner logs for this thread only, then restore. */
class PlannerLogSessionGuard {
public:
    explicit PlannerLogSessionGuard(const std::string& sessionId) {
        auto& logger = StructuredLogger::instance();
        previousRequestId_ = logger.currentRequestId();
        previousSessionId_ = logger.currentSessionId();
        logger.setContext(previousRequestId_, sessionId);
    }

    ~PlannerLogSessionGuard() {
        StructuredLogger::instance().setContext(previousRequestId_, previousSessionId_);
    }

    PlannerLogSessionGuard(const PlannerLogSessionGuard&) = delete;
    PlannerLogSessionGuard& operator=(const PlannerLogSessionGuard&) = delete;

private:
    std::string previousRequestId_;
    std::string previousSessionId_;
};

std::string ExecutiveController::execute_goal(const std::string& goal,
                                              const BenchmarkAttribution& benchmark,
                                              const std::string& mtcp_task_id,
                                              const std::vector<std::string>& fixed_evidence_roots,
                                              const Plan* fixed_experimental_plan) {
    // Declared first: released only after the loop handoff has set running_.
    GoalActivityScope activity(*this);
    // Admit before joining the previous loop so a newer goal keeps foreground
    // priority while that loop exits.
    ForegroundAdmission admission;
    // Join any prior loop outside the lock (same pattern as ~ExecutiveController).
    // Never unlock while a std::lock_guard still owns the mutex.
    {
        std::unique_ptr<std::thread> thread_to_join;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (loop_thread_) {
                stop_requested_ = true;
                thread_to_join = std::move(loop_thread_);
            }
        }
        if (thread_to_join && thread_to_join->joinable()) {
            thread_to_join->join();
        }
    }

    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_requested_ = false;
        flush_cognitive_metrics_outbox_unlocked();
        revisions_count_ = 0;
        reflection_count_ = 0;
        information_gap_persist_blocked_ = false;
        plan_reused_ = false;
        benchmark_attribution_ = benchmark;
        mtcp_task_id_ = mtcp_task_id;
        retire_in_flight_work_unlocked();
        reset_goal_metrics_unlocked();
        transition_to_unlocked(ControllerState::PLANNING);
        // Drop the previous goal's retrieval sets before this goal retrieves.
        active_sets_.clear();
        active_sets_plan_id_.clear();
        retrieval_sets_memory_authoritative_ = true;
        // T describes the previous goal's steps. Clear it before this goal retrieves.
        clear_trajectory_embedding_unlocked();

        current_plan_ = Plan();
        current_plan_.updated_at_ms = nowMs();
        persist_current_plan_unlocked();
    }

    emit_event(EventType::STATE_CHANGED);

    nlohmann::json plan_reuse_meta;
    nlohmann::json fixed_plan_meta;
    std::vector<EmbeddingFailureNotice> embedding_failures;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        {
            // plan_id does not exist yet. Leave it empty rather than attaching
            // this request to a later plan by assumption.
            Thoth::EmbeddingOwnerContext prePlanOwner;
            prePlanOwner.session_id = session_id_;
            prePlanOwner.task_id = mtcp_task_id_;
            Thoth::EmbeddingOwnerScope prePlanScope(prePlanOwner);
            update_goal_embedding_unlocked(goal, &embedding_failures);
        }

        if (fixed_experimental_plan != nullptr) {
            // Experimental path: reuse the supplied plan object. Do not call
            // planner_->create_plan or plan-reuse prompt augmentation.
            current_plan_ = *fixed_experimental_plan;
            current_plan_.goal = goal;
            if (current_plan_.plan_id.empty()) {
                current_plan_.plan_id = "fixed-plan-experimental";
            }
            current_plan_.status = PlanStatus::ACTIVE;
            current_plan_.current_index = 0;
            current_plan_.reflection_pending = false;
            current_plan_.created_at_ms = nowMs();
            current_plan_.updated_at_ms = current_plan_.created_at_ms;
            plan_reused_ = false;
            fixed_plan_meta = {
                {"fixed_plan", true},
                {"plan_id", current_plan_.plan_id},
                {"fixed_plan_sha256", Thoth::fixedExperimentalPlanSha256(current_plan_)},
                {"retrieval_query", Thoth::fixedExperimentalRetrievalQuery(current_plan_)},
                {"synthesis_task", Thoth::fixedExperimentalSynthesisTask(current_plan_)},
            };
            StructuredLogger::instance().log(
                LogLevel::Info,
                "controller",
                "FIXED_PLAN_EXECUTION",
                "Executing experimental fixed plan without live planner generation",
                fixed_plan_meta);
        } else {
            // Phase 5: Plan History Reuse logic
            std::string enhanced_goal = goal;
            if (memory_ && rag_) {
                const std::string live_pin = rag_->engine
                    ? rag_->engine->makeCompatibilityId()
                    : std::string();
                auto past_plans = memory_->retrieveSimilarPlans(
                    goal_embedding_, Thoth::PlanReuse::kDefaultRetrieveLimit, live_pin);
                if (!past_plans.empty()) {
                    enhanced_goal = goal + build_plan_reuse_context(past_plans);
                    plan_reused_ = true;
                    plan_reuse_meta = log_plan_reuse_injection(past_plans, "execute_goal");
                }
            }

            const auto planStart = nowMs();
            {
                PlannerLogSessionGuard sessionGuard(session_id_);
                Thoth::GenerationCallContext scopeContext;
                scopeContext.task_id = mtcp_task_id_;
                scopeContext.session_id = session_id_;
                scopeContext.call_type = "plan";
                Thoth::GenerationCallScope scope(scopeContext);
                current_plan_ = planner_->create_plan(enhanced_goal);
            }
            planning_time_ms_ += nowMs() - planStart;
            sync_planning_tokens_unlocked();
            current_plan_.created_at_ms = nowMs();
            current_plan_.updated_at_ms = current_plan_.created_at_ms;
        }
        bind_active_sets_to_plan_unlocked(current_plan_.plan_id);
        
        // Initialize Trajectory (Phase 7.3)
        current_trajectory_ = Trajectory();
        current_trajectory_.trajectory_id = "traj-" + current_plan_.plan_id;
        current_trajectory_.goal = goal;
        current_trajectory_.plan_initial = current_plan_;
        current_trajectory_.created_at = current_plan_.created_at_ms;
        current_trajectory_.embedding = goal_embedding_;
        if (current_plan_.experience_capture_present) {
            current_trajectory_.capture = current_plan_.experience_capture;
            current_trajectory_.capture_present = true;
        }

        {
            Thoth::EmbeddingOwnerContext planOwner;
            planOwner.plan_id = current_plan_.plan_id;
            planOwner.session_id = session_id_;
            planOwner.task_id = mtcp_task_id_;
            Thoth::EmbeddingOwnerScope planScope(planOwner);
            refresh_goal_state_embeddings_unlocked(&embedding_failures);
        }
        persist_current_plan_unlocked();

        fixed_evidence_roots_ = fixed_evidence_roots;
        state_ = ControllerState::IDLE;
        running_ = true;
    }

    // Embed failures first (chronological), then plan announcements. Never emit
    // EMBEDDING_FAILED while mutex_ is held (nested lock deadlock).
    emit_embedding_failure_events(embedding_failures);

    // Announce the plan before the loop can emit STEP_STARTED. The Plan
    // surface creates its rows from PLAN_CREATED; a step event that arrives
    // first has nowhere to land.
    if (!plan_reuse_meta.is_null()) {
        emit_event(EventType::PLAN_REUSE_INJECTION, "", plan_reuse_meta);
    }
    if (!fixed_plan_meta.is_null()) {
        emit_event(EventType::PLAN_CREATED, "", fixed_plan_meta);
    } else {
        emit_event(EventType::PLAN_CREATED);
    }

    nlohmann::json budget_abort_meta = nlohmann::json::object();
    bool budget_aborted = false;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        // Gate dispatch after initial planning. Planning itself may already have
        // consumed the budget; in-flight generateCall is not cancelled.
        if (abort_if_goal_wall_clock_budget_blocked_unlocked()) {
            budget_aborted = true;
            if (!abort_reason_.empty()) {
                budget_abort_meta["reason"] = abort_reason_;
            }
            running_ = false;
        } else {
            start_admitted_loop_unlocked(admission, false, false);
        }
    }
    if (budget_aborted) {
        emit_event(EventType::PLAN_ABORTED, "", budget_abort_meta);
        return "GOAL ABORTED: " + budget_abort_meta.value("reason", goal);
    }
    return "GOAL ACCEPTED: " + goal;
}

std::string ExecutiveController::execute_fixed_evidence_goal(
    const std::string& goal,
    const std::string& evidence_directory,
    const BenchmarkAttribution& benchmark,
    const std::string& mtcp_task_id,
    const Plan* fixed_experimental_plan) {
    std::string resolved;
    std::string error;
    if (!resolveAuthorizedEvidenceDirectory(evidence_directory, resolved, error)) {
        return "FIXED_EVIDENCE_REJECTED: " + error;
    }
    FixedEvidenceContainment::enable();
    return execute_goal(goal, benchmark, mtcp_task_id, {resolved}, fixed_experimental_plan);
}

void ExecutiveController::pause() {
    std::lock_guard<std::mutex> lock(mutex_);
    paused_ = true;
    current_plan_.updated_at_ms = nowMs();
    persist_current_plan_unlocked();
}

void ExecutiveController::resume() {
    std::lock_guard<std::mutex> lock(mutex_);
    paused_ = false;
    current_plan_.updated_at_ms = nowMs();
    persist_current_plan_unlocked();
}

bool ExecutiveController::begin_abort_unlocked(const std::string& reason) {
    if (state_ == ControllerState::COMPLETED
        || state_ == ControllerState::FAILED
        || state_ == ControllerState::ABORTED) {
        return false;
    }
    abort_reason_ = reason;
    transition_to_unlocked(ControllerState::ABORTED);
    current_plan_.status = PlanStatus::ABORTED;
    clear_owned_active_sets_unlocked();
    stop_requested_ = true;
    current_plan_.updated_at_ms = nowMs();
    emit_goal_cognitive_metrics_unlocked("aborted", final_trajectory_score_);
    persist_current_plan_unlocked();
    return true;
}

void ExecutiveController::abort(const std::string& reason) {
    nlohmann::json meta = nlohmann::json::object();
    bool emit = false;
    {
        std::unique_lock<std::mutex> lock(mutex_);
        emit = begin_abort_unlocked(reason);
        if (emit && !abort_reason_.empty()) {
            meta["reason"] = abort_reason_;
        }
    }
    if (emit) {
        emit_event(EventType::PLAN_ABORTED, "", meta);
    }
}

std::int64_t ExecutiveController::goal_wall_clock_budget_ms_unlocked() const {
    if (config_ && config_->goal_wall_clock_budget_ms > 0) {
        return config_->goal_wall_clock_budget_ms;
    }
    return 0;
}

std::string ExecutiveController::goal_wall_clock_budget_block_reason_unlocked() const {
    const std::int64_t budget_ms = goal_wall_clock_budget_ms_unlocked();
    if (budget_ms <= 0) {
        return {};
    }
    // Scheduling gate only. In-flight generateCall / retrieval futures are not
    // cancelled here; they may overshoot until their own timeout or join
    // (timeout Phase B — AGENTS.md).
    if (goal_started_at_ms_ <= 0) {
        return GoalWallClockBudget::kReasonTimingUnavailable;
    }
    if (nowMs() - goal_started_at_ms_ >= budget_ms) {
        return GoalWallClockBudget::kReasonExhausted;
    }
    return {};
}

bool ExecutiveController::abort_if_goal_wall_clock_budget_blocked_unlocked() {
    const std::string reason = goal_wall_clock_budget_block_reason_unlocked();
    if (reason.empty()) {
        return false;
    }
    return begin_abort_unlocked(reason);
}

bool ExecutiveController::is_running() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return running_;
}

bool ExecutiveController::has_active_goal() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return state_ != ControllerState::IDLE || running_ || goal_activity_depth_ > 0;
}

bool ExecutiveController::is_goal_processing() const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (running_ || goal_activity_depth_ > 0) return true;
    switch (state_) {
        case ControllerState::PLANNING:
        case ControllerState::EXECUTING_STEP:
        case ControllerState::OBSERVING_RESULT:
        case ControllerState::REVISING_PLAN:
        case ControllerState::SCIENTIFIC_MODE:
            return true;
        case ControllerState::IDLE:
        case ControllerState::COMPLETED:
        case ControllerState::FAILED:
        case ControllerState::ABORTED:
            return false;
    }
    return false;
}

void ExecutiveController::resume_from_plan(const Plan& plan) {
    // Declared first: released only after any loop handoff has set running_.
    GoalActivityScope activity(*this);
    ForegroundAdmission admission;
    {
        std::unique_ptr<std::thread> thread_to_join;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (loop_thread_) {
                stop_requested_ = true;
                thread_to_join = std::move(loop_thread_);
            }
        }
        if (thread_to_join && thread_to_join->joinable()) {
            thread_to_join->join();
        }
    }

    nlohmann::json failureMetadata;
    std::vector<std::string> requeued;
    bool failClosed = false;
    bool startLoop = false;
    bool continueReflection = false;
    bool finishHistoryTail = false;
    std::vector<EmbeddingFailureNotice> embedding_failures;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_requested_ = false;
        information_gap_persist_blocked_ = false;
        flush_cognitive_metrics_outbox_unlocked();

        // Resuming the plan already held keeps its T and running work. Any other plan
        // starts without them.
        if (plan.plan_id != current_plan_.plan_id) {
            retire_in_flight_work_unlocked();
            clear_trajectory_embedding_unlocked();
            // The resumed plan adds this counter to its own checkpointed totals.
            if (llm_interface_) {
                llm_interface_->resetSessionTokenUsage();
            }
        }
        current_plan_ = plan;
        current_plan_.updated_at_ms = nowMs();
        benchmark_attribution_ = {};

        std::vector<int> durable_episode_steps;
        durable_episode_steps.reserve(current_plan_.steps.size());
        for (int index = 0; index < static_cast<int>(current_plan_.steps.size()); ++index) {
            const StepStatus status = current_plan_.steps[static_cast<std::size_t>(index)].status;
            if (status == StepStatus::SUCCESS || status == StepStatus::FAILED) {
                durable_episode_steps.push_back(index);
            }
        }

        // A stored terminal plan is left unchanged, including any orphaned
        // RUNNING step. Reconciliation applies only to an unfinished plan.
        if (!planStatusIsTerminal(current_plan_.status)) {
            failClosed = reconcileOrphanedRunningSteps_unlocked(requeued, failureMetadata);
        }

        {
            Thoth::EmbeddingOwnerContext resumeOwner;
            resumeOwner.plan_id = current_plan_.plan_id;
            resumeOwner.session_id = session_id_;
            resumeOwner.task_id = mtcp_task_id_;
            Thoth::EmbeddingOwnerScope resumeScope(resumeOwner);
            update_goal_embedding_unlocked(current_plan_.goal, &embedding_failures);
            refresh_goal_state_embeddings_unlocked(&embedding_failures);
        }
        if (current_plan_.working_trajectory_present) {
            current_trajectory_ = Trajectory::from_json(current_plan_.working_trajectory);
            revisions_count_ = current_plan_.working_revisions_count;
            current_plan_.working_trajectory_present = false;
            current_plan_.working_trajectory = nlohmann::json::object();
            current_plan_.working_revisions_count = 0;
        } else {
            current_trajectory_ = Trajectory();
            revisions_count_ = 0;
        }
        // Durable traj-table row wins over stale checkpoint working_trajectory.
        reconcile_trajectory_from_durable_unlocked();
        restore_goal_metrics_unlocked();
        backfill_durable_episode_steps_unlocked(durable_episode_steps);

        nlohmann::json resume_budget_meta;
        bool resume_budget_aborted = false;
        if (!failClosed && !planStatusIsTerminal(current_plan_.status)
            && abort_if_goal_wall_clock_budget_blocked_unlocked()) {
            resume_budget_aborted = true;
            if (!abort_reason_.empty()) {
                resume_budget_meta["reason"] = abort_reason_;
            }
            running_ = false;
            startLoop = false;
            continueReflection = false;
        } else if (failClosed || current_plan_.status == PlanStatus::FAILED) {
            state_ = ControllerState::FAILED;
            running_ = false;
        } else if (current_plan_.status == PlanStatus::ABORTED) {
            state_ = ControllerState::ABORTED;
            running_ = false;
        } else if (current_plan_.status == PlanStatus::COMPLETED) {
            state_ = ControllerState::COMPLETED;
            running_ = false;
        } else if (current_plan_.reflection_pending) {
            state_ = ControllerState::IDLE;
            running_ = false;
            continueReflection = true;
        } else {
            state_ = ControllerState::IDLE;
            running_ = true;
            startLoop = true;
        }
        adopt_resumed_retrieval_sets_unlocked();
        persist_current_plan_unlocked();
        finishHistoryTail = !failClosed && !resume_budget_aborted &&
            planStatusIsTerminal(current_plan_.status) &&
            current_plan_.graph_reinforced;
        if (resume_budget_aborted) {
            failureMetadata = resume_budget_meta;
        }
    }

    emit_embedding_failure_events(embedding_failures);

    if (!failClosed && failureMetadata.is_object() && failureMetadata.contains("reason")
        && (failureMetadata["reason"] == GoalWallClockBudget::kReasonExhausted
            || failureMetadata["reason"]
                   == GoalWallClockBudget::kReasonTimingUnavailable)) {
        emit_event(EventType::PLAN_ABORTED, "", failureMetadata);
        return;
    }

    if (failClosed) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            bool all_successful = !current_plan_.steps.empty();
            for (const auto& step : current_plan_.steps) {
                if (step.status != StepStatus::SUCCESS) {
                    all_successful = false;
                    break;
                }
            }
            reflection_skip_reason_ = "interrupted_step_not_replayed";
            const float score = calculate_trajectory_score(all_successful);
            emit_goal_cognitive_metrics_unlocked("failed", score);
        }
        emit_event(EventType::PLAN_FAILED, "", failureMetadata);
        return;
    }
    for (const auto& stepId : requeued) {
        emit_event(EventType::STATE_CHANGED, stepId, {
            {"resume_reconciliation", "retrieval_requeued"},
            {"prior_status", "RUNNING"},
            {"success", true}
        });
    }
    if (continueReflection) {
        // Refresh Stage 2 if missing; never overwrite durable assessment from checkpoint.
        (void)ensure_stage2_evaluation_durable();
        {
            std::lock_guard<std::mutex> lock(mutex_);
            reconcile_trajectory_from_durable_unlocked();
            capture_working_trajectory_unlocked(current_plan_);
            (void)persist_current_plan_unlocked();
        }
        continue_pending_reflection(&admission);
        return;
    }
    if (startLoop) {
        std::lock_guard<std::mutex> lock(mutex_);
        start_admitted_loop_unlocked(admission, true, false);
    }
    if (finishHistoryTail) {
        // ABORTED: mechanical history / durable Stage 2 stay as committed.
        // Do not start new evaluation inference and do not publish EpisodeCompleted
        // (never map ABORTED → FAILED). Cleanup only.
        const bool aborted_disposition = [&]() {
            std::lock_guard<std::mutex> lock(mutex_);
            return current_plan_.status == PlanStatus::ABORTED
                || state_ == ControllerState::ABORTED;
        }();
        if (aborted_disposition) {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!current_plan_.history_aging_done) {
                if (commit_history_aging_unlocked() && memory_) {
                    memory_->deleteActivePlan(current_plan_.plan_id);
                }
            } else if (memory_) {
                memory_->deleteActivePlan(current_plan_.plan_id);
            }
            return;
        }

        // COMPLETED/FAILED recovery: retry unsaved Stage 2 once; skip if durable.
        // Slice C may latch assessment continuation instead of publishing.
        (void)ensure_stage2_evaluation_durable();
        nlohmann::json assessment_replan_meta;
        bool started_assessment = false;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            reconcile_trajectory_from_durable_unlocked();
            const bool goalSucceeded = current_plan_.status == PlanStatus::COMPLETED;
            const float score = current_plan_.recorded_trajectory_score_present
                ? current_plan_.recorded_trajectory_score
                : final_trajectory_score_;
            if (goalSucceeded
                && try_begin_assessment_continuation_unlocked(score, &assessment_replan_meta)) {
                started_assessment = true;
            } else {
                if (!current_plan_.history_aging_done) {
                    (void)commit_history_aging_unlocked();
                }
                const bool marker_durable =
                    publish_terminal_episode_once_unlocked(goalSucceeded, score);
                if (marker_durable) {
                    if (!current_plan_.history_aging_done) {
                        if (commit_history_aging_unlocked() && memory_) {
                            memory_->deleteActivePlan(current_plan_.plan_id);
                        }
                    } else if (memory_) {
                        memory_->deleteActivePlan(current_plan_.plan_id);
                    }
                }
            }
        }
        run_post_disposition_experience_enrichment();
        if (started_assessment) {
            emit_event(EventType::REFLECTION_REPLAN, "", assessment_replan_meta);
            continue_pending_reflection(&admission);
        }
    }
}

bool ExecutiveController::reconcileOrphanedRunningSteps_unlocked(std::vector<std::string>& requeued_step_ids,
                                                                nlohmann::json& failure_metadata) {
    if (planStatusIsTerminal(current_plan_.status)) {
        return false;
    }
    std::vector<PlanStep*> orphans;
    for (auto& step : current_plan_.steps) {
        if (step.status != StepStatus::RUNNING) {
            continue;
        }
        if (stepIsInFlight(step.step_id, active_step_ids_, prefetch_step_ids_)) {
            continue;
        }
        orphans.push_back(&step);
    }
    if (orphans.empty()) {
        return false;
    }

    bool unsafe = false;
    for (const PlanStep* step : orphans) {
        if (!isOrdinaryReadOnlyRetrieval(*step)) {
            unsafe = true;
            break;
        }
    }

    if (unsafe) {
        failure_metadata = {
            {"error", "interrupted_step_not_replayed"},
            {"prior_status", "RUNNING"},
            {"steps", nlohmann::json::array()}
        };
        for (PlanStep* step : orphans) {
            rememberPriorRunning(*step);
            step->result = {
                {"error", "interrupted_step_not_replayed"},
                {"prior_status", "RUNNING"},
                {"step_type", static_cast<int>(step->type)}
            };
            step->status = StepStatus::FAILED;
            step->completed_at_ms = nowMs();
            failure_metadata["steps"].push_back({
                {"step_id", step->step_id},
                {"step_type", static_cast<int>(step->type)},
                {"prior_status", "RUNNING"},
                {"error", "interrupted_step_not_replayed"}
            });
        }
        current_plan_.status = PlanStatus::FAILED;
        current_plan_.updated_at_ms = nowMs();
        return true;
    }

    for (PlanStep* step : orphans) {
        rememberPriorRunning(*step);
        step->status = StepStatus::PENDING;
        step->started_at_ms = 0;
        step->completed_at_ms = 0;
        requeued_step_ids.push_back(step->step_id);
    }
    current_plan_.updated_at_ms = nowMs();
    return false;
}

std::optional<Plan> ExecutiveController::get_resumable_plan() const {
    if (!memory_) return std::nullopt;
    
    std::string sid;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        sid = session_id_;
    }
    
    auto rec = memory_->getActivePlan(sid);
    if (!rec) return std::nullopt;

    try {
        Plan plan = Plan::from_json(nlohmann::json::parse(rec->steps_json));
        plan.plan_id = rec->plan_id;
        plan.goal = rec->goal;
        plan.current_index = static_cast<size_t>(rec->current_index);
        plan.created_at_ms = rec->created_at_ms;
        plan.updated_at_ms = rec->updated_at_ms;
        return plan;
    } catch (...) {
        return std::nullopt;
    }
}

void ExecutiveController::set_event_callback(EventCallback callback) {
    std::lock_guard<std::mutex> lock(mutex_);
    event_callback_ = callback;
}

void ExecutiveController::set_execution_mode(std::unique_ptr<IExecutionMode> mode) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        execution_mode_ = std::move(mode);
        current_plan_.updated_at_ms = nowMs();
        persist_current_plan_unlocked();
        persist_problem_state_unlocked();
    }
    emit_event(EventType::MODE_SWITCHED);
}

void ExecutiveController::update_problem_state(const ProblemState& state) {
    std::lock_guard<std::mutex> lock(mutex_);
    current_problem_state_ = state;
    current_problem_state_.updated_at = nowMs();
    persist_problem_state_unlocked();
}

ProblemState ExecutiveController::get_problem_state() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return current_problem_state_;
}

void ExecutiveController::persist_problem_state_unlocked() {
    if (!memory_ || current_problem_state_.problem_id.empty()) return;

    MemoryRepository::ProblemStateRecord rec;
    rec.problem_id = current_problem_state_.problem_id;
    rec.goal_id = current_plan_.plan_id; // Goal ID usually maps to plan_id
    rec.state_json = current_problem_state_.to_json().dump();
    rec.iteration_count = current_problem_state_.iteration_count;
    rec.confidence_score = current_problem_state_.confidence_score;
    rec.created_at = current_problem_state_.created_at;
    rec.updated_at = current_problem_state_.updated_at;
    
    memory_->saveProblemState(rec);
}

ControllerState ExecutiveController::get_state() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return state_;
}

Plan ExecutiveController::get_current_plan() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return current_plan_;
}

std::string ExecutiveController::get_current_plan_id() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return current_plan_.plan_id;
}

int ExecutiveController::get_current_step_index() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return static_cast<int>(current_plan_.current_index);
}

bool ExecutiveController::start_admitted_loop_unlocked(ForegroundAdmission& admission,
                                                      bool honor_stop,
                                                      bool mark_running) {
    if (loop_thread_) return false;
    if (honor_stop && stop_requested_) return false;
    if (mark_running) running_ = true;
    loop_thread_ = std::make_unique<std::thread>([this]() {
        struct Exit {
            ~Exit() { cm1ForegroundGoalCount().fetch_sub(1, std::memory_order_acq_rel); }
        } exit;
        run_loop();
    });
    admission.handToLoop();
    return true;
}

void ExecutiveController::wait_for_discovery_stop(std::chrono::milliseconds budget) {
    std::unique_lock<std::mutex> lock(discovery_wait_mutex_);
    discovery_cv_.wait_for(lock, budget, [this] {
        return discovery_stop_.load(std::memory_order_acquire);
    });
}

namespace {

constexpr std::chrono::milliseconds kDiscoveryIdleWait{1000};
constexpr std::chrono::milliseconds kDiscoveryForegroundWait{50};

/** Worker-local only. THOTH_CM1_DISCOVERY_RETRY_MS overrides the 60s default. */
std::chrono::milliseconds discoveryRetryCooldown() {
    constexpr int kDefaultMs = 60000;
    const char* env = std::getenv("THOTH_CM1_DISCOVERY_RETRY_MS");
    if (!env || !*env) return std::chrono::milliseconds(kDefaultMs);
    try {
        const int parsed = std::stoi(env);
        if (parsed > 0) return std::chrono::milliseconds(parsed);
    } catch (...) {
    }
    return std::chrono::milliseconds(kDefaultMs);
}

} // namespace

void ExecutiveController::run_idle_discovery() {
    // One in-flight discovery HTTP call cannot be cancelled. The goal waits on
    // llmMutex until that call returns. cm1DiscoveryTimeoutSeconds bounds it.
    // retrieveChunks can observe a prefix of a file that indexFile is still
    // publishing. This worker does not change that publication.
    // Claims that store no row wait out discoveryRetryCooldown before another
    // model call. A yield is not one of those attempts.
    std::unordered_map<std::string, std::chrono::steady_clock::time_point> retry_after;
    while (!discovery_stop_.load(std::memory_order_acquire)) {
        if (!Thoth::cm1CorroborationEnabled()) {
            wait_for_discovery_stop(kDiscoveryIdleWait);
            continue;
        }
        if (Thoth::cm1ForegroundWorkActive()) {
            wait_for_discovery_stop(kDiscoveryForegroundWait);
            continue;
        }

        LLMInterface* llm = nullptr;
        IndexManager* index = nullptr;
        std::shared_ptr<Thoth::MemoryRepository> repository;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            llm = llm_interface_;
            if (memory_) repository = memory_->getRepo();
            if (rag_) index = rag_->getIndexManager();
        }
        if (!llm || !index || !repository
            || discovery_stop_.load(std::memory_order_acquire)
            || !Thoth::cm1CorroborationEnabled()
            || Thoth::cm1ForegroundWorkActive()) {
            wait_for_discovery_stop(Thoth::cm1ForegroundWorkActive()
                                        ? kDiscoveryForegroundWait
                                        : kDiscoveryIdleWait);
            continue;
        }

        std::vector<Thoth::Cm1DiscoveryCandidate> candidates;
        try {
            candidates = Thoth::selectCm1DiscoveryCandidates(*repository);
        } catch (...) {
            wait_for_discovery_stop(kDiscoveryIdleWait);
            continue;
        }
        if (candidates.empty()) {
            retry_after.clear();
            wait_for_discovery_stop(kDiscoveryIdleWait);
            continue;
        }

        {
            std::unordered_set<std::string> live;
            for (const auto& candidate : candidates) live.insert(candidate.claim_id);
            for (auto it = retry_after.begin(); it != retry_after.end();) {
                if (live.count(it->first) == 0) it = retry_after.erase(it);
                else ++it;
            }
        }

        bool yielded = false;
        auto next_retry = std::chrono::steady_clock::time_point::max();
        const auto cooldown = discoveryRetryCooldown();
        const auto now = std::chrono::steady_clock::now();
        for (const auto& candidate : candidates) {
            if (discovery_stop_.load(std::memory_order_acquire)
                || !Thoth::cm1CorroborationEnabled()) {
                break;
            }
            if (Thoth::cm1ForegroundWorkActive()) {
                yielded = true;
                break;
            }
            const auto cooled = retry_after.find(candidate.claim_id);
            if (cooled != retry_after.end() && now < cooled->second) {
                if (cooled->second < next_retry) next_retry = cooled->second;
                continue;
            }

            const int timeout_seconds = Thoth::cm1DiscoveryTimeoutSeconds();
            Thoth::Cm1ClaimCorroborationResult result;
            std::optional<Thoth::GenerationOutcome> discovery_generated;
            Thoth::Cm1EvidenceCompletion discovery_completion;
            try {
                result = Thoth::runCm1ClaimDiscovery(
                    *index, *repository, candidate.answer_id, candidate.claim_id,
                    candidate.answer_text,
                    [this, llm, &discovery_generated, &discovery_completion](
                        const std::string& prompt, int call_timeout_seconds) {
                        Thoth::Cm1EvidenceCompletion completion;
                        if (void (*probe)() = Thoth::cm1DiscoveryBeforeCallForTests().load(
                                std::memory_order_acquire)) {
                            probe();
                        }
                        if (discovery_stop_.load(std::memory_order_acquire)
                            || Thoth::cm1ForegroundWorkActive()) {
                            completion.ok = false;
                            completion.error = Thoth::kCm1DiscoveryYieldError;
                            return completion;
                        }
                        Thoth::Cm1DiscoveryYieldScope yield_scope;
                        Thoth::GenerationCallContext call;
                        call.call_type = "cm1_discovery";
                        const Thoth::GenerationOutcome generated = llm->generateCall(
                            prompt, Thoth::kCm1EvidenceNumPredict, {}, call, 0.0,
                            static_cast<long>(std::max(1, call_timeout_seconds)));
                        discovery_generated = generated;
                        completion.called = true;
                        completion.ok = generated.ok;
                        if (generated.error == Thoth::kCm1DiscoveryYieldError) {
                            completion.ok = false;
                            completion.error = Thoth::kCm1DiscoveryYieldError;
                        } else if (!generated.ok
                                   && generated.error.find("Timeout was reached") != std::string::npos) {
                            completion.error = "timeout";
                        } else {
                            completion.error = generated.error;
                        }
                        completion.text = generated.text;
                        completion.finish_reason = generated.finish_reason;
                        completion.generation_id = generated.generation_id;
                        discovery_completion = completion;
                        return completion;
                    },
                    nowMs(), timeout_seconds);
            } catch (...) {
                result.reason = "exception";
            }
            if (discovery_generated
                && discovery_completion.called
                && discovery_generated->error != Thoth::kCm1DiscoveryYieldError
                && discovery_completion.error != Thoth::kCm1DiscoveryYieldError) {
                Thoth::GenerationRecordFields fields;
                const bool runtime_parsed = result.reason != "yielded";
                Thoth::fillCm1DiscoveryGenerationFields(
                    fields,
                    *discovery_generated,
                    discovery_completion,
                    result.reason,
                    runtime_parsed,
                    candidate.claim_id);
                appendReturnedGenerationCall(*discovery_generated, fields);
            }
            if (result.reason == "exception") {
                const auto when = std::chrono::steady_clock::now() + cooldown;
                retry_after[candidate.claim_id] = when;
                if (when < next_retry) next_retry = when;
                continue;
            }
            if (result.reason == "yielded") {
                yielded = true;
                break;
            }
            if (!result.wrote) {
                const auto when = std::chrono::steady_clock::now() + cooldown;
                retry_after[candidate.claim_id] = when;
                if (when < next_retry) next_retry = when;
            } else {
                retry_after.erase(candidate.claim_id);
            }
        }

        if (yielded) {
            while (!discovery_stop_.load(std::memory_order_acquire)
                   && Thoth::cm1ForegroundWorkActive()) {
                wait_for_discovery_stop(kDiscoveryForegroundWait);
            }
            continue;
        }

        auto delay = kDiscoveryIdleWait;
        if (next_retry != std::chrono::steady_clock::time_point::max()) {
            const auto remain = std::chrono::duration_cast<std::chrono::milliseconds>(
                next_retry - std::chrono::steady_clock::now());
            if (remain < delay) delay = remain;
        }
        if (delay.count() < 0) delay = std::chrono::milliseconds(0);
        wait_for_discovery_stop(delay);
    }
}

void ExecutiveController::run_loop() {
    while (!stop_requested_) {
        bool should_pause = false;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (state_ == ControllerState::COMPLETED || 
                state_ == ControllerState::ABORTED || 
                state_ == ControllerState::FAILED) {
                break;
            }
            should_pause = paused_;
        }

        if (should_pause) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            continue;
        }

        Thoth::EmbeddingOwnerContext loopOwner;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            loopOwner.plan_id = current_plan_.plan_id;
            loopOwner.session_id = session_id_;
            loopOwner.task_id = mtcp_task_id_;
        }
        Thoth::EmbeddingOwnerScope loopScope(loopOwner);

        evaluate_state();
        
        if (execution_mode_) {
            execution_mode_->execute_step(*this);
        }
        
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    
    std::lock_guard<std::mutex> lock(mutex_);
    fixed_evidence_roots_.clear();
    running_ = false;
}

void ExecutiveController::evaluate_state() {
    std::vector<StepResult> completed_results;

    {
        std::lock_guard<std::mutex> lock(mutex_);
        reap_retired_work_unlocked();
        collectPrefetchResults_unlocked();

        // Check for completed futures
        auto fut_it = active_step_futures_.begin();
        auto id_it = active_step_ids_.begin();

        while (fut_it != active_step_futures_.end()) {
            if (fut_it->valid() && fut_it->wait_for(std::chrono::milliseconds(0)) == std::future_status::ready) {
                try {
                    completed_results.push_back(fut_it->get());
                } catch (const std::exception& e) {
                    StepResult err;
                    err.step_id = *id_it;
                    err.success = false;
                    err.error_message = std::string("Future exception: ") + e.what();
                    completed_results.push_back(err);
                }
                
                fut_it = active_step_futures_.erase(fut_it);
                id_it = active_step_ids_.erase(id_it);
            } else {
                ++fut_it;
                ++id_it;
            }
        }

        if (active_step_futures_.empty() && (state_ == ControllerState::EXECUTING_STEP || state_ == ControllerState::OBSERVING_RESULT)) {
            transition_to_unlocked(ControllerState::IDLE);
        }
    }

    for (const auto& res : completed_results) {
        handle_step_completion(res);
    }
}

void ExecutiveController::decide_transition() {
    std::vector<PlanStep> steps_to_start;
    std::vector<PlanStep> steps_to_prefetch;
    std::vector<std::pair<std::string, StepResult>> prefetched_completions;
    std::string plan_id_for_dispatch;
    StepExecutionContext execution_context;
    nlohmann::json budget_abort_meta = nlohmann::json::object();
    bool budget_aborted = false;

    {
        std::unique_lock<std::mutex> lock(mutex_);
        
        if (state_ == ControllerState::REVISING_PLAN ||
            state_ == ControllerState::PLANNING ||
            state_ == ControllerState::COMPLETED ||
            state_ == ControllerState::FAILED ||
            state_ == ControllerState::ABORTED) {
            return;
        }

        if (information_gap_recovery_enabled_unlocked() &&
            information_gap_consideration_pending_unlocked()) {
            if (!information_gap_quiescent_unlocked()) {
                return;
            }
            nlohmann::json revised_meta = nlohmann::json::object();
            const bool revised = maybe_run_information_gap_recovery(lock, &revised_meta);
            if (state_ == ControllerState::COMPLETED || state_ == ControllerState::FAILED ||
                state_ == ControllerState::ABORTED) {
                return;
            }
            if (revised) {
                lock.unlock();
                emit_event(EventType::PLAN_REVISED, "", revised_meta);
                return;
            }
        }

        // 1. Check for Plan Completion
        bool any_unfinished = false;
        bool all_successful = true;
        for (const auto& s : current_plan_.steps) {
            if (s.status == StepStatus::PENDING || s.status == StepStatus::RUNNING) {
                any_unfinished = true;
                break;
            }
            if (s.status != StepStatus::SUCCESS) all_successful = false;
        }

        if (!any_unfinished && active_step_futures_.empty()) {
            if (current_plan_.reflection_pending) {
                // Continuation planning is new work under the same goal clock.
                if (abort_if_goal_wall_clock_budget_blocked_unlocked()) {
                    budget_aborted = true;
                    if (!abort_reason_.empty()) {
                        budget_abort_meta["reason"] = abort_reason_;
                    }
                } else {
                    lock.unlock();
                    continue_pending_reflection(nullptr);
                    return;
                }
            } else {
            float score = calculate_trajectory_score(all_successful);
            const bool timeout_failure = trajectoryHasTimeoutFailure(current_trajectory_);
            reflection_skip_reason_.clear();

            const bool reflectionEnabled = max_reflections_ > 0;
            const std::string skipReason = reflectionSkipReason(
                reflectionEnabled,
                reflection_count_,
                max_reflections_,
                score,
                Reflection::kScoreThreshold,
                timeout_failure);

            if (score < Reflection::kScoreThreshold && reflectionEnabled && skipReason.empty()) {
                std::cout << "[DEBUG] Low success score (" << score << "), triggering reflection cycle "
                          << (reflection_count_ + 1) << "\n";
                // Penalty polarity for the attempt being stored. The durable row
                // stays ACTIVE with reflection_pending until the replacement exists.
                // Reflection eligibility remains mechanical (score/budget/timeout only).
                current_plan_.status = PlanStatus::FAILED;
                reflection_handoff_ = true;
                store_plan_history(score);
                reflection_handoff_ = false;
                if (!current_plan_.graph_reinforced) {
                    current_plan_.status = PlanStatus::ACTIVE;
                    lock.unlock();
                    // Slice B: Stage 2 before successor; Stage 3.1/CM1 enrich the
                    // stored attempt without authorizing additional reasoning.
                    (void)ensure_stage2_evaluation_durable();
                    {
                        std::lock_guard<std::mutex> refresh(mutex_);
                        reconcile_trajectory_from_durable_unlocked();
                        if (current_plan_.reflection_pending) {
                            capture_working_trajectory_unlocked(current_plan_);
                            (void)persist_current_plan_unlocked();
                        }
                    }
                    run_post_disposition_experience_enrichment();
                    return;
                }
                auto reflection_meta = log_reflection_replan(score, reflection_count_);
                lock.unlock();
                (void)ensure_stage2_evaluation_durable();
                {
                    std::lock_guard<std::mutex> refresh(mutex_);
                    reconcile_trajectory_from_durable_unlocked();
                    if (current_plan_.reflection_pending) {
                        capture_working_trajectory_unlocked(current_plan_);
                        (void)persist_current_plan_unlocked();
                    }
                }
                run_post_disposition_experience_enrichment();
                emit_event(EventType::REFLECTION_REPLAN, "", reflection_meta);
                continue_pending_reflection(nullptr);
                return;
            }

            if (!skipReason.empty() && score < Reflection::kScoreThreshold) {
                reflection_skip_reason_ = skipReason;
            }

            const bool goalSucceeded = all_successful && !current_plan_.steps.empty();
            current_plan_.status = goalSucceeded ? PlanStatus::COMPLETED : PlanStatus::FAILED;
            current_plan_.updated_at_ms = nowMs();
            final_trajectory_score_ = score;
            auto history_meta = store_plan_history(score);
            if (memory_ && history_meta.is_null()) {
                if (!current_plan_.graph_reinforced) {
                    current_plan_.status = PlanStatus::ACTIVE;
                }
                return;
            }

            final_trajectory_score_ = score;
            // Slice B: durable Stage 2 assessment before terminal publication/deletion.
            // Inference runs outside the mutex so abort remains responsive.
            // Mechanical traj (store_plan_history) is already immutable SoT; abort
            // must not rewrite it — only executive disposition stays ABORTED.
            lock.unlock();
            (void)ensure_stage2_evaluation_durable();
            lock.lock();
            if (state_ == ControllerState::ABORTED
                || current_plan_.status == PlanStatus::ABORTED) {
                // Abort won during/after Stage 2. Leave traj + Stage 2 evidence
                // untouched; checkpoint remains ABORTED from abort(). No
                // COMPLETED/FAILED publication or PLAN_COMPLETED|FAILED events.
                return;
            }
            reconcile_trajectory_from_durable_unlocked();
            nlohmann::json assessment_replan_meta;
            if (goalSucceeded
                && try_begin_assessment_continuation_unlocked(score, &assessment_replan_meta)) {
                // No PLAN_COMPLETED / EpisodeCompleted while successor is pending.
                lock.unlock();
                run_post_disposition_experience_enrichment();
                if (!history_meta.is_null()) {
                    emit_event(EventType::PLAN_HISTORY_STORED, "", history_meta);
                }
                emit_event(EventType::REFLECTION_REPLAN, "", assessment_replan_meta);
                continue_pending_reflection(nullptr);
                return;
            }
            if (!current_plan_.history_aging_done) {
                (void)commit_history_aging_unlocked();
            }
            transition_to_unlocked(goalSucceeded ? ControllerState::COMPLETED : ControllerState::FAILED);
            emit_goal_cognitive_metrics_unlocked(goalSucceeded ? "completed" : "failed", score);
            const bool marker_durable =
                publish_terminal_episode_once_unlocked(goalSucceeded, score);
            // Delete only when publication marker is durable. A retain after
            // persist failure must not re-execute (terminal) or block a later
            // execute_goal (new plan_id / newer active_plans row).
            if (marker_durable && memory_) {
                memory_->deleteActivePlan(current_plan_.plan_id);
            }

            lock.unlock();
            run_post_disposition_experience_enrichment();
            if (!history_meta.is_null()) {
                emit_event(EventType::PLAN_HISTORY_STORED, "", history_meta);
            }
            emit_event(goalSucceeded ? EventType::PLAN_COMPLETED : EventType::PLAN_FAILED);
            return;
            } // else: not reflection_pending
        }

        // Gate ready-step dispatch and retrieval prefetch. Does not cancel
        // already-running step futures.
        if (abort_if_goal_wall_clock_budget_blocked_unlocked()) {
            budget_aborted = true;
            if (!abort_reason_.empty()) {
                budget_abort_meta["reason"] = abort_reason_;
            }
        } else {
        // 2. Identify ready steps
        for (auto& step : current_plan_.steps) {
            if (step.status != StepStatus::PENDING) continue;

            // Already being executed, or waiting for its own prefetch (bounded by its deadline)
            if (stepIsInFlight(step.step_id, active_step_ids_, prefetch_step_ids_))
                continue;

            bool deps_met = true;
            for (const auto& dep_id : step.depends_on) {
                bool found_dep = false;
                for (const auto& other : current_plan_.steps) {
                    if (other.step_id == dep_id) {
                        found_dep = true;
                        if (other.status != StepStatus::SUCCESS && other.status != StepStatus::FAILED) {
                            deps_met = false;
                        }
                        break;
                    }
                }
                if (found_dep && !deps_met) break;
            }

            if (deps_met) {
                if (const auto cached = prefetch_cache_.find(step.step_id);
                    cached != prefetch_cache_.end()) {
                    StepResult prefetched = std::move(cached->second);
                    prefetch_cache_.erase(cached);
                    if (prefetched.success) {
                        step.status = StepStatus::RUNNING;
                        step.started_at_ms = nowMs();
                        prefetched_completions.push_back({step.step_id, std::move(prefetched)});
                        ++retrieval_prefetch_hits_;
                        continue;
                    }
                    // Only a success can stand in for the step. Otherwise it runs normally.
                }

                if (step.type == StepType::RETRIEVAL &&
                    countActiveRetrievals_unlocked() >= maxParallelRetrieval_unlocked()) {
                    continue;
                }

                // Step 6.2: Global Constraint Check
                std::string action_type = "unknown";
                nlohmann::json check_payload = step.payload;
                
                if (step.type == StepType::TOOL) {
                    action_type = "tool_call";
                    check_payload["tool_name"] = step.payload.value("tool", "unknown");
                } else if (step.type == StepType::RETRIEVAL) {
                    action_type = "file_read";
                    // Authorize against the effective runtime query (may come from
                    // an explicitly listed successful LLM dependency).
                    std::vector<RetrievalStepQuery::PriorStepView> prior_views;
                    for (const auto& prior : current_plan_.steps) {
                        if (prior.status != StepStatus::SUCCESS || prior.result.is_null()) {
                            continue;
                        }
                        prior_views.push_back(
                            {prior.step_id, static_cast<int>(prior.type), prior.result});
                    }
                    const auto effective =
                        RetrievalStepQuery::resolveEffectiveQuery(step, prior_views);
                    check_payload["file_path"] = effective.query;
                    check_payload["effective_query"] = effective.query;
                } else if (step.type == StepType::NODE) {
                    action_type = "node_execution";
                }

                auto check_result = constraint_checker_.check_action(action_type, check_payload);
                if (!check_result.allowed) {
                    std::cout << "[DEBUG] Step " << step.step_id << " BLOCKED by constraint: " << check_result.reason << "\n";
                    step.status = StepStatus::FAILED;
                    step.result = {{"status", "error"}, {"error_message", "Action blocked by security policy: " + check_result.reason}};
                    Thoth::StepResult blocked;
                    blocked.step_id = step.step_id;
                    blocked.success = false;
                    blocked.error_message = step.result.value("error_message", "");
                    blocked.data = step.result;
                    record_trajectory_step(step, blocked);
                    persist_current_plan_unlocked();
                    continue; // Check next step
                }

                step.status = StepStatus::RUNNING;
                step.started_at_ms = nowMs();
                steps_to_start.push_back(step);
            }
        }

        if (retrievalPrefetchEnabled_unlocked()) {
            for (auto& step : current_plan_.steps) {
                if (!isRetrievalPrefetchCandidate_unlocked(step)) {
                    continue;
                }
                if (countActiveRetrievals_unlocked() >= maxParallelRetrieval_unlocked()) {
                    break;
                }

                // Prefetch only for static-query retrieval (query_from_depends_on
                // already excluded). Still authorize on the effective query.
                const auto effective =
                    RetrievalStepQuery::resolveEffectiveQuery(step, {});
                auto check_result = constraint_checker_.check_action(
                    "file_read", {{"file_path", effective.query}});
                if (!check_result.allowed) {
                    continue;
                }

                steps_to_prefetch.push_back(step);
            }
        }

        if (!steps_to_start.empty()) {
            transition_to_unlocked(ControllerState::EXECUTING_STEP);
            current_plan_.updated_at_ms = nowMs();
            persist_current_plan_unlocked();
        }

        plan_id_for_dispatch = current_plan_.plan_id;
        execution_context = buildStepExecutionContext(current_plan_, memory_.get());
        attachEmbeddingSnapshot_unlocked(execution_context);
        attach_mid_episode_progress_brief_unlocked(execution_context);
        execution_context.e2_strict_episode_log = e2_strict_episode_log_;
        execution_context.e2_eval_config = e2_eval_config_;
        execution_context.task_id = mtcp_task_id_;
        execution_context.session_id = session_id_;
        execution_context.fixed_evidence_roots = fixed_evidence_roots_;
        } // else: budget allows new step work
    }

    if (budget_aborted) {
        emit_event(EventType::PLAN_ABORTED, "", budget_abort_meta);
        return;
    }

    for (const auto& [step_id, cached] : prefetched_completions) {
        emit_event(EventType::STEP_STARTED, step_id);
        handle_step_completion(cached);
    }

    for (const auto& step : steps_to_start) {
        emit_event(EventType::STEP_STARTED, step.step_id);

        if (workflow_engine_) {
            auto fut = workflow_engine_->executeStepAsync(step, plan_id_for_dispatch, execution_context);
            std::lock_guard<std::mutex> lock(mutex_);
            active_step_futures_.push_back(std::move(fut));
            active_step_ids_.push_back(step.step_id);
        }
    }

    for (const auto& step : steps_to_prefetch) {
        if (workflow_engine_) {
            auto fut = workflow_engine_->executeStepAsync(step, plan_id_for_dispatch, execution_context);
            std::lock_guard<std::mutex> lock(mutex_);
            prefetch_futures_.push_back(std::move(fut));
            prefetch_step_ids_.push_back(step.step_id);
            prefetch_deadlines_.push_back(std::chrono::steady_clock::now() +
                                          std::chrono::milliseconds(LlmTimeoutPolicy::stepTimeoutMs(
                                              step.type, step.failure_policy.timeout_ms)));
        }
    }
}

namespace {

struct PendingCm1Evidence {
    bool run = false;
    Cm1AnswerVersionRecord answer;
    std::string answer_text;
    std::vector<Cm1EvidenceChunk> included;
    bool inclusion_known = false;
    bool evidence_texts_complete = false;
    bool mock_synthesis = false;
    std::string task_id;
    std::string session_id;
    std::string plan_id;
};

PendingCm1Evidence collectCm1Evidence(const Plan& plan, const PlanStep& step);
Cm1EvidenceCompletion callCm1EvidenceModel(LLMInterface* llm,
                                           const std::string& prompt,
                                           int timeout_seconds,
                                           const std::string& task_id,
                                           const std::string& session_id,
                                           const std::string& plan_id);

} // namespace

void ExecutiveController::handle_step_completion(const Thoth::StepResult& result) {
    std::unique_lock<std::mutex> lock(mutex_);
    
    // Find the step by ID
    auto it = std::find_if(current_plan_.steps.begin(), current_plan_.steps.end(), [&](const auto& s) {
        return s.step_id == result.step_id;
    });

    if (it == current_plan_.steps.end()) return;

    PlanStep& step = *it;
    step.result = result.data;
    step.status = result.success ? StepStatus::SUCCESS : StepStatus::FAILED;
    step.outcome.run_block_reason = result.run_block_reason;
    step.completed_at_ms = nowMs();
    current_plan_.updated_at_ms = step.completed_at_ms;

    record_step_metrics_unlocked(step, result);

    // Record Step in Trajectory (Phase 7.3)
    record_trajectory_step(step, result);

    const int episodeIndex = static_cast<int>(std::distance(current_plan_.steps.begin(), it));
    const auto storeAbortedEpisode = [&]() {
        if (!memory_) return;
        if (const auto episode = episodeFromDurableStep(current_plan_, episodeIndex)) {
            memory_->storeEpisodeStep(*episode);
        }
    };

    transition_to_unlocked(ControllerState::OBSERVING_RESULT);

    bool success = result.success;

    if (success) {
        current_plan_.updated_at_ms = nowMs();
        lock.unlock(); 
        emit_event(EventType::STEP_COMPLETED, step.step_id);
        
        lock.lock();
        std::vector<EmbeddingFailureNotice> embedding_failures;
        update_current_embedding_unlocked(&embedding_failures);
        if (!embedding_failures.empty()) {
            lock.unlock();
            emit_embedding_failure_events(embedding_failures);
            lock.lock();
        }
        
        // Phase 5.6: Capture Active Set from RETRIEVAL result
        if (step.type == StepType::RETRIEVAL) {
            const RetrievalCaptureResult captured = capture_retrieval_set_unlocked(
                step.step_id, step.result, true);
            if (!captured.set.chunk_hashes.empty()) {
                if (active_sets_plan_id_.empty()) {
                    bind_active_sets_to_plan_unlocked(current_plan_.plan_id);
                }
                active_sets_.push_back(captured.set);
            }
            if (information_gap_recovery_enabled_unlocked() &&
                !current_plan_.information_gap_recovery_retrieval_step_id.empty() &&
                step.step_id == current_plan_.information_gap_recovery_retrieval_step_id) {
                if (!current_trajectory_.capture_present ||
                    !current_trajectory_.capture.is_object()) {
                    current_trajectory_.capture = nlohmann::json::object();
                    current_trajectory_.capture_present = true;
                }
                const bool added =
                    Thoth::InformationGapRecovery::recoveryRetrievalAddsNewContent(current_plan_);
                Thoth::InformationGapRecovery::envelope(
                    current_trajectory_.capture)["recovery_added_new_content"] = added;
            }
        }

        update_trajectory_embedding_unlocked();
        const bool committed = commit_completed_step_unlocked(episodeIndex);
        if (committed && step.type == StepType::LLM) {
            maybe_run_mid_episode_reasoning_checkpoint(lock, step);
        }
        PendingCm1Evidence pending = collectCm1Evidence(current_plan_, step);
        pending.task_id = mtcp_task_id_;
        pending.session_id = session_id_;
        pending.plan_id = current_plan_.plan_id;
        std::shared_ptr<Memory> evidence_memory = memory_;
        LLMInterface* evidence_llm = llm_interface_;
        if (committed && pending.run && evidence_memory) {
            const int state_at_release = static_cast<int>(state_);
            lock.unlock();
            std::optional<Thoth::Cm1EvidenceJudgmentRecord> judgment;
            try {
                judgment = Thoth::runCm1EvidenceJudgment(
                    pending.answer,
                    pending.answer_text,
                    pending.included,
                    pending.inclusion_known,
                    pending.evidence_texts_complete,
                    pending.mock_synthesis,
                    [&](const std::string& prompt, int timeout_seconds) {
                        return callCm1EvidenceModel(
                            evidence_llm, prompt, timeout_seconds, pending.task_id,
                            pending.session_id, pending.plan_id);
                    },
                    nowMs(),
                    static_cast<int>(LlmTimeoutPolicy::timeoutSeconds()));
            } catch (const std::exception& ex) {
                std::cerr << "[ExecutiveController] CM-1 evidence judgment failed: " << ex.what()
                          << "\n";
            } catch (...) {
                std::cerr << "[ExecutiveController] CM-1 evidence judgment failed\n";
            }
            if (judgment) {
                try {
                    if (!evidence_memory->insertCm1EvidenceJudgment(*judgment)) {
                        std::cerr << "[ExecutiveController] CM-1 evidence judgment insert failed\n";
                    }
                } catch (...) {
                    std::cerr << "[ExecutiveController] CM-1 evidence judgment insert failed\n";
                }
            }
            lock.lock();
            if (cm1EvidenceStateUnchanged(state_at_release, static_cast<int>(state_))) {
                transition_to_unlocked(ControllerState::IDLE);
            }
        } else {
            transition_to_unlocked(ControllerState::IDLE);
        }
    } else {
        current_plan_.updated_at_ms = nowMs();
        std::string err = result.error_message;
        std::string next_action = "continue";
        if (step.failure_policy.revise_plan_on_failure) {
            next_action = "revise";
        } else if (step.failure_policy.abort_on_failure) {
            next_action = "abort";
        }
        nlohmann::json fail_meta = {{"error", err}, {"next_action", next_action}};
        fail_meta["timeout_ms"] = LlmTimeoutPolicy::stepTimeoutMs(
            step.type, step.failure_policy.timeout_ms);
        if (result.data.is_object() && result.data.contains("timeout_ms")) {
            fail_meta["timeout_ms"] = result.data["timeout_ms"];
        }
        lock.unlock();
        emit_event(EventType::STEP_FAILED, step.step_id, fail_meta);

        lock.lock();
        invalidatePrefetchForStep_unlocked(step.step_id);
        if (step.failure_policy.revise_plan_on_failure) {
            if (abort_if_goal_wall_clock_budget_blocked_unlocked()) {
                nlohmann::json meta = nlohmann::json::object();
                if (!abort_reason_.empty()) {
                    meta["reason"] = abort_reason_;
                }
                lock.unlock();
                emit_event(EventType::PLAN_ABORTED, "", meta);
                return;
            }
            transition_to_unlocked(ControllerState::REVISING_PLAN);
            current_plan_.updated_at_ms = nowMs();
            commit_completed_step_unlocked(episodeIndex);

            const GoalMetricsCheckpoint preserved_goal_metrics = current_plan_.goal_metrics;
            const std::int64_t preserved_goal_started = goal_started_at_ms_;
            const std::string revision_task = mtcp_task_id_;
            const std::string revision_session = session_id_;
            const std::string revision_plan = current_plan_.plan_id;
            lock.unlock();
            Thoth::GenerationCallContext scopeContext;
            scopeContext.task_id = revision_task;
            scopeContext.session_id = revision_session;
            scopeContext.plan_id = revision_plan;
            scopeContext.call_type = "revision";
            Thoth::GenerationCallScope scope(scopeContext);
            Plan revised = planner_->revise_plan(current_plan_, result.data);
            
            lock.lock();
            if (abort_if_goal_wall_clock_budget_blocked_unlocked()) {
                nlohmann::json meta = nlohmann::json::object();
                if (!abort_reason_.empty()) {
                    meta["reason"] = abort_reason_;
                }
                lock.unlock();
                emit_event(EventType::PLAN_ABORTED, "", meta);
                return;
            }
            revisions_count_++;
            // The revision may have changed the query behind a step_id. Repeating a plain
            // retrieval is harmless. Steps already dispatched keep running.
            retire_prefetch_unlocked();
            current_plan_ = revised;
            // Preserve the original goal clock across revision plan replacement.
            if (preserved_goal_metrics.present) {
                current_plan_.goal_metrics = preserved_goal_metrics;
            }
            if (preserved_goal_started > 0) {
                goal_started_at_ms_ = preserved_goal_started;
            }
            current_plan_.updated_at_ms = nowMs();
            persist_current_plan_unlocked();
            lock.unlock();
            emit_event(EventType::PLAN_REVISED);
            
            lock.lock();
            transition_to_unlocked(ControllerState::IDLE);
            current_plan_.updated_at_ms = nowMs();
            persist_current_plan_unlocked();
        } else if (step.failure_policy.abort_on_failure) {
            // This path does not store history or reinforce. Drop this goal's sets
            // so they cannot join the next goal. Status matches ControllerState::FAILED.
            current_plan_.status = PlanStatus::FAILED;
            active_sets_.clear();
            active_sets_plan_id_.clear();
            retrieval_sets_memory_authoritative_ = true;
            transition_to_unlocked(ControllerState::FAILED);
            current_plan_.updated_at_ms = nowMs();
            storeAbortedEpisode();
            emit_goal_cognitive_metrics_unlocked("failed", 0.0f);
            if (memory_) memory_->deleteActivePlan(current_plan_.plan_id);
            lock.unlock();
            emit_event(EventType::PLAN_FAILED);
        } else {
            transition_to_unlocked(ControllerState::IDLE);
            commit_completed_step_unlocked(episodeIndex);
        }
    }
}

nlohmann::json ExecutiveController::dispatch_step(PlanStep& step) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!workflow_engine_) {
        return {{"status", "error"}, {"error_message", "WorkflowEngine not available"}};
    }
    const StepExecutionContext context = [&]() {
        StepExecutionContext ctx = buildStepExecutionContext(current_plan_, memory_.get());
        attachEmbeddingSnapshot_unlocked(ctx);
        attach_mid_episode_progress_brief_unlocked(ctx);
        ctx.e2_strict_episode_log = e2_strict_episode_log_;
        ctx.e2_eval_config = e2_eval_config_;
        ctx.task_id = mtcp_task_id_;
        ctx.session_id = session_id_;
        ctx.fixed_evidence_roots = fixed_evidence_roots_;
        return ctx;
    }();
    auto result = workflow_engine_->executeStep(step, current_plan_.plan_id, context);
    return result.data;
}

void ExecutiveController::transition_to(ControllerState new_state) {
    std::lock_guard<std::mutex> lock(mutex_);
    transition_to_unlocked(new_state);
}

void ExecutiveController::transition_to_unlocked(ControllerState new_state) {
    state_ = new_state;
}

void ExecutiveController::emit_event(EventType type, const std::string& step_id, const nlohmann::json& metadata) {
    ControllerEvent event;
    EventCallback cb;
    
    {
        std::lock_guard<std::mutex> lock(mutex_);
        event.type = type;
        event.session_id = session_id_;
        event.plan_id = current_plan_.plan_id;
        event.step_id = step_id;
        event.timestamp_ms = nowMs();
        event.controller_state_name = state_to_name(state_);
        
        nlohmann::json enriched_meta = metadata;
        
        // Standard structural fields
        enriched_meta["current_index"] = current_plan_.current_index;
        if (!step_id.empty()) {
            enriched_meta["step_id"] = step_id;
        }

        // Schema Standardization (Cognate V2)
        // Ensure these fields exist if not provided to avoid UI key-missing errors
        if (!enriched_meta.contains("reasoning_stage")) enriched_meta["reasoning_stage"] = "standard";
        if (!enriched_meta.contains("confidence_score")) enriched_meta["confidence_score"] = 1.0f;
        if (!enriched_meta.contains("success")) enriched_meta["success"] = true;
        if (!enriched_meta.contains("iteration_count")) enriched_meta["iteration_count"] = reflection_count_;
        
        if (type == EventType::PLAN_CREATED || type == EventType::PLAN_REVISED) {
            enriched_meta["plan"] = current_plan_.to_json();
        }
        
        if (!step_id.empty()) {
            for (const auto& s : current_plan_.steps) {
                if (s.step_id == step_id) {
                    if (type == EventType::STEP_COMPLETED) {
                        enriched_meta["result"] = s.result;
                        enriched_meta["success"] = (s.status == StepStatus::SUCCESS);
                    }
                    if (type == EventType::STEP_STARTED) {
                        enriched_meta["step_type"] = static_cast<int>(s.type);
                        if (!enriched_meta.contains("timeout_ms")) {
                            enriched_meta["timeout_ms"] = LlmTimeoutPolicy::stepTimeoutMs(
                                s.type, s.failure_policy.timeout_ms);
                        }
                    }
                    if (type == EventType::STEP_FAILED) {
                        enriched_meta["success"] = false;
                        if (!enriched_meta.contains("timeout_ms")) {
                            enriched_meta["timeout_ms"] = LlmTimeoutPolicy::stepTimeoutMs(
                                s.type, s.failure_policy.timeout_ms);
                        }
                    }
                    if (!enriched_meta.contains("description") && !s.description.empty()) {
                        enriched_meta["description"] = s.description;
                    }
                    break;
                }
            }
        }

        // Special handling for terminal events
        if (type == EventType::PLAN_FAILED || type == EventType::PLAN_ABORTED) {
            enriched_meta["success"] = false;
        }
        
        event.metadata = enriched_meta;
        cb = event_callback_;
    }
    
    if (cb) {
        cb(event);
    }
    
    log_to_trace(event);
}

void ExecutiveController::bind_active_sets_to_plan_unlocked(const std::string& plan_id) {
    active_sets_plan_id_ = plan_id;
    retrieval_sets_memory_authoritative_ = true;
}

void ExecutiveController::clear_owned_active_sets_unlocked() {
    active_sets_.clear();
    if (!current_plan_.plan_id.empty()) {
        active_sets_plan_id_ = current_plan_.plan_id;
    }
    retrieval_sets_memory_authoritative_ = true;
}

void ExecutiveController::sync_retrieval_sets_into_plan_unlocked() {
    if (!retrieval_sets_memory_authoritative_) {
        return;
    }
    if (active_sets_plan_id_.empty() || active_sets_plan_id_ != current_plan_.plan_id) {
        return;
    }
    current_plan_.retrieval_sets_present = true;
    current_plan_.retrieval_sets.clear();
    for (const auto& set : active_sets_) {
        RetrievalSetRecord record;
        record.step_id = set.step_id;
        record.chunk_hashes = set.chunk_hashes;
        current_plan_.retrieval_sets.push_back(std::move(record));
    }
}

bool ExecutiveController::plan_has_unfinished_steps_unlocked() const {
    for (const auto& step : current_plan_.steps) {
        if (step.status == StepStatus::PENDING || step.status == StepStatus::RUNNING) {
            return true;
        }
    }
    return false;
}

void ExecutiveController::log_retrieval_set_diagnostic(const char* event, const std::string& detail) const {
    StructuredLogger::instance().log(
        LogLevel::Warn,
        "controller",
        event,
        detail,
        {{"plan_id", current_plan_.plan_id}});
}

ExecutiveController::RetrievalCaptureResult ExecutiveController::capture_retrieval_set_unlocked(
    const std::string& step_id,
    const nlohmann::json& result,
    bool register_nodes) {
    RetrievalCaptureResult captured;
    captured.set.step_id = step_id;
    if (!result.is_object() || !result.contains("diagnostics")) {
        captured.unusable = true;
        return captured;
    }
    try {
        const auto& diag = result["diagnostics"];
        if (!diag.is_object() || !diag.contains("breakdowns") || !diag["breakdowns"].is_array()) {
            captured.unusable = true;
            return captured;
        }
        const auto& breakdowns = diag["breakdowns"];
        float bestScore = 0.0f;
        if (!breakdowns.empty()) {
            bestScore = breakdowns[0].value("final_score", 0.0f);
        }
        for (const auto& breakdown : breakdowns) {
            if (!breakdown.is_object()) {
                continue;
            }
            const float score = breakdown.value("final_score", 0.0f);
            if (score < 0.8f * bestScore || captured.set.chunk_hashes.size() >= 5) {
                continue;
            }
            const std::string content = breakdown.value("code_text", "");
            if (content.empty()) {
                continue;
            }
            const std::string hash = Memory::calculateContentHash(content);
            captured.set.chunk_hashes.push_back(hash);
            if (register_nodes && memory_) {
                Memory::Node node;
                node.id = hash;
                node.file_path = breakdown.value("file_name", "");
                node.symbol = breakdown.value("symbol", "");
                node.type = "code_chunk";
                memory_->addNode(node);
            }
        }
    } catch (...) {
        captured.unusable = true;
        captured.set.chunk_hashes.clear();
    }
    return captured;
}

void ExecutiveController::restore_legacy_retrieval_sets_unlocked() {
    struct Candidate {
        int64_t completed_at_ms = 0;
        size_t index = 0;
        ActiveStepSet set;
    };
    std::vector<Candidate> candidates;
    for (size_t index = 0; index < current_plan_.steps.size(); ++index) {
        const PlanStep& step = current_plan_.steps[index];
        if (step.type != StepType::RETRIEVAL || step.status != StepStatus::SUCCESS) {
            continue;
        }
        const RetrievalCaptureResult captured = capture_retrieval_set_unlocked(
            step.step_id, step.result, false);
        if (captured.unusable) {
            log_retrieval_set_diagnostic(
                "retrieval_sets_legacy_incomplete",
                "Successful retrieval step has no usable diagnostics. Its set was not reconstructed.");
            continue;
        }
        if (captured.set.chunk_hashes.empty()) {
            continue;
        }
        Candidate candidate;
        candidate.completed_at_ms = step.completed_at_ms;
        candidate.index = index;
        candidate.set = captured.set;
        candidates.push_back(std::move(candidate));
    }
    std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
        if (a.completed_at_ms != b.completed_at_ms) {
            return a.completed_at_ms < b.completed_at_ms;
        }
        return a.index < b.index;
    });
    for (size_t i = 1; i < candidates.size(); ++i) {
        if (candidates[i].completed_at_ms == candidates[i - 1].completed_at_ms) {
            log_retrieval_set_diagnostic(
                "retrieval_sets_legacy_order_uncertain",
                "Completed retrieval steps share completed_at_ms. Order follows step index.");
            break;
        }
    }
    for (const auto& candidate : candidates) {
        active_sets_.push_back(candidate.set);
    }
}

void ExecutiveController::adopt_resumed_retrieval_sets_unlocked() {
    reflection_count_ = current_plan_.reflection_count;
    if (!current_plan_.plan_id.empty() && current_plan_.plan_id == active_sets_plan_id_) {
        return;
    }

    active_sets_.clear();
    active_sets_plan_id_ = current_plan_.plan_id;

    if (current_plan_.reflection_pending ||
        planStatusIsTerminal(current_plan_.status) ||
        current_plan_.graph_reinforced) {
        retrieval_sets_memory_authoritative_ = false;
        return;
    }
    // A finished ACTIVE plan with a persisted set list and no consumed marker
    // is a rolled-back reinforcement. Restore it so the attempt is applied once.
    // A legacy finished plan has no list and no marker, so its diagnostics must
    // not be reconstructed: those edges may already have autocommitted.
    if (!plan_has_unfinished_steps_unlocked() && !current_plan_.retrieval_sets_present) {
        retrieval_sets_memory_authoritative_ = false;
        log_retrieval_set_diagnostic(
            "retrieval_sets_restore_deferred",
            "Finished legacy plan has no retrieval_sets field. Sets were not reconstructed.");
        return;
    }

    retrieval_sets_memory_authoritative_ = true;
    if (current_plan_.retrieval_sets_present) {
        for (const auto& record : current_plan_.retrieval_sets) {
            if (record.chunk_hashes.empty()) {
                continue;
            }
            ActiveStepSet set;
            set.step_id = record.step_id;
            set.chunk_hashes = record.chunk_hashes;
            active_sets_.push_back(std::move(set));
        }
        return;
    }
    restore_legacy_retrieval_sets_unlocked();
}

namespace {

MemoryRepository::ActivePlanRecord activePlanRecordFrom(const Plan& plan,
                                                        const std::string& session_id,
                                                        const std::string& controller_state) {
    MemoryRepository::ActivePlanRecord rec;
    rec.plan_id = plan.plan_id;
    rec.session_id = session_id;
    rec.goal = plan.goal;
    rec.steps_json = plan.to_json().dump();
    rec.current_index = static_cast<int>(plan.current_index);
    rec.controller_state = controller_state;
    rec.created_at_ms = plan.created_at_ms;
    rec.updated_at_ms = plan.updated_at_ms;
    return rec;
}

void logGraphReinforcement(const std::string& plan_id,
                           const char* outcome,
                           const char* reason,
                           int edge_count,
                           bool score_applied,
                           float success_score) {
    nlohmann::json metadata = {
        {"plan_id", plan_id},
        {"outcome", outcome},
        {"reason", reason},
        {"edge_count", edge_count}
    };
    if (score_applied) {
        metadata["success_score"] = success_score;
    }
    StructuredLogger::instance().log(
        LogLevel::Info,
        "controller",
        "GRAPH_REINFORCEMENT",
        "Graph reinforcement outcome",
        metadata);
}

} // namespace

bool ExecutiveController::reinforce_plan_graph() {
    if (!memory_ || current_plan_.plan_id.empty()) {
        const std::string plan_id = current_plan_.plan_id;
        active_sets_.clear();
        active_sets_plan_id_.clear();
        retrieval_sets_memory_authoritative_ = true;
        logGraphReinforcement(plan_id, "indeterminate", "unavailable", 0, false, 0.0f);
        return false;
    }
    if (current_plan_.graph_reinforced) {
        active_sets_.clear();
        return true;
    }

    std::vector<Memory::Edge> reinforced;
    bool score_applied = false;
    float applied_score = 0.0f;
    const bool refiner_missing = !graph_refiner_ && active_sets_.size() >= 2;
    if (graph_refiner_ && active_sets_.size() >= 2) {
        std::vector<Memory::Edge> trajectory_edges;
        for (size_t i = 0; i < active_sets_.size() - 1; ++i) {
            const auto& fromSet = active_sets_[i];
            const auto& toSet = active_sets_[i + 1];
            for (const auto& fromHash : fromSet.chunk_hashes) {
                for (const auto& toHash : toSet.chunk_hashes) {
                    if (fromHash == toHash) continue;
                    Memory::Edge edge;
                    edge.from_id = fromHash;
                    edge.to_id = toHash;
                    auto existing = memory_->getEdgesFrom(fromHash);
                    bool found = false;
                    for (const auto& candidate : existing) {
                        if (candidate.to_id == toHash) {
                            edge = candidate;
                            found = true;
                            break;
                        }
                    }
                    if (!found) {
                        edge.weight = 0.1f;
                        edge.success_count = 0;
                        edge.failure_count = 0;
                    }
                    edge.last_used_ms = nowMs();
                    trajectory_edges.push_back(edge);
                }
            }
        }
        if (!trajectory_edges.empty()) {
            applied_score = (current_plan_.status == PlanStatus::COMPLETED) ? 1.0f : 0.0f;
            score_applied = true;
            reinforced = graph_refiner_->computeReinforcedEdges(trajectory_edges, applied_score);
        }
    }

    if (reflection_handoff_) {
        capture_working_trajectory_unlocked(current_plan_);
    }
    sync_goal_metrics_checkpoint_unlocked();
    Plan durable = current_plan_;
    durable.graph_reinforced = true;
    durable.retrieval_sets.clear();
    durable.retrieval_sets_present = true;
    durable.history_aging_done = false;
    durable.updated_at_ms = nowMs();
    if (reflection_handoff_) {
        durable.status = PlanStatus::ACTIVE;
        durable.reflection_pending = true;
        durable.reflection_count = reflection_count_ + 1;
        if (durable.continuation_reason.empty()) {
            durable.continuation_reason =
                Thoth::AssessmentContinuation::kReasonMechanical;
        }
    } else {
        durable.reflection_pending = false;
        durable.reflection_count = reflection_count_;
        durable.continuation_reason.clear();
        durable.continuation_brief.clear();
    }

    const int edge_count = static_cast<int>(reinforced.size());
    if (!memory_->commitReinforcedPlan(
            reinforced, activePlanRecordFrom(durable, session_id_, state_to_name(state_)))) {
        logGraphReinforcement(current_plan_.plan_id, "indeterminate", "failed_commit",
                              edge_count, score_applied, applied_score);
        return false;
    }

    current_plan_ = durable;
    if (reflection_handoff_) {
        reflection_count_ = durable.reflection_count;
    }
    active_sets_.clear();
    retrieval_sets_memory_authoritative_ = true;
    const char* outcome = "no_edge";
    const char* reason = "no_eligible_edges";
    if (refiner_missing) {
        outcome = "indeterminate";
        reason = "missing_refiner";
    } else if (score_applied) {
        outcome = (applied_score >= 0.8f) ? "reward" : "penalty";
        reason = outcome;
    }
    logGraphReinforcement(current_plan_.plan_id, outcome, reason, edge_count, score_applied, applied_score);
    return true;
}

bool ExecutiveController::commit_history_aging_unlocked() {
    if (!memory_ || current_plan_.plan_id.empty()) return false;
    if (current_plan_.history_aging_done) return true;

    sync_goal_metrics_checkpoint_unlocked();
    Plan durable = current_plan_;
    if (durable.reflection_pending) {
        capture_working_trajectory_unlocked(durable);
    }
    durable.history_aging_done = true;
    durable.graph_reinforced = true;
    durable.retrieval_sets.clear();
    durable.retrieval_sets_present = true;
    durable.updated_at_ms = nowMs();
    const std::string* metrics_payload = nullptr;
    std::string metrics_json;
    if (planStatusIsTerminal(current_plan_.status) && !current_plan_.reflection_pending) {
        std::string outcome = "failed";
        if (current_plan_.status == PlanStatus::COMPLETED) outcome = "completed";
        else if (current_plan_.status == PlanStatus::ABORTED) outcome = "aborted";
        metrics_json = goal_cognitive_metrics_payload_unlocked(outcome, final_trajectory_score_).dump();
        metrics_payload = &metrics_json;
    }
    if (!memory_->commitHistoryStoreAging(
            activePlanRecordFrom(durable, session_id_, state_to_name(state_)),
            metrics_payload)) {
        return false;
    }
    current_plan_.history_aging_done = true;
    current_plan_.updated_at_ms = durable.updated_at_ms;
    if (durable.working_trajectory_present) {
        current_plan_.working_trajectory_present = true;
        current_plan_.working_trajectory = durable.working_trajectory;
        current_plan_.working_revisions_count = durable.working_revisions_count;
    }
    return true;
}

void ExecutiveController::attach_mid_episode_progress_brief_unlocked(
    StepExecutionContext& ctx) const {
    if (!current_trajectory_.capture_present || !current_trajectory_.capture.is_object()) {
        return;
    }
    const std::string full =
        Thoth::MidEpisodeAssessment::latestAcceptedBriefText(current_trajectory_.capture);
    if (full.empty()) return;
    std::size_t delivery_cap = Thoth::MidEpisodeAssessment::kDefaultDeliveryBriefChars;
    if (config_ && config_->mid_episode_assessment_delivery_chars > 0) {
        delivery_cap = static_cast<std::size_t>(config_->mid_episode_assessment_delivery_chars);
    }
    ctx.in_episode_progress_brief =
        Thoth::MidEpisodeAssessment::truncateForDelivery(full, delivery_cap);
}

void ExecutiveController::maybe_run_mid_episode_reasoning_checkpoint(
    std::unique_lock<std::mutex>& lock,
    const PlanStep& completed_llm_step) {
    if (!lock.owns_lock()) return;
    if (!config_ || !config_->enable_mid_episode_reasoning_checkpoint) return;
    if (!llm_interface_) return;
    if (!fixed_evidence_roots_.empty()) return;
    if (stop_requested_.load()) return;
    if (state_ == ControllerState::ABORTED || state_ == ControllerState::FAILED
        || state_ == ControllerState::COMPLETED) {
        return;
    }
    if (!goal_wall_clock_budget_block_reason_unlocked().empty()) return;

    bool has_pending_llm_consumer = false;
    for (const auto& s : current_plan_.steps) {
        if (s.step_id == completed_llm_step.step_id) continue;
        if (s.type == StepType::LLM && s.status == StepStatus::PENDING) {
            has_pending_llm_consumer = true;
            break;
        }
    }
    if (!has_pending_llm_consumer) return;

    if (!current_trajectory_.capture_present || !current_trajectory_.capture.is_object()) {
        current_trajectory_.capture = nlohmann::json::object();
        current_trajectory_.capture_present = true;
    }
    if (Thoth::MidEpisodeAssessment::hasAcceptedForStep(current_trajectory_.capture,
                                                        completed_llm_step.step_id)) {
        return;
    }

    const int max_attempts = config_->max_mid_episode_assessment_attempts;
    int attempt_index = 0;
    if (!Thoth::MidEpisodeAssessment::beginAttempt(
            current_trajectory_.capture, max_attempts, &attempt_index)) {
        return;
    }
    // Persist attempt reservation immediately so failures/recovery count toward the bound.
    (void)persist_current_plan_unlocked();

    auto [clean_goal, _] = splitPlanReuseInjection(current_plan_.goal);
    const std::string traj_id = current_trajectory_.trajectory_id.empty()
        ? ("traj-" + current_plan_.plan_id)
        : current_trajectory_.trajectory_id;
    Thoth::MidEpisodeAssessment::TipIdentity tip;
    tip.plan_id = current_plan_.plan_id;
    tip.trajectory_id = traj_id;
    tip.after_step_id = completed_llm_step.step_id;
    tip.tip_step_count = static_cast<int>(current_trajectory_.steps.size());
    tip.controller_state = static_cast<int>(state_);

    nlohmann::json traj_json = current_trajectory_.to_json();
    const std::string body =
        Thoth::MidEpisodeAssessment::buildCompactTrajectoryBody(traj_json);
    const std::string prompt =
        Thoth::MidEpisodeAssessment::buildCheckpointPrompt(clean_goal, body);
    const std::string evidence_key = Thoth::MidEpisodeAssessment::makeEvidenceKey(
        traj_id, completed_llm_step.step_id, attempt_index);

    const std::string call_plan = current_plan_.plan_id;
    const std::string call_session = session_id_;
    const std::string call_task = mtcp_task_id_;
    LLMInterface* llm = llm_interface_;

    lock.unlock();
    Thoth::GenerationOutcome generated;
    try {
        Thoth::GenerationCallContext call;
        call.plan_id = call_plan;
        call.session_id = call_session;
        call.task_id = call_task;
        call.call_type = "mid_episode_assess";
        Thoth::GenerationCallScope scope(call);
        generated = llm->generateCall(prompt, -1, {}, call);
    } catch (...) {
        generated.ok = false;
        generated.error = "mid_episode_assess_exception";
    }
    lock.lock();

    const bool discarded =
        stop_requested_.load()
        || state_ == ControllerState::ABORTED || state_ == ControllerState::FAILED
        || state_ == ControllerState::COMPLETED;
    Thoth::MidEpisodeAssessment::TipIdentity actual;
    actual.plan_id = current_plan_.plan_id;
    actual.trajectory_id = current_trajectory_.trajectory_id.empty()
        ? ("traj-" + current_plan_.plan_id)
        : current_trajectory_.trajectory_id;
    actual.after_step_id = completed_llm_step.step_id;
    actual.tip_step_count = static_cast<int>(current_trajectory_.steps.size());
    actual.controller_state = static_cast<int>(state_);
    std::string stale_reason;
    const bool stale =
        !discarded
        && !Thoth::MidEpisodeAssessment::tipIdentityMatches(tip, actual, &stale_reason);
    const PlanStep* tip_step = discarded || stale ? nullptr
                                                 : findStepById_unlocked(completed_llm_step.step_id);
    const bool tip_unusable = !discarded && !stale
                              && (!tip_step || tip_step->status != StepStatus::SUCCESS);
    const bool already_recorded =
        !discarded && !stale && !tip_unusable
        && Thoth::MidEpisodeAssessment::recordsContainEvidenceKey(current_trajectory_.capture,
                                                                   evidence_key);
    if (discarded || stale || tip_unusable || already_recorded) {
        Thoth::GenerationRecordFields fields;
        Thoth::MidEpisodeAssessment::fillCheckpointGenerationFields(
            fields, generated, evidence_key, false, nullptr);
        appendReturnedGenerationCall(generated, fields);
        return;
    }

    if (!generated.ok) {
        Thoth::GenerationRecordFields fields;
        Thoth::MidEpisodeAssessment::fillCheckpointGenerationFields(
            fields, generated, evidence_key, false, nullptr);
        appendReturnedGenerationCall(generated, fields);
        (void)persist_current_plan_unlocked();
        return;
    }
    const auto parsed = Thoth::MidEpisodeAssessment::parseModelResponse(generated.text);
    {
        Thoth::GenerationRecordFields fields;
        Thoth::MidEpisodeAssessment::fillCheckpointGenerationFields(
            fields, generated, evidence_key, true, &parsed);
        appendReturnedGenerationCall(generated, fields);
    }
    if (!parsed.ok) {
        (void)persist_current_plan_unlocked();
        return;
    }

    if (!current_trajectory_.capture_present || !current_trajectory_.capture.is_object()) {
        current_trajectory_.capture = nlohmann::json::object();
        current_trajectory_.capture_present = true;
    }
    auto record = Thoth::MidEpisodeAssessment::makeAcceptedRecord(
        evidence_key,
        nowMs(),
        completed_llm_step.step_id,
        tip.plan_id,
        tip.trajectory_id,
        tip.tip_step_count,
        clean_goal,
        parsed);
    Thoth::MidEpisodeAssessment::appendAcceptedRecord(current_trajectory_.capture,
                                                      std::move(record));
    current_trajectory_.capture_present = true;
    (void)persist_current_plan_unlocked();
}

bool ExecutiveController::information_gap_recovery_enabled_unlocked() const {
    return config_ && config_->enable_in_plan_information_gap_recovery;
}

bool ExecutiveController::information_gap_quiescent_unlocked() const {
    if (!active_step_futures_.empty() || !prefetch_futures_.empty()) {
        return false;
    }
    for (const auto& step : current_plan_.steps) {
        if (step.status == StepStatus::RUNNING) {
            return false;
        }
    }
    return true;
}

bool ExecutiveController::information_gap_consideration_pending_unlocked() const {
    if (!information_gap_recovery_enabled_unlocked())
        return false;
    if (information_gap_persist_blocked_)
        return false;
    if (current_plan_.information_gap_recovery_count >=
        Thoth::InformationGapRecovery::kMaxRecoveriesPerPlan) {
        return false;
    }
    if (!current_plan_.information_gap_recovery_retrieval_step_id.empty() &&
        findStepById_unlocked(current_plan_.information_gap_recovery_retrieval_step_id)) {
        return false;
    }
    if (current_trajectory_.capture_present &&
        Thoth::InformationGapRecovery::recoveryAddedNewContentRecordedFalse(
            current_trajectory_.capture)) {
        return false;
    }
    const nlohmann::json* capture =
        (current_trajectory_.capture_present && current_trajectory_.capture.is_object())
            ? &current_trajectory_.capture
            : nullptr;
    for (const auto& step : current_plan_.steps) {
        if (step.type != StepType::LLM || step.status != StepStatus::SUCCESS) {
            continue;
        }
        if (!capture || !Thoth::InformationGapRecovery::isConsidered(*capture, step.step_id)) {
            return true;
        }
    }
    if (capture) {
        const nlohmann::json* rec = Thoth::InformationGapRecovery::latestAccepted(*capture);
        if (rec) {
            const auto parsed = Thoth::InformationGapRecovery::parsedFromRecord(*rec);
            const auto auth = Thoth::InformationGapRecovery::authorize(parsed);
            if (auth.authorized)
                return true;
        }
    }
    return false;
}

bool ExecutiveController::apply_information_gap_recovery_unlocked(
    const std::string& assess_step_id, const std::string& requirement_query,
    nlohmann::json* revised_meta) {
    const Plan plan_before = current_plan_;
    const Trajectory traj_before = current_trajectory_;
    const auto mutation = Thoth::InformationGapRecovery::applyAppendOnlyRecovery(
        current_plan_, assess_step_id, requirement_query);
    if (!mutation.applied) {
        current_plan_ = plan_before;
        return false;
    }
    current_plan_.updated_at_ms = nowMs();
    if (!persist_current_plan_unlocked()) {
        current_plan_ = plan_before;
        current_trajectory_ = traj_before;
        information_gap_persist_blocked_ = true;
        return false;
    }
    if (revised_meta) {
        *revised_meta = {
            {"revision_kind", "in_plan_information_gap_recovery"},
            {"plan_id", current_plan_.plan_id},
            {"assess_step_id", assess_step_id},
            {"recovery_retrieval_step_id", mutation.retrieval_step_id},
            {"recovery_llm_step_id", mutation.recovery_llm_step_id},
            {"recovery_query", current_plan_.information_gap_recovery_query},
            {"appended_recovery_llm", mutation.appended_recovery_llm},
            {"rewired_llm_step_ids", mutation.rewired_llm_step_ids},
            {"information_gap_recovery_count", current_plan_.information_gap_recovery_count},
        };
    }
    return true;
}

bool ExecutiveController::maybe_run_information_gap_recovery(std::unique_lock<std::mutex>& lock,
                                                             nlohmann::json* revised_meta) {
    if (!lock.owns_lock())
        return false;
    if (!information_gap_recovery_enabled_unlocked())
        return false;
    if (!llm_interface_)
        return false;
    if (stop_requested_.load())
        return false;
    if (information_gap_persist_blocked_)
        return false;
    if (state_ == ControllerState::ABORTED || state_ == ControllerState::FAILED ||
        state_ == ControllerState::COMPLETED) {
        return false;
    }
    if (!goal_wall_clock_budget_block_reason_unlocked().empty())
        return false;
    if (!information_gap_quiescent_unlocked())
        return false;
    if (current_plan_.information_gap_recovery_count >=
        Thoth::InformationGapRecovery::kMaxRecoveriesPerPlan) {
        return false;
    }
    if (current_trajectory_.capture_present &&
        Thoth::InformationGapRecovery::recoveryAddedNewContentRecordedFalse(
            current_trajectory_.capture)) {
        return false;
    }

    if (!current_trajectory_.capture_present || !current_trajectory_.capture.is_object()) {
        current_trajectory_.capture = nlohmann::json::object();
        current_trajectory_.capture_present = true;
    }

    const PlanStep* assess_step = nullptr;
    for (const auto& step : current_plan_.steps) {
        if (step.type != StepType::LLM || step.status != StepStatus::SUCCESS) {
            continue;
        }
        if (!Thoth::InformationGapRecovery::isConsidered(current_trajectory_.capture,
                                                         step.step_id)) {
            assess_step = &step;
            break;
        }
    }

    auto tryAuthorizeAndApply = [&](const Thoth::MidEpisodeAssessment::ParsedCheckpoint& parsed,
                                    const std::string& step_id) -> bool {
        const auto auth = Thoth::InformationGapRecovery::authorize(parsed);
        Thoth::InformationGapRecovery::markConsidered(current_trajectory_.capture, step_id);
        current_trajectory_.capture_present = true;
        if (!auth.authorized) {
            (void)persist_current_plan_unlocked();
            return false;
        }
        if (Thoth::InformationGapRecovery::queryRepeatsExistingRetrieval(current_plan_,
                                                                         auth.requirement_query)) {
            (void)persist_current_plan_unlocked();
            return false;
        }
        return apply_information_gap_recovery_unlocked(step_id, auth.requirement_query,
                                                       revised_meta);
    };

    if (!assess_step) {
        const nlohmann::json* rec =
            Thoth::InformationGapRecovery::latestAccepted(current_trajectory_.capture);
        if (!rec) {
            rec = Thoth::MidEpisodeAssessment::latestAccepted(current_trajectory_.capture);
        }
        if (!rec)
            return false;
        const std::string step_id = rec->value("after_step_id", "");
        return tryAuthorizeAndApply(Thoth::InformationGapRecovery::parsedFromRecord(*rec), step_id);
    }

    const std::string assess_step_id = assess_step->step_id;

    const nlohmann::json* reused = nullptr;
    if (config_ && config_->enable_mid_episode_reasoning_checkpoint) {
        const auto* env =
            Thoth::MidEpisodeAssessment::envelopeIfPresent(current_trajectory_.capture);
        if (env && env->contains("records") && (*env)["records"].is_array()) {
            const auto& records = (*env)["records"];
            for (auto it = records.rbegin(); it != records.rend(); ++it) {
                if (it->is_object() && it->value("status", "") == "accepted" &&
                    it->value("after_step_id", "") == assess_step_id) {
                    reused = &(*it);
                    break;
                }
            }
        }
    }
    if (!reused) {
        reused = Thoth::InformationGapRecovery::acceptedRecordForStep(current_trajectory_.capture,
                                                                      assess_step_id);
    }
    if (reused) {
        return tryAuthorizeAndApply(Thoth::InformationGapRecovery::parsedFromRecord(*reused),
                                    assess_step_id);
    }

    const int max_attempts = config_ ? config_->max_mid_episode_assessment_attempts : 2;
    int attempt_index = 0;
    const int prior_attempts =
        Thoth::InformationGapRecovery::attemptCount(current_trajectory_.capture);
    if (!Thoth::InformationGapRecovery::beginAttempt(current_trajectory_.capture, max_attempts,
                                                     &attempt_index)) {
        Thoth::InformationGapRecovery::markConsidered(current_trajectory_.capture, assess_step_id);
        (void)persist_current_plan_unlocked();
        return false;
    }
    if (!persist_current_plan_unlocked()) {
        Thoth::InformationGapRecovery::envelope(current_trajectory_.capture)["attempts"] =
            prior_attempts;
        information_gap_persist_blocked_ = true;
        return false;
    }

    auto [clean_goal, _] = splitPlanReuseInjection(current_plan_.goal);
    const std::string traj_id = current_trajectory_.trajectory_id.empty()
                                    ? ("traj-" + current_plan_.plan_id)
                                    : current_trajectory_.trajectory_id;
    Thoth::MidEpisodeAssessment::TipIdentity tip;
    tip.plan_id = current_plan_.plan_id;
    tip.trajectory_id = traj_id;
    tip.after_step_id = assess_step_id;
    tip.tip_step_count = static_cast<int>(current_trajectory_.steps.size());
    tip.controller_state = static_cast<int>(state_);

    nlohmann::json traj_json = current_trajectory_.to_json();
    const std::string body = Thoth::MidEpisodeAssessment::buildCompactTrajectoryBody(traj_json);
    const std::string prompt =
        Thoth::MidEpisodeAssessment::buildInformationGapAssessPrompt(clean_goal, body);
    const std::string evidence_key = std::string("information_gap_assess:") + traj_id + ":" +
                                     assess_step_id + ":" + std::to_string(attempt_index);

    const std::string call_plan = current_plan_.plan_id;
    const std::string call_session = session_id_;
    const std::string call_task = mtcp_task_id_;
    LLMInterface* llm = llm_interface_;

    lock.unlock();
    Thoth::GenerationOutcome generated;
    try {
        Thoth::GenerationCallContext call;
        call.plan_id = call_plan;
        call.session_id = call_session;
        call.task_id = call_task;
        call.call_type = "information_gap_assess";
        Thoth::GenerationCallScope scope(call);
        generated = llm->generateCall(prompt, -1, {}, call);
    } catch (...) {
        generated.ok = false;
        generated.error = "information_gap_assess_exception";
    }
    lock.lock();

    const bool discarded =
        stop_requested_.load()
        || state_ == ControllerState::ABORTED || state_ == ControllerState::FAILED
        || state_ == ControllerState::COMPLETED;
    Thoth::MidEpisodeAssessment::TipIdentity actual;
    actual.plan_id = current_plan_.plan_id;
    actual.trajectory_id = current_trajectory_.trajectory_id.empty()
                               ? ("traj-" + current_plan_.plan_id)
                               : current_trajectory_.trajectory_id;
    actual.after_step_id = assess_step_id;
    actual.tip_step_count = static_cast<int>(current_trajectory_.steps.size());
    actual.controller_state = static_cast<int>(state_);
    std::string stale_reason;
    const bool stale =
        !discarded
        && !Thoth::MidEpisodeAssessment::tipIdentityMatches(tip, actual, &stale_reason);
    const PlanStep* tip_step =
        discarded || stale ? nullptr : findStepById_unlocked(assess_step_id);
    const bool tip_unusable =
        !discarded && !stale && (!tip_step || tip_step->status != StepStatus::SUCCESS);
    const bool not_quiescent =
        !discarded && !stale && !tip_unusable && !information_gap_quiescent_unlocked();
    if (discarded || stale || tip_unusable || not_quiescent) {
        Thoth::GenerationRecordFields fields;
        Thoth::MidEpisodeAssessment::fillCheckpointGenerationFields(
            fields, generated, evidence_key, false, nullptr);
        appendReturnedGenerationCall(generated, fields);
        return false;
    }

    if (!generated.ok) {
        Thoth::GenerationRecordFields fields;
        Thoth::MidEpisodeAssessment::fillCheckpointGenerationFields(
            fields, generated, evidence_key, false, nullptr);
        appendReturnedGenerationCall(generated, fields);
        Thoth::InformationGapRecovery::markConsidered(current_trajectory_.capture, assess_step_id);
        (void)persist_current_plan_unlocked();
        return false;
    }
    const auto parsed = Thoth::MidEpisodeAssessment::parseModelResponse(generated.text);
    {
        Thoth::GenerationRecordFields fields;
        Thoth::MidEpisodeAssessment::fillCheckpointGenerationFields(
            fields, generated, evidence_key, true, &parsed);
        appendReturnedGenerationCall(generated, fields);
    }
    if (!parsed.ok) {
        Thoth::InformationGapRecovery::markConsidered(current_trajectory_.capture, assess_step_id);
        (void)persist_current_plan_unlocked();
        return false;
    }

    auto record = Thoth::MidEpisodeAssessment::makeAcceptedRecord(
        evidence_key, nowMs(), assess_step_id, tip.plan_id, tip.trajectory_id, tip.tip_step_count,
        clean_goal, parsed);
    record["provenance"] = {
        {"kind", Thoth::InformationGapRecovery::kProvenanceKind},
        {"refs", nlohmann::json::array()},
    };
    Thoth::InformationGapRecovery::appendAcceptedRecord(current_trajectory_.capture,
                                                        std::move(record));
    current_trajectory_.capture_present = true;
    (void)persist_current_plan_unlocked();
    return tryAuthorizeAndApply(parsed, assess_step_id);
}

bool ExecutiveController::assessment_continuation_enabled_unlocked() const {
    return config_ && config_->enable_assessment_guided_continuation;
}

bool ExecutiveController::defer_history_aging_for_assessment_unlocked() const {
    if (!assessment_continuation_enabled_unlocked()) return false;
    if (reflection_handoff_) return false;
    if (current_plan_.status != PlanStatus::COMPLETED) return false;
    if (max_reflections_ <= 0 || reflection_count_ >= max_reflections_) return false;
    if (!fixed_evidence_roots_.empty()) return false;
    return true;
}

Thoth::AssessmentContinuation::CapabilityContext
ExecutiveController::assessment_capability_context_unlocked() const {
    Thoth::AssessmentContinuation::CapabilityContext caps;
    if (config_) {
        caps.enable_tools = config_->enable_tools;
        caps.allow_shell_exec = config_->allow_shell_exec;
        caps.allow_network = config_->allow_network;
        caps.allow_web = config_->allow_web;
        caps.allow_file_io = config_->allow_file_io;
    }
    caps.fixed_plan_restricted = !fixed_evidence_roots_.empty();
    if (tool_registry_) {
        // Exclude Stage-1 evaluate from capability advertising (registered but not selectable).
        for (const ITool* tool : tool_registry_->getPromptAdvertisedTools()) {
            if (tool) caps.registered_tool_names.push_back(tool->name());
        }
    }
    return caps;
}

Thoth::AssessmentContinuation::Classification
ExecutiveController::classify_assessment_continuation_unlocked() const {
    Thoth::AssessmentContinuation::Classification blocked;
    blocked.skip_reason = "evaluation_missing";
    if (!current_trajectory_.capture_present
        || !current_trajectory_.capture.contains("evaluation")) {
        return blocked;
    }
    std::vector<std::string> prior_actions;
    // Walk predecessor chain via experience_capture when present.
    if (current_trajectory_.capture.contains("goal_progress")
        && current_trajectory_.capture["goal_progress"].is_object()) {
        // not used — progress lives under evaluation
    }
    const auto& ev = current_trajectory_.capture["evaluation"];
    if (ev.contains("goal_progress") && ev["goal_progress"].is_object()) {
        const std::string prior = ev["goal_progress"].value("next_action_or_blocker", "");
        if (!prior.empty()) prior_actions.push_back(prior);
    }
    // Load predecessor traj next-actions when linked.
    if (memory_ && current_plan_.experience_capture_present
        && current_plan_.experience_capture.contains("predecessor_trajectory_id")) {
        const std::string pred =
            current_plan_.experience_capture.value("predecessor_trajectory_id", "");
        if (!pred.empty()) {
            if (const auto row = memory_->loadTrajectory(pred)) {
                try {
                    const auto tj = nlohmann::json::parse(row->trajectory_json);
                    if (tj.contains("capture") && tj["capture"].contains("evaluation")
                        && tj["capture"]["evaluation"].contains("goal_progress")) {
                        const std::string pa =
                            tj["capture"]["evaluation"]["goal_progress"]
                                .value("next_action_or_blocker", "");
                        if (!pa.empty()) prior_actions.push_back(pa);
                    }
                } catch (...) {
                }
            }
        }
    }
    return Thoth::AssessmentContinuation::classify(
        ev,
        assessment_capability_context_unlocked(),
        reflection_count_,
        max_reflections_,
        prior_actions);
}

std::string ExecutiveController::build_continuation_brief_unlocked(
    const Thoth::AssessmentContinuation::Classification& classification) const {
    const std::string traj_id = current_trajectory_.trajectory_id.empty()
        ? ("traj-" + current_plan_.plan_id)
        : current_trajectory_.trajectory_id;
    return Thoth::AssessmentContinuation::formatContinuationBrief(
        classification,
        current_plan_.plan_id,
        traj_id,
        current_plan_.continuation_reason.empty()
            ? Thoth::AssessmentContinuation::kReasonAssessment
            : current_plan_.continuation_reason,
        reflection_count_,
        max_reflections_);
}

bool ExecutiveController::try_begin_assessment_continuation_unlocked(
    float score, nlohmann::json* replan_meta) {
    if (!assessment_continuation_enabled_unlocked()) return false;
    if (current_plan_.reflection_pending) return false;
    if (state_ == ControllerState::ABORTED
        || current_plan_.status == PlanStatus::ABORTED) {
        return false;
    }
    if (!fixed_evidence_roots_.empty()) return false;
    if (max_reflections_ <= 0 || reflection_count_ >= max_reflections_) return false;

    const auto classification = classify_assessment_continuation_unlocked();
    if (classification.clas != Thoth::AssessmentContinuation::ObjectiveClass::Actionable) {
        reflection_skip_reason_ = classification.skip_reason;
        return false;
    }

    // Format the authorizing brief BEFORE incrementing the budget counter so the
    // final authorized cycle retains Stage 2 fields. Persist with the latch;
    // continue must never reclassify to rebuild this text.
    const std::string traj_id = current_trajectory_.trajectory_id.empty()
        ? ("traj-" + current_plan_.plan_id)
        : current_trajectory_.trajectory_id;
    const int cycle = reflection_count_ + 1;
    const std::string authorizing_brief =
        Thoth::AssessmentContinuation::formatContinuationBrief(
            classification,
            current_plan_.plan_id,
            traj_id,
            Thoth::AssessmentContinuation::kReasonAssessment,
            cycle,
            max_reflections_);
    if (!Thoth::AssessmentContinuation::authorizingAssessmentBriefComplete(
            authorizing_brief)) {
        reflection_skip_reason_ = "continuation_brief_incomplete";
        return false;
    }

    current_plan_.status = PlanStatus::ACTIVE;
    current_plan_.reflection_pending = true;
    current_plan_.continuation_reason =
        Thoth::AssessmentContinuation::kReasonAssessment;
    current_plan_.continuation_brief = authorizing_brief;
    current_plan_.reflection_count = cycle;
    reflection_count_ = current_plan_.reflection_count;
    current_plan_.recorded_trajectory_score = score;
    current_plan_.recorded_trajectory_score_present = true;
    current_plan_.updated_at_ms = nowMs();
    capture_working_trajectory_unlocked(current_plan_);
    if (!persist_current_plan_unlocked()) {
        // Fail closed: do not leave a half-latched continuation.
        current_plan_.reflection_pending = false;
        current_plan_.continuation_reason.clear();
        current_plan_.continuation_brief.clear();
        current_plan_.status = PlanStatus::COMPLETED;
        reflection_count_ = std::max(0, reflection_count_ - 1);
        current_plan_.reflection_count = reflection_count_;
        reflection_skip_reason_ = "continuation_latch_persist_failed";
        return false;
    }
    if (replan_meta) {
        *replan_meta = log_reflection_replan(score, reflection_count_);
        (*replan_meta)["continuation_reason"] =
            Thoth::AssessmentContinuation::kReasonAssessment;
        (*replan_meta)["next_action_or_blocker"] = classification.next_action;
        (*replan_meta)["goal_satisfaction_polarity"] = classification.gs_polarity;
    }
    return true;
}

void ExecutiveController::fail_continuation_cleanly_unlocked(const std::string& reason,
                                                              float score) {
    current_plan_.reflection_pending = false;
    current_plan_.continuation_reason.clear();
    current_plan_.continuation_brief.clear();
    current_plan_.status = PlanStatus::FAILED;
    current_plan_.updated_at_ms = nowMs();
    reflection_skip_reason_ = reason;
    if (!current_plan_.history_aging_done) {
        (void)commit_history_aging_unlocked();
    }
    transition_to_unlocked(ControllerState::FAILED);
    emit_goal_cognitive_metrics_unlocked("failed", score);
    const bool marker_durable = publish_terminal_episode_once_unlocked(false, score);
    if (marker_durable && memory_) {
        memory_->deleteActivePlan(current_plan_.plan_id);
    }
    running_ = false;
}

void ExecutiveController::continue_pending_reflection(ForegroundAdmission* admission) {
    GoalActivityScope activity(*this);
    std::string planner_goal;
    std::string continuation_brief;
    std::string predecessor_lineage;
    std::string plannerSessionId;
    std::string reflectionTask;
    std::string continuation_reason;
    float score = 0.0f;
    nlohmann::json budget_abort_meta = nlohmann::json::object();
    bool budget_aborted = false;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!current_plan_.reflection_pending || !current_plan_.graph_reinforced) {
            return;
        }
        if (abort_if_goal_wall_clock_budget_blocked_unlocked()) {
            budget_aborted = true;
            if (!abort_reason_.empty()) {
                budget_abort_meta["reason"] = abort_reason_;
            }
        } else {
            // Aging for continuation predecessors must not emit root-completed metrics
            // (commit_history_aging skips terminal metrics while reflection_pending).
            if (!current_plan_.history_aging_done && !commit_history_aging_unlocked()) {
                return;
            }
            if (strategy_engine_) {
                strategy_engine_->processTrajectories();
            }
            if (current_plan_.recorded_trajectory_score_present) {
                score = current_plan_.recorded_trajectory_score;
            } else {
                bool all_successful = !current_plan_.steps.empty();
                for (const auto& step : current_plan_.steps) {
                    if (step.status != StepStatus::SUCCESS) {
                        all_successful = false;
                        break;
                    }
                }
                score = calculate_trajectory_score(all_successful);
            }
            continuation_reason = current_plan_.continuation_reason;
            if (continuation_reason.empty()) {
                continuation_reason = Thoth::AssessmentContinuation::kReasonMechanical;
                current_plan_.continuation_reason = continuation_reason;
            }
            const std::string root_goal = Thoth::AssessmentContinuation::rootGoalFromPlanGoal(
                Thoth::cleanGoalForStorage(current_plan_.goal));
            if (continuation_reason == Thoth::AssessmentContinuation::kReasonAssessment) {
                // Slice C: preserve original goal; deliver the durable authorizing brief
                // persisted at latch. Do not reclassify — final-cycle budget would
                // strip Stage 2 fields (RCV-01/B defect).
                planner_goal = root_goal;
                continuation_brief = current_plan_.continuation_brief;
                if (!Thoth::AssessmentContinuation::authorizingAssessmentBriefComplete(
                        continuation_brief)) {
                    fail_continuation_cleanly_unlocked("continuation_brief_incomplete", score);
                    continuation_brief.clear();
                }
            } else {
                // Mechanical reflection: keep historical goal-suffix contract used by
                // recovery tests and existing planners. Optional Slice C brief may
                // also attach when the feature flag is on.
                planner_goal = root_goal +
                    " (Reflection: previous attempt had low success score " +
                    std::to_string(score) + ")";
                if (assessment_continuation_enabled_unlocked()) {
                    continuation_brief = build_continuation_brief_unlocked(
                        classify_assessment_continuation_unlocked());
                }
            }
            // Bounded lineage from durable predecessor traj (+ earlier hops via links).
            {
                const std::string pred_traj =
                    current_trajectory_.trajectory_id.empty()
                        ? ("traj-" + current_plan_.plan_id)
                        : current_trajectory_.trajectory_id;
                if (memory_ && !pred_traj.empty()) {
                    auto digest = Thoth::PredecessorLineage::buildDigest(
                        pred_traj,
                        Thoth::PredecessorLineage::loaderFromMemory(memory_.get()),
                        Thoth::PredecessorLineage::kMaxLineageChars);
                    predecessor_lineage = std::move(digest.text);
                }
            }
            plannerSessionId = session_id_;
            reflectionTask = mtcp_task_id_;
        }
    }

    if (budget_aborted) {
        emit_event(EventType::PLAN_ABORTED, "", budget_abort_meta);
        return;
    }

    if (continuation_reason == Thoth::AssessmentContinuation::kReasonAssessment
        && !Thoth::AssessmentContinuation::authorizingAssessmentBriefComplete(
               continuation_brief)) {
        emit_event(EventType::PLAN_FAILED);
        return;
    }

    bool failed_clean = false;
    bool handoff_persist_failed = false;
    bool post_plan_budget_aborted = false;
    nlohmann::json post_plan_budget_meta = nlohmann::json::object();
    if (!planner_) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            fail_continuation_cleanly_unlocked("planner_missing", score);
        }
        emit_event(EventType::PLAN_FAILED);
        return;
    }
    const auto planStart = nowMs();
    Plan new_plan;
    {
        PlannerLogSessionGuard sessionGuard(plannerSessionId);
        Thoth::GenerationCallContext scopeContext;
        scopeContext.task_id = reflectionTask;
        scopeContext.session_id = plannerSessionId;
        scopeContext.call_type = "plan";
        scopeContext.reflection = true;
        Thoth::GenerationCallScope scope(scopeContext);
        new_plan = planner_->create_plan(
            planner_goal, continuation_brief, predecessor_lineage);
    }

    {
        std::lock_guard<std::mutex> lock(mutex_);
        planning_time_ms_ += nowMs() - planStart;
        sync_planning_tokens_unlocked();
        if (!current_plan_.reflection_pending) {
            // Latch cleared elsewhere — do not create a duplicate successor.
            return;
        }
        if (abort_if_goal_wall_clock_budget_blocked_unlocked()) {
            post_plan_budget_aborted = true;
            if (!abort_reason_.empty()) {
                post_plan_budget_meta["reason"] = abort_reason_;
            }
        } else if (new_plan.status == PlanStatus::FAILED || new_plan.steps.empty()) {
            fail_continuation_cleanly_unlocked("successor_planning_failed", score);
            failed_clean = true;
        } else {
            // Keep predecessor latch intact until successor + retirement commit
            // atomically. Failure must not abandon an authorized continuation,
            // leave a durable duplicate successor, or burn reflection budget again.
            sync_goal_metrics_checkpoint_unlocked();
            Plan successor = new_plan;
            successor.goal = planner_goal;
            successor.continuation_reason.clear();
            successor.continuation_brief.clear();
            successor.reflection_pending = false;
            successor.reflection_count = reflection_count_;
            successor.information_gap_recovery_count = 0;
            successor.information_gap_recovery_query.clear();
            successor.information_gap_assess_step_id.clear();
            successor.information_gap_recovery_retrieval_step_id.clear();
            successor.information_gap_recovery_llm_step_id.clear();
            successor.created_at_ms = nowMs();
            successor.updated_at_ms = successor.created_at_ms;
            // Preserve the original goal start across atomic continuation handoff.
            successor.goal_metrics = current_plan_.goal_metrics;

            const Plan previous = current_plan_;
            const std::string predecessorTrajectoryId =
                current_trajectory_.trajectory_id.empty()
                    ? ("traj-" + previous.plan_id)
                    : current_trajectory_.trajectory_id;

            Trajectory successor_traj;
            successor_traj.trajectory_id = "traj-" + successor.plan_id;
            successor_traj.goal = planner_goal;
            successor_traj.created_at = successor.created_at_ms;
            successor_traj.embedding = goal_embedding_;
            Thoth::ExperienceCapture::attachSuccessorPredecessorLinks(
                successor,
                successor_traj,
                previous.plan_id,
                predecessorTrajectoryId);

            Plan stored = successor;
            stored.working_trajectory_present = true;
            stored.working_trajectory = successor_traj.to_json();
            stored.working_revisions_count = 0;

            MemoryRepository::CognatePlanRecord cognateRec;
            cognatePlanRecordFromPlan(successor, cognateRec);
            cognateRec.status = static_cast<int>(ControllerState::IDLE);

            const bool handoff_ok =
                memory_
                && memory_->commitContinuationHandoff(
                       activePlanRecordFrom(stored, session_id_, "IDLE"),
                       previous.plan_id,
                       &cognateRec);
            if (!handoff_ok) {
                // Authorized latch remains; stop this loop so resume can retry
                // without spinning create_plan or incrementing reflection_count.
                handoff_persist_failed = true;
                stop_requested_ = true;
                running_ = false;
            } else {
                // A successor inherits its predecessor through the brief, stored lineage
                // and T, never through a prefetch made for one of the old steps.
                retire_in_flight_work_unlocked();
                current_plan_ = successor;
                information_gap_persist_blocked_ = false;
                active_sets_.clear();
                bind_active_sets_to_plan_unlocked(current_plan_.plan_id);
                current_trajectory_ = std::move(successor_traj);
                revisions_count_ = 0;
                transition_to_unlocked(ControllerState::IDLE);
                if (abort_if_goal_wall_clock_budget_blocked_unlocked()) {
                    post_plan_budget_aborted = true;
                    if (!abort_reason_.empty()) {
                        post_plan_budget_meta["reason"] = abort_reason_;
                    }
                } else if (admission) {
                    start_admitted_loop_unlocked(*admission, true, true);
                } else if (!stop_requested_ && !loop_thread_) {
                    running_ = true;
                    loop_thread_ = std::make_unique<std::thread>([this]() { run_loop(); });
                }
            }
        }
    }
    if (post_plan_budget_aborted) {
        emit_event(EventType::PLAN_ABORTED, "", post_plan_budget_meta);
        return;
    }
    if (failed_clean) {
        emit_event(EventType::PLAN_FAILED);
        return;
    }
    if (handoff_persist_failed) {
        // Leave pending continuation recoverable; do not emit terminal failure.
        return;
    }
    emit_event(EventType::PLAN_CREATED);
}

void ExecutiveController::record_trajectory_step(const PlanStep& step, const Thoth::StepResult& result) {
    RecordedStep recorded;
    recorded.step_id = step.step_id;
    recorded.description = step.description;
    recorded.type = step.type;
    recorded.tool = step.tool;
    recorded.result = result.data;
    recorded.error = result.error_message;
    recorded.timestamp = nowMs();
    current_trajectory_.steps.push_back(recorded);
}

void ExecutiveController::capture_working_trajectory_unlocked(Plan& plan) const {
    if (current_trajectory_.trajectory_id.empty()) return;
    plan.working_trajectory_present = true;
    plan.working_trajectory = current_trajectory_.to_json();
    plan.working_revisions_count = revisions_count_;
}

float ExecutiveController::calculate_trajectory_score(bool plan_completed_successfully) {
    if (current_plan_.steps.empty()) return 0.0f;
    float score = plan_completed_successfully ? 1.0f : 0.0f;

    int failed_steps = 0;
    for (const auto& s : current_trajectory_.steps) {
        if (!s.error.empty()) failed_steps++;
    }
    score -= (failed_steps * 0.1f);
    
    // Bonus for successfully completing even with revisions
    if (plan_completed_successfully && revisions_count_ > 0) {
        score += 0.1f; 
    }
    
    return std::max(0.0f, std::min(1.0f, score));
}

bool ExecutiveController::persist_current_plan_unlocked() {
    if (!memory_ || current_plan_.plan_id.empty()) return false;

    sync_goal_metrics_checkpoint_unlocked();
    sync_retrieval_sets_into_plan_unlocked();

    Plan stored = current_plan_;
    if (!current_trajectory_.trajectory_id.empty()) {
        stored.working_trajectory_present = true;
        stored.working_trajectory = current_trajectory_.to_json();
        stored.working_revisions_count = revisions_count_;
    }
    if (!memory_->storeActivePlan(
            activePlanRecordFrom(stored, session_id_, state_to_name(state_)))) {
        return false;
    }

    // A traj-<plan_id> row is written only after the finalized Cognate score.
    // Later active-plan checkpoints must not replace that row with score 0.
    // A computed score of 0 is valid history and is preserved the same way.
    if (memory_->loadTrajectory("traj-" + current_plan_.plan_id)) {
        return true;
    }

    MemoryRepository::CognatePlanRecord cognateRec;
    cognatePlanRecordFromPlan(current_plan_, cognateRec);
    cognateRec.status = static_cast<int>(state_);
    memory_->saveCognatePlan(cognateRec);
    return true;
}

namespace {

std::unordered_map<std::string, int> cm1IndexedCountsByFile(IndexManager* index) {
    std::unordered_map<std::string, int> counts;
    if (!index) return counts;
    for (const auto& chunk : index->snapshotChunks()) {
        if (chunk.fileName.empty()) continue;
        counts[chunk.fileName] += 1;
    }
    return counts;
}

std::vector<std::pair<std::string, std::string>> cm1SelectedChunksFromResult(
    const nlohmann::json& step_result) {
    std::vector<std::pair<std::string, std::string>> selected;
    if (!step_result.is_object()) return selected;
    const nlohmann::json* data = nullptr;
    if (step_result.contains("data") && step_result["data"].is_object()) {
        if (step_result["data"].contains("chunks")) {
            data = &step_result["data"];
        } else if (step_result["data"].contains("data") && step_result["data"]["data"].is_object()
                   && step_result["data"]["data"].contains("chunks")) {
            data = &step_result["data"]["data"];
        }
    }
    if (!data || !data->contains("chunks") || !(*data)["chunks"].is_array()) return selected;
    for (const auto& chunk : (*data)["chunks"]) {
        if (!chunk.is_object()) continue;
        selected.emplace_back(chunk.value("file", ""), chunk.value("content", ""));
    }
    return selected;
}

std::optional<GragDiagnostics> cm1DiagnosticsFromResult(const nlohmann::json& step_result) {
    if (!step_result.is_object() || !step_result.contains("diagnostics")
        || !step_result["diagnostics"].is_object()) {
        return std::nullopt;
    }
    return GragDiagnostics::from_json(step_result["diagnostics"]);
}

bool cm1MockSynthesisEnabled() {
    const char* mock = std::getenv("THOTH_MOCK_LLM");
    return mock && (std::string(mock) == "1" || std::string(mock) == "true");
}

PendingCm1Evidence collectCm1Evidence(const Plan& plan, const PlanStep& step) {
    PendingCm1Evidence pending;
    if (step.type != StepType::LLM || step.status != StepStatus::SUCCESS) return pending;
    if (!Thoth::cm1EvidenceEnabled() || !Thoth::cm1TelemetryEnabled()) return pending;
    if (!step.result.is_object()) return pending;
    const std::string generation_id = step.result.value("generation_id", "");
    std::string answer_text;
    if (step.result.contains("data") && step.result["data"].is_object()) {
        answer_text = step.result["data"].value("response", "");
    }
    pending.answer = Thoth::buildCm1AnswerVersion(
        plan.plan_id, step.step_id, generation_id, answer_text, 0);
    if (pending.answer.answer_id.empty()) return pending;
    pending.run = true;
    pending.answer_text = std::move(answer_text);
    pending.mock_synthesis = cm1MockSynthesisEnabled();
    pending.inclusion_known = step.result.value("cm1_included_in_synthesis_available", false)
        && step.result.contains("cm1_included_content_sha256")
        && step.result["cm1_included_content_sha256"].is_array();
    if (!pending.inclusion_known) return pending;

    std::vector<std::string> hashes;
    for (const auto& hash : step.result["cm1_included_content_sha256"]) {
        if (hash.is_string()) hashes.push_back(hash.get<std::string>());
    }
    std::unordered_map<std::string, std::string> content_by_hash;
    for (const auto& prior : plan.steps) {
        if (prior.type != StepType::RETRIEVAL) continue;
        for (const auto& selected : cm1SelectedChunksFromResult(prior.result)) {
            if (selected.second.empty()) continue;
            const std::string hash = Thoth::sha256Hex(selected.second);
            if (!content_by_hash.count(hash)) {
                content_by_hash.emplace(hash, selected.second);
            }
        }
    }
    pending.evidence_texts_complete = true;
    std::unordered_map<std::string, bool> seen;
    for (const auto& hash : hashes) {
        if (seen.count(hash)) continue;
        seen.emplace(hash, true);
        const auto found = content_by_hash.find(hash);
        if (found == content_by_hash.end()) {
            pending.evidence_texts_complete = false;
            pending.included.clear();
            return pending;
        }
        Thoth::Cm1EvidenceChunk chunk;
        chunk.content_sha256 = hash;
        chunk.content = found->second;
        pending.included.push_back(std::move(chunk));
    }
    return pending;
}

Thoth::Cm1EvidenceCompletion callCm1EvidenceModel(LLMInterface* llm,
                                                  const std::string& prompt,
                                                  int timeout_seconds,
                                                  const std::string& task_id,
                                                  const std::string& session_id,
                                                  const std::string& plan_id) {
    Thoth::Cm1EvidenceCompletion completion;
    if (!llm) {
        completion.ok = false;
        completion.error = "llm_unavailable";
        return completion;
    }
    Thoth::GenerationCallContext call;
    call.task_id = task_id;
    call.session_id = session_id;
    call.plan_id = plan_id;
    call.call_type = "evidence_judgment";
    const Thoth::GenerationOutcome generated = llm->generateCall(
        prompt, Thoth::kCm1EvidenceNumPredict, {}, call, 0.0,
        static_cast<long>(std::max(1, timeout_seconds)));
    completion.called = true;
    completion.ok = generated.ok;
    if (!generated.ok && generated.error.find("Timeout was reached") != std::string::npos) {
        completion.error = "timeout";
    } else {
        completion.error = generated.error;
    }
    completion.text = generated.text;
    completion.finish_reason = generated.finish_reason;
    completion.generation_id = generated.generation_id;
    try {
        Thoth::GenerationRecordFields fields;
        fields.associated_generation_id = generated.generation_id;
        Thoth::GenerationCallLog::append(generated, fields);
    } catch (...) {
    }
    return completion;
}

} // namespace

bool ExecutiveController::commit_completed_step_unlocked(int episode_index) {
    if (!memory_ || current_plan_.plan_id.empty()) return false;
    const auto episode = episodeFromDurableStep(current_plan_, episode_index);
    if (!episode) return false;

    sync_goal_metrics_checkpoint_unlocked();
    sync_retrieval_sets_into_plan_unlocked();

    Plan stored = current_plan_;
    if (!current_trajectory_.trajectory_id.empty()) {
        stored.working_trajectory_present = true;
        stored.working_trajectory = current_trajectory_.to_json();
        stored.working_revisions_count = revisions_count_;
    }

    std::optional<MemoryRepository::CognatePlanRecord> cognate;
    if (!memory_->loadTrajectory("traj-" + current_plan_.plan_id)) {
        MemoryRepository::CognatePlanRecord cognateRec;
        cognatePlanRecordFromPlan(current_plan_, cognateRec);
        cognateRec.status = static_cast<int>(state_);
        cognate = cognateRec;
    }

    std::optional<Thoth::Cm1SnapshotRecord> cm1_snapshot;
    std::optional<Thoth::Cm1AnswerVersionRecord> cm1_answer;
    if (Thoth::cm1TelemetryEnabled()
        && episode_index >= 0
        && episode_index < static_cast<int>(current_plan_.steps.size())) {
        const PlanStep& step = current_plan_.steps[static_cast<std::size_t>(episode_index)];
        try {
            if (step.type == StepType::RETRIEVAL) {
                Thoth::Cm1SnapshotBuildInput input;
                input.plan_id = current_plan_.plan_id;
                input.step_id = step.step_id;
                input.snapshot_type = "retrieval_observed";
                input.lifecycle_stage = "after_retrieval";
                input.observed_at_ms = nowMs();
                const auto diagnostics = cm1DiagnosticsFromResult(step.result);
                if (diagnostics) {
                    input.diagnostics = &(*diagnostics);
                }
                IndexManager* index =
                    rag_ ? rag_->getIndexManager() : nullptr;
                auto counts = cm1IndexedCountsByFile(index);
                if (index) {
                    input.indexed_counts_available = true;
                    input.indexed_counts_by_file = std::move(counts);
                }
                input.selected_chunks = cm1SelectedChunksFromResult(step.result);
                cm1_snapshot = Thoth::buildCm1Snapshot(input);
            } else if (step.type == StepType::LLM && step.status == StepStatus::SUCCESS) {
                Thoth::Cm1SnapshotBuildInput input;
                input.plan_id = current_plan_.plan_id;
                input.step_id = step.step_id;
                input.snapshot_type = "synthesis_observed";
                input.lifecycle_stage = "after_synthesis";
                input.observed_at_ms = nowMs();
                std::optional<GragDiagnostics> held_diagnostics;
                for (const auto& prior : current_plan_.steps) {
                    if (prior.type != StepType::RETRIEVAL) continue;
                    auto selected = cm1SelectedChunksFromResult(prior.result);
                    input.selected_chunks.insert(
                        input.selected_chunks.end(), selected.begin(), selected.end());
                }
                for (auto it = current_plan_.steps.rbegin(); it != current_plan_.steps.rend();
                     ++it) {
                    if (it->type != StepType::RETRIEVAL) continue;
                    held_diagnostics = cm1DiagnosticsFromResult(it->result);
                    if (held_diagnostics) {
                        input.diagnostics = &(*held_diagnostics);
                        break;
                    }
                }
                IndexManager* index = rag_ ? rag_->getIndexManager() : nullptr;
                if (index) {
                    input.indexed_counts_available = true;
                    input.indexed_counts_by_file = cm1IndexedCountsByFile(index);
                }
                if (step.result.is_object()) {
                    if (step.result.contains("synthesis_context_truncated")) {
                        input.synthesis_context_truncated_available = true;
                        input.synthesis_context_truncated =
                            step.result.value("synthesis_context_truncated", false);
                    }
                    if (step.result.value("cm1_included_in_synthesis_available", false)
                        && step.result.contains("cm1_included_content_sha256")
                        && step.result["cm1_included_content_sha256"].is_array()) {
                        input.included_in_synthesis_available = true;
                        for (const auto& h : step.result["cm1_included_content_sha256"]) {
                            if (h.is_string()) input.included_content_sha256.push_back(h.get<std::string>());
                        }
                    }
                }
                cm1_snapshot = Thoth::buildCm1Snapshot(input);

                std::string generation_id;
                std::string answer_text;
                if (step.result.is_object()) {
                    generation_id = step.result.value("generation_id", "");
                    if (step.result.contains("data") && step.result["data"].is_object()) {
                        answer_text = step.result["data"].value("response", "");
                    }
                }
                if (!generation_id.empty() && !answer_text.empty()) {
                    cm1_answer = Thoth::buildCm1AnswerVersion(
                        current_plan_.plan_id,
                        step.step_id,
                        generation_id,
                        answer_text,
                        nowMs());
                }
            }
        } catch (const std::exception& ex) {
            std::cerr << "[ExecutiveController] CM-1 telemetry build failed: " << ex.what()
                      << " — continuing without telemetry\n";
            cm1_snapshot.reset();
            cm1_answer.reset();
        } catch (...) {
            std::cerr << "[ExecutiveController] CM-1 telemetry build failed — "
                         "continuing without telemetry\n";
            cm1_snapshot.reset();
            cm1_answer.reset();
        }
    }

    std::optional<Thoth::Cm1BreadthEstimate> cm1_breadth;
    if (cm1_snapshot && Thoth::cm1BreadthEnabled()) {
        try {
            const auto prior = memory_->listCm1SnapshotsForPlan(current_plan_.plan_id);
            cm1_breadth = Thoth::buildCm1BreadthEstimate(*cm1_snapshot, prior);
        } catch (const std::exception& ex) {
            std::cerr << "[ExecutiveController] CM-1 breadth estimate failed: " << ex.what()
                      << " — snapshot kept, estimate omitted\n";
        } catch (...) {
            std::cerr << "[ExecutiveController] CM-1 breadth estimate failed — "
                         "snapshot kept, estimate omitted\n";
        }
    }

    return memory_->commitStepCheckpoint(
        activePlanRecordFrom(stored, session_id_, state_to_name(state_)),
        cognate,
        episode,
        cm1_snapshot,
        cm1_answer,
        cm1_breadth);
}

void ExecutiveController::backfill_durable_episode_steps_unlocked(const std::vector<int>& durable_indices) {
    if (!memory_) return;
    for (const int index : durable_indices) {
        if (const auto episode = episodeFromDurableStep(current_plan_, index)) {
            memory_->storeEpisodeStep(*episode);
        }
    }
}

std::string ExecutiveController::state_to_name(ControllerState state) const {
    switch (state) {
        case ControllerState::IDLE: return "IDLE";
        case ControllerState::PLANNING: return "PLANNING";
        case ControllerState::EXECUTING_STEP: return "EXECUTING_STEP";
        case ControllerState::OBSERVING_RESULT: return "OBSERVING_RESULT";
        case ControllerState::REVISING_PLAN: return "REVISING_PLAN";
        case ControllerState::SCIENTIFIC_MODE: return "SCIENTIFIC_MODE";
        case ControllerState::COMPLETED: return "COMPLETED";
        case ControllerState::ABORTED: return "ABORTED";
        case ControllerState::FAILED: return "FAILED";
    }
    return "UNKNOWN";
}

void ExecutiveController::log_to_trace(const ControllerEvent& event) {
    std::string type_str;
    switch (event.type) {
        case EventType::PLAN_CREATED: type_str = "PLAN_CREATED"; break;
        case EventType::STEP_STARTED: type_str = "STEP_STARTED"; break;
        case EventType::STEP_COMPLETED: type_str = "STEP_COMPLETED"; break;
        case EventType::STEP_FAILED: type_str = "STEP_FAILED"; break;
        case EventType::STEP_RETRYING: type_str = "STEP_RETRYING"; break;
        case EventType::PLAN_REVISED: type_str = "PLAN_REVISED"; break;
        case EventType::PLAN_COMPLETED: type_str = "PLAN_COMPLETED"; break;
        case EventType::PLAN_ABORTED: type_str = "PLAN_ABORTED"; break;
        case EventType::PLAN_FAILED: type_str = "PLAN_FAILED"; break;
        case EventType::STATE_CHANGED: type_str = "STATE_CHANGED"; break;
        case EventType::MODE_SWITCHED: type_str = "MODE_SWITCHED"; break;
        case EventType::EMBEDDING_FAILED: type_str = "EMBEDDING_FAILED"; break;
        case EventType::RETRIEVAL_DIAGNOSTICS: type_str = "RETRIEVAL_DIAGNOSTICS"; break;
        case EventType::INDEXING_STARTED: type_str = "INDEXING_STARTED"; break;
        case EventType::INDEXING_COMPLETED: type_str = "INDEXING_COMPLETED"; break;
        case EventType::PLAN_REUSE_INJECTION: type_str = "PLAN_REUSE_INJECTION"; break;
        case EventType::REFLECTION_REPLAN: type_str = "REFLECTION_REPLAN"; break;
        case EventType::PLAN_HISTORY_STORED: type_str = "PLAN_HISTORY_STORED"; break;
    }

    nlohmann::json entry;
    entry["timestamp_ms"] = event.timestamp_ms;
    entry["event_type"] = type_str;
    entry["plan_id"] = event.plan_id;
    entry["step_id"] = event.step_id;
    entry["controller_state"] = event.controller_state_name;
    entry["metadata"] = event.metadata;

    FileHandler fh;
    std::string path = fh.getAgentWorkspacePath("decision_trace.jsonl");
    
    static std::mutex trace_file_mutex;
    std::lock_guard<std::mutex> lock(trace_file_mutex);
    
    std::ofstream out(path, std::ios::app);
    if (out.is_open()) {
        out << entry.dump() << "\n";
    }
}

void ExecutiveController::emit_embedding_failure_events(
    const std::vector<EmbeddingFailureNotice>& failures) {
    for (const auto& notice : failures) {
        emit_event(EventType::EMBEDDING_FAILED, "",
                   {{"type", notice.type}, {"input", notice.input}});
    }
}

void ExecutiveController::update_goal_embedding(const std::string& goal) {
    std::vector<EmbeddingFailureNotice> failures;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        Thoth::EmbeddingOwnerContext owner;
        owner.plan_id = current_plan_.plan_id;
        owner.session_id = session_id_;
        owner.task_id = mtcp_task_id_;
        Thoth::EmbeddingOwnerScope ownerScope(owner);
        update_goal_embedding_unlocked(goal, &failures);
    }
    emit_embedding_failure_events(failures);
}

void ExecutiveController::update_goal_embedding_unlocked(
    const std::string& goal,
    std::vector<EmbeddingFailureNotice>* failures) {
    if (rag_ && rag_->engine) {
        nlohmann::json structured_goal;
        structured_goal["schema_version"] = 2;
        structured_goal["type"] = "goal";
        structured_goal["content"] = goal;
        
        std::string goal_str = structured_goal.dump();
        goal_embedding_ = rag_->engine->embed(goal_str);
        // Drop TfIdf / wrong-dim fallbacks so they are never treated as valid
        // External vectors for live retrieval or EGAR persistence.
        if (!rag_->engine->acceptsStoredEmbedding(goal_embedding_)) {
            goal_embedding_.clear();
        }
        
        if (goal_embedding_.empty() && failures) {
            failures->push_back({"goal", goal_str});
        }
        
        rag_->setGoalEmbedding(goal_embedding_);
    }
}

namespace {

/** Text embedded as C. The progress fields are a deferred placeholder (docs/GRAG.md 8.3). */
std::string currentStateText(const std::string& clean_goal) {
    nlohmann::json state;
    state["schema_version"] = 2;
    state["goal"] = clean_goal;
    state["completed_steps_summary"] = "none";
    state["remaining_steps_summary"] = "none";
    state["constraints"] = "none";
    state["known_blockers"] = "none";
    return state.dump();
}

} // namespace

void ExecutiveController::update_current_embedding() {
    std::vector<EmbeddingFailureNotice> failures;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        Thoth::EmbeddingOwnerContext owner;
        owner.plan_id = current_plan_.plan_id;
        owner.session_id = session_id_;
        owner.task_id = mtcp_task_id_;
        Thoth::EmbeddingOwnerScope ownerScope(owner);
        update_current_embedding_unlocked(&failures);
    }
    emit_embedding_failure_events(failures);
}

void ExecutiveController::update_current_embedding_unlocked(
    std::vector<EmbeddingFailureNotice>* failures) {
    if (!rag_ || !rag_->engine) return;

    const std::string state_str = currentStateText(Thoth::cleanGoalForStorage(current_plan_.goal));
    if (state_str == current_embedding_text_ &&
        rag_->engine->acceptsStoredEmbedding(current_embedding_)) {
        // Same text, accepted vector: keep it. Chat may have replaced the RAG slot.
        rag_->setCurrentEmbedding(current_embedding_);
        return;
    }

    current_embedding_ = rag_->engine->embed(state_str);
    current_embedding_text_ = state_str;
    if (!rag_->engine->acceptsStoredEmbedding(current_embedding_)) {
        current_embedding_.clear();
    }

    if (current_embedding_.empty() && failures) {
        failures->push_back({"state", state_str});
    }

    rag_->setCurrentEmbedding(current_embedding_);
}

void ExecutiveController::refresh_goal_state_embeddings_unlocked(
    std::vector<EmbeddingFailureNotice>* failures) {
    if (!rag_ || !rag_->engine || current_plan_.goal.empty()) {
        return;
    }

    const std::string clean_goal = Thoth::cleanGoalForStorage(current_plan_.goal);

    nlohmann::json structured_goal;
    structured_goal["schema_version"] = 2;
    structured_goal["type"] = "goal";
    structured_goal["content"] = clean_goal;

    const std::string goal_str = structured_goal.dump();
    const std::string state_str = currentStateText(clean_goal);
    const auto batch = rag_->engine->embedBatch({goal_str, state_str});
    if (batch.size() < 2) {
        return;
    }

    goal_embedding_ = batch[0];
    current_embedding_ = batch[1];
    current_embedding_text_ = state_str;
    if (!rag_->engine->acceptsStoredEmbedding(goal_embedding_)) {
        goal_embedding_.clear();
    }
    if (!rag_->engine->acceptsStoredEmbedding(current_embedding_)) {
        current_embedding_.clear();
    }

    if (failures) {
        if (goal_embedding_.empty()) {
            failures->push_back({"goal", goal_str});
        }
        if (current_embedding_.empty()) {
            failures->push_back({"state", state_str});
        }
    }

    rag_->setGoalEmbedding(goal_embedding_);
    rag_->setCurrentEmbedding(current_embedding_);
    current_trajectory_.embedding = goal_embedding_;
}

void ExecutiveController::update_trajectory_embedding() {
    std::lock_guard<std::mutex> lock(mutex_);
    Thoth::EmbeddingOwnerContext owner;
    owner.plan_id = current_plan_.plan_id;
    owner.session_id = session_id_;
    owner.task_id = mtcp_task_id_;
    Thoth::EmbeddingOwnerScope ownerScope(owner);
    update_trajectory_embedding_unlocked();
}

void ExecutiveController::update_trajectory_embedding_unlocked() {
    if (trajectory_builder_ && rag_) {
        // T embedding is computed from recent episode steps
        trajectory_embedding_ = trajectory_builder_->buildTrajectory(current_plan_.plan_id);
        
        // Requirement: If fewer than 3 episode steps exist, return a zero vector and set wt=0.0
        // buildTrajectory already returns zero vector if < 3 steps.
        // We need to temporarily override wt in the RAG config if it's zero.
        
        bool is_zero = true;
        for (float v : trajectory_embedding_) {
            if (std::abs(v) > TrajectoryReuse::kZeroVectorEpsilon) {
                is_zero = false;
                break;
            }
        }

        if (is_zero) {
            rag_->getRetrievalConfig().wt = 0.0f;
        } else {
            // Restore from global config if it was zeroed
            if (rag_->config) rag_->getRetrievalConfig().wt = rag_->config->wt;
            else rag_->getRetrievalConfig().wt = -0.05f;
        }

        rag_->setTrajectoryEmbedding(trajectory_embedding_);
    }
}

void ExecutiveController::clear_embeddings() {
    std::lock_guard<std::mutex> lock(mutex_);
    clear_embeddings_unlocked();
}

void ExecutiveController::clear_embeddings_unlocked() {
    goal_embedding_.clear();
    current_embedding_.clear();
    current_embedding_text_.clear();
    if (rag_) {
        rag_->setGoalEmbedding({});
        rag_->setCurrentEmbedding({});
    }
    clear_trajectory_embedding_unlocked();
}

void ExecutiveController::clear_trajectory_embedding_unlocked() {
    trajectory_embedding_.clear();
    // Retrieval falls back to the pipeline slot when a step carries no T.
    if (rag_) {
        rag_->setTrajectoryEmbedding({});
    }
}

namespace {

bool graphCampaignHaltEnabled(const char* flag) {
    const char* value = std::getenv(flag);
    if (!value || std::string(value) != "1") {
        return false;
    }
    const char* dir = std::getenv("THOTH_GRAPH_HALT_DIR");
    if (!dir || std::string(dir).rfind("/tmp/thoth-e2e-graph-", 0) != 0) {
        return false;
    }
    if (std::string(dir).find("..") != std::string::npos) {
        return false;
    }
    return true;
}

// Test-only park. Both the flag and the disposable halt directory are required.
// The parent supervisor observes SIGSTOP, reads the committed database, then
// sends SIGKILL. Production runs leave the flag unset and never enter.
void parkForGraphCampaignHalt(const char* boundary) {
    const std::filesystem::path dir(std::getenv("THOTH_GRAPH_HALT_DIR"));
    const std::filesystem::path marker = dir / "graph_halt.json";
    const std::filesystem::path temporary = dir / "graph_halt.json.tmp";
    nlohmann::json body = {
        {"boundary", boundary},
        {"pid", static_cast<int>(::getpid())}
    };
    {
        std::ofstream out(temporary, std::ios::trunc);
        if (!out) {
            return;
        }
        out << body.dump(2);
        out.flush();
    }
    std::error_code renameError;
    std::filesystem::rename(temporary, marker, renameError);
    if (renameError) {
        return;
    }
    for (;;) {
        ::raise(SIGSTOP);
    }
}

} // namespace

ExecutiveController::Stage2EvalBoundaryResult
ExecutiveController::ensure_stage2_evaluation_durable() {
    GoalActivityScope activity(*this);
    Stage2EvalBoundaryResult out;
    if (!memory_ || !llm_interface_) return out;

    std::string traj_id;
    std::string plan_id;
    std::string session;
    std::string task;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        traj_id = current_trajectory_.trajectory_id;
        if (traj_id.empty() && !current_plan_.plan_id.empty()) {
            traj_id = "traj-" + current_plan_.plan_id;
        }
        plan_id = current_plan_.plan_id;
        session = session_id_;
        task = mtcp_task_id_;
    }
    if (traj_id.empty()) return out;

    auto loaded = memory_->loadTrajectory(traj_id);
    if (!loaded) return out;
    out.trajectory_found = true;

    nlohmann::json traj_json;
    try {
        traj_json = nlohmann::json::parse(loaded->trajectory_json);
    } catch (...) {
        return out;
    }
    nlohmann::json capture =
        traj_json.contains("capture") && traj_json["capture"].is_object()
            ? traj_json["capture"]
            : nlohmann::json::object();
    capture = Thoth::ExperienceEvaluation::ensureEvaluationObject(std::move(capture));
    const std::string success_key = "autonomous_infer:" + traj_id + ":0";
    const std::string failed_key = "autonomous_infer_failed:" + traj_id + ":0";
    const bool already_inferred =
        Thoth::ExperienceEvaluation::historyHasEvidenceKey(capture["evaluation"], success_key)
        || Thoth::ExperienceEvaluation::historyHasEvidenceKey(capture["evaluation"], failed_key);

    if (already_inferred) {
        // Repeating a durably saved evaluation: do not infer again and do not
        // rewrite the durable trajectory through history storage.
        out.already_durable = true;
        out.assessment_available = true;
        out.durable_save_ok = true;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (current_trajectory_.trajectory_id == traj_id
                || current_trajectory_.trajectory_id.empty()) {
                try {
                    current_trajectory_ = Thoth::Trajectory::from_json(traj_json);
                } catch (...) {
                }
            }
        }
        return out;
    }

    // Retrying an unsaved assessment: run Stage 2 infer outside the mutex.
    out.inference_attempted = true;
    if (stop_requested_.load()) {
        return out;
    }

    const std::size_t budget =
        Thoth::ExperienceEvaluation::resolveEvalBudgetChars(config_);
    const auto built = Thoth::ExperienceEvaluation::buildBudgetedEvaluationPrompt(
        traj_json, budget, /*learning_reeval_only=*/false);
    if (built.core_exceeds_budget) {
        Thoth::ExperienceEvaluation::recordAutonomousInferFailed(
            capture, traj_id, 0, /*core_exceeds_budget=*/true);
    } else {
        Thoth::GenerationCallContext call;
        call.plan_id = plan_id;
        call.session_id = session;
        call.task_id = task;
        call.call_type = "experience_eval";
        Thoth::GenerationCallScope scope(call);
        const Thoth::GenerationOutcome generated =
            llm_interface_->generateCall(built.prompt, -1, {}, call);
        bool applied = false;
        if (generated.ok) {
            applied = Thoth::ExperienceEvaluation::applyAutonomousInferResult(
                capture,
                traj_id,
                generated.text,
                0,
                built.truncated,
                built.core_exceeds_budget);
        }
        try {
            Thoth::GenerationRecordFields fields;
            Thoth::ExperienceEvaluation::fillEvaluationGenerationFields(
                fields, generated, applied, "autonomous_infer:" + traj_id + ":0");
            Thoth::GenerationCallLog::append(generated, fields);
        } catch (...) {
        }
        if (!applied) {
            Thoth::ExperienceEvaluation::recordAutonomousInferFailed(capture, traj_id);
        }
    }
    traj_json["capture"] = capture;
    traj_json["capture_present"] = true;

    // Assessment is available to disposition only when the trajectory-table
    // write succeeds. A failed save leaves axes/history non-durable so a later
    // recovery entry may retry once.
    out.durable_save_ok = memory_->saveTrajectoryEvaluationJson(traj_id, traj_json.dump());
    if (!out.durable_save_ok) {
        out.assessment_available = false;
        return out;
    }
    out.assessment_available = true;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (current_trajectory_.trajectory_id == traj_id
            || current_trajectory_.trajectory_id.empty()) {
            try {
                current_trajectory_ = Thoth::Trajectory::from_json(traj_json);
            } catch (...) {
            }
        }
    }
    return out;
}

void ExecutiveController::run_post_disposition_experience_enrichment() {
    GoalActivityScope activity(*this);
    if (!memory_ || !llm_interface_) return;
    std::string traj_id;
    std::string plan_id;
    std::string session;
    std::string task;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        traj_id = current_trajectory_.trajectory_id;
        if (traj_id.empty() && !current_plan_.plan_id.empty()) {
            traj_id = "traj-" + current_plan_.plan_id;
        }
        plan_id = current_plan_.plan_id;
        session = session_id_;
        task = mtcp_task_id_;
    }
    if (traj_id.empty()) return;

    // EGAR Stage 3.1: separate skeleton extraction call. Default OFF.
    // Independent of whether Stage 2 infer already succeeded or failed;
    // interrupted extracts recover when no skeleton_extract /
    // skeleton_extract_failed evidence_key exists. Disabled runs omit the
    // generateCall and do not record a success or failure marker.
    if (config_ && config_->enable_skeleton_extraction) {
        auto loaded_for_skel = memory_->loadTrajectory(traj_id);
        if (loaded_for_skel) {
            nlohmann::json traj_skel;
            try {
                traj_skel = nlohmann::json::parse(loaded_for_skel->trajectory_json);
            } catch (...) {
                traj_skel = nlohmann::json::object();
            }
            nlohmann::json capture_skel =
                traj_skel.contains("capture") && traj_skel["capture"].is_object()
                    ? traj_skel["capture"]
                    : nlohmann::json::object();
            capture_skel =
                Thoth::ExperienceEvaluation::ensureEvaluationObject(std::move(capture_skel));
            capture_skel =
                Thoth::ExperienceSkeleton::ensureReasoningSkeletonsObject(std::move(capture_skel));
            if (!Thoth::ExperienceSkeleton::skeletonExtractionAlreadyAttempted(capture_skel,
                                                                               traj_id)) {
                if (stop_requested_.load()) {
                    return;
                }
                const std::size_t budget =
                    Thoth::ExperienceEvaluation::resolveEvalBudgetChars(config_);
                traj_skel["capture"] = capture_skel;
                const auto built =
                    Thoth::ExperienceSkeleton::buildBudgetedSkeletonExtractionPrompt(traj_skel,
                                                                                     budget);
                if (built.core_exceeds_budget) {
                    Thoth::ExperienceSkeleton::recordSkeletonExtractFailed(
                        capture_skel, traj_id, 0, /*core_exceeds_budget=*/true);
                } else {
                    Thoth::GenerationCallContext call;
                    call.plan_id = plan_id;
                    call.session_id = session;
                    call.task_id = task;
                    call.call_type = "experience_skeleton";
                    Thoth::GenerationCallScope scope(call);
                    const Thoth::GenerationOutcome generated =
                        llm_interface_->generateCall(built.prompt, -1, {}, call);
                    bool applied = false;
                    if (generated.ok) {
                        applied = Thoth::ExperienceSkeleton::applySkeletonExtractionResult(
                            capture_skel,
                            traj_skel,
                            traj_id,
                            generated.text,
                            0,
                            built.truncated);
                    }
                    try {
                        Thoth::GenerationRecordFields fields;
                        Thoth::ExperienceSkeleton::fillSkeletonGenerationFields(
                            fields,
                            generated,
                            applied,
                            Thoth::ExperienceSkeleton::skeletonExtractKey(traj_id));
                        appendReturnedGenerationCall(generated, fields);
                    } catch (...) {
                    }
                    if (!applied) {
                        Thoth::ExperienceSkeleton::recordSkeletonExtractFailed(capture_skel,
                                                                               traj_id);
                    }
                }
                traj_skel["capture"] = capture_skel;
                traj_skel["capture_present"] = true;
                (void)memory_->saveTrajectoryEvaluationJson(traj_id, traj_skel.dump());
                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    if (current_trajectory_.trajectory_id == traj_id
                        || current_trajectory_.trajectory_id.empty()) {
                        try {
                            current_trajectory_ = Thoth::Trajectory::from_json(traj_skel);
                        } catch (...) {
                        }
                    }
                }
            }
        }
    }

    // EGAR Stage 3.2: provisional methodology extract. Default OFF. Independent
    // of skeleton extraction and skeleton success; interrupted extracts recover
    // when no methodology_extract / methodology_extract_failed evidence_key exists.
    // Isolated generation ceiling 1024 does not change Config::max_tokens.
    if (config_ && config_->enable_methodology_extraction) {
        auto loaded_for_method = memory_->loadTrajectory(traj_id);
        if (loaded_for_method) {
            nlohmann::json traj_method;
            try {
                traj_method = nlohmann::json::parse(loaded_for_method->trajectory_json);
            } catch (...) {
                traj_method = nlohmann::json::object();
            }
            nlohmann::json capture_method =
                traj_method.contains("capture") && traj_method["capture"].is_object()
                    ? traj_method["capture"]
                    : nlohmann::json::object();
            capture_method =
                Thoth::ExperienceEvaluation::ensureEvaluationObject(std::move(capture_method));
            capture_method =
                Thoth::ExperienceMethodology::ensureMethodologiesObject(std::move(capture_method));
            if (!Thoth::ExperienceMethodology::methodologyExtractionAlreadyAttempted(capture_method,
                                                                                     traj_id)) {
                if (stop_requested_.load()) {
                    return;
                }
                const std::size_t budget =
                    Thoth::ExperienceEvaluation::resolveEvalBudgetChars(config_);
                traj_method["capture"] = capture_method;
                const auto built =
                    Thoth::ExperienceMethodology::buildBudgetedMethodologyExtractionPrompt(
                        traj_method, budget);
                if (built.core_exceeds_budget) {
                    Thoth::ExperienceMethodology::recordMethodologyExtractFailed(
                        capture_method, traj_id, 0, /*core_exceeds_budget=*/true);
                } else {
                    Thoth::GenerationCallContext call;
                    call.plan_id = plan_id;
                    call.session_id = session;
                    call.task_id = task;
                    call.call_type = "experience_methodology";
                    Thoth::GenerationCallScope scope(call);
                    const Thoth::GenerationOutcome generated = llm_interface_->generateCall(
                        built.prompt, Thoth::ExperienceMethodology::kMethodologyMaxTokens, {},
                        call);
                    bool applied = false;
                    if (generated.ok) {
                        applied = Thoth::ExperienceMethodology::applyMethodologyExtractionResult(
                            capture_method, traj_method, traj_id, generated.text, 0,
                            built.truncated);
                    }
                    try {
                        Thoth::GenerationRecordFields fields;
                        Thoth::ExperienceMethodology::fillMethodologyGenerationFields(
                            fields,
                            generated,
                            applied,
                            Thoth::ExperienceMethodology::methodologyExtractKey(traj_id));
                        appendReturnedGenerationCall(generated, fields);
                    } catch (...) {
                    }
                    if (!applied) {
                        Thoth::ExperienceMethodology::recordMethodologyExtractFailed(capture_method,
                                                                                     traj_id);
                    }
                }
                traj_method["capture"] = capture_method;
                traj_method["capture_present"] = true;
                (void)memory_->saveTrajectoryEvaluationJson(traj_id, traj_method.dump());
                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    if (current_trajectory_.trajectory_id == traj_id ||
                        current_trajectory_.trajectory_id.empty()) {
                        try {
                            current_trajectory_ = Thoth::Trajectory::from_json(traj_method);
                        } catch (...) {
                        }
                    }
                }
            }
        }
    }

    // CM1-driven learning reevaluation (accumulated evidence). Safe after unlock.
    if (!plan_id.empty()) {
        (void)memory_->runPendingLearningReevaluations(
            plan_id, llm_interface_, config_);
        if (const auto reloaded = memory_->loadTrajectory(traj_id)) {
            std::lock_guard<std::mutex> lock(mutex_);
            if (current_trajectory_.trajectory_id == traj_id
                || current_trajectory_.trajectory_id.empty()) {
                try {
                    current_trajectory_ = Thoth::Trajectory::from_json(
                        nlohmann::json::parse(reloaded->trajectory_json));
                } catch (...) {
                }
            }
        }
    }
}

void ExecutiveController::run_autonomous_experience_evaluation() {
    (void)ensure_stage2_evaluation_durable();
    run_post_disposition_experience_enrichment();
}

nlohmann::json ExecutiveController::store_plan_history(float success_score) {
    if (!memory_ || current_plan_.plan_id.empty()) {
        active_sets_.clear();
        active_sets_plan_id_.clear();
        retrieval_sets_memory_authoritative_ = true;
        return nlohmann::json();
    }

    Memory::PastPlanRecord record;
    record.plan_id = current_plan_.plan_id;
    record.goal = Thoth::cleanGoalForStorage(current_plan_.goal);
    record.outline = current_plan_.to_json().dump();
    record.success_score = success_score;
    record.duration_ms = nowMs() - current_plan_.created_at_ms;
    record.failure_count = 0;
    for (const auto& step : current_plan_.steps) {
        record.failure_count += step.retry_count;
    }
    // Persist goal/trajectory text even when embedding is invalid, but never
    // write a wrong-dimension vector that would pollute EGAR retrieval.
    if (rag_ && rag_->engine) {
        if (!rag_->engine->acceptsStoredEmbedding(goal_embedding_)) {
            goal_embedding_.clear();
        }
        if (!rag_->engine->acceptsStoredEmbedding(current_trajectory_.embedding)) {
            current_trajectory_.embedding.clear();
        }
    } else {
        goal_embedding_.clear();
        current_trajectory_.embedding.clear();
    }
    record.goal_embedding = goal_embedding_;
    record.plan_origin = Thoth::normalizePlanOrigin(current_plan_.plan_origin);
    if (!record.goal_embedding.empty() && rag_ && rag_->engine) {
        record.embedding_compat_id = rag_->engine->makeCompatibilityId();
    } else {
        record.embedding_compat_id.clear();
    }

    if (!current_plan_.graph_reinforced) {
        // storePastPlan, saveCognatePlan, then saveTrajectory. Each returns
        // before the next begins, so a committed traj-<plan_id> row means the
        // past-plan and Cognate rows for this plan were already committed.
        // Leave all three untouched. A replace would reset usage_count and tier.
        const std::string stableTrajectoryId = "traj-" + current_plan_.plan_id;
        const auto existingTrajectory = memory_->loadTrajectory(stableTrajectoryId);
        if (!existingTrajectory) {
            if (current_trajectory_.trajectory_id.empty()) {
                current_trajectory_.trajectory_id = stableTrajectoryId;
            }
            if (graphCampaignHaltEnabled("THOTH_HALT_BEFORE_HISTORY_WRITE")) {
                parkForGraphCampaignHalt("before_history_write");
            }
            if (!memory_->storePastPlan(record)) return nlohmann::json();
            if (graphCampaignHaltEnabled("THOTH_HALT_AFTER_PAST_PLAN")) {
                parkForGraphCampaignHalt("after_past_plan");
            }

            MemoryRepository::CognatePlanRecord cognateRec;
            cognatePlanRecordFromPlan(current_plan_, cognateRec);
            cognateRec.status = static_cast<int>(state_);
            cognateRec.success_score = success_score;
            if (!memory_->saveCognatePlan(cognateRec)) return nlohmann::json();

            current_trajectory_.final_status = current_plan_.status;
            current_trajectory_.success_score = success_score;
            current_trajectory_.results = current_plan_.steps.empty()
                ? nlohmann::json::object()
                : current_plan_.steps.back().result;

            // EGAR Stage 1: stamp mechanical (+ reflection_observed under handoff)
            // onto the trajectory envelope before the existing saveTrajectory write.
            Thoth::ExperienceCapture::stampTrajectoryHistoryCapture(
                current_trajectory_,
                current_plan_,
                success_score,
                reflection_handoff_,
                reflection_count_ + (reflection_handoff_ ? 1 : 0));

            // EGAR Stage 2: both axes start unevaluated (no mechanical proxy).
            Thoth::ExperienceEvaluation::stampInitialUnevaluated(current_trajectory_);

            Memory::CognateTrajectoryRecord trajRec;
            trajRec.trajectory_id = current_trajectory_.trajectory_id;
            trajRec.goal = current_trajectory_.goal;
            trajRec.trajectory_json = current_trajectory_.to_json().dump();
            trajRec.success_score = success_score;
            trajRec.plan_origin = record.plan_origin;
            trajRec.embedding = current_trajectory_.embedding;
            trajRec.created_at = current_trajectory_.created_at;
            if (!trajRec.embedding.empty() && rag_ && rag_->engine) {
                trajRec.embedding_compat_id = rag_->engine->makeCompatibilityId();
            } else {
                trajRec.embedding_compat_id.clear();
            }
            if (!memory_->saveTrajectory(trajRec)) return nlohmann::json();

            // Late CM1 evidence that arrived before the traj row is durable.
            // Failures here must not unwind the completed history write.
            (void)memory_->reconcileTrajectoryEvaluationFromCm1(current_plan_.plan_id);
            if (const auto reloaded =
                    memory_->loadTrajectory(current_trajectory_.trajectory_id)) {
                try {
                    current_trajectory_ =
                        Thoth::Trajectory::from_json(nlohmann::json::parse(reloaded->trajectory_json));
                } catch (...) {
                }
            }
            // Slice B: Stage 2 durable boundary runs after store_plan_history
            // releases mutex_ (ensure_stage2_evaluation_durable). Repeated
            // history storage must not rewrite an existing traj row.

            if (graphCampaignHaltEnabled("THOTH_HALT_AFTER_TRAJECTORY_COMMIT")) {
                parkForGraphCampaignHalt("after_trajectory_commit");
            }
        }

        if (reflection_handoff_) {
            current_plan_.recorded_trajectory_score = success_score;
            current_plan_.recorded_trajectory_score_present = true;
            if (current_trajectory_.trajectory_id.empty()) {
                current_trajectory_.trajectory_id = "traj-" + current_plan_.plan_id;
            }
            capture_working_trajectory_unlocked(current_plan_);
        }
        if (!reinforce_plan_graph()) return nlohmann::json();
    }

    if (graphCampaignHaltEnabled("THOTH_HALT_AFTER_GRAPH_COMMIT")) {
        parkForGraphCampaignHalt("after_graph_commit");
    }

    // Slice C: defer aging/terminal metrics until Stage 2 classify decides whether
    // assessment-guided continuation will latch (avoids premature root completion).
    if (!defer_history_aging_for_assessment_unlocked()) {
        if (!current_plan_.history_aging_done && !commit_history_aging_unlocked()) {
            return nlohmann::json();
        }
    }

    if (graphCampaignHaltEnabled("THOTH_HALT_AFTER_AGING_COMMIT")) {
        parkForGraphCampaignHalt("after_aging_commit");
    }
    if (strategy_engine_) {
        strategy_engine_->processTrajectories();
    }

    nlohmann::json history_meta = log_plan_history_persisted(success_score, record);
    
    StructuredLogger::instance().log(LogLevel::Info, "controller", "plan_history_stored", "Plan history persisted", 
        {{"plan_id", record.plan_id}, {"success_score", success_score}});

    Thoth::GragMetrics metrics;
    metrics.goal_id = current_plan_.plan_id;
    metrics.start_time_ms = current_plan_.created_at_ms;
    metrics.end_time_ms = nowMs();
    metrics.revision_count = revisions_count_;
    metrics.total_steps = (int)current_plan_.steps.size();
    metrics.successful_steps = 0;
    metrics.failed_steps = 0;
    for (const auto& step : current_plan_.steps) {
        if (step.status == StepStatus::SUCCESS) metrics.successful_steps++;
        else if (step.status == StepStatus::FAILED) metrics.failed_steps++;
    }
    metrics.plan_reused = plan_reused_;
    metrics.final_success_score = success_score;
    metrics.status = state_to_name(state_);

    Thoth::GragMetricsLogger::instance().logMetrics(metrics);
    return history_meta;
}

void ExecutiveController::reset_goal_metrics_unlocked() {
    goal_started_at_ms_ = nowMs();
    abort_reason_.clear();
    planning_time_ms_ = 0;
    retrieval_time_ms_ = 0;
    llm_synthesis_time_ms_ = 0;
    retrieved_chunk_count_ = 0;
    synthesis_prompt_chars_ = 0;
    synthesis_context_truncated_ = false;
    synthesis_output_incomplete_ = false;
    planning_tokens_ = 0;
    if (llm_interface_) {
        llm_interface_->resetSessionTokenUsage();
    }
    last_grag_alpha_ = 0.0f;
    last_grag_routing_mode_.clear();
    final_trajectory_score_ = 0.0f;
    c64_window_id_.clear();
    c64_protocol_version_.clear();
    c64_metric_schema_version_.clear();
    c64_environment_schema_version_.clear();
    c64_cohort_fingerprint_.clear();
    const C64WindowAssignment window = resolveC64WindowAssignment(goal_started_at_ms_);
    if (window.assigned) {
        c64_window_id_ = window.window_id;
        c64_protocol_version_ = window.protocol_version;
        c64_metric_schema_version_ = window.metric_schema_version;
        c64_environment_schema_version_ = window.environment_schema_version;
        c64_cohort_fingerprint_ = window.c64_cohort_fingerprint;
    }
    reflection_skip_reason_.clear();
    metrics_checkpoint_gap_ = false;
    metrics_legacy_resume_ = false;
    cognitive_metrics_emitted_ = false;
    planning_tokens_at_resume_ = 0;
    token_base_prompt_ = 0;
    token_base_completion_ = 0;
    token_base_total_ = 0;
    retrieval_prefetch_hits_ = 0;
}

void ExecutiveController::record_step_metrics_unlocked(const PlanStep& step, const StepResult& result) {
    if (step.type == StepType::RETRIEVAL) {
        retrieval_time_ms_ += result.latency_ms;
        if (result.data.contains("grag_alpha") && result.data["grag_alpha"].is_number()) {
            last_grag_alpha_ = result.data["grag_alpha"].get<float>();
        }
        if (result.data.contains("grag_routing_mode") && result.data["grag_routing_mode"].is_string()) {
            last_grag_routing_mode_ = result.data["grag_routing_mode"].get<std::string>();
        }
        if (result.data.contains("retrieved_chunk_count") && result.data["retrieved_chunk_count"].is_number()) {
            retrieved_chunk_count_ += result.data["retrieved_chunk_count"].get<int>();
        } else if (result.data.contains("data") && result.data["data"].is_object() &&
                   result.data["data"].contains("chunks") && result.data["data"]["chunks"].is_array()) {
            retrieved_chunk_count_ +=
                static_cast<int>(result.data["data"]["chunks"].size());
        }
    } else if (step.type == StepType::LLM) {
        llm_synthesis_time_ms_ += result.latency_ms;
        if (result.data.contains("synthesis_prompt_chars") && result.data["synthesis_prompt_chars"].is_number()) {
            synthesis_prompt_chars_ = result.data["synthesis_prompt_chars"].get<int>();
        }
        if (result.data.contains("synthesis_context_truncated") &&
            result.data["synthesis_context_truncated"].is_boolean()) {
            synthesis_context_truncated_ = result.data["synthesis_context_truncated"].get<bool>();
        }
        if (result.data.contains("synthesis_output_incomplete") &&
            result.data["synthesis_output_incomplete"].is_boolean()) {
            synthesis_output_incomplete_ = result.data["synthesis_output_incomplete"].get<bool>();
        }
    }
}

void ExecutiveController::sync_planning_tokens_unlocked() {
    if (!llm_interface_) {
        return;
    }
    planning_tokens_ = planning_tokens_at_resume_ + llm_interface_->sessionTokenUsage().total_tokens;
}

void ExecutiveController::sync_goal_metrics_checkpoint_unlocked() {
    if (metrics_legacy_resume_) {
        return;
    }
    LlmTokenUsage session;
    if (llm_interface_) {
        session = llm_interface_->sessionTokenUsage();
    }
    GoalMetricsCheckpoint& metrics = current_plan_.goal_metrics;
    metrics.present = true;
    metrics.window_assigned = !c64_window_id_.empty();
    metrics.window_id = c64_window_id_;
    metrics.protocol_version = c64_protocol_version_;
    metrics.metric_schema_version = c64_metric_schema_version_;
    metrics.environment_schema_version = c64_environment_schema_version_;
    metrics.cohort_fingerprint = c64_cohort_fingerprint_;
    metrics.run_id = benchmark_attribution_.run_id;
    metrics.env_hash = benchmark_attribution_.env_hash;
    metrics.goal_started_at_ms = goal_started_at_ms_;
    metrics.planning_time_ms = planning_time_ms_;
    metrics.retrieval_time_ms = retrieval_time_ms_;
    metrics.llm_synthesis_time_ms = llm_synthesis_time_ms_;
    metrics.retrieved_chunk_count = retrieved_chunk_count_;
    metrics.grag_alpha = last_grag_alpha_;
    metrics.grag_routing_mode = last_grag_routing_mode_;
    metrics.synthesis_prompt_chars = synthesis_prompt_chars_;
    metrics.synthesis_context_truncated = synthesis_context_truncated_;
    metrics.synthesis_output_incomplete = synthesis_output_incomplete_;
    metrics.planning_tokens = planning_tokens_;
    metrics.prompt_tokens = token_base_prompt_ + session.prompt_tokens;
    metrics.completion_tokens = token_base_completion_ + session.completion_tokens;
    metrics.total_tokens = token_base_total_ + session.total_tokens;
}

void ExecutiveController::restore_goal_metrics_unlocked() {
    metrics_checkpoint_gap_ = true;
    cognitive_metrics_emitted_ = false;
    const GoalMetricsCheckpoint& metrics = current_plan_.goal_metrics;
    if (!metrics.present) {
        metrics_legacy_resume_ = true;
        c64_window_id_.clear();
        c64_protocol_version_.clear();
        c64_metric_schema_version_.clear();
        c64_environment_schema_version_.clear();
        c64_cohort_fingerprint_.clear();
        goal_started_at_ms_ = 0;
        planning_time_ms_ = 0;
        retrieval_time_ms_ = 0;
        llm_synthesis_time_ms_ = 0;
        retrieved_chunk_count_ = 0;
        synthesis_prompt_chars_ = 0;
        synthesis_context_truncated_ = false;
        synthesis_output_incomplete_ = false;
        planning_tokens_ = 0;
        planning_tokens_at_resume_ = 0;
        token_base_prompt_ = 0;
        token_base_completion_ = 0;
        token_base_total_ = 0;
        benchmark_attribution_ = {};
        return;
    }
    metrics_legacy_resume_ = false;
    if (metrics.window_assigned) {
        c64_window_id_ = metrics.window_id;
        c64_protocol_version_ = metrics.protocol_version;
        c64_metric_schema_version_ = metrics.metric_schema_version;
        c64_environment_schema_version_ = metrics.environment_schema_version;
        c64_cohort_fingerprint_ = metrics.cohort_fingerprint;
    } else {
        c64_window_id_.clear();
        c64_protocol_version_.clear();
        c64_metric_schema_version_.clear();
        c64_environment_schema_version_.clear();
        c64_cohort_fingerprint_.clear();
    }
    goal_started_at_ms_ = metrics.goal_started_at_ms;
    planning_time_ms_ = metrics.planning_time_ms;
    retrieval_time_ms_ = metrics.retrieval_time_ms;
    llm_synthesis_time_ms_ = metrics.llm_synthesis_time_ms;
    retrieved_chunk_count_ = metrics.retrieved_chunk_count;
    last_grag_alpha_ = metrics.grag_alpha;
    last_grag_routing_mode_ = metrics.grag_routing_mode;
    synthesis_prompt_chars_ = metrics.synthesis_prompt_chars;
    synthesis_context_truncated_ = metrics.synthesis_context_truncated;
    synthesis_output_incomplete_ = metrics.synthesis_output_incomplete;
    planning_tokens_ = metrics.planning_tokens;
    planning_tokens_at_resume_ = metrics.planning_tokens;
    token_base_prompt_ = metrics.prompt_tokens;
    token_base_completion_ = metrics.completion_tokens;
    token_base_total_ = metrics.total_tokens;
    benchmark_attribution_.run_id = metrics.run_id;
    benchmark_attribution_.env_hash = metrics.env_hash;
}

nlohmann::json ExecutiveController::goal_cognitive_metrics_payload_unlocked(
    const std::string& outcome,
    float trajectory_score) {
    sync_goal_metrics_checkpoint_unlocked();

    const std::int64_t finished = nowMs();
    const GoalMetricsCheckpoint& metrics = current_plan_.goal_metrics;
    GoalCognitiveMetricsRecord record;
    record.plan_id = current_plan_.plan_id;
    record.session_id = session_id_;
    record.goal = cleanGoalForStorage(current_plan_.goal);
    record.outcome = outcome;
    record.goal_finished_at_ms = finished;
    record.step_count = static_cast<int>(current_plan_.steps.size());
    record.trajectory_score = trajectory_score;
    record.final_success_score = trajectory_score;
    record.reflection_count = reflection_count_;
    record.revisions_count = revisions_count_;
    record.max_reflections = max_reflections_;
    record.plan_reused = plan_reused_;
    record.reflection_skip_reason = reflection_skip_reason_;
    record.abort_reason = abort_reason_;
    record.metrics_partial = metrics_checkpoint_gap_ || metrics_legacy_resume_;
    if (metrics_legacy_resume_) {
        record.metrics_partial_reason = "not_checkpointed";
        record.emit_exact_counters = false;
        record.emit_available_counters = false;
        record.emit_goal_started = false;
        record.emit_wall_clock = false;
    } else if (metrics_checkpoint_gap_) {
        record.metrics_partial_reason = "checkpoint_gap";
        record.emit_exact_counters = false;
        record.emit_available_counters = true;
        record.emit_goal_started = true;
        record.emit_wall_clock = false;
        record.goal_started_at_ms = goal_started_at_ms_;
        record.planning_time_ms = metrics.planning_time_ms;
        record.retrieval_time_ms = metrics.retrieval_time_ms;
        record.llm_synthesis_time_ms = metrics.llm_synthesis_time_ms;
        record.retrieved_chunk_count = metrics.retrieved_chunk_count;
        record.total_tokens = metrics.total_tokens;
        record.prompt_tokens = metrics.prompt_tokens;
        record.completion_tokens = metrics.completion_tokens;
        record.planning_tokens = metrics.planning_tokens;
        record.synthesis_tokens = std::max<std::int64_t>(0, metrics.total_tokens - metrics.planning_tokens);
        record.synthesis_prompt_chars = metrics.synthesis_prompt_chars;
        record.c64_window_id = c64_window_id_;
        record.c64_protocol_version = c64_protocol_version_;
        record.c64_metric_schema_version = c64_metric_schema_version_;
        record.c64_environment_schema_version = c64_environment_schema_version_;
        record.c64_cohort_fingerprint = c64_cohort_fingerprint_;
    } else {
        record.emit_exact_counters = true;
        record.emit_available_counters = false;
        record.emit_goal_started = true;
        record.emit_wall_clock = true;
        record.goal_started_at_ms =
            goal_started_at_ms_ > 0 ? goal_started_at_ms_ : current_plan_.created_at_ms;
        record.total_wall_clock_ms =
            record.goal_started_at_ms > 0 ? finished - record.goal_started_at_ms : 0;
        record.planning_time_ms = metrics.planning_time_ms;
        record.retrieval_time_ms = metrics.retrieval_time_ms;
        record.llm_synthesis_time_ms = metrics.llm_synthesis_time_ms;
        record.retrieved_chunk_count = metrics.retrieved_chunk_count;
        record.grag_alpha = metrics.grag_alpha;
        record.grag_routing_mode = metrics.grag_routing_mode;
        record.total_tokens = metrics.total_tokens;
        record.prompt_tokens = metrics.prompt_tokens;
        record.completion_tokens = metrics.completion_tokens;
        record.planning_tokens = metrics.planning_tokens;
        record.synthesis_tokens = std::max<std::int64_t>(0, metrics.total_tokens - metrics.planning_tokens);
        record.synthesis_prompt_chars = metrics.synthesis_prompt_chars;
        record.synthesis_context_truncated = metrics.synthesis_context_truncated;
        record.synthesis_output_incomplete = metrics.synthesis_output_incomplete;
        record.c64_window_id = c64_window_id_;
        record.c64_protocol_version = c64_protocol_version_;
        record.c64_metric_schema_version = c64_metric_schema_version_;
        record.c64_environment_schema_version = c64_environment_schema_version_;
        record.c64_cohort_fingerprint = c64_cohort_fingerprint_;
    }
    record.plan_origin = Thoth::normalizePlanOrigin(current_plan_.plan_origin);
    record.learning_eligible = Thoth::learningEligibleOrigin(record.plan_origin);
    for (const auto& step : current_plan_.steps) {
        record.step_ids.push_back(step.step_id);
        if (record.retrieval_query.empty() && step.type == StepType::RETRIEVAL
            && step.payload.is_object() && step.payload.contains("query")
            && step.payload["query"].is_string()) {
            record.retrieval_query = step.payload["query"].get<std::string>();
        }
    }
    if (!benchmark_attribution_.empty()) {
        record.run_id = benchmark_attribution_.run_id;
        record.env_hash = benchmark_attribution_.env_hash;
    }
    if (!metrics_legacy_resume_) {
        record.c64_window_id = c64_window_id_;
        record.c64_protocol_version = c64_protocol_version_;
        record.c64_metric_schema_version = c64_metric_schema_version_;
        record.c64_environment_schema_version = c64_environment_schema_version_;
        record.c64_cohort_fingerprint = c64_cohort_fingerprint_;
    }

    nlohmann::json payload = CognitiveMetricsLogger::toJson(record);
    payload["metrics_id"] = current_plan_.plan_id;
    return payload;
}

bool ExecutiveController::flush_cognitive_metrics_outbox_unlocked() {
    if (!memory_) return false;
    const char* inject = std::getenv("THOTH_INJECT_METRICS_FLUSH");
    const std::string mode = inject ? inject : "";
    const auto pending = memory_->pendingCognitiveMetrics();
    for (const auto& row : pending) {
        if (mode == "before_append") return false;
        nlohmann::json payload;
        try {
            payload = nlohmann::json::parse(row.payload_json);
        } catch (...) {
            std::cerr << "[ExecutiveController] cognitive metrics outbox payload is not JSON; "
                         "left unflushed\n";
            return false;
        }
        if (!payload.is_object() || !payload.contains("metrics_id") || !payload["metrics_id"].is_string()
            || payload["metrics_id"].get<std::string>() != row.metrics_id) {
            std::cerr << "[ExecutiveController] cognitive metrics outbox metrics_id mismatch; "
                         "left unflushed\n";
            return false;
        }
        if (!CognitiveMetricsLogger::instance().appendIfNotDelivered(row.metrics_id, payload)) return false;
        if (mode == "after_append") return false;
        if (mode == "kill_after_append") {
            ::raise(SIGKILL);
        }
        if (!memory_->markCognitiveMetricsFlushed(row.metrics_id)) return false;
    }
    return true;
}

void ExecutiveController::emit_goal_cognitive_metrics_unlocked(const std::string& outcome,
                                                               float trajectory_score) {
    if (current_plan_.plan_id.empty() || cognitive_metrics_emitted_) {
        return;
    }
    const nlohmann::json payload = goal_cognitive_metrics_payload_unlocked(outcome, trajectory_score);
    if (memory_) {
        if (!memory_->commitCognitiveMetrics(current_plan_.plan_id, payload.dump())) return;
        if (!flush_cognitive_metrics_outbox_unlocked()) return;
    } else if (!CognitiveMetricsLogger::instance().appendStoredRecord(payload)) {
        return;
    }
    cognitive_metrics_emitted_ = true;
    StructuredLogger::instance().log(LogLevel::Info,
                                     "controller",
                                     "GOAL_COGNITIVE_METRICS",
                                     "Per-goal cognitive metrics recorded",
                                     payload);
}

namespace {

int countStepsFromOutline(const std::string& outline) {
    try {
        auto j = nlohmann::json::parse(outline);
        if (j.contains("steps") && j["steps"].is_array()) {
            return static_cast<int>(j["steps"].size());
        }
    } catch (...) {
    }
    return 0;
}

std::string truncateOutline(const std::string& outline) {
    if (outline.size() <= Thoth::PlanReuse::kOutlineMaxChars) return outline;
    return outline.substr(0, Thoth::PlanReuse::kOutlineMaxChars) + "...";
}

nlohmann::json pastPlansToJson(const std::vector<Memory::PastPlanRecord>& plans) {
    nlohmann::json arr = nlohmann::json::array();
    for (const auto& p : plans) {
        arr.push_back({
            {"plan_id", p.plan_id},
            {"goal", p.goal},
            {"success_score", p.success_score},
            {"step_count", countStepsFromOutline(p.outline)},
            {"outline_preview", truncateOutline(p.outline)},
            {"plan_origin", Thoth::normalizePlanOrigin(p.plan_origin)},
            {"learning_eligible", Thoth::learningEligibleOrigin(p.plan_origin)}
        });
    }
    return arr;
}

} // namespace

std::string ExecutiveController::build_plan_reuse_context(const std::vector<Memory::PastPlanRecord>& plans) const {
    std::ostringstream oss;
    bool any = false;
    for (const auto& p : plans) {
        if (!Thoth::learningEligibleOrigin(p.plan_origin)) {
            continue;
        }
        if (!any) {
            oss << "\n\n[RELEVANT PAST APPROACHES — similar goals, prior success >= "
                << Thoth::PlanReuse::kMinSuccessScore << "]\n";
            any = true;
        }
        oss << "- Plan ID: " << p.plan_id << "\n";
        oss << "  Outline: " << Thoth::sanitizePlanOutline(p.outline) << "\n";
        oss << "  Goal: " << Thoth::cleanGoalForStorage(p.goal) << "\n";
        oss << "  Success: " << std::fixed << std::setprecision(2) << p.success_score;
        oss << " | Steps: " << countStepsFromOutline(p.outline) << "\n";
    }
    return oss.str();
}

nlohmann::json ExecutiveController::log_plan_reuse_injection(
    const std::vector<Memory::PastPlanRecord>& plans,
    const std::string& source) {
    nlohmann::json meta = {
        {"source", source},
        {"plan_count", plans.size()},
        {"min_success_score", Thoth::PlanReuse::kMinSuccessScore},
        {"success_boost_threshold", Thoth::PlanReuse::kSuccessBoostThreshold},
        {"success_boost", Thoth::PlanReuse::kSuccessBoost},
        {"retrieve_limit", Thoth::PlanReuse::kDefaultRetrieveLimit},
        {"plans", pastPlansToJson(plans)}
    };

    StructuredLogger::instance().log(
        LogLevel::Info,
        "executive",
        "PLAN_REUSE_INJECTION",
        "Injected similar past plans into planner context",
        meta,
        "",
        session_id_);

    return meta;
}

nlohmann::json ExecutiveController::log_reflection_replan(float score, int reflection_cycle) {
    nlohmann::json meta = {
        {"trajectory_score", score},
        {"reflection_threshold", Thoth::Reflection::kScoreThreshold},
        {"reflection_cycle", reflection_cycle},
        {"max_reflections", max_reflections_},
        {"plan_id", current_plan_.plan_id}
    };

    StructuredLogger::instance().log(
        LogLevel::Info,
        "executive",
        "REFLECTION_REPLAN",
        "Low trajectory score triggered reflection replan",
        meta,
        "",
        session_id_);

    return meta;
}

nlohmann::json ExecutiveController::log_plan_history_persisted(float success_score, const Memory::PastPlanRecord& past_record) {
    nlohmann::json meta = {
        {"plan_id", past_record.plan_id},
        {"success_score", success_score},
        {"failure_count", past_record.failure_count},
        {"duration_ms", past_record.duration_ms},
        {"storage_targets", nlohmann::json::array({"past_plans", "cognate_plans", "trajectories"})},
        {"past_plans_table", "past_plans"},
        {"cognate_plans_table", "cognate_plans"},
        {"embedding_version", 2},
        {"min_success_for_reuse", Thoth::PlanReuse::kMinSuccessScore},
        {"plan_origin", Thoth::normalizePlanOrigin(past_record.plan_origin)},
        {"learning_eligible", Thoth::learningEligibleOrigin(past_record.plan_origin)},
        {"trajectory_score", success_score}
    };

    StructuredLogger::instance().log(
        LogLevel::Info,
        "executive",
        "PLAN_HISTORY_STORED",
        "Persisted completed plan to past_plans and cognate_plans",
        meta,
        "",
        session_id_);

    return meta;
}

} // namespace Thoth
