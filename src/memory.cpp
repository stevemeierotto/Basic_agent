#include "../include/memory.h"
#include "../include/experience_evaluation.h"
#include "../include/experience_provenance.h"
#include "../include/grag_scorer.h"
#include "../include/plan_reuse_config.h"
#include "../include/planner_injection_config.h"
#include "../include/sqlite_memory_repository.h"
#include "../include/memory_consolidation_config.h"
#include "../include/embedding_engine.h"
#include "../include/llm_interface.h"
#include "../include/clock.h"
#include "../include/decision_trace.h"
#include "../include/file_handler.h"
#include "../include/generation_call.h"
#include "../include/generation_call_log.h"
#include "../include/trajectory.h"
#include <iostream>
#include <algorithm>
#include <ctime>
#include <chrono>
#include <cstdlib>
#include <filesystem>

using json = nlohmann::json;

namespace fs = std::filesystem;

Memory::Memory(const Config& config)
    : config_(&config),
      clock_(Thoth::makeSystemClock()) {
    FileHandler fh;
    const std::string dbPath =
        (fs::path(fh.getAgentWorkspacePath()) / "memory.db").string();
    repo = Thoth::MemoryRepositoryFactory::createRepository(config, dbPath);
    
    if (!repo) {
        std::cerr << "[Memory] CRITICAL: Failed to initialize repository backend.\n";
    } else if (config_) {
        const auto policy = Thoth::PruningPolicy::fromConfig(*config_);
        pruner = std::make_unique<Thoth::MemoryPruner>(*repo, policy, nullptr, nullptr, clock_);
    }

    // Phase 4: Embedding Migration
    migrateEmbeddings();
    
    // Phase 7.7: Load index
    loadTrajectoryIndex();
}

Memory::~Memory() = default;

void Memory::setActiveSessionId(const std::string& sessionId) {
    if (sessionId.empty()) {
        return;
    }
    {
        std::unique_lock lock(mtx);
        activeSessionId = sessionId;
    }
    onSessionActivated(sessionId);
}

void Memory::onSessionActivated(const std::string& sessionId) {
    if (!pruner) {
        return;
    }

    // Activating a session is a deliberate state change; give consolidation a
    // fresh attempt even if it had backed off after earlier failures.
    pruner->resetConsolidationBackoff(sessionId);

    bool markedStale = false;
    {
        std::shared_lock lock(mtx);
        markedStale = stale_session_ids_.count(sessionId) > 0;
    }

    const auto decision = pruner->evaluatePolicy(sessionId);
    if (!markedStale && !decision.shouldConsolidate()) {
        return;
    }

    consolidateIfNeeded(sessionId);

    {
        std::unique_lock lock(mtx);
        stale_session_ids_.erase(sessionId);
    }
}

std::string Memory::getActiveSessionId() const {
    std::shared_lock lock(mtx);
    return activeSessionId;
}

void Memory::migrateEmbeddings() {
    std::unique_lock lock(mtx);
    if (!repo) return;

    // Check current version
    std::string current_v_str = repo->getMeta("embedding_schema_version");
    int current_v = current_v_str.empty() ? 1 : std::stoi(current_v_str);

    if (current_v < 2) {
        std::cout << "[Memory] Phase 4: Migrating embedding schema from v1 to v2...\n";
        repo->clearPlanEmbeddings(1);
        repo->setMeta("embedding_schema_version", "2");
        std::cout << "[Memory] Migration complete. All v1 embeddings invalidated.\n";
    }
}

int64_t Memory::currentTimeMs() const {
    return clock_ ? clock_->nowMs() : Thoth::makeSystemClock()->nowMs();
}

void Memory::addMessage(const std::string& role, const std::string& content) {
    addMessageWithTimestamp(role, content, 0, true);
}

void Memory::addMessageWithTimestamp(const std::string& role,
                                     const std::string& content,
                                     int64_t timestamp_ms,
                                     bool triggerConsolidation) {
    std::string sessionForConsolidate;
    {
        std::unique_lock lock(mtx);
        if (!repo) return;

        repo->createSession(activeSessionId, currentTimeMs());

        Thoth::MessageRecord msg;
        msg.role = role;
        msg.content = content;
        msg.timestamp_ms = timestamp_ms > 0 ? timestamp_ms : currentTimeMs();

        repo->appendMessage(activeSessionId, msg);
        if (triggerConsolidation) {
            sessionForConsolidate = activeSessionId;
        }
    }

    if (!sessionForConsolidate.empty()) {
        consolidateIfNeeded(sessionForConsolidate);
    }
}

void Memory::loadConversation(const std::vector<TimedMessage>& messages,
                              const std::string& summary) {
    clear();
    for (const auto& message : messages) {
        addMessageWithTimestamp(message.role, message.content, message.timestamp_ms, false);
    }
    if (!summary.empty()) {
        updateSummary("Imported context", summary);
    }
    std::string sessionId;
    {
        std::shared_lock lock(mtx);
        sessionId = activeSessionId;
    }
    if (!sessionId.empty()) {
        consolidateIfNeeded(sessionId);
    }
}

std::vector<json> Memory::getConversation() const {
    std::shared_lock lock(mtx);
    if (!repo) return {};
    auto messages = repo->getMessages(activeSessionId);
    std::vector<json> result;
    for (const auto& m : messages) {
        result.push_back({{"role", m.role}, {"content", m.content}});
    }
    return result;
}

std::vector<Memory::TimedMessage> Memory::getTimedMessages(const std::string& sessionId) const {
    std::shared_lock lock(mtx);
    if (!repo) {
        return {};
    }
    std::vector<TimedMessage> result;
    for (const auto& record : repo->getMessages(sessionId)) {
        result.push_back({record.role, record.content, record.timestamp_ms});
    }
    return result;
}

std::string Memory::getSummaryForSession(const std::string& sessionId,
                                         bool useExtended) const {
    std::shared_lock lock(mtx);
    if (!repo) {
        return {};
    }
    return repo->getSummary(sessionId, useExtended ? "extended" : "short");
}

void Memory::clear() {
    std::unique_lock lock(mtx);
    if (repo) repo->clearMessages(activeSessionId);
}

std::vector<Memory::CognateTrajectoryRecord> Memory::retrieveSimilarTrajectories(
    const std::vector<float>& target_embedding,
    int limit,
    const std::string& live_embedding_compat_id) const {
    std::shared_lock lock(mtx);
    if (!repo || target_embedding.empty() || live_embedding_compat_id.empty()) return {};

    std::vector<std::pair<std::string, float>> ranked_ids;

    for (const auto& entry : trajectory_index_) {
        if (entry.goal_embedding.empty()) continue;
        if (entry.goal_embedding.size() != target_embedding.size()) continue;
        if (!EmbeddingEngine::compatibilityIdsEqual(entry.embedding_compat_id,
                                                    live_embedding_compat_id)) {
            continue;
        }
        // Boost successful plans
        float score = GragScorer::cosine_similarity(target_embedding, entry.goal_embedding);
        if (entry.success_score >= 0.8f) score += 0.1f;
        
        ranked_ids.push_back({entry.trajectory_id, score});
    }

    std::sort(ranked_ids.begin(), ranked_ids.end(), [](const auto& a, const auto& b) {
        return a.second > b.second;
    });

    std::vector<CognateTrajectoryRecord> results;
    for (const auto& ranked : ranked_ids) {
        if (ranked.second < Thoth::PlannerTrajectory::kMinSimilarityFloor) {
            break;
        }
        const auto indexed = std::find_if(trajectory_index_.begin(), trajectory_index_.end(),
            [&](const TrajectoryIndexEntry& entry) { return entry.trajectory_id == ranked.first; });
        if (indexed == trajectory_index_.end() || !Thoth::learningEligibleOrigin(indexed->plan_origin)) {
            continue;
        }
        auto t = repo->loadTrajectory(ranked.first);
        if (!t || !Thoth::learningEligibleOrigin(t->plan_origin)) {
            continue;
        }
        results.push_back(std::move(*t));
        if (static_cast<int>(results.size()) >= limit) {
            break;
        }
    }

    return results;
}

void Memory::processMemoryAging() {
    std::unique_lock lock(mtx);
    applyAgingLocked(false, nullptr, nullptr);
}

bool Memory::applyAgingLocked(bool transactional,
                              const Thoth::MemoryRepository::ActivePlanRecord* marker,
                              const std::string* metrics_payload) {
    if (!repo) return false;
    if (transactional && !repo->beginTransaction()) return false;

    int64_t now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::system_clock::now().time_since_epoch()).count();

    constexpr int64_t ONE_DAY_MS = 1000LL * 60 * 60 * 24;
    const int64_t THIRTY_DAYS_MS = 30LL * ONE_DAY_MS;

    struct TierChange {
        size_t index = 0;
        int tier = 0;
    };
    std::vector<TierChange> pending_tiers;
    bool index_changed = false;
    bool ok = true;

    for (size_t i = 0; i < trajectory_index_.size(); ++i) {
        auto& entry = trajectory_index_[i];
        const int old_tier = entry.tier;
        const int64_t age = now_ms - entry.created_at;
        int new_tier = TIER_COLD;
        if (age < ONE_DAY_MS) {
            new_tier = TIER_HOT;
        } else if (entry.success_score >= 0.8f || entry.usage_count > 5) {
            new_tier = TIER_WARM;
        }
        if (new_tier == old_tier) continue;
        index_changed = true;
        auto traj = repo->loadTrajectory(entry.trajectory_id);
        if (!traj) continue;
        traj->tier = new_tier;
        if (transactional) {
            if (!repo->saveTrajectory(*traj)) {
                ok = false;
                break;
            }
            pending_tiers.push_back(TierChange{i, new_tier});
        } else {
            entry.tier = new_tier;
            repo->saveTrajectory(*traj);
        }
    }

    if (ok) {
        auto edges = repo->getAllEdges();
        for (auto& edge : edges) {
            edge.weight *= 0.995f;
            if (now_ms - edge.last_used_ms > THIRTY_DAYS_MS) {
                edge.weight *= 0.97f;
            }
            if (edge.weight < 0.02f) {
                if (transactional) {
                    if (!repo->deleteEdge(edge.from_id, edge.to_id)) {
                        ok = false;
                        break;
                    }
                } else {
                    repo->deleteEdge(edge.from_id, edge.to_id);
                }
            } else if (transactional) {
                if (!repo->addEdge(edge)) {
                    ok = false;
                    break;
                }
            } else {
                repo->addEdge(edge);
            }
        }
    }

    if (ok && marker && !repo->storeActivePlan(*marker)) {
        ok = false;
    }
    if (ok && marker && metrics_payload && !metrics_payload->empty()
        && !repo->enqueueCognitiveMetrics(marker->plan_id, *metrics_payload)) {
        ok = false;
    }
    if (ok && transactional) {
        if (const char* env = std::getenv("THOTH_INJECT_AGING_COMMIT_FAIL")) {
            if (std::string(env) == "1") ok = false;
        }
    }

    if (transactional) {
        if (!ok) {
            repo->rollback();
            return false;
        }
        if (!repo->commit()) return false;
        for (const auto& change : pending_tiers) {
            trajectory_index_[change.index].tier = change.tier;
        }
    }

    if (index_changed && ok) {
        std::cout << "[Memory] Aging process completed. Tiers updated.\n";
    }
    return ok;
}

bool Memory::commitReinforcedPlan(const std::vector<Edge>& edges,
                                  const Thoth::MemoryRepository::ActivePlanRecord& plan) {
    std::unique_lock lock(mtx);
    if (!repo) return false;
    if (!repo->beginTransaction()) return false;
    for (const auto& edge : edges) {
        if (!repo->addEdge(edge)) {
            repo->rollback();
            return false;
        }
    }
    if (!repo->storeActivePlan(plan)) {
        repo->rollback();
        return false;
    }
    if (const char* env = std::getenv("THOTH_INJECT_GRAPH_COMMIT_FAIL")) {
        if (std::string(env) == "1") {
            repo->rollback();
            return false;
        }
    }
    if (!repo->commit()) return false;
    return true;
}

bool Memory::commitContinuationHandoff(
    const Thoth::MemoryRepository::ActivePlanRecord& successor,
    const std::string& predecessor_plan_id,
    const CognatePlanRecord* successor_cognate) {
    std::unique_lock lock(mtx);
    if (!repo || successor.plan_id.empty()) return false;

    if (fail_next_continuation_handoff_before_store_) {
        fail_next_continuation_handoff_before_store_ = false;
        return false;
    }
    // Honor the same store-fail budget used by Memory::storeActivePlan.
    if (fail_next_active_plan_store_count_ > 0) {
        --fail_next_active_plan_store_count_;
        return false;
    }

    if (!repo->beginTransaction()) return false;
    if (!repo->storeActivePlan(successor)) {
        repo->rollback();
        return false;
    }
    if (fail_next_continuation_handoff_after_store_) {
        // Simulate interruption after successor write, before retire/commit.
        fail_next_continuation_handoff_after_store_ = false;
        repo->rollback();
        return false;
    }
    if (!predecessor_plan_id.empty() && predecessor_plan_id != successor.plan_id) {
        if (!repo->deleteActivePlan(predecessor_plan_id)) {
            repo->rollback();
            return false;
        }
    }
    if (successor_cognate) {
        if (!repo->saveCognatePlan(*successor_cognate)) {
            repo->rollback();
            return false;
        }
    }
    if (!repo->commit()) return false;
    return true;
}

bool Memory::commitHistoryStoreAging(const Thoth::MemoryRepository::ActivePlanRecord& plan,
                                     const std::string* metrics_payload) {
    std::unique_lock lock(mtx);
    return applyAgingLocked(true, &plan, metrics_payload);
}

bool Memory::commitCognitiveMetrics(const std::string& plan_id, const std::string& payload_json) {
    std::unique_lock lock(mtx);
    if (!repo || plan_id.empty() || payload_json.empty()) return false;
    if (!repo->beginTransaction()) return false;
    if (!repo->enqueueCognitiveMetrics(plan_id, payload_json)) {
        repo->rollback();
        return false;
    }
    return repo->commit();
}

std::vector<Thoth::MemoryRepository::CognitiveMetricsOutboxRow> Memory::pendingCognitiveMetrics() {
    std::unique_lock lock(mtx);
    if (!repo) return {};
    return repo->pendingCognitiveMetrics();
}

bool Memory::markCognitiveMetricsFlushed(const std::string& metrics_id) {
    std::unique_lock lock(mtx);
    if (!repo) return false;
    return repo->markCognitiveMetricsFlushed(metrics_id);
}

void Memory::loadTrajectoryIndex() {
    std::unique_lock lock(mtx);
    if (!repo) return;

    trajectory_index_.clear();
    auto all = repo->getAllTrajectories();
    for (const auto& t : all) {
        TrajectoryIndexEntry entry;
        entry.trajectory_id = t.trajectory_id;
        entry.goal_embedding = t.embedding;
        entry.success_score = t.success_score;
        entry.created_at = t.created_at;
        entry.usage_count = t.usage_count;
        entry.tier = t.tier;
        entry.plan_origin = t.plan_origin;
        entry.embedding_compat_id = t.embedding.empty() ? std::string() : t.embedding_compat_id;
        trajectory_index_.push_back(std::move(entry));
    }
}

void Memory::updateTrajectoryIndex(const CognateTrajectoryRecord& record) {
    std::unique_lock lock(mtx);
    
    // Find existing or add new
    auto it = std::find_if(trajectory_index_.begin(), trajectory_index_.end(), [&](const auto& e) {
        return e.trajectory_id == record.trajectory_id;
    });

    const std::string pin =
        record.embedding.empty() ? std::string() : record.embedding_compat_id;
    if (it != trajectory_index_.end()) {
        it->goal_embedding = record.embedding;
        it->success_score = record.success_score;
        it->usage_count = record.usage_count;
        it->tier = record.tier;
        it->plan_origin = record.plan_origin;
        it->embedding_compat_id = pin;
    } else {
        TrajectoryIndexEntry entry;
        entry.trajectory_id = record.trajectory_id;
        entry.goal_embedding = record.embedding;
        entry.success_score = record.success_score;
        entry.created_at = record.created_at;
        entry.usage_count = record.usage_count;
        entry.tier = record.tier;
        entry.plan_origin = record.plan_origin;
        entry.embedding_compat_id = pin;
        trajectory_index_.push_back(std::move(entry));
    }
}

std::vector<Memory::TrajectoryIndexEntry> Memory::getTrajectoryIndex() const {
    std::shared_lock lock(mtx);
    return trajectory_index_;
}

void Memory::addNode(const Node& node) {
    std::unique_lock lock(mtx);
    if (repo) repo->addNode(node);
}

void Memory::addEdge(const Edge& edge) {
    std::unique_lock lock(mtx);
    if (repo) repo->addEdge(edge);
}

std::vector<Memory::Node> Memory::getNodesByType(const std::string& type) const {
    std::shared_lock lock(mtx);
    if (!repo) return {};
    return repo->getNodesByType(type);
}

std::vector<Memory::Edge> Memory::getEdgesFrom(const std::string& nodeId) const {
    std::shared_lock lock(mtx);
    if (!repo) return {};
    return repo->getEdgesFrom(nodeId);
}

Memory::GraphStatistics Memory::getGraphStatistics() const {
    std::shared_lock lock(mtx);
    if (!repo) return {};
    return repo->getGraphStatistics();
}

std::string Memory::calculateContentHash(const std::string& text) {
    std::size_t h = std::hash<std::string>{}(text);
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%zx", h);
    return std::string(buf);
}

void Memory::storeEpisodeStep(const EpisodeStepRecord& step) {
    std::unique_lock lock(mtx);
    if (repo) repo->storeEpisodeStep(step);
}

Thoth::MemoryRepository::EpisodeIdentityReport Memory::inspectEpisodeIdentity() const {
    std::shared_lock lock(mtx);
    if (!repo) return {};
    return repo->inspectEpisodeIdentity();
}

bool Memory::commitStepCheckpoint(
    const Thoth::MemoryRepository::ActivePlanRecord& plan,
    const std::optional<Thoth::MemoryRepository::CognatePlanRecord>& cognate,
    const std::optional<EpisodeStepRecord>& episode,
    const std::optional<Thoth::Cm1SnapshotRecord>& cm1_snapshot,
    const std::optional<Thoth::Cm1AnswerVersionRecord>& cm1_answer,
    const std::optional<Thoth::Cm1BreadthEstimate>& cm1_breadth) {
    std::unique_lock lock(mtx);
    if (!repo) return false;
    return repo->commitStepCheckpoint(plan, cognate, episode, cm1_snapshot, cm1_answer, cm1_breadth);
}

bool Memory::insertCm1Snapshot(const Thoth::Cm1SnapshotRecord& record) {
    std::unique_lock lock(mtx);
    if (!repo) return false;
    return repo->insertCm1Snapshot(record);
}

std::optional<Thoth::Cm1SnapshotRecord> Memory::loadCm1Snapshot(const std::string& snapshot_id) const {
    std::shared_lock lock(mtx);
    if (!repo) return std::nullopt;
    return repo->loadCm1Snapshot(snapshot_id);
}

std::vector<Thoth::Cm1SnapshotRecord> Memory::listCm1SnapshotsForPlan(
    const std::string& plan_id) const {
    std::shared_lock lock(mtx);
    if (!repo) return {};
    return repo->listCm1SnapshotsForPlan(plan_id);
}

bool Memory::insertCm1AnswerVersion(const Thoth::Cm1AnswerVersionRecord& record) {
    std::unique_lock lock(mtx);
    if (!repo) return false;
    return repo->insertCm1AnswerVersion(record);
}

std::optional<Thoth::Cm1AnswerVersionRecord> Memory::loadCm1AnswerVersion(
    const std::string& answer_id) const {
    std::shared_lock lock(mtx);
    if (!repo) return std::nullopt;
    return repo->loadCm1AnswerVersion(answer_id);
}

bool Memory::insertCm1BreadthEstimate(const Thoth::Cm1BreadthEstimate& record) {
    std::unique_lock lock(mtx);
    if (!repo) return false;
    return repo->insertCm1BreadthEstimate(record);
}

std::optional<Thoth::Cm1BreadthEstimate> Memory::loadCm1BreadthEstimate(
    const std::string& estimate_id) const {
    std::shared_lock lock(mtx);
    if (!repo) return std::nullopt;
    return repo->loadCm1BreadthEstimate(estimate_id);
}

bool Memory::insertCm1EvidenceJudgment(const Thoth::Cm1EvidenceJudgmentRecord& record) {
    std::unique_lock lock(mtx);
    if (!repo) return false;
    return repo->insertCm1EvidenceJudgment(record);
}

std::optional<Thoth::Cm1EvidenceJudgmentRecord> Memory::loadCm1EvidenceJudgment(
    const std::string& judgment_id) const {
    std::shared_lock lock(mtx);
    if (!repo) return std::nullopt;
    return repo->loadCm1EvidenceJudgment(judgment_id);
}

Thoth::Cm1UserFeedbackDraft Memory::submitCm1UserFeedback(
    const Thoth::Cm1FeedbackSubmission& submission, std::int64_t created_at_ms) {
    std::unique_lock lock(mtx);
    Thoth::Cm1UserFeedbackDraft rejected;
    rejected.message = "Memory repository is unavailable.";
    if (!repo) return rejected;
    const auto answer = repo->loadCm1AnswerVersion(submission.answer_id);
    const auto latest = repo->latestCm1UserFeedback(submission.answer_id);
    const auto draft = Thoth::prepareCm1UserFeedback(
        answer ? &*answer : nullptr,
        latest ? &*latest : nullptr,
        submission,
        created_at_ms);
    if (draft.disposition != Thoth::Cm1RecordDisposition::Insert) {
        return draft;
    }

    const std::string traj_id =
        answer && !answer->plan_id.empty() ? ("traj-" + answer->plan_id) : std::string();
    auto traj = traj_id.empty() ? std::nullopt : repo->loadTrajectory(traj_id);

    // Traj absent: CM1-only path (durable SoR for raw feedback; reconcile later).
    if (!traj) {
        if (!repo->insertCm1UserFeedback(draft.record)) {
            Thoth::Cm1UserFeedbackDraft failed;
            failed.message = "Feedback could not be stored.";
            return failed;
        }
        return draft;
    }

    nlohmann::json traj_json;
    try {
        traj_json = nlohmann::json::parse(traj->trajectory_json);
    } catch (...) {
        Thoth::Cm1UserFeedbackDraft failed;
        failed.message = "Trajectory JSON could not be parsed for evaluation merge.";
        return failed;
    }
    Thoth::Trajectory parsed = Thoth::Trajectory::from_json(traj_json);
    nlohmann::json capture =
        parsed.capture_present && parsed.capture.is_object() ? parsed.capture
                                                             : nlohmann::json::object();
    const auto outcome =
        Thoth::ExperienceEvaluation::outcomeFromUserFeedback(draft.record, created_at_ms);
    // Learning value is not auto-assigned from CM1; autonomous reevaluation does that.
    Thoth::ExperienceEvaluation::AxisUpdate no_learning;
    const std::string evidence_key = "feedback:" + draft.record.feedback_id;
    Thoth::ExperienceEvaluation::mergeEvaluationUpdate(
        capture,
        "cm1_user_feedback",
        evidence_key,
        "cm1_bridge",
        outcome,
        no_learning,
        nlohmann::json::array({{{"type", "feedback_id"}, {"id", draft.record.feedback_id}}}),
        created_at_ms);
    parsed.capture = std::move(capture);
    parsed.capture_present = true;
    traj->trajectory_json = parsed.to_json().dump();
    // Preserve mechanical score and aging columns from the loaded row.

    if (!repo->beginTransaction()) {
        Thoth::Cm1UserFeedbackDraft failed;
        failed.message = "Feedback could not be stored.";
        return failed;
    }
    if (!repo->insertCm1UserFeedback(draft.record)) {
        repo->rollback();
        Thoth::Cm1UserFeedbackDraft failed;
        failed.message = "Feedback could not be stored.";
        return failed;
    }
    const bool force_fail = fail_next_trajectory_save_for_tests_;
    if (force_fail) fail_next_trajectory_save_for_tests_ = false;
    if (force_fail || !repo->saveTrajectory(*traj)) {
        repo->rollback();
        Thoth::Cm1UserFeedbackDraft failed;
        failed.message = "Feedback could not be stored.";
        return failed;
    }
    if (!repo->commit()) {
        Thoth::Cm1UserFeedbackDraft failed;
        failed.message = "Feedback could not be stored.";
        return failed;
    }
    const CognateTrajectoryRecord indexed = *traj;
    lock.unlock();
    updateTrajectoryIndex(indexed);
    return draft;
}

std::optional<Thoth::Cm1UserFeedback> Memory::latestCm1UserFeedback(
    const std::string& answer_id) const {
    std::shared_lock lock(mtx);
    if (!repo) return std::nullopt;
    return repo->latestCm1UserFeedback(answer_id);
}

std::vector<Thoth::Cm1UserFeedback> Memory::listCm1UserFeedback(
    const std::string& answer_id) const {
    std::shared_lock lock(mtx);
    if (!repo) return {};
    return repo->listCm1UserFeedback(answer_id);
}

Thoth::Cm1VerifiedLabelDraft Memory::submitCm1VerifiedLabel(
    const Thoth::Cm1VerifiedLabelSubmission& submission, std::int64_t created_at_ms) {
    std::unique_lock lock(mtx);
    Thoth::Cm1VerifiedLabelDraft rejected;
    rejected.message = "Memory repository is unavailable.";
    if (!repo) return rejected;
    const auto answer = repo->loadCm1AnswerVersion(submission.answer_id);
    const auto latest = repo->latestCm1VerifiedLabel(submission.answer_id, submission.protocol_id);
    const auto draft = Thoth::prepareCm1VerifiedLabel(
        answer ? &*answer : nullptr,
        latest ? &*latest : nullptr,
        submission,
        created_at_ms);
    if (draft.disposition != Thoth::Cm1RecordDisposition::Insert) {
        return draft;
    }

    const std::string traj_id =
        answer && !answer->plan_id.empty() ? ("traj-" + answer->plan_id) : std::string();
    auto traj = traj_id.empty() ? std::nullopt : repo->loadTrajectory(traj_id);

    if (!traj) {
        if (!repo->insertCm1VerifiedLabel(draft.record)) {
            Thoth::Cm1VerifiedLabelDraft failed;
            failed.message = "Verified label could not be stored.";
            return failed;
        }
        return draft;
    }

    nlohmann::json traj_json;
    try {
        traj_json = nlohmann::json::parse(traj->trajectory_json);
    } catch (...) {
        Thoth::Cm1VerifiedLabelDraft failed;
        failed.message = "Trajectory JSON could not be parsed for evaluation merge.";
        return failed;
    }
    Thoth::Trajectory parsed = Thoth::Trajectory::from_json(traj_json);
    nlohmann::json capture =
        parsed.capture_present && parsed.capture.is_object() ? parsed.capture
                                                             : nlohmann::json::object();
    const auto outcome =
        Thoth::ExperienceEvaluation::outcomeFromVerifiedLabel(draft.record, created_at_ms);
    Thoth::ExperienceEvaluation::AxisUpdate no_learning;
    const std::string evidence_key = "label:" + draft.record.label_id;
    Thoth::ExperienceEvaluation::mergeEvaluationUpdate(
        capture,
        "cm1_verified_label",
        evidence_key,
        "cm1_bridge",
        outcome,
        no_learning,
        nlohmann::json::array({{{"type", "label_id"}, {"id", draft.record.label_id}},
                               {{"type", "protocol_id"}, {"id", draft.record.protocol_id}}}),
        created_at_ms);
    parsed.capture = std::move(capture);
    parsed.capture_present = true;
    traj->trajectory_json = parsed.to_json().dump();

    if (!repo->beginTransaction()) {
        Thoth::Cm1VerifiedLabelDraft failed;
        failed.message = "Verified label could not be stored.";
        return failed;
    }
    if (!repo->insertCm1VerifiedLabel(draft.record)) {
        repo->rollback();
        Thoth::Cm1VerifiedLabelDraft failed;
        failed.message = "Verified label could not be stored.";
        return failed;
    }
    const bool force_fail = fail_next_trajectory_save_for_tests_;
    if (force_fail) fail_next_trajectory_save_for_tests_ = false;
    if (force_fail || !repo->saveTrajectory(*traj)) {
        repo->rollback();
        Thoth::Cm1VerifiedLabelDraft failed;
        failed.message = "Verified label could not be stored.";
        return failed;
    }
    if (!repo->commit()) {
        Thoth::Cm1VerifiedLabelDraft failed;
        failed.message = "Verified label could not be stored.";
        return failed;
    }
    const CognateTrajectoryRecord indexed = *traj;
    lock.unlock();
    updateTrajectoryIndex(indexed);
    return draft;
}

std::optional<Thoth::Cm1VerifiedLabel> Memory::latestCm1VerifiedLabel(
    const std::string& answer_id, const std::string& protocol_id) const {
    std::shared_lock lock(mtx);
    if (!repo) return std::nullopt;
    return repo->latestCm1VerifiedLabel(answer_id, protocol_id);
}

std::vector<Thoth::Cm1AnswerVersionRecord> Memory::listCm1AnswerVersionsForPlan(
    const std::string& plan_id) const {
    std::shared_lock lock(mtx);
    if (!repo) return {};
    return repo->listCm1AnswerVersionsForPlan(plan_id);
}

void Memory::failNextTrajectorySaveForTests() {
    std::unique_lock lock(mtx);
    fail_next_trajectory_save_for_tests_ = true;
}

void Memory::failNextActivePlanStoresForTests(int count) {
    std::unique_lock lock(mtx);
    fail_next_active_plan_store_count_ = std::max(0, count);
}

void Memory::failNextContinuationHandoffBeforeStoreForTests() {
    std::unique_lock lock(mtx);
    fail_next_continuation_handoff_before_store_ = true;
}

void Memory::failNextContinuationHandoffAfterSuccessorStoreForTests() {
    std::unique_lock lock(mtx);
    fail_next_continuation_handoff_after_store_ = true;
}

bool Memory::saveTrajectoryEvaluationJson(const std::string& trajectory_id,
                                          const std::string& trajectory_json) {
    std::unique_lock lock(mtx);
    if (!repo || trajectory_id.empty() || trajectory_json.empty()) return false;
    auto traj = repo->loadTrajectory(trajectory_id);
    if (!traj) return false;
    if (fail_next_trajectory_save_for_tests_) {
        fail_next_trajectory_save_for_tests_ = false;
        return false;
    }
    traj->trajectory_json = trajectory_json;
    if (!repo->saveTrajectory(*traj)) return false;
    const CognateTrajectoryRecord indexed = *traj;
    lock.unlock();
    updateTrajectoryIndex(indexed);
    return true;
}

bool Memory::reconcileTrajectoryEvaluationFromCm1(const std::string& plan_id) {
    std::unique_lock lock(mtx);
    if (!repo || plan_id.empty()) return false;
    const std::string traj_id = "traj-" + plan_id;
    auto traj = repo->loadTrajectory(traj_id);
    if (!traj) return true; // nothing to reconcile yet

    nlohmann::json traj_json;
    try {
        traj_json = nlohmann::json::parse(traj->trajectory_json);
    } catch (...) {
        return false;
    }
    Thoth::Trajectory parsed = Thoth::Trajectory::from_json(traj_json);
    nlohmann::json capture =
        parsed.capture_present && parsed.capture.is_object() ? parsed.capture
                                                             : nlohmann::json::object();
    bool changed = false;
    const auto answers = repo->listCm1AnswerVersionsForPlan(plan_id);
    for (const auto& answer : answers) {
        for (const auto& fb : repo->listCm1UserFeedback(answer.answer_id)) {
            const std::string evidence_key = "feedback:" + fb.feedback_id;
            if (Thoth::ExperienceEvaluation::historyHasEvidenceKey(
                    capture.contains("evaluation") ? capture["evaluation"] : nlohmann::json{},
                    evidence_key)) {
                continue;
            }
            const auto outcome =
                Thoth::ExperienceEvaluation::outcomeFromUserFeedback(fb, fb.created_at_ms);
            Thoth::ExperienceEvaluation::AxisUpdate no_learning;
            if (Thoth::ExperienceEvaluation::mergeEvaluationUpdate(
                    capture,
                    "reconcile",
                    evidence_key,
                    "cm1_bridge",
                    outcome,
                    no_learning,
                    nlohmann::json::array({{{"type", "feedback_id"}, {"id", fb.feedback_id}}}),
                    fb.created_at_ms)) {
                changed = true;
            }
        }
        for (const auto& label : repo->listCm1VerifiedLabels(answer.answer_id)) {
            const std::string evidence_key = "label:" + label.label_id;
            if (Thoth::ExperienceEvaluation::historyHasEvidenceKey(
                    capture.contains("evaluation") ? capture["evaluation"] : nlohmann::json{},
                    evidence_key)) {
                continue;
            }
            const auto outcome =
                Thoth::ExperienceEvaluation::outcomeFromVerifiedLabel(label, label.created_at_ms);
            Thoth::ExperienceEvaluation::AxisUpdate no_learning;
            if (Thoth::ExperienceEvaluation::mergeEvaluationUpdate(
                    capture,
                    "reconcile",
                    evidence_key,
                    "cm1_bridge",
                    outcome,
                    no_learning,
                    nlohmann::json::array({{{"type", "label_id"}, {"id", label.label_id}}}),
                    label.created_at_ms)) {
                changed = true;
            }
        }
    }
    if (!changed) return true;
    parsed.capture = std::move(capture);
    parsed.capture_present = true;
    traj->trajectory_json = parsed.to_json().dump();
    if (fail_next_trajectory_save_for_tests_) {
        fail_next_trajectory_save_for_tests_ = false;
        return false;
    }
    if (!repo->saveTrajectory(*traj)) return false;
    const CognateTrajectoryRecord indexed = *traj;
    lock.unlock();
    updateTrajectoryIndex(indexed);
    return true;
}

bool Memory::runPendingLearningReevaluations(const std::string& plan_id,
                                             LLMInterface* llm,
                                             const Config* config) {
    if (!llm || plan_id.empty()) return true;
    const std::string traj_id = "traj-" + plan_id;
    auto loaded = loadTrajectory(traj_id);
    if (!loaded) return true;

    nlohmann::json traj_json;
    try {
        traj_json = nlohmann::json::parse(loaded->trajectory_json);
    } catch (...) {
        return false;
    }
    nlohmann::json capture =
        traj_json.contains("capture") && traj_json["capture"].is_object()
            ? traj_json["capture"]
            : nlohmann::json::object();
    capture = Thoth::ExperienceEvaluation::ensureEvaluationObject(std::move(capture));
    auto& ev = capture["evaluation"];

    // Accumulated CM1 evidence from Memory (raw SoR), not only the triggering event.
    nlohmann::json accumulated = nlohmann::json::array();
    std::vector<std::string> pending_keys;
    {
        std::shared_lock lock(mtx);
        if (!repo) return false;
        for (const auto& answer : repo->listCm1AnswerVersionsForPlan(plan_id)) {
            for (const auto& fb : repo->listCm1UserFeedback(answer.answer_id)) {
                const std::string key = "feedback:" + fb.feedback_id;
                accumulated.push_back(Thoth::ExperienceEvaluation::cm1FeedbackEvidenceJson(fb));
                if (Thoth::ExperienceEvaluation::cm1EvidenceNeedsLearningReeval(ev, key)) {
                    pending_keys.push_back(key);
                }
            }
            for (const auto& label : repo->listCm1VerifiedLabels(answer.answer_id)) {
                const std::string key = "label:" + label.label_id;
                accumulated.push_back(Thoth::ExperienceEvaluation::cm1LabelEvidenceJson(label));
                if (Thoth::ExperienceEvaluation::cm1EvidenceNeedsLearningReeval(ev, key)) {
                    pending_keys.push_back(key);
                }
            }
        }
    }
    if (pending_keys.empty()) return true;

    const std::size_t budget = Thoth::ExperienceEvaluation::resolveEvalBudgetChars(config);
    bool all_ok = true;
    for (const auto& cm1_key : pending_keys) {
        // Re-check after prior iterations may have updated capture.
        if (!Thoth::ExperienceEvaluation::cm1EvidenceNeedsLearningReeval(
                capture.contains("evaluation") ? capture["evaluation"] : nlohmann::json{},
                cm1_key)) {
            continue;
        }
        traj_json["capture"] = capture;
        const auto built = Thoth::ExperienceEvaluation::buildBudgetedEvaluationPrompt(
            traj_json, budget, /*learning_reeval_only=*/true, accumulated);
        if (built.core_exceeds_budget) {
            Thoth::ExperienceEvaluation::recordLearningReevalFailed(capture, cm1_key);
            all_ok = false;
            continue;
        }
        Thoth::GenerationCallContext call;
        call.plan_id = plan_id;
        call.session_id = getActiveSessionId();
        call.call_type = "experience_eval";
        Thoth::GenerationCallScope scope(call);
        const Thoth::GenerationOutcome generated = llm->generateCall(built.prompt, -1, {}, call);
        nlohmann::json refs = nlohmann::json::array({{{"type", "cm1_evidence_key"}, {"id", cm1_key}}});
        if (built.truncated) {
            refs.push_back({{"type", "flag"}, {"id", "eval_context_truncated"}});
        }
        bool applied = false;
        if (generated.ok) {
            applied = Thoth::ExperienceEvaluation::applyLearningReevalResult(
                capture, cm1_key, generated.text, refs);
        }
        try {
            Thoth::GenerationRecordFields fields;
            Thoth::ExperienceEvaluation::fillEvaluationGenerationFields(
                fields, generated, applied, cm1_key);
            Thoth::GenerationCallLog::append(generated, fields);
        } catch (...) {
        }
        if (!applied) {
            Thoth::ExperienceEvaluation::recordLearningReevalFailed(capture, cm1_key);
            all_ok = false;
        }
    }
    traj_json["capture"] = capture;
    traj_json["capture_present"] = true;
    if (!saveTrajectoryEvaluationJson(traj_id, traj_json.dump())) {
        // CM1 durable evidence already committed; evaluation write failure is non-fatal.
        return false;
    }
    return all_ok;
}

std::vector<Memory::EpisodeStepRecord> Memory::getRecentEpisodeSteps(const std::string& goal_id, int n) const {
    std::shared_lock lock(mtx);
    if (!repo) return {};
    return repo->getRecentEpisodeSteps(goal_id, n);
}

std::vector<Memory::EpisodeStepRecord> Memory::getAllEpisodeSteps() const {
    std::shared_lock lock(mtx);
    if (!repo) return {};
    return repo->getAllEpisodeSteps();
}

std::shared_ptr<Thoth::MemoryRepository> Memory::getRepo() const {
    return std::shared_ptr<Thoth::MemoryRepository>(repo.get(), [](Thoth::MemoryRepository*){});
}

std::vector<Thoth::MemoryRepository::ArchivedTurnRecord> Memory::getArchivedTurns() const {
    std::shared_lock lock(mtx);
    if (!pruner) return {};
    return pruner->restore(activeSessionId);
}

void Memory::configureConsolidation(LLMInterface* llm,
                                    EmbeddingEngine* embeddingEngine,
                                    std::shared_ptr<Thoth::Clock> clock) {
    std::unique_lock lock(mtx);
    if (!repo || !config_) return;
    if (clock) {
        clock_ = std::move(clock);
    } else if (!clock_) {
        clock_ = Thoth::makeSystemClock();
    }
    const auto policy = Thoth::PruningPolicy::fromConfig(*config_);
    pruner = std::make_unique<Thoth::MemoryPruner>(*repo, policy, llm, embeddingEngine, clock_);
}

Thoth::ConsolidationDecision Memory::evaluateConsolidationPolicy(const std::string& sessionId) const {
    std::shared_lock lock(mtx);
    if (!pruner) {
        return {};
    }
    return pruner->evaluatePolicy(sessionId);
}

bool Memory::isSessionMarkedStale(const std::string& sessionId) const {
    std::shared_lock lock(mtx);
    return stale_session_ids_.count(sessionId) > 0;
}

void Memory::setGoalActiveChecker(std::function<bool()> checker) {
    std::unique_lock lock(mtx);
    goal_active_checker_ = std::move(checker);
}

Thoth::ConsolidationStatus Memory::getConsolidationStatus(const std::string& sessionId) const {
    std::shared_lock lock(mtx);
    const std::string resolved = sessionId.empty() ? activeSessionId : sessionId;
    if (!pruner) {
        Thoth::ConsolidationStatus status;
        status.session_id = resolved;
        return status;
    }
    const bool goal_active = goal_active_checker_ ? goal_active_checker_() : false;
    const bool marked_stale = stale_session_ids_.count(resolved) > 0;
    return pruner->buildStatus(resolved, marked_stale, goal_active);
}

Thoth::ConsolidationResult Memory::runConsolidation(const std::string& sessionId,
                                                    const Thoth::ConsolidationRequest& request) {
    std::unique_lock lock(mtx);
    if (!pruner) {
        Thoth::ConsolidationResult result;
        result.blocked = true;
        result.block_reason = "Consolidation not configured.";
        return result;
    }

    const std::string resolved = sessionId.empty() ? activeSessionId : sessionId;
    const bool goal_active = goal_active_checker_ ? goal_active_checker_() : false;

    if (request.source == Thoth::ConsolidationSource::MANUAL
        && goal_active
        && !request.allow_during_goal) {
        Thoth::ConsolidationResult result;
        result.source = request.source;
        result.blocked = true;
        result.block_reason =
            "Goal in progress. Consolidation blocked until goal completes. Use --unsafe to override.";
        result.decision = pruner->evaluatePolicy(resolved);
        result.remaining_hot = result.decision.hot_count;
        result.total_archived = 0;
        result.batches_completed = 0;
        result.final_decision = result.decision;
        return result;
    }

    auto result = pruner->runConsolidation(resolved, request);
    if (result.archived > 0 || result.deferred) {
        stale_session_ids_.erase(resolved);
    }
    return result;
}

Thoth::RestoreResult Memory::runRestore(const std::string& sessionId,
                                        const Thoth::RestoreRequest& request) {
    std::unique_lock lock(mtx);
    if (!pruner) {
        Thoth::RestoreResult result;
        result.mode = request.mode;
        result.blocked = true;
        result.block_reason = "Restore not configured.";
        return result;
    }

    const std::string resolved = sessionId.empty() ? activeSessionId : sessionId;
    const bool goal_active = goal_active_checker_ ? goal_active_checker_() : false;

    if (request.mode == Thoth::RestoreMode::REHYDRATE
        && goal_active
        && !request.allow_during_goal) {
        Thoth::RestoreResult result;
        result.mode = request.mode;
        result.blocked = true;
        result.block_reason =
            "Goal in progress. Rehydrate blocked until goal completes. Use --unsafe to override.";
        return result;
    }

    return pruner->restore(resolved, request);
}

void Memory::runStartupConsolidationDiscovery() {
    if (!pruner || !repo) {
        return;
    }

    std::vector<std::string> sessionIds;
    std::string activeSession;
    {
        std::shared_lock lock(mtx);
        sessionIds = repo->getAllSessionIds();
        activeSession = activeSessionId;
    }

    std::vector<std::string> markedStale;
    for (const auto& sessionId : sessionIds) {
        const auto decision = pruner->evaluatePolicy(sessionId);
        if (!decision.shouldConsolidate()) {
            continue;
        }
        if (sessionId == activeSession) {
            continue;
        }
        {
            std::unique_lock lock(mtx);
            stale_session_ids_.insert(sessionId);
        }
        markedStale.push_back(sessionId);
    }

    if (!markedStale.empty()) {
        DecisionTraceLogger logger;
        DecisionTrace trace = logger.startTrace("memory_consolidation", static_cast<int>(markedStale.size()));
        logger.addStage(trace, "stale_sessions_discovered", true,
                        "Discovered stale sessions (no LLM work during discovery)", {
            {"stale_session_count", static_cast<int>(markedStale.size())},
            {"stale_session_ids", markedStale},
            {"active_session_id", activeSession}
        });
        logger.finishTrace(trace, true, "Stale session discovery complete");
        logger.writeTrace(trace);
    }

    if (!activeSession.empty()) {
        const auto decision = pruner->evaluatePolicy(activeSession);
        if (decision.shouldConsolidate()) {
            consolidateIfNeeded(activeSession);
        }
    }
}

void Memory::consolidateIfNeeded(const std::string& sessionId) {
    if (!pruner || sessionId.empty()) {
        return;
    }

    const auto result = pruner->consolidateIfNeeded(sessionId);
    if (result.archived > 0 || result.deferred) {
        const auto labels = Thoth::consolidationReasonsToStrings(result.decision.reasons);
        std::cerr << "[Memory] Consolidated " << result.archived << " turn(s) for session "
                  << sessionId;
        if (!labels.empty() && labels[0] != "NONE") {
            std::cerr << " (reasons:";
            for (const auto& label : labels) {
                if (label != "NONE") {
                    std::cerr << ' ' << label;
                }
            }
            std::cerr << ')';
        }
        if (result.deferred) {
            std::cerr << (result.archived > 0
                ? " [deferred: batch cap reached]"
                : " [deferred: no forward progress — consolidation failing]");
        }
        std::cerr << '\n';
    }
}

std::vector<Thoth::MemoryRepository::WarmMemoryRecord> Memory::getRecentWarmMemory(int limit) const {
    std::shared_lock lock(mtx);
    if (!repo) return {};
    return repo->getRecentWarmMemory(activeSessionId, limit);
}

std::vector<Thoth::MemoryRepository::WarmMemoryRecord> Memory::searchWarmMemory(
    const std::vector<float>& queryEmbedding,
    int limit,
    const std::string& live_embedding_compat_id) const {
    std::shared_lock lock(mtx);
    if (!repo || queryEmbedding.empty() || live_embedding_compat_id.empty()) return {};
    return repo->searchWarmMemoryByEmbedding(
        activeSessionId,
        Thoth::MemoryScope::SESSION,
        queryEmbedding,
        limit,
        Thoth::MemoryConsolidation::kWarmMemoryEmbeddingVersion,
        live_embedding_compat_id);
}

std::vector<Thoth::MemoryRepository::WarmMemoryRecord> Memory::searchWarmMemoryAllSessions(
    const std::vector<float>& queryEmbedding,
    int limit,
    const std::string& live_embedding_compat_id) const {
    std::shared_lock lock(mtx);
    if (!repo || queryEmbedding.empty() || live_embedding_compat_id.empty()) return {};
    return repo->searchWarmMemoryByEmbedding(
        "",
        Thoth::MemoryScope::SESSION,
        queryEmbedding,
        limit,
        Thoth::MemoryConsolidation::kWarmMemoryEmbeddingVersion,
        live_embedding_compat_id);
}

void Memory::markDirty() const {}
void Memory::saveIfNeeded() const {}
void Memory::flushInternal() const {}
void Memory::load() {}
void Memory::save() const {}
void Memory::flush() const {}

Thoth::SQLiteMemoryRepository* Memory::getSQLiteRepo() const {
    return dynamic_cast<Thoth::SQLiteMemoryRepository*>(repo.get());
}

// These were missing but declared in header
void Memory::addMessages(const std::vector<std::pair<std::string, std::string>>& messages) {
    for (const auto& m : messages) addMessage(m.first, m.second);
}

void Memory::setSummary(const std::string& summary) {
    std::unique_lock lock(mtx);
    if (repo) repo->storeSummary(activeSessionId, "short", summary);
}

std::string Memory::getSummary(bool useExtended) const {
    std::shared_lock lock(mtx);
    if (!repo) return "";
    return repo->getSummary(activeSessionId, useExtended ? "extended" : "short");
}

void Memory::updateSummary(const std::string& goal, const std::string& response) {
    std::unique_lock lock(mtx);
    if (!repo) return;
    
    std::string newSummary = "Last Goal: " + goal + "\nLast Result: " + response;
    repo->storeSummary(activeSessionId, "short", newSummary);
}

bool Memory::setMeta(const std::string& key, const std::string& value) {
    std::unique_lock lock(mtx);
    if (!repo) return false;
    return repo->setMeta(key, value);
}

std::string Memory::getMeta(const std::string& key) const {
    std::shared_lock lock(mtx);
    if (!repo) return "";
    return repo->getMeta(key);
}

bool Memory::storePlanEmbedding(const std::string& planId, const std::string& type, const std::vector<float>& embedding) {
    std::unique_lock lock(mtx);
    if (!repo) return false;
    return repo->storePlanEmbedding(planId, type, embedding, 2);
}

std::vector<float> Memory::getPlanEmbedding(const std::string& planId, const std::string& type) const {
    std::shared_lock lock(mtx);
    if (!repo) return {};
    return repo->getPlanEmbedding(planId, type, 2);
}

bool Memory::clearPlanEmbeddings(int version) {
    std::unique_lock lock(mtx);
    if (!repo) return false;
    return repo->clearPlanEmbeddings(version);
}

bool Memory::storePastPlan(const PastPlanRecord& plan) {
    std::unique_lock lock(mtx);
    if (!repo) return false;
    return repo->storePastPlan(plan, 2);
}

std::vector<Memory::PastPlanRecord> Memory::getAllPastPlans() const {
    std::shared_lock lock(mtx);
    if (!repo) return {};
    return repo->getAllPastPlans(2);
}

void Memory::storeStepMetric(const Thoth::MemoryRepository::StepMetricRecord& metric) {
    std::unique_lock lock(mtx);
    if (repo) repo->storeStepMetric(metric);
}

bool Memory::storeActivePlan(const Thoth::MemoryRepository::ActivePlanRecord& plan) {
    std::unique_lock lock(mtx);
    if (!repo) return false;
    if (fail_next_active_plan_store_count_ > 0) {
        --fail_next_active_plan_store_count_;
        return false;
    }
    return repo->storeActivePlan(plan);
}

std::optional<Thoth::MemoryRepository::ActivePlanRecord> Memory::getActivePlan(const std::string& session_id) const {
    std::shared_lock lock(mtx);
    if (!repo) return std::nullopt;
    return repo->getActivePlan(session_id);
}

bool Memory::deleteActivePlan(const std::string& plan_id) {
    std::unique_lock lock(mtx);
    if (!repo) return false;
    return repo->deleteActivePlan(plan_id);
}

bool Memory::saveCognatePlan(const CognatePlanRecord& record) {
    std::unique_lock lock(mtx);
    if (!repo) return false;
    return repo->saveCognatePlan(record);
}

std::optional<Memory::CognatePlanRecord> Memory::loadCognatePlan(const std::string& plan_id) const {
    std::shared_lock lock(mtx);
    if (!repo) return std::nullopt;
    return repo->loadCognatePlan(plan_id);
}

std::vector<Memory::PastPlanRecord> Memory::retrieveSimilarPlans(
    const std::vector<float>& target_embedding,
    int limit,
    const std::string& live_embedding_compat_id) const {
    std::shared_lock lock(mtx);
    if (!repo || target_embedding.empty() || limit <= 0 || live_embedding_compat_id.empty()) {
        return {};
    }

    std::vector<std::pair<PastPlanRecord, float>> ranked;

    for (const auto& plan : repo->getAllPastPlans(2)) {
        if (plan.goal_embedding.empty()) continue;
        if (plan.goal_embedding.size() != target_embedding.size()) continue;
        if (!EmbeddingEngine::compatibilityIdsEqual(plan.embedding_compat_id,
                                                    live_embedding_compat_id)) {
            continue;
        }
        if (plan.success_score < Thoth::PlanReuse::kMinSuccessScore) continue;

        float score = GragScorer::cosine_similarity(target_embedding, plan.goal_embedding);
        if (plan.success_score >= Thoth::PlanReuse::kSuccessBoostThreshold) {
            score += Thoth::PlanReuse::kSuccessBoost;
        }
        ranked.push_back({plan, score});
    }

    std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
        return a.second > b.second;
    });

    std::vector<PastPlanRecord> results;
    for (auto& rankedPlan : ranked) {
        if (rankedPlan.second < Thoth::PlanReuse::kMinSimilarityFloor) {
            break;
        }
        if (!Thoth::learningEligibleOrigin(rankedPlan.first.plan_origin)) {
            continue;
        }
        results.push_back(std::move(rankedPlan.first));
        if (static_cast<int>(results.size()) >= limit) {
            break;
        }
    }
    return results;
}

bool Memory::saveTrajectory(const CognateTrajectoryRecord& record) {
    std::unique_lock lock(mtx);
    if (!repo) return false;
    bool ok = repo->saveTrajectory(record);
    if (ok) {
        lock.unlock(); // Update index after release
        updateTrajectoryIndex(record);
    }
    return ok;
}

std::optional<Memory::CognateTrajectoryRecord> Memory::loadTrajectory(const std::string& trajectory_id) const {
    std::shared_lock lock(mtx);
    if (!repo) return std::nullopt;
    return repo->loadTrajectory(trajectory_id);
}

std::vector<Memory::CognateTrajectoryRecord> Memory::getAllTrajectories() const {
    std::shared_lock lock(mtx);
    if (!repo) return {};
    return repo->getAllTrajectories();
}

bool Memory::saveStrategy(const CognateStrategyRecord& record) {
    std::unique_lock lock(mtx);
    if (!repo) return false;
    return repo->saveStrategy(record);
}

std::optional<Memory::CognateStrategyRecord> Memory::loadStrategy(const std::string& strategy_id) const {
    std::shared_lock lock(mtx);
    if (!repo) return std::nullopt;
    return repo->loadStrategy(strategy_id);
}

std::vector<Memory::CognateStrategyRecord> Memory::getAllStrategies() const {
    std::shared_lock lock(mtx);
    if (!repo) return {};
    return repo->getAllStrategies();
}

bool Memory::saveExperiment(const CognateExperimentRecord& record) {
    std::unique_lock lock(mtx);
    if (!repo) return false;
    return repo->saveExperiment(record);
}

std::optional<Memory::CognateExperimentRecord> Memory::loadExperiment(const std::string& experiment_id) const {
    std::shared_lock lock(mtx);
    if (!repo) return std::nullopt;
    return repo->loadExperiment(experiment_id);
}

std::vector<Memory::CognateExperimentRecord> Memory::getAllExperiments() const {
    std::shared_lock lock(mtx);
    if (!repo) return {};
    return repo->getAllExperiments();
}

bool Memory::saveProblemState(const ProblemStateRecord& record) {
    std::unique_lock lock(mtx);
    if (!repo) return false;
    return repo->saveProblemState(record);
}

std::optional<Memory::ProblemStateRecord> Memory::loadProblemState(const std::string& problem_id) const {
    std::shared_lock lock(mtx);
    if (!repo) return std::nullopt;
    return repo->loadProblemState(problem_id);
}

std::optional<Memory::ProblemStateRecord> Memory::getLatestProblemState(const std::string& goal_id) const {
    std::shared_lock lock(mtx);
    if (!repo) return std::nullopt;
    return repo->getLatestProblemState(goal_id);
}
