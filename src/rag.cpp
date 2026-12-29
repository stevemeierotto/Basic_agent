#include "../include/rag.h"
#include "../include/agent_context_retrieval.h"
#include "../include/e2_strict_enforcement.h"
#include "../include/decision_trace.h"
#include "../include/file_handler.h"
#include "../include/chunkers/chunker.h"
#include "../include/grag_scorer.h"
#include "../include/logger.h"
#include "../include/grag_metrics.h"
#include "../include/memory.h"
#include "../include/memory_consolidation_config.h"
#include "../include/chat_retrieval_boost.h"
#include "../include/chat_retrieval_config.h"
#include <sstream>
#include <iostream>
#include <algorithm>
#include <filesystem>
#include <shared_mutex>
#include <mutex>
#include <chrono>
#include <fstream>
#include <cmath>

namespace fs = std::filesystem;

namespace {

RetrievalRankingKind resolveRankingKind(RetrievalRankingKind requested,
                                        const RetrievalConfig& cfg) {
    if (requested != RetrievalRankingKind::Unspecified) {
        return requested;
    }
    // Pipeline config, then dense default. AUTO no longer implies GRAG on goal/plan.
    if (cfg.mode == RetrievalMode::GRAG) {
        return RetrievalRankingKind::GoalDirected;
    }
    return RetrievalRankingKind::DenseQuery;
}

/** Stamp dense scoring profile (including empty-candidate early returns). */
void stampDenseQueryDiagnosticsProfile(GragDiagnostics& diagnostics) {
    diagnostics.scoring_type = "dense_query";
    diagnostics.alpha = 0.0f;
    diagnostics.direction_magnitude = 0.0f;
    diagnostics.directional_scoring_active = false;
    diagnostics.directional_status = "inactive";
    diagnostics.trajectory_available = false;
    diagnostics.trajectory_scoring_active = false;
    diagnostics.trajectory_status = "inactive";
    diagnostics.effective_retrieval_diag_present = true;
    diagnostics.effective_wq = 1.0f;
    diagnostics.effective_wd = 0.0f;
    diagnostics.effective_wt = 0.0f;
    diagnostics.effective_keyword_weight = 0.0f;
    diagnostics.effective_graph_weight = 0.0f;
    diagnostics.query_semantic_weight_applied = 1.0f;
    diagnostics.keyword_channel_status = "inactive";
    diagnostics.keyword_channel_available = false;
    diagnostics.graph_activations = 0;
    diagnostics.graph_max_contribution = 0.0f;
}

/**
 * Consumer gate for warm-memory merge and dense ranking.
 * IndexManager recall still accepts any nonempty vector, including a
 * non-strict External TfIdf fallback. Warm/dense reject that fallback.
 */
std::vector<float> acceptedQueryEmbedding(EmbeddingEngine* engine,
                                          const std::vector<float>& candidate) {
    if (!engine || !engine->acceptsStoredEmbedding(candidate)) {
        return {};
    }
    return candidate;
}

std::vector<float> embedAcceptedQuery(EmbeddingEngine* engine, const std::string& query) {
    if (!engine) {
        return {};
    }
    return acceptedQueryEmbedding(engine, engine->embed(query));
}

void applyDenseQueryRanking(std::vector<std::pair<CodeChunk, float>>& rag_results,
                            const std::vector<float>& q_emb, int topK, GragDiagnostics& diagnostics,
                            std::vector<CodeChunk>& finalMatches) {
    std::vector<std::pair<CodeChunk, float>> scored;
    scored.reserve(rag_results.size());
    for (auto& entry : rag_results) {
        CodeChunk& chunk = entry.first;
        float cos = entry.second;
        const bool is_warm = chunk.fileName.rfind("warm_memory:", 0) == 0;
        if (!q_emb.empty() && !chunk.embedding.empty()
            && q_emb.size() == chunk.embedding.size()) {
            // Genuine query cosine for index, warm, and filename-injected candidates.
            cos = GragScorer::cosine_similarity(q_emb, chunk.embedding);
        } else if (is_warm || chunk.embedding.empty()) {
            // Do not keep importance-scaled warm scores or constant filename inject scores.
            continue;
        } else if (!std::isfinite(cos)) {
            continue;
        }
        // q_emb unavailable: reuse finite dense recall scores (hybrid bypass fallback).
        scored.push_back({std::move(chunk), cos});
    }

    std::stable_sort(scored.begin(), scored.end(),
                     [](const auto& a, const auto& b) { return a.second > b.second; });

    stampDenseQueryDiagnosticsProfile(diagnostics);
    diagnostics.chunks_retrieved = static_cast<int>(scored.size());
    diagnostics.breakdowns.clear();
    diagnostics.final_scores.clear();

    finalMatches.clear();
    const size_t n = std::min(scored.size(), static_cast<size_t>(std::max(topK, 0)));
    for (size_t i = 0; i < n; ++i) {
        ScoreBreakdown sb;
        sb.file_name = scored[i].first.fileName;
        sb.symbol = scored[i].first.symbolName;
        sb.code_text = scored[i].first.code;
        sb.query_sim = scored[i].second;
        sb.goal_sim = 0.0f;
        sb.trajectory_sim = 0.0f;
        sb.keyword_score = 0.0f;
        sb.graph_score = 0.0f;
        sb.final_score = scored[i].second;
        diagnostics.breakdowns.push_back(sb);
        diagnostics.final_scores.push_back(scored[i].second);
        finalMatches.push_back(std::move(scored[i].first));
    }
    diagnostics.chunks_reranked = static_cast<int>(finalMatches.size());
    rag_results = std::move(scored);
}

}  // namespace

RAGPipeline::RAGPipeline(std::unique_ptr<EmbeddingEngine> eng, IndexManager* idx, Config* cfg, Memory* mem)
    : engine(std::move(eng)), indexManager(idx), config(cfg), memory(mem) {
    
    if (config) {
        retrievalConfig.wq = config->wq;
        retrievalConfig.wd = config->wd;
        retrievalConfig.wt = config->wt;
        retrievalConfig.keyword_weight = config->keyword_weight;
        retrievalConfig.graph_weight = config->graph_weight;
    }
}

std::vector<CodeChunk> RAGPipeline::retrieveRelevant(const std::string& query, 
                                                   const std::vector<int>& /*errorLines*/, 
                                                   int topK,
                                                   const std::string& requestId,
                                                   const std::string& pId,
                                                   const std::string& sId,
                                                   const std::vector<float>& g_emb,
                                                   const std::vector<float>& c_emb,
                                                   const std::vector<float>& t_emb,
                                                   GragDiagnostics* outDiagnostics,
                                                   const Thoth::RetrievalScope* retrievalScope,
                                                   Thoth::RetrievalTrace* outTrace,
                                                   bool suppress_directional_embeddings,
                                                   RetrievalRankingKind ranking_kind) {
    // A5.0b — runtime diagnostic fuse: STRICT eval context must not reach heuristics.
    Thoth::guardAgainstStrictHeuristicRetrieval(activeE2EvalConfig_);

    std::vector<CodeChunk> finalMatches;
    GragDiagnostics diagnostics;

    // Sync weights before kind resolution so Unspecified can honor config GRAG.
    if (config && retrievalConfig.mode == RetrievalMode::AUTO) {
        retrievalConfig.wq = config->wq;
        retrievalConfig.wd = config->wd;
        retrievalConfig.wt = config->wt;
        retrievalConfig.keyword_weight = config->keyword_weight;
        retrievalConfig.graph_weight = config->graph_weight;
        retrievalConfig.grag_directional = config->grag_directional;
    }

    const RetrievalRankingKind resolved_kind =
        resolveRankingKind(ranking_kind, retrievalConfig);
    const bool dense_mode = (resolved_kind == RetrievalRankingKind::DenseQuery);
    const bool requirement_mode =
        (resolved_kind == RetrievalRankingKind::RequirementDirected);
    const bool grag_mode = (resolved_kind == RetrievalRankingKind::GoalDirected);

    if (!indexManager) {
        if (dense_mode) {
            stampDenseQueryDiagnosticsProfile(diagnostics);
            diagnostics.top_k = topK;
            diagnostics.recall_k = std::max(topK * 12, 120);
            diagnostics.suppress_directional = true;
            diagnostics.chunks_retrieved = 0;
            diagnostics.chunks_reranked = 0;
        }
        if (outDiagnostics) {
            *outDiagnostics = diagnostics;
        }
        return finalMatches;
    }

    const Thoth::RetrievalScope localScope =
        retrievalScope ? *retrievalScope
                       : Thoth::resolveAgentContextRetrievalScope(indexManager->getSessionId(),
                                                                  indexManager);
    const Thoth::RetrievalScope* activeScope = retrievalScope ? retrievalScope : &localScope;

    auto emitRetrievalTrace = [&](const nlohmann::json& groundingJson) {
        Thoth::RetrievalTrace trace =
            Thoth::buildRetrievalTrace(*activeScope, requestId, &diagnostics, groundingJson);
        const nlohmann::json envelope = trace.toJson();
        if (outTrace) {
            *outTrace = std::move(trace);
        }
        diagnostics.retrieval_trace = envelope;
        if (outDiagnostics) {
            *outDiagnostics = diagnostics;
            outDiagnostics->retrieval_trace = envelope;
        }
        if (eventCallback) {
            ControllerEvent ev;
            ev.type = EventType::RETRIEVAL_DIAGNOSTICS;
            ev.session_id = activeScope->active_context_key;
            ev.metadata = diagnostics.to_json();
            eventCallback(ev);
        }
    };

    // Dense and requirement suppress G/C/T for ranking; explicit flag still honored.
    const bool suppress_directional =
        dense_mode || requirement_mode || suppress_directional_embeddings;

    static const std::vector<float> kEmptyEmbedding;
    const std::vector<float>& activeGoal = suppress_directional
        ? kEmptyEmbedding
        : (g_emb.empty() ? goalEmbedding : g_emb);
    const std::vector<float>& activeCurrent = suppress_directional
        ? kEmptyEmbedding
        : (c_emb.empty() ? currentEmbedding : c_emb);
    const std::vector<float>& activeTraj = suppress_directional
        ? kEmptyEmbedding
        : (t_emb.empty() ? trajectoryEmbedding : t_emb);

    // Dense: goal-independent recall depth (preserve former no-goal depth).
    // GRAG / requirement: keep prior goal-dependent recallK behavior.
    int recallK = std::max(topK * 4, 40);
    if (dense_mode) {
        recallK = std::max(topK * 12, 120);
    } else if (activeGoal.empty()) {
        recallK = std::max(topK * 12, 120);
    }

    diagnostics.effective_retrieval_diag_present = true;
    diagnostics.top_k = topK;
    diagnostics.recall_k = recallK;
    diagnostics.suppress_directional = suppress_directional;
    if (dense_mode) {
        stampDenseQueryDiagnosticsProfile(diagnostics);
    }
    {
        const std::vector<float>& cForClass = suppress_directional
            ? (c_emb.empty() ? currentEmbedding : c_emb)
            : activeCurrent;
        diagnostics.cognitive_state_class = cForClass.empty() ? "empty" : "unknown";
    }
    
    // Dense-only shared-engine reuse: one query embed for this retrieveRelevant
    // call when IndexManager and RAGPipeline use the same engine. A valid accepted
    // vector is reused by warm merge and dense ranking. That removes the later
    // successful-path embed calls and also removes those calls' independent
    // failure opportunities. An empty or consumer-rejected initial vector still
    // leaves the later stages free to embed again, preserving fallback.
    // GRAG, requirement-directed, and split-engine calls leave shared_query_vec
    // empty and keep independent embeds. Standalone
    // IndexManager::retrieveChunks(query, ...) still embeds internally.
    std::vector<float> shared_query_vec;
    const bool reuse_query_embedding = dense_mode && indexManager->usesEngine(engine.get());
    std::vector<std::pair<std::string, float>> rawResults;
    if (reuse_query_embedding) {
        shared_query_vec = engine->embed(query);
        rawResults = indexManager->retrieveChunks(shared_query_vec, recallK, activeScope);
    } else {
        rawResults = indexManager->retrieveChunks(query, recallK, activeScope);
    }

    std::vector<std::pair<CodeChunk, float>> rag_results;
    for (const auto& [chunkCode, score] : rawResults) {
        if (auto chunk = indexManager->copyChunkByCode(chunkCode)) {
            rag_results.push_back({std::move(*chunk), score});
        }
    }

    // Warm-memory merge.
    // Dense: preserve search eligibility (plan/goal → all-sessions) and live_pin
    // auth, but admit on pure cosine only — no token gate, importance scale, or
    // beat-index exclusion (those are goal-dependent ranking heuristics).
    // Remaining pool differences vs pure index: warm rows; filename coverage;
    // IndexManager scope oversample; live_pin may drop incompatible warm emb.
    if (memory && engine) {
        std::vector<float> q_emb = acceptedQueryEmbedding(engine.get(), shared_query_vec);
        if (q_emb.empty()) {
            q_emb = embedAcceptedQuery(engine.get(), query);
        }
        const std::string live_pin =
            q_emb.empty() ? std::string() : engine->makeCompatibilityId();
        const std::vector<float>& preSuppressGoal =
            g_emb.empty() ? goalEmbedding : g_emb;
        const bool memory_all_sessions =
            !pId.empty() || !preSuppressGoal.empty();
        // Repository preselection is importance-scaled; dense takes the whole
        // eligibility window so final ranking is pure cosine.
        const int warm_limit = dense_mode
            ? Thoth::MemoryConsolidation::kWarmMemorySearchWindow
            : std::max(topK, 3);

        const auto warmRows = q_emb.empty()
                                  ? std::vector<Thoth::MemoryRepository::WarmMemoryRecord>{}
                                  : (memory_all_sessions
                                         ? memory->searchWarmMemoryAllSessions(
                                               q_emb, warm_limit, live_pin)
                                         : memory->searchWarmMemory(
                                               q_emb, warm_limit, live_pin));
        float best_index_score = 0.0f;
        for (const auto& [chunk, score] : rag_results) {
            if (chunk.fileName.rfind("warm_memory:", 0) != 0) {
                best_index_score = std::max(best_index_score, score);
            }
        }
        auto querySharesToken = [](const std::string& queryText, const std::string& text) {
            std::istringstream iss(queryText);
            std::string word;
            while (iss >> word) {
                if (word.size() < 4) {
                    continue;
                }
                if (text.find(word) != std::string::npos) {
                    return true;
                }
            }
            return false;
        };
        // Goal-admission heuristics only on non-dense GRAG-like paths.
        const bool apply_goal_admission_heuristics =
            !dense_mode && (!activeGoal.empty() || !pId.empty());
        for (const auto& row : warmRows) {
            if (row.rendered_summary.empty() || row.embedding.empty()) {
                continue;
            }
            if (apply_goal_admission_heuristics
                && !querySharesToken(query, row.rendered_summary)) {
                continue;
            }
            const float pure_cos = GragScorer::cosine_similarity(q_emb, row.embedding);
            const float warm_score = dense_mode
                ? pure_cos
                : (pure_cos * (0.5f + 0.5f * row.importance));
            if (apply_goal_admission_heuristics && best_index_score > warm_score) {
                continue;
            }
            CodeChunk chunk;
            chunk.fileName = "warm_memory:" + row.id;
            chunk.symbolName = row.session_id;
            chunk.code = row.rendered_summary;
            chunk.embedding = row.embedding;
            rag_results.push_back({chunk, warm_score});
        }
    }

    if (rag_results.empty()) {
        if (dense_mode) {
            stampDenseQueryDiagnosticsProfile(diagnostics);
            diagnostics.chunks_retrieved = 0;
            diagnostics.chunks_reranked = 0;
        }
        emitRetrievalTrace(nlohmann::json::object());
        if (outDiagnostics && outDiagnostics->retrieval_trace.empty()) {
            *outDiagnostics = diagnostics;
        }
        return finalMatches;
    }

    // Filename coverage: dense always eligible (goal embedding must not disable it).
    // GRAG/requirement keep prior gate (only when activeGoal empty).
    const bool allow_filename_coverage =
        dense_mode || (activeGoal.empty() && !query.empty());
    if (allow_filename_coverage && !query.empty()) {
        auto filenameTokens = Thoth::ChatRetrieval::extractFilenameTokens(query);
        if (Thoth::ChatRetrieval::isUsageQuery(query)) {
            filenameTokens.push_back("howto");
        }
        if (!filenameTokens.empty()) {
            Thoth::ChatRetrieval::ensureFilenameCoverage(
                indexManager, filenameTokens, query, rag_results, 3, activeScope);
        }
    }

    if (activeScope) {
        std::vector<std::pair<CodeChunk, float>> scoped;
        scoped.reserve(rag_results.size());
        for (const auto& entry : rag_results) {
            if (entry.first.fileName.rfind("warm_memory:", 0) == 0) {
                scoped.push_back(entry);
                continue;
            }
            if (Thoth::chunkPassesRetrievalScope(entry.first, *activeScope)) {
                scoped.push_back(entry);
            }
        }
        rag_results = std::move(scoped);
    }

    if (rag_results.empty()) {
        if (dense_mode) {
            stampDenseQueryDiagnosticsProfile(diagnostics);
            diagnostics.chunks_retrieved = 0;
            diagnostics.chunks_reranked = 0;
        }
        emitRetrievalTrace(nlohmann::json::object());
        return finalMatches;
    }

    try {
        // goal_present for diagnostics/telemetry: plan or goal context, not rank mode.
        const bool goalDirected = !activeGoal.empty() || !pId.empty()
            || (dense_mode && (!g_emb.empty() || !goalEmbedding.empty()));

        if (dense_mode) {
            std::vector<float> q_emb = acceptedQueryEmbedding(engine.get(), shared_query_vec);
            if (q_emb.empty()) {
                q_emb = embedAcceptedQuery(engine.get(), query);
            }
            applyDenseQueryRanking(rag_results, q_emb, topK, diagnostics, finalMatches);
        } else {
            EmbeddingEngine* tfidf = indexManager->getTfIdfEngine();
            std::vector<std::pair<CodeChunk, float>> rescored_results;
            if (grag_mode) {
                std::vector<float> q_emb;
                if (engine) q_emb = engine->embed(query);
                rescored_results = GragScorer::rescore(
                    rag_results, q_emb, activeGoal, activeCurrent, activeTraj,
                    retrievalConfig, diagnostics, {}, tfidf, query, memory);
            } else {
                // requirement_directed: empty G/C/T, hybrid keyword/graph retained.
                rescored_results = GragScorer::rescore(
                    rag_results, {}, {}, {}, {}, retrievalConfig, diagnostics, {},
                    tfidf, query, memory);
            }

            // Dense disables conversational boosts; GRAG/requirement keep prior delivery.
            if (goalDirected || requirement_mode || grag_mode) {
                for (const auto& [chunk, score] : rescored_results) {
                    finalMatches.push_back(chunk);
                }
                if (finalMatches.size() > static_cast<size_t>(topK)) {
                    finalMatches.resize(topK);
                }
            } else {
                Thoth::ChatRetrieval::applyConversationalBoosts(
                    rescored_results, query, diagnostics);
                const auto selected = Thoth::ChatRetrieval::selectTopKForInjection(
                    rescored_results, topK, Thoth::ChatRetrieval::kMinChunkChars,
                    diagnostics);
                for (const auto& [chunk, score] : selected) {
                    finalMatches.push_back(chunk);
                }
            }
        }

        diagnostics.plan_id = pId.empty() ? planId : pId;
        diagnostics.step_id = sId.empty() ? stepId : sId;
        diagnostics.goal_present = goalDirected;

        emitRetrievalTrace(nlohmann::json::object());
        logGragBenchmark(requestId, query, diagnostics);

        if (outDiagnostics) {
            *outDiagnostics = diagnostics;
        }

    } catch (const std::exception& e) {
        std::cerr << "[RAG] Rescoring failed: " << e.what() << "\n";
        for (size_t i = 0; i < std::min(rag_results.size(), static_cast<size_t>(topK)); ++i) {
            finalMatches.push_back(rag_results[i].first);
        }
        if (outDiagnostics) {
            *outDiagnostics = diagnostics;
        }
    }

    return finalMatches;
}

void RAGPipeline::logGragBenchmark(const std::string& requestId, 
                                  const std::string& query,
                                  const GragDiagnostics& diags) {
    nlohmann::json j;
    j["request_id"] = requestId;
    j["query"] = query;
    j["diagnostics"] = diags.to_json();
    j["timestamp_ms"] = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();

    FileHandler fh;
    std::string path = fh.getAgentWorkspacePath("grag_benchmark.jsonl");
    std::ofstream out(path, std::ios::app);
    if (out.is_open()) {
        out << j.dump() << "\n";
    }
}

std::string RAGPipeline::query(const std::string& queryStr) {
    auto results = retrieveRelevant(queryStr);
    std::string out = "Top Results:\n";
    for (const auto& c : results) {
        out += "- " + c.fileName + "\n";
    }
    return out;
}

void RAGPipeline::clear() {
    std::lock_guard<std::shared_mutex> lock(chunksMutex);
    goalEmbedding.clear();
    currentEmbedding.clear();
    trajectoryEmbedding.clear();
}

std::string RAGPipeline::limitText(const std::string& text, size_t maxChars) {
    if (text.length() <= maxChars) return text;
    size_t cutoff = text.find_last_of(" \n\t", maxChars);
    if (cutoff == std::string::npos || cutoff < maxChars / 2) cutoff = maxChars;
    return text.substr(0, cutoff) + "...";
}
