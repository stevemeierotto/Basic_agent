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

namespace fs = std::filesystem;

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
                                                   bool suppress_directional_embeddings) {
    // A5.0b — runtime diagnostic fuse: STRICT eval context must not reach heuristics.
    Thoth::guardAgainstStrictHeuristicRetrieval(activeE2EvalConfig_);

    std::vector<CodeChunk> finalMatches;
    GragDiagnostics diagnostics;

    if (!indexManager) {
        if (outDiagnostics) {
            *outDiagnostics = GragDiagnostics{};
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

    // Use passed embeddings if provided, otherwise fallback to internal state.
    // suppress_directional_embeddings: keep G/C/T empty for this call (query-focused
    // GRAG path via empty D → alpha=0). Do not fall back to pipeline embeddings.
    static const std::vector<float> kEmptyEmbedding;
    const std::vector<float>& activeGoal = suppress_directional_embeddings
        ? kEmptyEmbedding
        : (g_emb.empty() ? goalEmbedding : g_emb);
    const std::vector<float>& activeCurrent = suppress_directional_embeddings
        ? kEmptyEmbedding
        : (c_emb.empty() ? currentEmbedding : c_emb);
    const std::vector<float>& activeTraj = suppress_directional_embeddings
        ? kEmptyEmbedding
        : (t_emb.empty() ? trajectoryEmbedding : t_emb);

    // Sync weights
    if (config && retrievalConfig.mode == RetrievalMode::AUTO) {
        retrievalConfig.wq = config->wq;
        retrievalConfig.wd = config->wd;
        retrievalConfig.wt = config->wt;
        retrievalConfig.keyword_weight = config->keyword_weight;
        retrievalConfig.graph_weight = config->graph_weight;
        retrievalConfig.grag_directional = config->grag_directional;
    }

    int recallK = std::max(topK * 4, 40);
    if (activeGoal.empty()) {
        recallK = std::max(topK * 12, 120);
    }

    // P4b — call-level diagnostics (scorer fills weights / T / keyword activity)
    diagnostics.effective_retrieval_diag_present = true;
    diagnostics.top_k = topK;
    diagnostics.recall_k = recallK;
    diagnostics.suppress_directional = suppress_directional_embeddings;
    {
        const std::vector<float>& cForClass = suppress_directional_embeddings
            ? (c_emb.empty() ? currentEmbedding : c_emb)
            : activeCurrent;
        // Only empty is reliable from embeddings; stub "none" C embeds as non-empty → unknown.
        diagnostics.cognitive_state_class = cForClass.empty() ? "empty" : "unknown";
    }
    
    // Note: indexManager->retrieveChunks usually handles its own locking for the search,
    // but we need the chunks themselves to stay valid while we rescore.
    auto rawResults = indexManager->retrieveChunks(query, recallK, activeScope);

    std::vector<std::pair<CodeChunk, float>> rag_results;
    for (const auto& [chunkCode, score] : rawResults) {
        if (auto chunk = indexManager->copyChunkByCode(chunkCode)) {
            rag_results.push_back({std::move(*chunk), score});
        }
    }

    if (memory && engine) {
        std::vector<float> q_emb = engine->embed(query);
        // Reject External→TfIdf fallback query vectors before warm ranking.
        if (!engine->acceptsStoredEmbedding(q_emb)) {
            q_emb.clear();
        }
        const std::string live_pin =
            q_emb.empty() ? std::string() : engine->makeCompatibilityId();
        const bool goalDirected = !activeGoal.empty() || !pId.empty();
        const auto warmRows = q_emb.empty()
                                  ? std::vector<Thoth::MemoryRepository::WarmMemoryRecord>{}
                                  : (goalDirected
                                         ? memory->searchWarmMemoryAllSessions(
                                               q_emb, std::max(topK, 3), live_pin)
                                         : memory->searchWarmMemory(
                                               q_emb, std::max(topK, 3), live_pin));
        float best_index_score = 0.0f;
        for (const auto& [chunk, score] : rag_results) {
            if (chunk.fileName.rfind("warm_memory:", 0) != 0) {
                best_index_score = std::max(best_index_score, score);
            }
        }
        auto querySharesToken = [](const std::string& query, const std::string& text) {
            std::istringstream iss(query);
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
        for (const auto& row : warmRows) {
            if (row.rendered_summary.empty() || row.embedding.empty()) {
                continue;
            }
            if (goalDirected && !querySharesToken(query, row.rendered_summary)) {
                continue;
            }
            const float warm_score =
                GragScorer::cosine_similarity(q_emb, row.embedding) *
                (0.5f + 0.5f * row.importance);
            if (goalDirected && best_index_score > warm_score) {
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
        emitRetrievalTrace(nlohmann::json::object());
        if (outDiagnostics && outDiagnostics->retrieval_trace.empty()) {
            *outDiagnostics = diagnostics;
        }
        return finalMatches;
    }

    if (activeGoal.empty() && !query.empty()) {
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
        emitRetrievalTrace(nlohmann::json::object());
        return finalMatches;
    }

    try {
        const bool goalDirected = !activeGoal.empty() || !pId.empty();
        bool use_grag = false;
        if (retrievalConfig.mode == RetrievalMode::AUTO) {
            use_grag = goalDirected;
        } else if (retrievalConfig.mode == RetrievalMode::GRAG) {
            use_grag = true;
        }

        std::vector<std::pair<CodeChunk, float>> rescored_results;
        EmbeddingEngine* tfidf = indexManager->getTfIdfEngine();

        if (use_grag) {
            std::vector<float> q_emb;
            if (engine) q_emb = engine->embed(query);
            rescored_results = GragScorer::rescore(rag_results, q_emb, activeGoal, activeCurrent, activeTraj, retrievalConfig, diagnostics, {}, tfidf, query, memory);
        } else {
            rescored_results = GragScorer::rescore(rag_results, {}, {}, {}, {}, retrievalConfig, diagnostics, {}, tfidf, query, memory);
        }

        if (goalDirected) {
            for (const auto& [chunk, score] : rescored_results) {
                finalMatches.push_back(chunk);
            }
            if (finalMatches.size() > static_cast<size_t>(topK)) {
                finalMatches.resize(topK);
            }
        } else {
            Thoth::ChatRetrieval::applyConversationalBoosts(rescored_results, query, diagnostics);
            const auto selected = Thoth::ChatRetrieval::selectTopKForInjection(
                rescored_results, topK, Thoth::ChatRetrieval::kMinChunkChars, diagnostics);
            for (const auto& [chunk, score] : selected) {
                finalMatches.push_back(chunk);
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
