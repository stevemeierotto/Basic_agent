/*
 * Copyright (c) 2025 Steve Meierotto
 *
 * Thoth — GRAG-CORE-VALIDATION-v1 research-only mathematical harness
 * (docs/GRAG_CORE_VALIDATION_PROTOCOL.md v1.0 LOCKED)
 *
 * Licensed under the MIT License (see LICENSE in project root)
 */

#pragma once

#include <cstddef>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "json.hpp"

/**
 * Research-only math for GRAG-CORE-VALIDATION-v1.
 * - Does not call EmbeddingEngine / inference.
 * - A2 balanced scoring lives here only (not in GragScorer).
 * - A1 vector terms reuse GragScorer::cosine_similarity / compute_direction /
 *   compute_alpha for formula fidelity with production directional core.
 */
namespace Thoth {
namespace GragCoreValidation {

constexpr float kDirectionThreshold = 0.3f;
constexpr float kWq = 0.4f;
constexpr float kWd = 0.4f;
constexpr float kA2QueryWeight = 0.5f;
constexpr float kA2GoalWeight = 0.5f;
constexpr int kDefaultTopK = 5;
constexpr int kDefaultRecallK = 40;
constexpr float kTieEpsilon = 0.001f;
constexpr float kDeltaFail = 0.02f;
constexpr float kEpsilonNull = 0.01f;

enum class Arm { A0, A1, A2 };
enum class Regime { R_FULL, R_POOL };

inline const char* armName(Arm a) {
    switch (a) {
        case Arm::A0: return "A0";
        case Arm::A1: return "A1";
        case Arm::A2: return "A2";
    }
    return "UNKNOWN";
}

inline const char* regimeName(Regime r) {
    return r == Regime::R_FULL ? "R_FULL" : "R_POOL";
}

/** Frozen vector store — no embedding generation. */
struct FrozenEmbeddingCache {
    std::map<std::string, std::vector<float>> vectors; // id -> embedding
    std::string embedding_version = "synthetic";

    bool has(const std::string& id) const { return vectors.count(id) > 0; }
    const std::vector<float>* get(const std::string& id) const {
        auto it = vectors.find(id);
        return it == vectors.end() ? nullptr : &it->second;
    }
    void put(std::string id, std::vector<float> v) { vectors[std::move(id)] = std::move(v); }

    /** Deterministic checksum of cache contents for artifact integrity. */
    std::string contentFingerprint() const;
};

struct ChunkRef {
    std::string id;
    std::string embedding_id; // key in FrozenEmbeddingCache
};

struct EvidenceGroup {
    std::string group_id;
    std::vector<std::string> chunk_ids; // interchangeable satisfiers
};

struct CaseSpec {
    std::string case_id;
    std::string query_embedding_id;
    std::string goal_embedding_id; // empty for A0-only paths; required for A1/A2
    std::vector<ChunkRef> corpus;
    std::vector<std::string> essential_chunk_ids;
    std::vector<EvidenceGroup> evidence_groups; // if empty, each essential is its own group
    std::string category;
    std::string match_group_id; // empty if independent
};

struct ChannelContributions {
    float query_vector = 0.f;
    float direction_vector = 0.f;
    float keyword = 0.f;
    float graph = 0.f;
    float trajectory = 0.f;
};

struct ScoredCandidate {
    std::string chunk_id;
    float score = 0.f;
    float query_sim = 0.f;      // cos(Q, chunk) when Q present
    float direction_sim = 0.f;  // cos(D, chunk) for A1; cos(G, chunk) for A2 goal term
    float alpha = 0.f;
    float effective_query_weight = 0.f; // (1-alpha)*wq for A1; 1 for A0; 0.5 for A2
    float effective_direction_weight = 0.f;
    ChannelContributions channels;
};

struct RankResult {
    Arm arm = Arm::A0;
    Regime regime = Regime::R_FULL;
    std::vector<ScoredCandidate> ranked; // descending score; ties keep stable input order among equals
    std::vector<std::string> candidate_pool_ids; // R_POOL membership or full corpus ids
    float alpha = 0.f;
    bool isolation_ok = false;
    std::string isolation_detail;
};

struct CoverageMetrics {
    float hit_at_k = 0.f;
    float essential_precision_at_k = 0.f;
    float essential_ndcg_at_k = 0.f;
    float reciprocal_rank = 0.f;
    float partial_group_coverage = 0.f;
    float complete_group_coverage = 0.f;
};

struct EvidenceDynamics {
    std::vector<std::string> gained;
    std::vector<std::string> retained;
    std::vector<std::string> displaced;
};

enum class OutcomeClass {
    Support,
    Null,
    Caution,
    Fail,
    Inconclusive
};

inline const char* outcomeName(OutcomeClass o) {
    switch (o) {
        case OutcomeClass::Support: return "SUPPORT";
        case OutcomeClass::Null: return "NULL";
        case OutcomeClass::Caution: return "CAUTION";
        case OutcomeClass::Fail: return "FAIL";
        case OutcomeClass::Inconclusive: return "INCONCLUSIVE";
    }
    return "UNKNOWN";
}

struct OutcomeInputs {
    float ci_low = 0.f;
    float ci_high = 0.f;
    bool safeguards_pass = true;
    bool isolation_pass = true;
    bool freeze_ok = true;
};

// --- Scoring (frozen vectors only) ---

float cosine(const std::vector<float>& a, const std::vector<float>& b);

/** A0: score = cos(Q, chunk). */
float scoreA0(const std::vector<float>& q, const std::vector<float>& chunk);

/**
 * A1: existing directional vector core with C=0, wt=wk=wg=0.
 * Uses GragScorer direction/alpha/cosine; does not invoke GragScorer::rescore.
 */
float scoreA1(const std::vector<float>& q,
              const std::vector<float>& g,
              const std::vector<float>& chunk,
              float* alpha_out = nullptr,
              float* eff_qw_out = nullptr,
              float* dir_sim_out = nullptr,
              float* query_sim_out = nullptr);

/** A2 research-only: 0.5*cos(Q,chunk)+0.5*cos(G,chunk). Not in production GragScorer. */
float scoreA2(const std::vector<float>& q,
              const std::vector<float>& g,
              const std::vector<float>& chunk,
              float* query_sim_out = nullptr,
              float* goal_sim_out = nullptr);

/** Dense-Q recall pool (shared across arms). */
std::vector<std::string> denseQueryPool(const FrozenEmbeddingCache& cache,
                                        const std::string& query_embedding_id,
                                        const std::vector<ChunkRef>& corpus,
                                        int recall_k);

RankResult rankCase(const FrozenEmbeddingCache& cache,
                    const CaseSpec& spec,
                    Arm arm,
                    Regime regime,
                    int top_k = kDefaultTopK,
                    int recall_k = kDefaultRecallK);

CoverageMetrics computeCoverage(const std::vector<std::string>& top_k_ids,
                                const CaseSpec& spec,
                                int k = kDefaultTopK);

EvidenceDynamics computeDynamics(const std::vector<std::string>& top_a0,
                                 const std::vector<std::string>& top_arm,
                                 const std::vector<std::string>& essential_ids);

/** Protocol §7.3 ordered classification. */
OutcomeClass classifyOutcome(const OutcomeInputs& in,
                             float epsilon_null = kEpsilonNull);

bool nearlyEqual(float a, float b, float eps = 1e-5f);

/** Artifact: canonical JSON + sha256 hex of payload. */
std::string sha256HexOfString(const std::string& data);
nlohmann::json rankResultToJson(const RankResult& r);
std::string artifactSha256(const nlohmann::json& j);

}  // namespace GragCoreValidation
}  // namespace Thoth
