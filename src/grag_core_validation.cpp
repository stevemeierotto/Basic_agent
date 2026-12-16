/*
 * Copyright (c) 2025 Steve Meierotto
 *
 * Thoth — GRAG-CORE-VALIDATION-v1 research-only mathematical harness
 * (docs/GRAG_CORE_VALIDATION_PROTOCOL.md v1.0 LOCKED)
 *
 * Licensed under the MIT License (see LICENSE in project root)
 */

#include "../include/grag_core_validation.h"

#include "../include/benchmark_environment.h"
#include "../include/grag_scorer.h"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <unordered_set>

namespace Thoth {
namespace GragCoreValidation {

namespace {

constexpr float kAlphaPureRagEps = 0.001f;

std::vector<EvidenceGroup> effectiveGroups(const CaseSpec& spec) {
    if (!spec.evidence_groups.empty()) {
        return spec.evidence_groups;
    }
    std::vector<EvidenceGroup> groups;
    groups.reserve(spec.essential_chunk_ids.size());
    for (const auto& id : spec.essential_chunk_ids) {
        groups.push_back(EvidenceGroup{id, {id}});
    }
    return groups;
}

float dcgBinary(const std::vector<bool>& hits) {
    // Same discount schedule as BenchmarkRunner::calculate_dcg.
    float dcg = 0.0f;
    for (size_t i = 0; i < hits.size(); ++i) {
        if (hits[i]) {
            dcg += 1.0f / std::log2(static_cast<float>(i) + 2.0f);
        }
    }
    return dcg;
}

float idcgBinary(int ideal_hits) {
    float idcg = 0.0f;
    for (int i = 0; i < ideal_hits; ++i) {
        idcg += 1.0f / std::log2(static_cast<float>(i) + 2.0f);
    }
    return idcg;
}

bool ciSubsetOfNull(float L, float U, float epsilon_null) {
    return L >= -epsilon_null && U <= epsilon_null;
}

}  // namespace

std::string FrozenEmbeddingCache::contentFingerprint() const {
    std::ostringstream oss;
    oss << embedding_version << '\n';
    for (const auto& [id, vec] : vectors) {
        oss << id << ':' << vec.size() << ':';
        for (float v : vec) {
            oss << v << ',';
        }
        oss << '\n';
    }
    return Thoth::sha256Hex(oss.str());
}

float cosine(const std::vector<float>& a, const std::vector<float>& b) {
    return GragScorer::cosine_similarity(a, b);
}

float scoreA0(const std::vector<float>& q, const std::vector<float>& chunk) {
    return GragScorer::cosine_similarity(q, chunk);
}

float scoreA1(const std::vector<float>& q,
              const std::vector<float>& g,
              const std::vector<float>& chunk,
              float* alpha_out,
              float* eff_qw_out,
              float* dir_sim_out,
              float* query_sim_out) {
    // Mirror production vector core from GragScorer::rescore with C={}, wt=wk=wg=0.
    // Does not call rescore (avoids TF-IDF / graph / chunk pipeline).
    const std::vector<float> D = GragScorer::compute_direction(g, /*current=*/{});
    const float alpha = GragScorer::compute_alpha(D, kDirectionThreshold);
    const float query_sim = GragScorer::cosine_similarity(q, chunk);
    const float dir_sim = D.empty() ? 0.0f : GragScorer::cosine_similarity(D, chunk);

    float semantic_weight = (1.0f - alpha) * kWq;
    if (alpha < kAlphaPureRagEps) {
        semantic_weight = 1.0f;
    }
    const float score = semantic_weight * query_sim + alpha * kWd * dir_sim;

    if (alpha_out) *alpha_out = alpha;
    if (eff_qw_out) *eff_qw_out = semantic_weight;
    if (dir_sim_out) *dir_sim_out = dir_sim;
    if (query_sim_out) *query_sim_out = query_sim;
    return score;
}

float scoreA2(const std::vector<float>& q,
              const std::vector<float>& g,
              const std::vector<float>& chunk,
              float* query_sim_out,
              float* goal_sim_out) {
    // Research-only; not present in production GragScorer.
    const float qs = GragScorer::cosine_similarity(q, chunk);
    const float gs = GragScorer::cosine_similarity(g, chunk);
    if (query_sim_out) *query_sim_out = qs;
    if (goal_sim_out) *goal_sim_out = gs;
    return kA2QueryWeight * qs + kA2GoalWeight * gs;
}

std::vector<std::string> denseQueryPool(const FrozenEmbeddingCache& cache,
                                        const std::string& query_embedding_id,
                                        const std::vector<ChunkRef>& corpus,
                                        int recall_k) {
    const auto* q = cache.get(query_embedding_id);
    if (!q || recall_k <= 0) {
        return {};
    }

    struct ScoredId {
        std::string id;
        float score = 0.f;
        size_t order = 0;
    };
    std::vector<ScoredId> scored;
    scored.reserve(corpus.size());
    for (size_t i = 0; i < corpus.size(); ++i) {
        const auto* emb = cache.get(corpus[i].embedding_id);
        if (!emb) continue;
        scored.push_back({corpus[i].id, GragScorer::cosine_similarity(*q, *emb), i});
    }

    std::stable_sort(scored.begin(), scored.end(), [](const ScoredId& a, const ScoredId& b) {
        if (std::fabs(a.score - b.score) < kTieEpsilon) {
            return a.order < b.order;
        }
        return a.score > b.score;
    });

    const size_t n = std::min(scored.size(), static_cast<size_t>(recall_k));
    std::vector<std::string> pool;
    pool.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        pool.push_back(scored[i].id);
    }
    return pool;
}

RankResult rankCase(const FrozenEmbeddingCache& cache,
                    const CaseSpec& spec,
                    Arm arm,
                    Regime regime,
                    int top_k,
                    int recall_k) {
    RankResult out;
    out.arm = arm;
    out.regime = regime;

    std::unordered_set<std::string> allow;
    if (regime == Regime::R_POOL) {
        out.candidate_pool_ids =
            denseQueryPool(cache, spec.query_embedding_id, spec.corpus, recall_k);
        for (const auto& id : out.candidate_pool_ids) {
            allow.insert(id);
        }
    } else {
        for (const auto& c : spec.corpus) {
            out.candidate_pool_ids.push_back(c.id);
            allow.insert(c.id);
        }
    }

    const auto* q = cache.get(spec.query_embedding_id);
    const auto* g = cache.get(spec.goal_embedding_id);

    std::ostringstream iso;
    bool isolation_ok = true;

    if (!q) {
        isolation_ok = false;
        iso << "missing_query_embedding;";
    }
    if (arm != Arm::A0 && !g) {
        isolation_ok = false;
        iso << "missing_goal_embedding;";
    }
    // A0 may share CaseSpec.goal_embedding_id for multi-arm cache reuse; scoring
    // never reads G (protocol §2 / §3).

    struct ScoredOrder {
        ScoredCandidate cand;
        size_t order = 0;
    };
    std::vector<ScoredOrder> scored;
    scored.reserve(spec.corpus.size());

    float alpha_case = 0.f;
    for (size_t i = 0; i < spec.corpus.size(); ++i) {
        const auto& cref = spec.corpus[i];
        if (!allow.count(cref.id)) continue;
        const auto* emb = cache.get(cref.embedding_id);
        if (!emb || !q) continue;

        ScoredCandidate sc;
        sc.chunk_id = cref.id;
        sc.channels.keyword = 0.f;
        sc.channels.graph = 0.f;
        sc.channels.trajectory = 0.f;

        if (arm == Arm::A0) {
            sc.score = scoreA0(*q, *emb);
            sc.query_sim = sc.score;
            sc.effective_query_weight = 1.f;
            sc.effective_direction_weight = 0.f;
            sc.alpha = 0.f;
            sc.channels.query_vector = sc.score;
            sc.channels.direction_vector = 0.f;
            alpha_case = 0.f;
        } else if (arm == Arm::A1) {
            if (!g) continue;
            float alpha = 0.f, eqw = 0.f, ds = 0.f, qs = 0.f;
            sc.score = scoreA1(*q, *g, *emb, &alpha, &eqw, &ds, &qs);
            sc.alpha = alpha;
            sc.effective_query_weight = eqw;
            sc.effective_direction_weight = alpha * kWd;
            sc.query_sim = qs;
            sc.direction_sim = ds;
            sc.channels.query_vector = eqw * qs;
            sc.channels.direction_vector = alpha * kWd * ds;
            alpha_case = alpha;
        } else {  // A2
            if (!g) continue;
            float qs = 0.f, gs = 0.f;
            sc.score = scoreA2(*q, *g, *emb, &qs, &gs);
            sc.query_sim = qs;
            sc.direction_sim = gs;
            sc.effective_query_weight = kA2QueryWeight;
            sc.effective_direction_weight = kA2GoalWeight;
            sc.alpha = 0.f;
            sc.channels.query_vector = kA2QueryWeight * qs;
            sc.channels.direction_vector = kA2GoalWeight * gs;
            alpha_case = 0.f;
        }

        if (sc.channels.keyword != 0.f || sc.channels.graph != 0.f ||
            sc.channels.trajectory != 0.f) {
            isolation_ok = false;
            iso << "nonzero_disabled_channel:" << cref.id << ';';
        }

        scored.push_back({std::move(sc), i});
    }

    std::stable_sort(scored.begin(), scored.end(), [](const ScoredOrder& a, const ScoredOrder& b) {
        if (std::fabs(a.cand.score - b.cand.score) < kTieEpsilon) {
            return a.order < b.order;
        }
        return a.cand.score > b.cand.score;
    });

    out.ranked.reserve(scored.size());
    for (auto& s : scored) {
        out.ranked.push_back(std::move(s.cand));
    }
    out.alpha = alpha_case;

    // Truncation for metric consumers is done by callers via top_k on ids;
    // keep full ranked list for diagnostics (protocol: full candidate scores).
    (void)top_k;

    out.isolation_ok = isolation_ok;
    out.isolation_detail = iso.str();
    return out;
}

CoverageMetrics computeCoverage(const std::vector<std::string>& top_k_ids,
                                const CaseSpec& spec,
                                int k) {
    CoverageMetrics m;
    const int use_k = std::min(k, static_cast<int>(top_k_ids.size()));
    std::unordered_set<std::string> essential(spec.essential_chunk_ids.begin(),
                                              spec.essential_chunk_ids.end());

    int hits = 0;
    float first_rr = 0.f;
    std::vector<bool> hit_mask;
    hit_mask.reserve(static_cast<size_t>(use_k));
    for (int i = 0; i < use_k; ++i) {
        const bool hit = essential.count(top_k_ids[static_cast<size_t>(i)]) > 0;
        hit_mask.push_back(hit);
        if (hit) {
            ++hits;
            if (first_rr <= 0.f) {
                first_rr = 1.0f / static_cast<float>(i + 1);
            }
        }
    }

    m.hit_at_k = hits > 0 ? 1.f : 0.f;
    m.essential_precision_at_k =
        use_k > 0 ? static_cast<float>(hits) / static_cast<float>(k) : 0.f;
    m.reciprocal_rank = first_rr;

    const int ideal = std::min(static_cast<int>(essential.size()), k);
    const float idcg = idcgBinary(ideal);
    const float dcg = dcgBinary(hit_mask);
    m.essential_ndcg_at_k = (idcg > 0.f) ? (dcg / idcg) : 0.f;

    const auto groups = effectiveGroups(spec);
    if (groups.empty()) {
        m.partial_group_coverage = 0.f;
        m.complete_group_coverage = 0.f;
        return m;
    }

    std::unordered_set<std::string> top_set(top_k_ids.begin(),
                                            top_k_ids.begin() + use_k);
    int groups_hit = 0;
    for (const auto& g : groups) {
        bool any = false;
        for (const auto& cid : g.chunk_ids) {
            if (top_set.count(cid)) {
                any = true;
                break;
            }
        }
        if (any) ++groups_hit;
    }
    m.partial_group_coverage =
        static_cast<float>(groups_hit) / static_cast<float>(groups.size());
    m.complete_group_coverage = (groups_hit == static_cast<int>(groups.size())) ? 1.f : 0.f;
    return m;
}

EvidenceDynamics computeDynamics(const std::vector<std::string>& top_a0,
                                 const std::vector<std::string>& top_arm,
                                 const std::vector<std::string>& essential_ids) {
    EvidenceDynamics d;
    std::unordered_set<std::string> E(essential_ids.begin(), essential_ids.end());
    std::unordered_set<std::string> Ta0;
    std::unordered_set<std::string> Tarm;
    for (const auto& id : top_a0) {
        if (E.count(id)) Ta0.insert(id);
    }
    for (const auto& id : top_arm) {
        if (E.count(id)) Tarm.insert(id);
    }
    for (const auto& id : Tarm) {
        if (!Ta0.count(id)) d.gained.push_back(id);
        else d.retained.push_back(id);
    }
    for (const auto& id : Ta0) {
        if (!Tarm.count(id)) d.displaced.push_back(id);
    }
    std::sort(d.gained.begin(), d.gained.end());
    std::sort(d.retained.begin(), d.retained.end());
    std::sort(d.displaced.begin(), d.displaced.end());
    return d;
}

OutcomeClass classifyOutcome(const OutcomeInputs& in, float epsilon_null) {
    // Protocol §7.3 — ordered mutually exclusive rules.
    if (!in.isolation_pass) {
        return OutcomeClass::Fail;
    }
    if (!in.freeze_ok) {
        return OutcomeClass::Inconclusive;
    }
    const bool in_null = ciSubsetOfNull(in.ci_low, in.ci_high, epsilon_null);
    if (in_null && in.safeguards_pass) {
        return OutcomeClass::Null;
    }
    if (in_null && !in.safeguards_pass) {
        return OutcomeClass::Caution;
    }
    if (in.safeguards_pass && in.ci_low > 0.f && in.ci_high > epsilon_null) {
        return OutcomeClass::Support;
    }
    if (!in.safeguards_pass && in.ci_low > 0.f && in.ci_high > epsilon_null) {
        return OutcomeClass::Caution;
    }
    if (in.ci_high < 0.f && in.ci_low < -epsilon_null) {
        return OutcomeClass::Fail;
    }
    return OutcomeClass::Inconclusive;
}

bool nearlyEqual(float a, float b, float eps) {
    return std::fabs(a - b) <= eps;
}

std::string sha256HexOfString(const std::string& data) {
    return Thoth::sha256Hex(data);
}

nlohmann::json rankResultToJson(const RankResult& r) {
    nlohmann::json j;
    j["arm"] = armName(r.arm);
    j["regime"] = regimeName(r.regime);
    j["alpha"] = r.alpha;
    j["isolation_ok"] = r.isolation_ok;
    j["isolation_detail"] = r.isolation_detail;
    j["candidate_pool_ids"] = r.candidate_pool_ids;
    j["ranked"] = nlohmann::json::array();
    for (const auto& c : r.ranked) {
        j["ranked"].push_back({
            {"chunk_id", c.chunk_id},
            {"score", c.score},
            {"query_sim", c.query_sim},
            {"direction_sim", c.direction_sim},
            {"alpha", c.alpha},
            {"effective_query_weight", c.effective_query_weight},
            {"effective_direction_weight", c.effective_direction_weight},
            {"channels",
             {{"query_vector", c.channels.query_vector},
              {"direction_vector", c.channels.direction_vector},
              {"keyword", c.channels.keyword},
              {"graph", c.channels.graph},
              {"trajectory", c.channels.trajectory}}},
        });
    }
    return j;
}

std::string artifactSha256(const nlohmann::json& j) {
    return Thoth::sha256Hex(j.dump());
}

}  // namespace GragCoreValidation
}  // namespace Thoth
