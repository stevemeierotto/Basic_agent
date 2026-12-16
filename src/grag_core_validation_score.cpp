/*
 * Copyright (c) 2025 Steve Meierotto
 *
 * Thoth — GRAG-CORE-VALIDATION-v1 score-from-cache pipeline (research-only)
 *
 * Licensed under the MIT License (see LICENSE in project root)
 */

#include "../include/grag_core_validation_runner.h"

#include "../include/benchmark_environment.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace Thoth {
namespace GragCoreValidation {

namespace {

namespace fs = std::filesystem;

bool writeTextFile(const std::string& path, const std::string& body, std::string* err) {
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        if (err) *err = "cannot write: " + path;
        return false;
    }
    out << body;
    if (!out) {
        if (err) *err = "write failed: " + path;
        return false;
    }
    return true;
}

std::string readAll(const std::string& path, std::string* err) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        if (err) *err = "cannot open: " + path;
        return {};
    }
    std::ostringstream oss;
    oss << in.rdbuf();
    return oss.str();
}

nlohmann::json coverageToJson(const CoverageMetrics& m) {
    return {
        {"hit_at_k", m.hit_at_k},
        {"essential_precision_at_k", m.essential_precision_at_k},
        {"essential_ndcg_at_k", m.essential_ndcg_at_k},
        {"reciprocal_rank", m.reciprocal_rank},
        {"partial_group_coverage", m.partial_group_coverage},
        {"complete_group_coverage", m.complete_group_coverage},
    };
}

nlohmann::json dynamicsToJson(const EvidenceDynamics& d) {
    return {{"gained", d.gained}, {"retained", d.retained}, {"displaced", d.displaced}};
}

nlohmann::json aggregateToJson(const AggregateContrast& a) {
    return {
        {"contrast_id", a.contrast_id},
        {"regime", regimeName(a.regime)},
        {"n_cases", a.n_cases},
        {"mean_delta_ndcg", a.mean_delta_ndcg},
        {"ci_low", a.ci_low},
        {"ci_high", a.ci_high},
        {"safeguards_pass", a.safeguards_pass},
        {"category_safeguard_pass", a.category_safeguard_pass},
        {"m_interf_safeguard_pass", a.m_interf_safeguard_pass},
        {"m_interf_mean_delta", a.m_interf_mean_delta},
        {"m_interf_n_cases", a.m_interf_n_cases},
        {"isolation_pass", a.isolation_pass},
        {"freeze_ok", a.freeze_ok},
        {"outcome", outcomeName(a.outcome)},
        {"category_mean_delta", a.category_mean_delta},
        {"bootstrap_replicates", a.bootstrap_replicates},
        {"ties_visibility_ok", a.ties_visibility_ok},
        {"wins", a.wins},
        {"losses", a.losses},
        {"ties", a.ties},
    };
}

std::map<std::string, float> collectDelta(const std::vector<CaseArmRegimeResult>& rows,
                                          Arm arm,
                                          Regime regime) {
    std::map<std::string, float> a0;
    std::map<std::string, float> ax;
    for (const auto& row : rows) {
        if (!row.metrics_defined || row.regime != regime) continue;
        if (row.arm == Arm::A0) a0[row.blind_id] = row.coverage.essential_ndcg_at_k;
        if (row.arm == arm) ax[row.blind_id] = row.coverage.essential_ndcg_at_k;
    }
    std::map<std::string, float> d;
    for (const auto& [id, v] : ax) {
        auto it = a0.find(id);
        d[id] = v - (it == a0.end() ? 0.f : it->second);
    }
    return d;
}

float meanOfMap(const std::map<std::string, float>& m,
                const std::unordered_set<std::string>& allow) {
    float s = 0.f;
    int n = 0;
    for (const auto& [id, v] : m) {
        if (!allow.empty() && !allow.count(id)) continue;
        s += v;
        ++n;
    }
    return n > 0 ? s / static_cast<float>(n) : 0.f;
}

std::vector<float> unitFromSeed(const std::string& key, int dim, float bias0) {
    // Deterministic embedding; bias0 tilts first dim for planted A1 lift.
    std::vector<float> v(static_cast<size_t>(dim), 0.f);
    const std::string h = Thoth::sha256Hex(key);
    for (int i = 0; i < dim; ++i) {
        unsigned int b = 0;
        std::stringstream ss;
        ss << std::hex << h.substr(static_cast<size_t>((i * 2) % (h.size() / 2)), 2);
        ss >> b;
        v[static_cast<size_t>(i)] = (static_cast<float>(b) / 255.f) * 2.f - 1.f;
    }
    v[0] += bias0;
    float norm = 0.f;
    for (float x : v) norm += x * x;
    norm = std::sqrt(norm);
    if (norm > 0.f) {
        for (float& x : v) x /= norm;
    }
    return v;
}

}  // namespace

bool loadCorpusChunksJsonl(const std::string& path, CorpusLoadResult* out, std::string* err) {
    if (!out) {
        if (err) *err = "out null";
        return false;
    }
    out->refs.clear();
    out->chunk_texts.clear();
    out->chunks_sha256 = sha256FileHex(path);
    if (out->chunks_sha256.empty()) {
        if (err) *err = "cannot hash corpus: " + path;
        return false;
    }
    std::ifstream in(path);
    if (!in) {
        if (err) *err = "cannot open corpus: " + path;
        return false;
    }
    std::string line;
    int line_no = 0;
    while (std::getline(in, line)) {
        ++line_no;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        nlohmann::json j = nlohmann::json::parse(line, nullptr, false);
        if (j.is_discarded()) {
            if (err) *err = "bad corpus JSON at line " + std::to_string(line_no);
            return false;
        }
        if (!j.contains("chunk_id") || !j["chunk_id"].is_string()) {
            if (err) *err = "missing chunk_id at line " + std::to_string(line_no);
            return false;
        }
        const std::string id = j["chunk_id"].get<std::string>();
        if (id.empty()) {
            if (err) *err = "empty chunk_id at line " + std::to_string(line_no);
            return false;
        }
        if (out->chunk_texts.count(id)) {
            if (err) *err = "duplicate chunk_id: " + id;
            return false;
        }
        std::string text;
        if (j.contains("text") && j["text"].is_string()) text = j["text"].get<std::string>();
        if (text.empty()) {
            if (err) *err = "empty text for chunk_id: " + id;
            return false;
        }
        out->chunk_texts[id] = text;
        out->refs.push_back(ChunkRef{id, "E:" + id});
    }
    out->n_chunks = static_cast<int>(out->refs.size());
    if (out->n_chunks == 0) {
        if (err) *err = "corpus empty: " + path;
        return false;
    }
    return true;
}

bool requireCorpusChunksSha(const CorpusLoadResult& corpus,
                            const std::string& expected_sha,
                            std::string* err) {
    if (corpus.chunks_sha256 != expected_sha) {
        if (err) {
            *err = "corpus sha mismatch: got=" + corpus.chunks_sha256 + " want=" + expected_sha;
        }
        return false;
    }
    return true;
}

bool loadEmbeddingCacheFile(const std::string& path,
                            EmbeddingCacheDocument* out,
                            std::string* err) {
    const std::string body = readAll(path, err);
    if (body.empty() && err && !err->empty()) return false;
    nlohmann::json j = nlohmann::json::parse(body, nullptr, false);
    if (j.is_discarded()) {
        if (err) *err = "embedding cache is not valid JSON: " + path;
        return false;
    }
    return embeddingCacheFromJson(j, out, err);
}

bool requireCacheCoversCases(const EmbeddingCacheDocument& cache,
                             const std::vector<RunnableCase>& cases,
                             std::string* err) {
    for (const auto& rc : cases) {
        if (!rc.metrics_defined) continue;
        if (!cache.cache.has(rc.spec.query_embedding_id)) {
            if (err) *err = "missing query embedding: " + rc.spec.query_embedding_id;
            return false;
        }
        if (!rc.spec.goal_embedding_id.empty() && !cache.cache.has(rc.spec.goal_embedding_id)) {
            if (err) *err = "missing goal embedding: " + rc.spec.goal_embedding_id;
            return false;
        }
        for (const auto& cref : rc.spec.corpus) {
            if (!cache.cache.has(cref.embedding_id)) {
                if (err) *err = "missing chunk embedding: " + cref.embedding_id;
                return false;
            }
        }
    }
    return true;
}

bool requireCacheMatchesExpectations(const EmbeddingCacheDocument& cache,
                                     const EmbeddingCacheExpectations& expect,
                                     std::string* err) {
    if (!expect.embedding_version.empty() && cache.embedding_version != expect.embedding_version) {
        if (err) {
            *err = "embedding_version mismatch: got=" + cache.embedding_version +
                   " want=" + expect.embedding_version;
        }
        return false;
    }
    if (!expect.backend_id.empty() && cache.backend_id != expect.backend_id) {
        if (err) {
            *err = "backend_id mismatch: got=" + cache.backend_id + " want=" + expect.backend_id;
        }
        return false;
    }
    if (expect.dim > 0) {
        for (const auto& [id, vec] : cache.cache.vectors) {
            if (vec.size() != expect.dim) {
                if (err) {
                    *err = "dim mismatch for " + id + " got=" + std::to_string(vec.size()) +
                           " want=" + std::to_string(expect.dim);
                }
                return false;
            }
        }
    }
    return true;
}

bool requireCacheContentBinding(const EmbeddingCacheDocument& cache,
                                const CorpusLoadResult& corpus,
                                const std::vector<RunnableCase>& cases,
                                std::string* err) {
    std::unordered_map<std::string, std::string> want_sha;
    for (const auto& [cid, text] : corpus.chunk_texts) {
        want_sha["E:" + cid] = Thoth::sha256Hex(text);
    }
    for (const auto& rc : cases) {
        if (!rc.prompt.query.empty()) {
            want_sha["Q:" + rc.eligibility.blind_id] = Thoth::sha256Hex(rc.prompt.query);
        }
        if (!rc.prompt.goal.empty()) {
            want_sha["G:" + rc.eligibility.blind_id] = Thoth::sha256Hex(rc.prompt.goal);
        }
    }
    for (const auto& e : cache.manifest) {
        auto it = want_sha.find(e.embedding_id);
        if (it == want_sha.end()) continue;  // allow extra ids
        if (e.content_sha256 != it->second) {
            if (err) {
                *err = "content binding mismatch for " + e.embedding_id +
                       " (corpus/query/goal text does not match cache manifest)";
            }
            return false;
        }
    }
    // Required ids for scored cases must appear in manifest with binding.
    for (const auto& rc : cases) {
        if (!rc.metrics_defined) continue;
        for (const auto& id :
             {rc.spec.query_embedding_id, rc.spec.goal_embedding_id}) {
            if (id.empty()) continue;
            bool found = false;
            for (const auto& e : cache.manifest) {
                if (e.embedding_id == id) {
                    found = true;
                    break;
                }
            }
            if (!found) {
                if (err) *err = "manifest missing required id: " + id;
                return false;
            }
        }
    }
    return true;
}

bool designateOfficialBenchmarkResult(bool synthetic_fixture,
                                      bool locked_pins_match,
                                      bool corpus_sha_pinned,
                                      bool cache_provenance_verified,
                                      bool official_statistical_config) {
    if (synthetic_fixture) return false;
    if (!locked_pins_match) return false;
    if (!corpus_sha_pinned) return false;
    if (!cache_provenance_verified) return false;
    if (!official_statistical_config) return false;
    return true;
}

nlohmann::json bootstrapDrawPlanToJson(const BootstrapDrawPlan& plan, const std::string& frame_id) {
    nlohmann::json j;
    j["frame_id"] = frame_id;
    j["seed"] = plan.seed;
    j["replicates"] = plan.replicates;
    j["content_sha256"] = bootstrapDrawPlanContentSha(plan);
    j["replicate_case_ids"] = plan.replicate_case_ids;
    return j;
}

std::string bootstrapDrawPlanContentSha(const BootstrapDrawPlan& plan) {
    std::ostringstream oss;
    oss << plan.seed << '\n' << plan.replicates << '\n';
    for (const auto& rep : plan.replicate_case_ids) {
        for (size_t i = 0; i < rep.size(); ++i) {
            if (i) oss << ',';
            oss << rep[i];
        }
        oss << '\n';
    }
    return Thoth::sha256Hex(oss.str());
}

bool buildSyntheticOfficialPopulationFixture(CorpusLoadResult* corpus,
                                             EmbeddingCacheDocument* cache,
                                             std::vector<RunnableCase>* cases,
                                             std::string* err) {
    if (!corpus || !cache || !cases) {
        if (err) *err = "null out";
        return false;
    }
    corpus->refs.clear();
    corpus->chunk_texts.clear();
    cases->clear();

    // Compact corpus: c00..c39
    constexpr int kChunks = 40;
    constexpr int kDim = 8;
    std::vector<std::pair<std::string, std::string>> texts;
    for (int i = 0; i < kChunks; ++i) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "c%02d", i);
        const std::string id = buf;
        const std::string text = "synthetic chunk text " + id;
        corpus->chunk_texts[id] = text;
        corpus->refs.push_back(ChunkRef{id, "E:" + id});
        texts.emplace_back("E:" + id, text);
    }
    corpus->n_chunks = kChunks;
    corpus->chunks_sha256 = Thoth::sha256Hex("synthetic_panel_population_v1");

    auto add_case = [&](const std::string& blind, const std::string& cat, const std::string& mg,
                        const std::string& role, bool primary, bool metrics, bool gce, bool mi,
                        const std::string& answerability, const std::vector<EvidenceGroup>& groups,
                        const std::string& q, const std::string& g, float q_bias, float g_bias) {
        RunnableCase rc;
        rc.eligibility.blind_id = blind;
        rc.eligibility.case_id = blind;
        rc.eligibility.category = cat;
        rc.eligibility.match_group_id = mg;
        rc.eligibility.match_role = role;
        rc.eligibility.primary_eligible = primary;
        rc.eligibility.gce_member = gce;
        rc.eligibility.m_interf_safeguard_eligible = mi;
        rc.eligibility.answerability = answerability;
        rc.eligibility.n_essential_groups = static_cast<int>(groups.size());
        rc.eligibility.relevance_metrics =
            metrics ? "score_supported_essential_groups" : "undefined_unscored_control";
        rc.eligibility.disposition =
            answerability == "partial" ? "HOLD_PARTIAL"
                                       : (answerability == "none" ? "HOLD_NONE" : "PROPOSE");
        rc.prompt = BlindPrompt{blind, q, g};
        rc.key.blind_id = blind;
        rc.key.answerability = answerability;
        rc.key.essential_groups = groups;
        rc.key.supporting_chunk_ids = {"c39"};  // never used for ranking
        if (answerability == "partial") {
            rc.key.missing_requirements = {"unsupported requirement (not a retrieval target)"};
        }
        rc.metrics_defined = metrics;
        if (metrics) {
            rc.spec.case_id = blind;
            rc.spec.category = cat;
            rc.spec.match_group_id = mg;
            rc.spec.query_embedding_id = "Q:" + blind;
            rc.spec.goal_embedding_id = "G:" + blind;
            rc.spec.corpus = corpus->refs;
            rc.spec.evidence_groups = groups;
            std::unordered_set<std::string> seen;
            for (const auto& eg : groups) {
                for (const auto& cid : eg.chunk_ids) {
                    if (seen.insert(cid).second) rc.spec.essential_chunk_ids.push_back(cid);
                }
            }
        }
        texts.emplace_back("Q:" + blind, q);
        texts.emplace_back("G:" + blind, g);
        // Plant biases into synthetic vectors after synthesize by overwriting.
        (void)q_bias;
        (void)g_bias;
        cases->push_back(std::move(rc));
    };

    int blind_n = 1;
    auto next_blind = [&]() {
        // Reserve BLIND-018 for the unscored DIST control (eligibility role).
        while (blind_n == 18) ++blind_n;
        char b[32];
        std::snprintf(b, sizeof(b), "BLIND-%03d", blind_n++);
        return std::string(b);
    };

    // AMB: 10 pairs, different essentials
    for (int p = 1; p <= 10; ++p) {
        char mg[32];
        std::snprintf(mg, sizeof(mg), "M-DISAMB-%02d", p);
        const int ea = (p - 1) % 20;
        const int eb = (p - 1 + 10) % 20;
        char ca[8], cb[8];
        std::snprintf(ca, sizeof(ca), "c%02d", ea);
        std::snprintf(cb, sizeof(cb), "c%02d", eb);
        const std::string ba = next_blind();
        const std::string bb = next_blind();
        add_case(ba, "AMB", mg, "A", true, true, false, false, "full", {{"E1", {ca}}},
                 "amb shared query " + std::to_string(p), "amb goal A " + std::to_string(p), 0.f,
                 0.2f);
        add_case(bb, "AMB", mg, "B", true, true, false, false, "full", {{"E1", {cb}}},
                 "amb shared query " + std::to_string(p), "amb goal B " + std::to_string(p), 0.f,
                 -0.2f);
    }

    // UNA: 10 pairs; pair 05 = GCE (different E*); others identical E* and m_interf eligible
    for (int p = 1; p <= 10; ++p) {
        char mg[32];
        std::snprintf(mg, sizeof(mg), "M-INTERF-%02d", p);
        const bool gce = (p == 5);
        const bool mi = !gce;
        char ca[8], cb[8];
        if (gce) {
            std::snprintf(ca, sizeof(ca), "c%02d", 20);
            std::snprintf(cb, sizeof(cb), "c%02d", 21);
        } else {
            std::snprintf(ca, sizeof(ca), "c%02d", 22 + ((p - 1) % 5));
            std::snprintf(cb, sizeof(cb), "%s", ca);
        }
        const std::string ba = next_blind();
        const std::string bb = next_blind();
        add_case(ba, "UNA", mg, "A", true, true, gce, mi, "full", {{"E1", {ca}}},
                 "una shared query " + std::to_string(p), "una goal A " + std::to_string(p), 0.f,
                 0.1f);
        add_case(bb, "UNA", mg, "B", true, true, gce, mi, "full", {{"E1", {cb}}},
                 "una shared query " + std::to_string(p), "una goal B " + std::to_string(p), 0.f,
                 -0.1f);
    }

    // REQ: 20 — first 8 partial; planted A1-friendly essentials on c30
    for (int i = 1; i <= 20; ++i) {
        const bool partial = (i <= 8);
        char cid[8];
        std::snprintf(cid, sizeof(cid), "c%02d", 30);
        add_case(next_blind(), "REQ", "", "", true, true, false, false,
                 partial ? "partial" : "full", {{"E1", {cid}}}, "req query " + std::to_string(i),
                 "req goal " + std::to_string(i), 0.f, 0.5f);
    }

    // CMP: 20 — 4 partial
    for (int i = 1; i <= 20; ++i) {
        const bool partial = (i <= 4);
        char cid[8];
        std::snprintf(cid, sizeof(cid), "c%02d", 31);
        add_case(next_blind(), "CMP", "", "", true, true, false, false,
                 partial ? "partial" : "full", {{"E1", {cid}}}, "cmp query " + std::to_string(i),
                 "cmp goal " + std::to_string(i), 0.f, 0.f);
    }

    // DIST: 19 primary + 1 unscored control (BLIND-018 role) = 20 rows
    for (int i = 1; i <= 19; ++i) {
        char cid[8];
        std::snprintf(cid, sizeof(cid), "c%02d", 32);
        add_case(next_blind(), "DIST", "", "", true, true, false, false, "full", {{"E1", {cid}}},
                 "dist query " + std::to_string(i), "dist goal " + std::to_string(i), 0.f, 0.f);
    }
    // Unscored control — force id BLIND-018 style last
    {
        RunnableCase rc;
        // Replace last allocated pattern: use explicit BLIND-100 for clarity; eligibility
        // treats as unscored like 018.
        rc.eligibility.blind_id = "BLIND-018";
        rc.eligibility.case_id = "PF-DIST-04";
        rc.eligibility.category = "DIST";
        rc.eligibility.primary_eligible = false;
        rc.eligibility.answerability = "none";
        rc.eligibility.relevance_metrics = "undefined_unscored_control";
        rc.eligibility.disposition = "HOLD_NONE";
        rc.prompt = BlindPrompt{"BLIND-018", "unanswerable control query", "n/a"};
        rc.key.blind_id = "BLIND-018";
        rc.key.answerability = "none";
        rc.metrics_defined = false;
        // Remove accidental duplicate if next_blind already used 100 ids — we built 99
        // primary-eligible + need exactly one unscored. Count cases so far:
        // AMB20+UNA20+REQ20+CMP20+DIST19 = 99; then push 018.
        cases->push_back(std::move(rc));
    }

    if (cases->size() != 100) {
        if (err) *err = "synthetic population size " + std::to_string(cases->size());
        return false;
    }

    // Build cache from texts, then overwrite Q/G/E vectors with planted biases for REQ.
    if (!synthesizeEmbeddingCache(texts, kDim, "synthetic_panel_population_v1", cache, err)) {
        return false;
    }
    // Plant: make goal embeddings for REQ cases align with essential chunk c30, and
    // query embeddings align with a distractor so A0 prefers distractor, A1 prefers c30.
    const auto ess = unitFromSeed("plant:E:c30", kDim, 0.8f);
    const auto dist = unitFromSeed("plant:E:c33", kDim, 0.8f);
    cache->cache.put("E:c30", ess);
    cache->cache.put("E:c33", dist);
    for (const auto& rc : *cases) {
        if (rc.eligibility.category != "REQ" || !rc.metrics_defined) continue;
        cache->cache.put(rc.spec.query_embedding_id, dist);
        cache->cache.put(rc.spec.goal_embedding_id, ess);
    }
    cache->content_fingerprint = recomputeEmbeddingCacheFingerprint(*cache);
    if (!validateEmbeddingCacheIntegrity(*cache, err)) return false;
    return true;
}

bool scoreLoadedCases(const FrozenEmbeddingCache& cache,
                      const std::vector<RunnableCase>& cases,
                      uint64_t bootstrap_seed,
                      int bootstrap_replicates,
                      bool freeze_ok,
                      ScoreFromCacheResult* out,
                      std::string* err) {
    if (!out) {
        if (err) *err = "out null";
        return false;
    }
    std::vector<BootstrapUnit> primary;
    std::vector<BootstrapUnit> mi;
    if (!buildBootstrapUnits(cases, &primary, &mi, err)) return false;

    bool isolation_all = true;
    std::vector<CaseArmRegimeResult> per_case;
    for (const auto& rc : cases) {
        auto rows = evaluateCase(cache, rc);
        for (const auto& row : rows) {
            if (row.metrics_defined && !row.isolation_ok) isolation_all = false;
            per_case.push_back(row);
        }
    }

    const auto primary_plan =
        planStratifiedCaseWeightedDraws(primary, bootstrap_seed, bootstrap_replicates);
    const auto mi_plan =
        planMInterfPairDraws(mi, bootstrap_seed ^ kMInterfBootstrapSeedSalt, bootstrap_replicates);

    std::vector<AggregateContrast> aggregates;
    for (Regime regime : {Regime::R_FULL, Regime::R_POOL}) {
        auto p1 = collectDelta(per_case, Arm::A1, regime);
        auto p2 = collectDelta(per_case, Arm::A2, regime);
        aggregates.push_back(classifyContrast("P1", regime, cases, p1, primary, mi, isolation_all,
                                              freeze_ok, bootstrap_seed, bootstrap_replicates,
                                              &primary_plan, &mi_plan));
        aggregates.push_back(classifyContrast("P2", regime, cases, p2, primary, mi, isolation_all,
                                              freeze_ok, bootstrap_seed, bootstrap_replicates,
                                              &primary_plan, &mi_plan));
    }

    auto p1_full = collectDelta(per_case, Arm::A1, Regime::R_FULL);
    std::unordered_set<std::string> full_ids;
    std::unordered_set<std::string> partial_ids;
    std::unordered_set<std::string> primary_ids;
    for (const auto& rc : cases) {
        if (!rc.metrics_defined) continue;
        primary_ids.insert(rc.eligibility.blind_id);
        if (rc.eligibility.answerability == "partial") partial_ids.insert(rc.eligibility.blind_id);
        else if (rc.eligibility.answerability == "full") full_ids.insert(rc.eligibility.blind_id);
    }
    out->sensitivity = {
        {"primary", static_cast<int>(primary_ids.size()), meanOfMap(p1_full, primary_ids)},
        {"full_only", static_cast<int>(full_ids.size()), meanOfMap(p1_full, full_ids)},
        {"partial_only", static_cast<int>(partial_ids.size()), meanOfMap(p1_full, partial_ids)},
    };

    out->cases = cases;
    out->primary_units = std::move(primary);
    out->m_interf_units = std::move(mi);
    out->primary_draw_plan = primary_plan;
    out->m_interf_draw_plan = mi_plan;
    out->per_case = std::move(per_case);
    out->aggregates = std::move(aggregates);
    out->isolation_pass = isolation_all;
    out->freeze_ok = freeze_ok;
    for (const auto& a : out->aggregates) {
        if (a.contrast_id == "P1" && a.regime == Regime::R_FULL) {
            out->category_mean_delta_p1_rfull = a.category_mean_delta;
        }
    }

    nlohmann::json det;
    det["cache_fingerprint"] = out->cache_fingerprint;
    det["primary_plan_sha"] = bootstrapDrawPlanContentSha(out->primary_draw_plan);
    det["m_interf_plan_sha"] = bootstrapDrawPlanContentSha(out->m_interf_draw_plan);
    det["aggregates"] = nlohmann::json::array();
    for (const auto& a : out->aggregates) det["aggregates"].push_back(aggregateToJson(a));
    det["sensitivity"] = nlohmann::json::array();
    for (const auto& s : out->sensitivity) {
        det["sensitivity"].push_back(
            {{"slice_id", s.slice_id}, {"n_cases", s.n_cases}, {"mean_delta_ndcg", s.mean_delta_ndcg}});
    }
    out->package_content_fingerprint = Thoth::sha256Hex(det.dump());
    return true;
}

bool runScoreFromCache(const ScoreFromCacheConfig& cfg,
                       ScoreFromCacheResult* out,
                       std::string* err) {
    if (!out) {
        if (err) *err = "out null";
        return false;
    }
    *out = ScoreFromCacheResult{};
    out->synthetic_fixture = cfg.synthetic_panel_fixture;

    if (cfg.require_official_stats) {
        if (!requireOfficialStatisticalConfig(cfg.bootstrap_seed, cfg.bootstrap_replicates, err)) {
            return false;
        }
    }
    out->official_statistical_config =
        isOfficialStatisticalConfig(cfg.bootstrap_seed, cfg.bootstrap_replicates);

    CorpusLoadResult corpus;
    EmbeddingCacheDocument cache_doc;
    std::vector<RunnableCase> cases;

    if (cfg.synthetic_panel_fixture) {
        if (!buildSyntheticOfficialPopulationFixture(&corpus, &cache_doc, &cases, err)) {
            return false;
        }
        out->pins.protocol_sha256 = kProtocolSha256;
        out->pins.eligibility_addendum_sha256 = kEligibilityAddendumSha256;
        out->pins.corpus_chunks_sha256 = "synthetic_not_real_corpus";
        out->pins.evidence_key_sha256 = "synthetic_not_real_key";
        out->pins.corpus_freeze_id = "synthetic_panel_population_v1";
        out->pins.label_freeze_id = "synthetic_panel_population_v1";
        out->freeze_ok = true;  // fixture-internal only
        out->locked_pins_match = false;
        out->corpus_sha_pinned = false;
        // Bind synthetic texts for internal consistency; still not official provenance.
        if (!requireCacheContentBinding(cache_doc, corpus, cases, err)) return false;
        out->cache_provenance_verified = false;
    } else {
        if (cfg.label_seal_dir.empty() || cfg.corpus_chunks_path.empty() ||
            cfg.embedding_cache_path.empty()) {
            if (err) {
                *err = "score-from-cache requires --label-seal, --corpus-chunks, --embedding-cache";
            }
            return false;
        }
        if (!verifyLabelSealLayout(cfg.label_seal_dir, cfg.corpus_chunks_path, &out->pins, err)) {
            return false;
        }
        out->locked_pins_match = pinsMatchExpected(out->pins, err);
        if (!out->locked_pins_match) return false;

        if (!loadCorpusChunksJsonl(cfg.corpus_chunks_path, &corpus, err)) return false;
        out->corpus_sha_pinned = false;
        if (cfg.enforce_corpus_sha_pin) {
            if (!requireCorpusChunksSha(corpus, kCorpusChunksSha256, err)) return false;
            out->corpus_sha_pinned = true;
        }
        if (!loadEmbeddingCacheFile(cfg.embedding_cache_path, &cache_doc, err)) return false;
        if (!cfg.cache_expect.embedding_version.empty() || !cfg.cache_expect.backend_id.empty() ||
            cfg.cache_expect.dim > 0) {
            if (!requireCacheMatchesExpectations(cache_doc, cfg.cache_expect, err)) return false;
        }

        const std::string elig = cfg.label_seal_dir + "/eligibility/case_eligibility.jsonl";
        const std::string key = cfg.label_seal_dir + "/frozen_key/panel_f_proposed_key_v2.jsonl";
        const std::string pkt = cfg.label_seal_dir + "/cases/adjudication_packet.jsonl";
        if (!loadPanelFCases(elig, key, pkt, corpus.refs, &cases, err)) return false;
        if (static_cast<int>(cases.size()) != 100) {
            if (err) *err = "expected 100 cases, got " + std::to_string(cases.size());
            return false;
        }
        if (!requireCacheContentBinding(cache_doc, corpus, cases, err)) return false;
        out->cache_provenance_verified = true;
        out->freeze_ok = true;
    }

    if (!requireCacheCoversCases(cache_doc, cases, err)) return false;

    out->cache_fingerprint = cache_doc.content_fingerprint;
    out->embedding_version = cache_doc.embedding_version;
    out->backend_id = cache_doc.backend_id;

    if (!scoreLoadedCases(cache_doc.cache, cases, cfg.bootstrap_seed, cfg.bootstrap_replicates,
                          out->freeze_ok, out, err)) {
        return false;
    }

    if (!cfg.synthetic_panel_fixture) {
        if (static_cast<int>(out->primary_units.size()) != kBootstrapUnitCount) {
            if (err) *err = "expected 79 primary units";
            return false;
        }
        if (static_cast<int>(out->m_interf_units.size()) != kMInterfSafeguardPairCount) {
            if (err) *err = "expected 9 M-INTERF units";
            return false;
        }
    } else if (static_cast<int>(out->primary_units.size()) != kBootstrapUnitCount ||
               static_cast<int>(out->m_interf_units.size()) != kMInterfSafeguardPairCount) {
        if (err) {
            *err = "synthetic population unit mismatch primary=" +
                   std::to_string(out->primary_units.size()) +
                   " mi=" + std::to_string(out->m_interf_units.size());
        }
        return false;
    }

    out->official_benchmark_result = designateOfficialBenchmarkResult(
        out->synthetic_fixture, out->locked_pins_match, out->corpus_sha_pinned,
        out->cache_provenance_verified, out->official_statistical_config);
    return true;
}

bool runPlantedAggregateOutcomeFixture(PlantedAggregateKind kind,
                                       ScoreFromCacheResult* out,
                                       std::string* err) {
    if (!out) {
        if (err) *err = "out null";
        return false;
    }
    *out = ScoreFromCacheResult{};
    out->synthetic_fixture = true;
    out->official_benchmark_result = false;
    out->cache_provenance_verified = false;

    constexpr int kDim = 4;
    constexpr int kN = 12;  // singletons in one category → clean safeguards
    std::vector<ChunkRef> corpus;
    std::vector<std::pair<std::string, std::string>> texts;
    for (int i = 0; i < 6; ++i) {
        char id[8];
        std::snprintf(id, sizeof(id), "p%02d", i);
        corpus.push_back(ChunkRef{id, std::string("E:") + id});
        texts.emplace_back(std::string("E:") + id, std::string("plant chunk ") + id);
    }

    std::vector<RunnableCase> cases;
    for (int i = 0; i < kN; ++i) {
        char bid[32];
        std::snprintf(bid, sizeof(bid), "P-REQ-%02d", i);
        RunnableCase rc;
        rc.eligibility.blind_id = bid;
        rc.eligibility.case_id = bid;
        rc.eligibility.category = "REQ";
        rc.eligibility.primary_eligible = true;
        rc.eligibility.answerability = "full";
        rc.eligibility.relevance_metrics = "score_supported_essential_groups";
        rc.metrics_defined = true;
        rc.prompt = BlindPrompt{bid, std::string("q ") + bid, std::string("g ") + bid};
        rc.key.blind_id = bid;
        rc.key.essential_groups = {{"E1", {"p00"}}};
        rc.spec.case_id = bid;
        rc.spec.category = "REQ";
        rc.spec.query_embedding_id = std::string("Q:") + bid;
        rc.spec.goal_embedding_id = std::string("G:") + bid;
        rc.spec.corpus = corpus;
        rc.spec.evidence_groups = rc.key.essential_groups;
        rc.spec.essential_chunk_ids = {"p00"};
        texts.emplace_back(rc.spec.query_embedding_id, rc.prompt.query);
        texts.emplace_back(rc.spec.goal_embedding_id, rc.prompt.goal);
        cases.push_back(std::move(rc));
    }

    EmbeddingCacheDocument cache_doc;
    if (!synthesizeEmbeddingCache(texts, kDim, "planted_outcome_v1", &cache_doc, err)) {
        return false;
    }

    const auto ess = unitFromSeed("plant:ess", kDim, 1.0f);
    const auto dist = unitFromSeed("plant:dist", kDim, 1.0f);
    const auto anti = unitFromSeed("plant:anti", kDim, -1.0f);
    cache_doc.cache.put("E:p00", ess);
    cache_doc.cache.put("E:p01", dist);
    for (int i = 2; i < 6; ++i) {
        char id[8];
        std::snprintf(id, sizeof(id), "p%02d", i);
        cache_doc.cache.put(std::string("E:") + id, unitFromSeed(std::string("noise:") + id, kDim, 0.f));
    }

    bool freeze_ok = true;
    for (const auto& rc : cases) {
        switch (kind) {
            case PlantedAggregateKind::Support:
                // A0 prefers distractor; A1 goal recovers essential → positive Δ.
                cache_doc.cache.put(rc.spec.query_embedding_id, dist);
                cache_doc.cache.put(rc.spec.goal_embedding_id, ess);
                break;
            case PlantedAggregateKind::NullEquivalent:
                // Query≈goal≈essential → A0/A1 nearly identical.
                cache_doc.cache.put(rc.spec.query_embedding_id, ess);
                cache_doc.cache.put(rc.spec.goal_embedding_id, ess);
                break;
            case PlantedAggregateKind::FailHarm:
                // A0 finds essential; A1 goal pulls toward anti → negative Δ.
                cache_doc.cache.put(rc.spec.query_embedding_id, ess);
                cache_doc.cache.put(rc.spec.goal_embedding_id, anti);
                cache_doc.cache.put("E:p01", anti);
                break;
            case PlantedAggregateKind::InconclusiveFreeze:
                cache_doc.cache.put(rc.spec.query_embedding_id, dist);
                cache_doc.cache.put(rc.spec.goal_embedding_id, ess);
                freeze_ok = false;
                break;
        }
    }
    cache_doc.content_fingerprint = recomputeEmbeddingCacheFingerprint(cache_doc);

    out->cache_fingerprint = cache_doc.content_fingerprint;
    out->embedding_version = cache_doc.embedding_version;
    out->backend_id = cache_doc.backend_id;
    // Compact B keeps CI stable while exercising the same classifyContrast path.
    constexpr int kB = 2000;
    if (!scoreLoadedCases(cache_doc.cache, cases, kOfficialBootstrapSeed, kB, freeze_ok, out,
                          err)) {
        return false;
    }
    out->synthetic_fixture = true;
    out->official_benchmark_result = designateOfficialBenchmarkResult(
        true, false, false, false, isOfficialStatisticalConfig(kOfficialBootstrapSeed, kB));
    return true;
}

bool runPoolExclusionFixture(RankResult* r_full_a1,
                             RankResult* r_pool_a1,
                             std::string* err) {
    if (!r_full_a1 || !r_pool_a1) {
        if (err) *err = "null out";
        return false;
    }
    constexpr int kDim = 4;
    constexpr int kCorpus = 55;  // > recall_k=40
    std::vector<ChunkRef> corpus;
    FrozenEmbeddingCache cache;
    cache.embedding_version = "pool_excl_v1";
    const auto ess = unitFromSeed("pool:ess", kDim, 1.0f);
    const auto qvec = unitFromSeed("pool:q", kDim, 1.0f);
    const auto gvec = ess;
    for (int i = 0; i < kCorpus; ++i) {
        char id[8];
        std::snprintf(id, sizeof(id), "x%02d", i);
        corpus.push_back(ChunkRef{id, std::string("E:") + id});
        if (i == 50) {
            cache.put(std::string("E:") + id, ess);  // essential outside dense-40
        } else {
            // Strongly align first 50 distractors with Q so they fill the pool.
            auto v = qvec;
            v[1] += 0.01f * static_cast<float>(i);
            float n = 0.f;
            for (float x : v) n += x * x;
            n = std::sqrt(n);
            for (float& x : v) x /= n;
            cache.put(std::string("E:") + id, v);
        }
    }
    cache.put("Q:pool", qvec);
    cache.put("G:pool", gvec);

    CaseSpec spec;
    spec.case_id = "POOL-1";
    spec.query_embedding_id = "Q:pool";
    spec.goal_embedding_id = "G:pool";
    spec.corpus = corpus;
    spec.essential_chunk_ids = {"x50"};
    spec.evidence_groups = {{"E1", {"x50"}}};

    *r_full_a1 = rankCase(cache, spec, Arm::A1, Regime::R_FULL, kDefaultTopK, kDefaultRecallK);
    *r_pool_a1 = rankCase(cache, spec, Arm::A1, Regime::R_POOL, kDefaultTopK, kDefaultRecallK);

    if (r_pool_a1->candidate_pool_ids.size() != static_cast<size_t>(kDefaultRecallK)) {
        if (err) *err = "R_POOL size != 40";
        return false;
    }
    for (const auto& id : r_pool_a1->candidate_pool_ids) {
        if (id == "x50") {
            if (err) *err = "essential unexpectedly inside R_POOL";
            return false;
        }
    }
    bool full_has = false;
    for (const auto& c : r_full_a1->ranked) {
        if (c.chunk_id == "x50") {
            full_has = true;
            break;
        }
    }
    if (!full_has) {
        if (err) *err = "R_FULL missing essential candidate";
        return false;
    }
    return true;
}

bool writeScoreFromCachePackage(const ScoreFromCacheResult& result,
                                const std::string& output_dir,
                                std::string* err) {
    std::error_code ec;
    fs::create_directories(output_dir, ec);
    if (ec) {
        if (err) *err = "cannot create output_dir: " + output_dir + " " + ec.message();
        return false;
    }

    std::map<std::string, std::string> files;

    {
        nlohmann::json manifest;
        manifest["schema"] = "grag_core_validation_score_from_cache_v1";
        manifest["synthetic_fixture"] = result.synthetic_fixture;
        manifest["official_statistical_config"] = result.official_statistical_config;
        manifest["official_benchmark_result"] = result.official_benchmark_result;
        manifest["cache_provenance_verified"] = result.cache_provenance_verified;
        manifest["locked_pins_match"] = result.locked_pins_match;
        manifest["corpus_sha_pinned"] = result.corpus_sha_pinned;
        manifest["bootstrap_seed"] = result.primary_draw_plan.seed;
        manifest["bootstrap_replicates"] = result.primary_draw_plan.replicates;
        manifest["m_interf_seed"] = result.m_interf_draw_plan.seed;
        manifest["cache_fingerprint"] = result.cache_fingerprint;
        manifest["embedding_version"] = result.embedding_version;
        manifest["backend_id"] = result.backend_id;
        manifest["package_content_fingerprint"] = result.package_content_fingerprint;
        manifest["isolation_pass"] = result.isolation_pass;
        manifest["freeze_ok"] = result.freeze_ok;
        manifest["pins"] = {
            {"protocol_sha256", result.pins.protocol_sha256},
            {"eligibility_addendum_sha256", result.pins.eligibility_addendum_sha256},
            {"corpus_chunks_sha256", result.pins.corpus_chunks_sha256},
            {"evidence_key_sha256", result.pins.evidence_key_sha256},
            {"corpus_freeze_id", result.pins.corpus_freeze_id},
            {"label_freeze_id", result.pins.label_freeze_id},
        };
        manifest["n_cases"] = result.cases.size();
        manifest["n_primary_units"] = result.primary_units.size();
        manifest["n_m_interf_units"] = result.m_interf_units.size();
        manifest["files"] = nlohmann::json::array({
            "per_case.jsonl",
            "aggregates.json",
            "category_summary.json",
            "sensitivity.json",
            "bootstrap_draw_plan_primary.json",
            "bootstrap_draw_plan_m_interf.json",
            "SHA256SUMS",
        });
        files["manifest.json"] = manifest.dump(2) + "\n";
    }

    {
        std::ostringstream oss;
        for (const auto& row : result.per_case) {
            nlohmann::json j = {
                {"blind_id", row.blind_id},
                {"arm", armName(row.arm)},
                {"regime", regimeName(row.regime)},
                {"metrics_defined", row.metrics_defined},
                {"isolation_ok", row.isolation_ok},
                {"isolation_detail", row.isolation_detail},
                {"top_k_ids", row.top_k_ids},
            };
            if (row.metrics_defined) {
                j["coverage"] = coverageToJson(row.coverage);
                j["dynamics"] = dynamicsToJson(row.dynamics);
            }
            oss << j.dump() << '\n';
        }
        files["per_case.jsonl"] = oss.str();
    }

    {
        nlohmann::json j = nlohmann::json::array();
        for (const auto& a : result.aggregates) j.push_back(aggregateToJson(a));
        files["aggregates.json"] = j.dump(2) + "\n";
    }

    {
        nlohmann::json j = {{"contrast", "P1"},
                            {"regime", "R_FULL"},
                            {"category_mean_delta", result.category_mean_delta_p1_rfull}};
        files["category_summary.json"] = j.dump(2) + "\n";
    }

    {
        nlohmann::json j = nlohmann::json::array();
        for (const auto& s : result.sensitivity) {
            j.push_back({{"slice_id", s.slice_id},
                         {"n_cases", s.n_cases},
                         {"mean_delta_ndcg", s.mean_delta_ndcg},
                         {"note", "descriptive_not_support_gate"}});
        }
        files["sensitivity.json"] = j.dump(2) + "\n";
    }

    // Compact JSON (no indent): official B=20000 plans are large.
    files["bootstrap_draw_plan_primary.json"] =
        bootstrapDrawPlanToJson(result.primary_draw_plan, "primary_79").dump() + "\n";
    files["bootstrap_draw_plan_m_interf.json"] =
        bootstrapDrawPlanToJson(result.m_interf_draw_plan, "m_interf_9").dump() + "\n";

    std::ostringstream sums;
    for (const auto& [name, body] : files) {
        if (name == "SHA256SUMS") continue;
        sums << Thoth::sha256Hex(body) << "  " << name << '\n';
    }
    files["SHA256SUMS"] = sums.str();

    for (const auto& [name, body] : files) {
        if (!writeTextFile((fs::path(output_dir) / name).string(), body, err)) return false;
    }
    return true;
}

}  // namespace GragCoreValidation
}  // namespace Thoth
