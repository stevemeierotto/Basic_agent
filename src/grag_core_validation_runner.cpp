/*
 * Copyright (c) 2025 Steve Meierotto
 *
 * Thoth — GRAG-CORE-VALIDATION-v1 research-only benchmark runner
 * (docs/GRAG_CORE_VALIDATION_PROTOCOL.md + Panel F eligibility addendum)
 *
 * Licensed under the MIT License (see LICENSE in project root)
 */

#include "../include/grag_core_validation_runner.h"

#include "../include/benchmark_environment.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace Thoth {
namespace GragCoreValidation {

namespace {

std::string readFileBytes(const std::string& path, std::string* err) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        if (err) *err = "cannot open: " + path;
        return {};
    }
    std::ostringstream oss;
    oss << in.rdbuf();
    return oss.str();
}

std::vector<std::string> readJsonlLines(const std::string& path, std::string* err) {
    std::ifstream in(path);
    if (!in) {
        if (err) *err = "cannot open: " + path;
        return {};
    }
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        lines.push_back(line);
    }
    return lines;
}

std::string trim(std::string s) {
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
    size_t i = 0;
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t')) ++i;
    return s.substr(i);
}

std::string optionalString(const nlohmann::json& j, const char* key) {
    if (!j.contains(key) || j[key].is_null()) return {};
    if (j[key].is_string()) return j[key].get<std::string>();
    return {};
}

bool optionalBool(const nlohmann::json& j, const char* key, bool def = false) {
    if (!j.contains(key) || j[key].is_null()) return def;
    return j[key].get<bool>();
}

/** SplitMix64 — deterministic, no external RNG dependency. */
uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

size_t drawIndex(uint64_t& state, size_t n) {
    if (n == 0) return 0;
    return static_cast<size_t>(splitmix64(state) % n);
}

std::vector<float> unitVectorFromText(const std::string& text, int dim) {
    std::vector<float> v(static_cast<size_t>(dim), 0.f);
    // Deterministic pseudo-embedding from content hash only (no labels).
    const std::string h = Thoth::sha256Hex(text);
    for (int i = 0; i < dim; ++i) {
        const size_t byte = static_cast<size_t>((i * 2) % (h.size() / 2));
        unsigned int b = 0;
        std::stringstream ss;
        ss << std::hex << h.substr(byte, 2);
        ss >> b;
        v[static_cast<size_t>(i)] = (static_cast<float>(b) / 255.f) * 2.f - 1.f;
    }
    float norm = 0.f;
    for (float x : v) norm += x * x;
    norm = std::sqrt(norm);
    if (norm > 0.f) {
        for (float& x : v) x /= norm;
    }
    return v;
}

std::vector<std::string> flattenEssentialIds(const std::vector<EvidenceGroup>& groups) {
    std::unordered_set<std::string> seen;
    std::vector<std::string> out;
    for (const auto& g : groups) {
        for (const auto& id : g.chunk_ids) {
            if (seen.insert(id).second) out.push_back(id);
        }
    }
    return out;
}

std::vector<std::string> topIds(const RankResult& r, int k) {
    std::vector<std::string> ids;
    const int n = std::min(k, static_cast<int>(r.ranked.size()));
    ids.reserve(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) ids.push_back(r.ranked[static_cast<size_t>(i)].chunk_id);
    return ids;
}

float meanOfDeltas(const std::vector<std::string>& case_ids,
                   const std::map<std::string, float>& case_delta) {
    if (case_ids.empty()) return 0.f;
    float s = 0.f;
    int n = 0;
    for (const auto& id : case_ids) {
        auto it = case_delta.find(id);
        if (it == case_delta.end()) continue;
        s += it->second;
        ++n;
    }
    return n > 0 ? s / static_cast<float>(n) : 0.f;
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
    return {
        {"gained", d.gained},
        {"retained", d.retained},
        {"displaced", d.displaced},
    };
}

}  // namespace

bool requireOfficialStatisticalConfig(uint64_t seed, int replicates, std::string* err) {
    if (isOfficialStatisticalConfig(seed, replicates)) return true;
    if (err) {
        *err = "non-official statistical config: seed=" + std::to_string(seed) + " B=" +
               std::to_string(replicates) + " require seed=" +
               std::to_string(kOfficialBootstrapSeed) +
               " B=" + std::to_string(kOfficialBootstrapReplicates) +
               " (synthetic B=" + std::to_string(kSyntheticSelfTestReplicates) +
               " is self-test only)";
    }
    return false;
}

float percentileLinearSorted(std::vector<float> xs, float p) {
    if (xs.empty()) return 0.f;
    std::sort(xs.begin(), xs.end());
    if (xs.size() == 1) return xs[0];
    const float idx = p * static_cast<float>(xs.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(idx));
    const size_t hi = static_cast<size_t>(std::ceil(idx));
    if (lo == hi) return xs[lo];
    const float w = idx - static_cast<float>(lo);
    return xs[lo] * (1.f - w) + xs[hi] * w;
}

std::string sha256FileHex(const std::string& path) {
    std::string err;
    const std::string bytes = readFileBytes(path, &err);
    if (bytes.empty() && !err.empty()) return {};
    return Thoth::sha256Hex(bytes);
}

bool pinsMatchExpected(const SealPins& pins, std::string* err) {
    auto check = [&](const char* name, const std::string& got, const char* want) {
        if (got != want) {
            if (err) {
                *err = std::string(name) + " mismatch: got=" + got + " want=" + want;
            }
            return false;
        }
        return true;
    };
    return check("protocol_sha256", pins.protocol_sha256, kProtocolSha256) &&
           check("eligibility_addendum_sha256", pins.eligibility_addendum_sha256,
                 kEligibilityAddendumSha256) &&
           check("corpus_chunks_sha256", pins.corpus_chunks_sha256, kCorpusChunksSha256) &&
           check("evidence_key_sha256", pins.evidence_key_sha256, kEvidenceKeySha256) &&
           check("corpus_freeze_id", pins.corpus_freeze_id, kCorpusFreezeId) &&
           check("label_freeze_id", pins.label_freeze_id, kLabelFreezeId);
}

bool loadPanelFCases(const std::string& eligibility_jsonl,
                     const std::string& evidence_key_jsonl,
                     const std::string& adjudication_packet_jsonl,
                     const std::vector<ChunkRef>& corpus_refs,
                     std::vector<RunnableCase>* out,
                     std::string* err) {
    if (!out) {
        if (err) *err = "out is null";
        return false;
    }
    out->clear();

    std::unordered_map<std::string, EvidenceKeyRecord> keys;
    {
        const auto lines = readJsonlLines(evidence_key_jsonl, err);
        if (lines.empty() && err && !err->empty()) return false;
        for (const auto& line : lines) {
            nlohmann::json j = nlohmann::json::parse(line, nullptr, false);
            if (j.is_discarded()) {
                if (err) *err = "bad evidence key JSON: " + line.substr(0, 80);
                return false;
            }
            EvidenceKeyRecord rec;
            rec.blind_id = j.at("blind_id").get<std::string>();
            rec.answerability = optionalString(j, "answerability");
            rec.disposition = optionalString(j, "disposition");
            if (j.contains("essential_groups") && j["essential_groups"].is_array()) {
                for (const auto& g : j["essential_groups"]) {
                    EvidenceGroup eg;
                    eg.group_id = optionalString(g, "group_id");
                    if (g.contains("acceptable_chunk_ids")) {
                        for (const auto& cid : g["acceptable_chunk_ids"]) {
                            eg.chunk_ids.push_back(cid.get<std::string>());
                        }
                    }
                    rec.essential_groups.push_back(std::move(eg));
                }
            }
            // Supporting labels are loaded for audit only — never into CaseSpec / ranking.
            if (j.contains("supporting_chunk_ids")) {
                for (const auto& cid : j["supporting_chunk_ids"]) {
                    rec.supporting_chunk_ids.push_back(cid.get<std::string>());
                }
            }
            if (j.contains("missing_requirements")) {
                for (const auto& m : j["missing_requirements"]) {
                    if (m.is_string()) rec.missing_requirements.push_back(m.get<std::string>());
                    else if (m.is_object() && m.contains("requirement")) {
                        rec.missing_requirements.push_back(m["requirement"].get<std::string>());
                    }
                }
            }
            keys[rec.blind_id] = std::move(rec);
        }
    }

    std::unordered_map<std::string, BlindPrompt> prompts;
    {
        const auto lines = readJsonlLines(adjudication_packet_jsonl, err);
        if (lines.empty() && err && !err->empty()) return false;
        for (const auto& line : lines) {
            nlohmann::json j = nlohmann::json::parse(line, nullptr, false);
            if (j.is_discarded()) {
                if (err) *err = "bad adjudication JSON";
                return false;
            }
            BlindPrompt p;
            p.blind_id = j.at("blind_id").get<std::string>();
            p.query = optionalString(j, "query");
            p.goal = optionalString(j, "goal");
            prompts[p.blind_id] = std::move(p);
        }
    }

    const auto elines = readJsonlLines(eligibility_jsonl, err);
    if (elines.empty() && err && !err->empty()) return false;

    for (const auto& line : elines) {
        nlohmann::json j = nlohmann::json::parse(line, nullptr, false);
        if (j.is_discarded()) {
            if (err) *err = "bad eligibility JSON";
            return false;
        }
        RunnableCase rc;
        rc.eligibility.blind_id = j.at("blind_id").get<std::string>();
        rc.eligibility.case_id = optionalString(j, "case_id");
        rc.eligibility.category = optionalString(j, "category");
        rc.eligibility.match_group_id = optionalString(j, "match_group_id");
        rc.eligibility.match_role = optionalString(j, "match_role");
        rc.eligibility.answerability = optionalString(j, "answerability");
        rc.eligibility.disposition = optionalString(j, "disposition");
        rc.eligibility.n_essential_groups = j.value("n_essential_groups", 0);
        rc.eligibility.primary_eligible = optionalBool(j, "primary_eligible", false);
        rc.eligibility.relevance_metrics = optionalString(j, "relevance_metrics");
        rc.eligibility.gce_member = optionalBool(j, "gce_member", false);
        rc.eligibility.m_interf_safeguard_eligible =
            optionalBool(j, "m_interf_safeguard_eligible", false);

        auto kit = keys.find(rc.eligibility.blind_id);
        if (kit == keys.end()) {
            if (err) *err = "missing evidence key for " + rc.eligibility.blind_id;
            return false;
        }
        rc.key = kit->second;

        auto pit = prompts.find(rc.eligibility.blind_id);
        if (pit != prompts.end()) {
            rc.prompt = pit->second;
        } else {
            rc.prompt.blind_id = rc.eligibility.blind_id;
        }

        // Relevance metrics undefined for unscored control (BLIND-018 / none).
        rc.metrics_defined = rc.eligibility.primary_eligible &&
                             rc.eligibility.relevance_metrics != "undefined_unscored_control" &&
                             rc.eligibility.answerability != "none";

        if (rc.metrics_defined) {
            CaseSpec& spec = rc.spec;
            spec.case_id = rc.eligibility.blind_id;
            spec.category = rc.eligibility.category;
            spec.match_group_id = rc.eligibility.match_group_id;
            // Embedding ids are content handles — never label payloads.
            spec.query_embedding_id = "Q:" + rc.eligibility.blind_id;
            spec.goal_embedding_id = "G:" + rc.eligibility.blind_id;
            spec.corpus = corpus_refs;
            // Supported-only: essential_groups from key; ignore supporting / missing.
            spec.evidence_groups = rc.key.essential_groups;
            spec.essential_chunk_ids = flattenEssentialIds(spec.evidence_groups);
        }

        out->push_back(std::move(rc));
    }
    return true;
}

bool buildBootstrapUnits(const std::vector<RunnableCase>& cases,
                         std::vector<BootstrapUnit>* primary_units,
                         std::vector<BootstrapUnit>* m_interf_units,
                         std::string* err) {
    if (!primary_units || !m_interf_units) {
        if (err) *err = "null unit outputs";
        return false;
    }
    primary_units->clear();
    m_interf_units->clear();

    std::unordered_map<std::string, std::vector<const RunnableCase*>> by_match;
    std::vector<const RunnableCase*> singletons;
    for (const auto& rc : cases) {
        if (!rc.eligibility.primary_eligible) continue;
        if (!rc.eligibility.match_group_id.empty()) {
            by_match[rc.eligibility.match_group_id].push_back(&rc);
        } else {
            singletons.push_back(&rc);
        }
    }

    for (auto& [mg, members] : by_match) {
        if (members.size() != 2) {
            if (err) *err = "match group not size 2: " + mg;
            return false;
        }
        BootstrapUnit u;
        u.unit_id = mg;
        u.stratum_category = members[0]->eligibility.category;
        u.case_ids = {members[0]->eligibility.blind_id, members[1]->eligibility.blind_id};
        u.gce_unit = members[0]->eligibility.gce_member || members[1]->eligibility.gce_member;
        u.m_interf_safeguard_unit =
            members[0]->eligibility.m_interf_safeguard_eligible &&
            members[1]->eligibility.m_interf_safeguard_eligible;
        primary_units->push_back(u);
        if (u.m_interf_safeguard_unit) {
            m_interf_units->push_back(u);
        }
    }

    for (const auto* rc : singletons) {
        BootstrapUnit u;
        u.unit_id = rc->eligibility.blind_id;
        u.stratum_category = rc->eligibility.category;
        u.case_ids = {rc->eligibility.blind_id};
        u.gce_unit = false;
        u.m_interf_safeguard_unit = false;
        primary_units->push_back(u);
    }

    std::sort(primary_units->begin(), primary_units->end(),
              [](const BootstrapUnit& a, const BootstrapUnit& b) { return a.unit_id < b.unit_id; });
    std::sort(m_interf_units->begin(), m_interf_units->end(),
              [](const BootstrapUnit& a, const BootstrapUnit& b) { return a.unit_id < b.unit_id; });
    return true;
}

bool refuseLiveEmbedding(std::string* err) {
    if (err) {
        *err = "live embedding / inference refused (research runner; synthetic/frozen cache only)";
    }
    return false;
}

bool synthesizeEmbeddingCache(const std::vector<std::pair<std::string, std::string>>& id_to_text,
                              int dim,
                              const std::string& embedding_version,
                              EmbeddingCacheDocument* out,
                              std::string* err,
                              const std::string& backend_id) {
    if (!out) {
        if (err) *err = "out null";
        return false;
    }
    if (dim <= 0) {
        if (err) *err = "dim must be > 0";
        return false;
    }
    out->embedding_version = embedding_version;
    out->backend_id = backend_id;
    out->manifest.clear();
    out->cache = FrozenEmbeddingCache{};
    out->cache.embedding_version = embedding_version;

    for (const auto& [id, text] : id_to_text) {
        // Manifest seals embeddable text only — caller must not pass labels.
        const std::string csha = Thoth::sha256Hex(text);
        auto vec = unitVectorFromText(text, dim);
        EmbeddingManifestEntry e;
        e.embedding_id = id;
        e.content_sha256 = csha;
        e.dim = vec.size();
        out->manifest.push_back(e);
        out->cache.put(id, std::move(vec));
    }
    out->content_fingerprint = recomputeEmbeddingCacheFingerprint(*out);
    return true;
}

nlohmann::json embeddingCacheToJson(const EmbeddingCacheDocument& doc) {
    nlohmann::json j;
    j["embedding_version"] = doc.embedding_version;
    j["backend_id"] = doc.backend_id;
    j["content_fingerprint"] = doc.content_fingerprint;
    j["manifest"] = nlohmann::json::array();
    for (const auto& e : doc.manifest) {
        j["manifest"].push_back({
            {"embedding_id", e.embedding_id},
            {"content_sha256", e.content_sha256},
            {"dim", e.dim},
        });
    }
    j["vectors"] = nlohmann::json::object();
    for (const auto& [id, vec] : doc.cache.vectors) {
        j["vectors"][id] = vec;
    }
    return j;
}

bool embeddingCacheFromJson(const nlohmann::json& j, EmbeddingCacheDocument* out, std::string* err) {
    if (!out) {
        if (err) *err = "out null";
        return false;
    }
    out->embedding_version = j.value("embedding_version", "");
    out->backend_id = j.value("backend_id", "");
    out->content_fingerprint = j.value("content_fingerprint", "");
    out->manifest.clear();
    out->cache = FrozenEmbeddingCache{};
    out->cache.embedding_version = out->embedding_version;
    if (j.contains("manifest")) {
        for (const auto& e : j["manifest"]) {
            EmbeddingManifestEntry m;
            m.embedding_id = e.value("embedding_id", "");
            m.content_sha256 = e.value("content_sha256", "");
            m.dim = e.value("dim", 0);
            out->manifest.push_back(m);
        }
    }
    if (j.contains("vectors")) {
        for (auto it = j["vectors"].begin(); it != j["vectors"].end(); ++it) {
            out->cache.put(it.key(), it.value().get<std::vector<float>>());
        }
    }
    return validateEmbeddingCacheIntegrity(*out, err);
}

std::string recomputeEmbeddingCacheFingerprint(const EmbeddingCacheDocument& doc) {
    // Seal: version + backend + text manifest shas + full vector payload fingerprint.
    std::ostringstream fp;
    fp << doc.embedding_version << '\n';
    fp << doc.backend_id << '\n';
    std::size_t dim = 0;
    if (!doc.cache.vectors.empty()) {
        dim = doc.cache.vectors.begin()->second.size();
    }
    fp << dim << '\n';
    if (!doc.manifest.empty()) {
        for (const auto& e : doc.manifest) {
            fp << e.embedding_id << ':' << e.content_sha256 << '\n';
        }
    } else {
        for (const auto& [id, vec] : doc.cache.vectors) {
            (void)vec;
            fp << id << ":missing_manifest_sha\n";
        }
    }
    FrozenEmbeddingCache tmp = doc.cache;
    tmp.embedding_version = doc.embedding_version;
    fp << "vectors:" << tmp.contentFingerprint() << '\n';
    return Thoth::sha256Hex(fp.str());
}

bool validateEmbeddingCacheIntegrity(const EmbeddingCacheDocument& doc, std::string* err) {
    if (doc.content_fingerprint.empty()) {
        if (err) *err = "empty content_fingerprint";
        return false;
    }
    if (doc.embedding_version.empty()) {
        if (err) *err = "empty embedding_version";
        return false;
    }
    if (doc.backend_id.empty()) {
        if (err) *err = "empty backend_id";
        return false;
    }
    std::size_t dim0 = 0;
    bool have_dim = false;
    for (const auto& e : doc.manifest) {
        const auto* v = doc.cache.get(e.embedding_id);
        if (!v) {
            if (err) *err = "manifest id missing from vectors: " + e.embedding_id;
            return false;
        }
        if (v->empty()) {
            if (err) *err = "empty vector: " + e.embedding_id;
            return false;
        }
        if (!have_dim) {
            dim0 = v->size();
            have_dim = true;
        } else if (v->size() != dim0) {
            if (err) *err = "inconsistent vector dimensions in cache";
            return false;
        }
        if (e.dim != 0 && e.dim != v->size()) {
            if (err) *err = "dim mismatch for " + e.embedding_id;
            return false;
        }
        if (e.content_sha256.empty()) {
            if (err) *err = "empty content_sha256 for " + e.embedding_id;
            return false;
        }
    }
    if (!doc.manifest.empty()) {
        std::unordered_set<std::string> mid;
        for (const auto& e : doc.manifest) mid.insert(e.embedding_id);
        for (const auto& [id, vec] : doc.cache.vectors) {
            (void)vec;
            if (!mid.count(id)) {
                if (err) *err = "vector id not in manifest: " + id;
                return false;
            }
        }
    }
    const std::string recomputed = recomputeEmbeddingCacheFingerprint(doc);
    if (recomputed != doc.content_fingerprint) {
        if (err) {
            *err = "content_fingerprint mismatch: claimed=" + doc.content_fingerprint +
                   " recomputed=" + recomputed;
        }
        return false;
    }
    return true;
}

std::vector<CaseArmRegimeResult> evaluateCase(const FrozenEmbeddingCache& cache,
                                              const RunnableCase& rc,
                                              int top_k,
                                              int recall_k) {
    std::vector<CaseArmRegimeResult> out;
    if (!rc.metrics_defined) {
        // Unscored control: emit placeholder rows without calling computeCoverage.
        for (Arm arm : {Arm::A0, Arm::A1, Arm::A2}) {
            for (Regime regime : {Regime::R_FULL, Regime::R_POOL}) {
                CaseArmRegimeResult r;
                r.blind_id = rc.eligibility.blind_id;
                r.arm = arm;
                r.regime = regime;
                r.metrics_defined = false;
                out.push_back(std::move(r));
            }
        }
        return out;
    }

    std::map<std::pair<Arm, Regime>, std::vector<std::string>> tops;
    for (Arm arm : {Arm::A0, Arm::A1, Arm::A2}) {
        for (Regime regime : {Regime::R_FULL, Regime::R_POOL}) {
            CaseArmRegimeResult r;
            r.blind_id = rc.eligibility.blind_id;
            r.arm = arm;
            r.regime = regime;
            r.metrics_defined = true;
            r.rank = rankCase(cache, rc.spec, arm, regime, top_k, recall_k);
            r.isolation_ok = r.rank.isolation_ok;
            r.isolation_detail = r.rank.isolation_detail;
            r.top_k_ids = topIds(r.rank, top_k);
            r.coverage = computeCoverage(r.top_k_ids, rc.spec, top_k);
            tops[{arm, regime}] = r.top_k_ids;
            out.push_back(std::move(r));
        }
    }

    for (auto& r : out) {
        if (r.arm == Arm::A0) continue;
        const auto& a0 = tops[{Arm::A0, r.regime}];
        r.dynamics = computeDynamics(a0, r.top_k_ids, rc.spec.essential_chunk_ids);
    }
    return out;
}

BootstrapDrawPlan planStratifiedCaseWeightedDraws(const std::vector<BootstrapUnit>& units,
                                                  uint64_t seed,
                                                  int replicates) {
    BootstrapDrawPlan plan;
    plan.seed = seed;
    plan.replicates = replicates;
    if (replicates <= 0 || units.empty()) return plan;

    // std::map: deterministic stratum order (AMB, CMP, DIST, REQ, UNA, ...).
    std::map<std::string, std::vector<const BootstrapUnit*>> by_stratum;
    for (const auto& u : units) {
        by_stratum[u.stratum_category].push_back(&u);
    }

    uint64_t state = seed;
    plan.replicate_case_ids.reserve(static_cast<size_t>(replicates));
    for (int b = 0; b < replicates; ++b) {
        std::vector<std::string> expanded;
        for (const auto& [stratum, stratum_units] : by_stratum) {
            (void)stratum;
            const size_t n = stratum_units.size();
            for (size_t i = 0; i < n; ++i) {
                const BootstrapUnit* u = stratum_units[drawIndex(state, n)];
                for (const auto& cid : u->case_ids) expanded.push_back(cid);
            }
        }
        plan.replicate_case_ids.push_back(std::move(expanded));
    }
    return plan;
}

BootstrapDrawPlan planMInterfPairDraws(const std::vector<BootstrapUnit>& m_interf_units,
                                       uint64_t seed,
                                       int replicates) {
    BootstrapDrawPlan plan;
    plan.seed = seed;
    plan.replicates = replicates;
    if (replicates <= 0 || m_interf_units.empty()) return plan;
    uint64_t state = seed;
    const size_t n = m_interf_units.size();
    plan.replicate_case_ids.reserve(static_cast<size_t>(replicates));
    for (int b = 0; b < replicates; ++b) {
        std::vector<std::string> expanded;
        for (size_t i = 0; i < n; ++i) {
            const auto& u = m_interf_units[drawIndex(state, n)];
            for (const auto& cid : u.case_ids) expanded.push_back(cid);
        }
        plan.replicate_case_ids.push_back(std::move(expanded));
    }
    return plan;
}

void meanDeltaCIFromPlan(const BootstrapDrawPlan& plan,
                         const std::map<std::string, float>& case_delta,
                         float* mean_out,
                         float* ci_low,
                         float* ci_high) {
    std::unordered_set<std::string> seen;
    std::vector<std::string> all_cases;
    for (const auto& rep : plan.replicate_case_ids) {
        for (const auto& c : rep) {
            if (seen.insert(c).second) all_cases.push_back(c);
        }
    }
    // Point estimate: equal weight over unique cases present in the plan's frame.
    // Prefer explicit case_delta keys when plan empty.
    if (all_cases.empty()) {
        for (const auto& [id, v] : case_delta) {
            (void)v;
            all_cases.push_back(id);
        }
    }
    const float point = meanOfDeltas(all_cases, case_delta);
    if (mean_out) *mean_out = point;
    if (plan.replicate_case_ids.empty()) {
        if (ci_low) *ci_low = point;
        if (ci_high) *ci_high = point;
        return;
    }
    std::vector<float> boots;
    boots.reserve(plan.replicate_case_ids.size());
    for (const auto& expanded : plan.replicate_case_ids) {
        boots.push_back(meanOfDeltas(expanded, case_delta));
    }
    if (ci_low) *ci_low = percentileLinearSorted(boots, kOfficialCiLowerQuantile);
    if (ci_high) *ci_high = percentileLinearSorted(boots, kOfficialCiUpperQuantile);
}

void bootstrapMeanDeltaCI(const std::vector<BootstrapUnit>& primary_units,
                          const std::map<std::string, float>& case_delta,
                          uint64_t seed,
                          int replicates,
                          float* mean_out,
                          float* ci_low,
                          float* ci_high) {
    // Point estimate over all cases in units (not unique-from-draws).
    std::vector<std::string> all_cases;
    for (const auto& u : primary_units) {
        for (const auto& c : u.case_ids) all_cases.push_back(c);
    }
    const float point = meanOfDeltas(all_cases, case_delta);
    auto plan = planStratifiedCaseWeightedDraws(primary_units, seed, replicates);
    meanDeltaCIFromPlan(plan, case_delta, nullptr, ci_low, ci_high);
    if (mean_out) *mean_out = point;
    if (replicates <= 0 || primary_units.empty()) {
        if (ci_low) *ci_low = point;
        if (ci_high) *ci_high = point;
    }
}

void bootstrapMInterfMeanDeltaCI(const std::vector<BootstrapUnit>& m_interf_units,
                                 const std::map<std::string, float>& case_delta,
                                 uint64_t seed,
                                 int replicates,
                                 float* mean_out,
                                 float* ci_low,
                                 float* ci_high) {
    std::vector<std::string> all_cases;
    for (const auto& u : m_interf_units) {
        for (const auto& c : u.case_ids) all_cases.push_back(c);
    }
    const float point = meanOfDeltas(all_cases, case_delta);
    auto plan = planMInterfPairDraws(m_interf_units, seed, replicates);
    meanDeltaCIFromPlan(plan, case_delta, nullptr, ci_low, ci_high);
    if (mean_out) *mean_out = point;
    if (replicates <= 0 || m_interf_units.empty()) {
        if (ci_low) *ci_low = point;
        if (ci_high) *ci_high = point;
    }
}

bool checkCategorySafeguard(const std::map<std::string, float>& category_mean_delta,
                            float delta_fail) {
    for (const auto& [cat, mean] : category_mean_delta) {
        if (mean <= -delta_fail) return false;
    }
    return true;
}

bool checkMInterfSafeguard(float m_interf_mean_delta, float delta_fail) {
    return m_interf_mean_delta >= -delta_fail;
}

AggregateContrast classifyContrast(const std::string& contrast_id,
                                   Regime regime,
                                   const std::vector<RunnableCase>& cases,
                                   const std::map<std::string, float>& case_delta,
                                   const std::vector<BootstrapUnit>& primary_units,
                                   const std::vector<BootstrapUnit>& m_interf_units,
                                   bool isolation_pass,
                                   bool freeze_ok,
                                   uint64_t bootstrap_seed,
                                   int bootstrap_replicates,
                                   const BootstrapDrawPlan* shared_primary_plan,
                                   const BootstrapDrawPlan* shared_m_interf_plan) {
    AggregateContrast a;
    a.contrast_id = contrast_id;
    a.regime = regime;
    a.bootstrap_replicates = bootstrap_replicates;
    a.freeze_ok = freeze_ok;
    a.isolation_pass = isolation_pass;

    std::map<std::string, std::vector<float>> by_cat;
    for (const auto& rc : cases) {
        if (!rc.metrics_defined) continue;
        auto it = case_delta.find(rc.eligibility.blind_id);
        if (it == case_delta.end()) continue;
        by_cat[rc.eligibility.category].push_back(it->second);
        ++a.n_cases;
        // Case-level Δ win/loss/tie (protocol §6.4 ε = 0.001).
        if (std::fabs(it->second) < kTieEpsilon) ++a.ties;
        else if (it->second > 0.f) ++a.wins;
        else ++a.losses;
    }
    a.ties_visibility_ok = true;
    for (const auto& [cat, vals] : by_cat) {
        float s = 0.f;
        for (float v : vals) s += v;
        a.category_mean_delta[cat] = vals.empty() ? 0.f : s / static_cast<float>(vals.size());
    }
    a.category_safeguard_pass = checkCategorySafeguard(a.category_mean_delta);

    BootstrapDrawPlan mi_plan_local;
    const BootstrapDrawPlan* mi_plan = shared_m_interf_plan;
    if (!mi_plan) {
        mi_plan_local = planMInterfPairDraws(m_interf_units,
                                             bootstrap_seed ^ kMInterfBootstrapSeedSalt,
                                             bootstrap_replicates);
        mi_plan = &mi_plan_local;
    }
    float mi_lo = 0.f, mi_hi = 0.f;
    meanDeltaCIFromPlan(*mi_plan, case_delta, &a.m_interf_mean_delta, &mi_lo, &mi_hi);
    // Point mean over the M-INTERF frame (all cases in units), not unique-from-draws.
    {
        std::vector<std::string> mi_cases;
        for (const auto& u : m_interf_units) {
            for (const auto& c : u.case_ids) mi_cases.push_back(c);
        }
        a.m_interf_mean_delta = meanOfDeltas(mi_cases, case_delta);
    }
    a.m_interf_n_cases = 0;
    for (const auto& u : m_interf_units) a.m_interf_n_cases += static_cast<int>(u.case_ids.size());
    a.m_interf_safeguard_pass = checkMInterfSafeguard(a.m_interf_mean_delta);
    a.safeguards_pass =
        a.ties_visibility_ok && a.category_safeguard_pass && a.m_interf_safeguard_pass;

    BootstrapDrawPlan primary_local;
    const BootstrapDrawPlan* primary_plan = shared_primary_plan;
    if (!primary_plan) {
        primary_local =
            planStratifiedCaseWeightedDraws(primary_units, bootstrap_seed, bootstrap_replicates);
        primary_plan = &primary_local;
    }
    {
        std::vector<std::string> all_cases;
        for (const auto& u : primary_units) {
            for (const auto& c : u.case_ids) all_cases.push_back(c);
        }
        a.mean_delta_ndcg = meanOfDeltas(all_cases, case_delta);
    }
    meanDeltaCIFromPlan(*primary_plan, case_delta, nullptr, &a.ci_low, &a.ci_high);

    OutcomeInputs in;
    in.ci_low = a.ci_low;
    in.ci_high = a.ci_high;
    in.safeguards_pass = a.safeguards_pass;
    in.isolation_pass = isolation_pass;
    in.freeze_ok = freeze_ok;
    a.outcome = classifyOutcome(in);
    return a;
}

std::vector<AggregateContrast> classifyContrastsSharedDraws(
    Regime regime,
    const std::vector<RunnableCase>& cases,
    const std::map<std::string, float>& p1_delta,
    const std::map<std::string, float>& p2_delta,
    const std::vector<BootstrapUnit>& primary_units,
    const std::vector<BootstrapUnit>& m_interf_units,
    bool isolation_pass,
    bool freeze_ok,
    uint64_t bootstrap_seed,
    int bootstrap_replicates) {
    const auto primary_plan =
        planStratifiedCaseWeightedDraws(primary_units, bootstrap_seed, bootstrap_replicates);
    const auto mi_plan = planMInterfPairDraws(m_interf_units,
                                              bootstrap_seed ^ kMInterfBootstrapSeedSalt,
                                              bootstrap_replicates);
    std::vector<AggregateContrast> out;
    out.push_back(classifyContrast("P1", regime, cases, p1_delta, primary_units, m_interf_units,
                                   isolation_pass, freeze_ok, bootstrap_seed, bootstrap_replicates,
                                   &primary_plan, &mi_plan));
    out.push_back(classifyContrast("P2", regime, cases, p2_delta, primary_units, m_interf_units,
                                   isolation_pass, freeze_ok, bootstrap_seed, bootstrap_replicates,
                                   &primary_plan, &mi_plan));
    return out;
}

float panelHDocumentHitAtK(const std::vector<std::string>& top_k_ids,
                            const PanelHCase& hc,
                            int k) {
    const int use_k = std::min(k, static_cast<int>(top_k_ids.size()));
    for (int i = 0; i < use_k; ++i) {
        auto it = hc.chunk_to_doc.find(top_k_ids[static_cast<size_t>(i)]);
        if (it != hc.chunk_to_doc.end() && it->second == hc.expected_source_doc) {
            return 1.f;
        }
    }
    return 0.f;
}

bool verifyLabelSealLayout(const std::string& label_seal_dir,
                           const std::string& corpus_chunks_path,
                           SealPins* pins_out,
                           std::string* err) {
    SealPins pins;
    pins.label_freeze_id = kLabelFreezeId;
    pins.corpus_freeze_id = kCorpusFreezeId;

    const std::string key_path = label_seal_dir + "/frozen_key/panel_f_proposed_key_v2.jsonl";
    pins.evidence_key_sha256 = sha256FileHex(key_path);
    if (pins.evidence_key_sha256.empty()) {
        if (err) *err = "cannot hash evidence key: " + key_path;
        return false;
    }

    const std::string proto_path =
        label_seal_dir + "/pins/GRAG_CORE_VALIDATION_PROTOCOL.md";
    pins.protocol_sha256 = sha256FileHex(proto_path);

    const std::string add_path =
        label_seal_dir + "/pins/GRAG_CORE_VALIDATION_PANEL_F_ELIGIBILITY_ADDENDUM.md";
    pins.eligibility_addendum_sha256 = sha256FileHex(add_path);

    if (!corpus_chunks_path.empty()) {
        pins.corpus_chunks_sha256 = sha256FileHex(corpus_chunks_path);
    } else {
        const std::string pin_file = label_seal_dir + "/pins/corpus_chunks_sha256.txt";
        std::string body = readFileBytes(pin_file, err);
        pins.corpus_chunks_sha256 = trim(body);
    }

    // Optional freeze id file
    {
        const std::string fid = label_seal_dir + "/pins/corpus_freeze_id.txt";
        std::string body;
        std::string local_err;
        body = readFileBytes(fid, &local_err);
        if (!body.empty()) pins.corpus_freeze_id = trim(body);
    }

    if (!pinsMatchExpected(pins, err)) return false;
    if (pins_out) *pins_out = pins;
    return true;
}

PanelFEvalBundle runSyntheticPanelFFixture(uint64_t bootstrap_seed, int bootstrap_replicates) {
    // Miniature world: 6 chunks, AMB pair, UNA pair (safeguard), GCE-like UNA pair,
    // REQ singleton, DIST unscored control — exercises eligibility + scoring paths.
    PanelFEvalBundle bundle;
    bundle.pins.protocol_sha256 = kProtocolSha256;
    bundle.pins.eligibility_addendum_sha256 = kEligibilityAddendumSha256;
    bundle.pins.corpus_chunks_sha256 = kCorpusChunksSha256;
    bundle.pins.evidence_key_sha256 = kEvidenceKeySha256;
    bundle.pins.corpus_freeze_id = kCorpusFreezeId;
    bundle.pins.label_freeze_id = kLabelFreezeId;
    bundle.embedding_version = "synthetic_v1";

    const std::vector<std::string> chunk_ids = {"c0", "c1", "c2", "c3", "c4", "c5"};
    std::vector<ChunkRef> corpus;
    std::vector<std::pair<std::string, std::string>> texts;
    for (const auto& id : chunk_ids) {
        corpus.push_back(ChunkRef{id, "E:" + id});
        texts.emplace_back("E:" + id, "chunk text " + id);
    }

    auto make_rc = [&](const std::string& blind, const std::string& cat, const std::string& mg,
                       bool primary, bool metrics, bool gce, bool mi,
                       const std::vector<EvidenceGroup>& groups, const std::string& q,
                       const std::string& g) {
        RunnableCase rc;
        rc.eligibility.blind_id = blind;
        rc.eligibility.case_id = blind;
        rc.eligibility.category = cat;
        rc.eligibility.match_group_id = mg;
        rc.eligibility.primary_eligible = primary;
        rc.eligibility.gce_member = gce;
        rc.eligibility.m_interf_safeguard_eligible = mi;
        rc.eligibility.answerability = metrics ? "full" : "none";
        rc.eligibility.relevance_metrics =
            metrics ? "score_supported_essential_groups" : "undefined_unscored_control";
        rc.prompt = BlindPrompt{blind, q, g};
        rc.key.blind_id = blind;
        rc.key.essential_groups = groups;
        rc.key.supporting_chunk_ids = {"c5"};  // must never affect ranking
        rc.metrics_defined = metrics;
        if (metrics) {
            rc.spec.case_id = blind;
            rc.spec.category = cat;
            rc.spec.match_group_id = mg;
            rc.spec.query_embedding_id = "Q:" + blind;
            rc.spec.goal_embedding_id = "G:" + blind;
            rc.spec.corpus = corpus;
            rc.spec.evidence_groups = groups;
            rc.spec.essential_chunk_ids = flattenEssentialIds(groups);
        }
        texts.emplace_back("Q:" + blind, q);
        texts.emplace_back("G:" + blind, g);
        return rc;
    };

    // AMB pair: different essentials
    bundle.cases.push_back(make_rc(
        "S-AMB-A", "AMB", "M-DISAMB-S1", true, true, false, false,
        {{"E1", {"c0"}}}, "amb query shared", "goal A os scheduling"));
    bundle.cases.push_back(make_rc(
        "S-AMB-B", "AMB", "M-DISAMB-S1", true, true, false, false,
        {{"E1", {"c1"}}}, "amb query shared", "goal B screw threads"));

    // UNA M-INTERF safeguard pair: same essentials
    bundle.cases.push_back(make_rc(
        "S-UNA-A", "UNA", "M-INTERF-S1", true, true, false, true,
        {{"E1", {"c2"}}}, "una query shared", "goal interfer A"));
    bundle.cases.push_back(make_rc(
        "S-UNA-B", "UNA", "M-INTERF-S1", true, true, false, true,
        {{"E1", {"c2"}}}, "una query shared", "goal interfer B"));

    // GCE UNA pair (in primary UNA stratum; not in M-INTERF safeguard)
    bundle.cases.push_back(make_rc(
        "S-GCE-A", "UNA", "M-INTERF-GCE", true, true, true, false,
        {{"E1", {"c3"}}}, "gce query", "goal gce A"));
    bundle.cases.push_back(make_rc(
        "S-GCE-B", "UNA", "M-INTERF-GCE", true, true, true, false,
        {{"E1", {"c4"}}}, "gce query", "goal gce B"));

    // REQ singleton
    bundle.cases.push_back(make_rc(
        "S-REQ-1", "REQ", "", true, true, false, false,
        {{"E1", {"c0", "c1"}}}, "req query", "req goal"));

    // DIST unscored control
    bundle.cases.push_back(make_rc(
        "S-DIST-018", "DIST", "", false, false, false, false, {}, "dist none", "dist goal"));

    EmbeddingCacheDocument cache_doc;
    std::string emb_err;
    synthesizeEmbeddingCache(texts, 8, bundle.embedding_version, &cache_doc, &emb_err);
    bundle.cache_fingerprint = cache_doc.content_fingerprint;

    std::string bu_err;
    buildBootstrapUnits(bundle.cases, &bundle.primary_units, &bundle.m_interf_safeguard_units,
                        &bu_err);

    bool isolation_all = true;
    for (const auto& rc : bundle.cases) {
        auto rows = evaluateCase(cache_doc.cache, rc);
        for (const auto& row : rows) {
            if (row.metrics_defined && !row.isolation_ok) isolation_all = false;
            bundle.per_case.push_back(row);
        }
    }

    auto collect_delta = [&](Arm arm, Regime regime) {
        std::map<std::string, float> d;
        std::map<std::string, float> a0;
        std::map<std::string, float> ax;
        for (const auto& row : bundle.per_case) {
            if (!row.metrics_defined) continue;
            if (row.regime != regime) continue;
            if (row.arm == Arm::A0) a0[row.blind_id] = row.coverage.essential_ndcg_at_k;
            if (row.arm == arm) ax[row.blind_id] = row.coverage.essential_ndcg_at_k;
        }
        for (const auto& [id, v] : ax) {
            d[id] = v - a0[id];
        }
        return d;
    };

    for (Regime regime : {Regime::R_FULL, Regime::R_POOL}) {
        auto p1 = collect_delta(Arm::A1, regime);
        auto p2 = collect_delta(Arm::A2, regime);
        auto shared = classifyContrastsSharedDraws(
            regime, bundle.cases, p1, p2, bundle.primary_units,
            bundle.m_interf_safeguard_units, isolation_all, /*freeze_ok=*/true, bootstrap_seed,
            bootstrap_replicates);
        for (auto& a : shared) bundle.aggregates.push_back(std::move(a));
    }
    return bundle;
}

nlohmann::json panelFEvalBundleToJson(const PanelFEvalBundle& b) {
    nlohmann::json j;
    j["pins"] = {
        {"protocol_sha256", b.pins.protocol_sha256},
        {"eligibility_addendum_sha256", b.pins.eligibility_addendum_sha256},
        {"corpus_chunks_sha256", b.pins.corpus_chunks_sha256},
        {"evidence_key_sha256", b.pins.evidence_key_sha256},
        {"corpus_freeze_id", b.pins.corpus_freeze_id},
        {"label_freeze_id", b.pins.label_freeze_id},
    };
    j["cache_fingerprint"] = b.cache_fingerprint;
    j["embedding_version"] = b.embedding_version;
    j["n_cases"] = b.cases.size();
    j["n_primary_units"] = b.primary_units.size();
    j["n_m_interf_safeguard_units"] = b.m_interf_safeguard_units.size();
    j["per_case"] = nlohmann::json::array();
    for (const auto& r : b.per_case) {
        nlohmann::json row = {
            {"blind_id", r.blind_id},
            {"arm", armName(r.arm)},
            {"regime", regimeName(r.regime)},
            {"metrics_defined", r.metrics_defined},
            {"isolation_ok", r.isolation_ok},
            {"isolation_detail", r.isolation_detail},
            {"top_k_ids", r.top_k_ids},
        };
        if (r.metrics_defined) {
            row["coverage"] = coverageToJson(r.coverage);
            row["dynamics"] = dynamicsToJson(r.dynamics);
        }
        j["per_case"].push_back(std::move(row));
    }
    j["aggregates"] = nlohmann::json::array();
    for (const auto& a : b.aggregates) {
        j["aggregates"].push_back({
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
        });
    }
    return j;
}

}  // namespace GragCoreValidation
}  // namespace Thoth
