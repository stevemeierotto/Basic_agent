/*
 * Copyright (c) 2025 Steve Meierotto
 *
 * Thoth — GRAG-CORE-VALIDATION-v1 research-only embedding plan / freeze path
 *
 * Licensed under the MIT License (see LICENSE in project root)
 */

#include "../include/grag_core_validation_embed.h"

#include "../include/benchmark_environment.h"
#include "../include/inference_endpoint.h"
#include "../include/inference_http.h"
#include "../include/inference_types.h"
#include "../include/llama_server_client.h"

#include <algorithm>
#include <cmath>
#include <cctype>
#include <cstdlib>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace Thoth {
namespace GragCoreValidation {

namespace {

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

bool writeAll(const std::string& path, const std::string& body, std::string* err) {
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        if (err) *err = "cannot write: " + path;
        return false;
    }
    out << body;
    return static_cast<bool>(out);
}

std::string makeDedupeKey(EmbedRole role, const std::string& content_sha) {
    return std::string(embedRoleName(role)) + "|" + content_sha;
}

/** Optional Nomic prefixes — OFF by default; only if owner unlocks policy. */
std::string applyOptionalPrefix(EmbedRole role, const std::string& text, bool enabled) {
    if (!enabled) return text;
    switch (role) {
        case EmbedRole::Query:
            return std::string("search_query: ") + text;
        case EmbedRole::Document:
            return std::string("search_document: ") + text;
        case EmbedRole::Goal:
            // Goals are plain-text goal statements in protocol §2; treat as query-side
            // if prefixes ever enabled (requires owner lock before use).
            return std::string("search_query: ") + text;
    }
    return text;
}

}  // namespace

std::string truncateForEmbed(const std::string& text, bool* truncated_out) {
    if (text.size() <= kEmbedMaxCharLimit) {
        if (truncated_out) *truncated_out = false;
        return text;
    }
    if (truncated_out) *truncated_out = true;
    return text.substr(0, kEmbedMaxCharLimit);
}

std::vector<float> mockEmbedVector(const std::string& truncated_text, int dim) {
    std::vector<float> v(static_cast<size_t>(dim), 0.f);
    const std::string h = Thoth::sha256Hex(truncated_text);
    for (int i = 0; i < dim; ++i) {
        unsigned int b = 0;
        std::stringstream ss;
        ss << std::hex << h.substr(static_cast<size_t>((i * 2) % (h.size() / 2)), 2);
        ss >> b;
        v[static_cast<size_t>(i)] = (static_cast<float>(b) / 255.f) * 2.f - 1.f;
    }
    float norm = 0.f;
    for (float x : v) norm += x * x;
    norm = std::sqrt(norm);
    if (norm > 1e-9f) {
        for (float& x : v) x /= norm;
    }
    return v;
}

/** Same post-L2 path as runEmbedGeneration mock batches (bit-stable resume). */
std::vector<float> canonicalMockEmbedVector(const std::string& truncated_text, int dim) {
    std::vector<float> v = mockEmbedVector(truncated_text, dim);
    float norm = 0.f;
    for (float x : v) norm += x * x;
    norm = std::sqrt(norm);
    if (norm > 1e-9f) {
        for (float& x : v) x /= norm;
    }
    return v;
}

bool validateEmbedVector(const std::vector<float>& v, int expect_dim, std::string* err) {
    if (static_cast<int>(v.size()) != expect_dim) {
        if (err) {
            *err = "dim mismatch got=" + std::to_string(v.size()) +
                   " want=" + std::to_string(expect_dim);
        }
        return false;
    }
    float norm_sq = 0.f;
    for (float x : v) {
        if (!std::isfinite(x)) {
            if (err) *err = "non-finite component";
            return false;
        }
        norm_sq += x * x;
    }
    if (!(norm_sq > 1e-18f)) {
        if (err) *err = "zero-norm vector";
        return false;
    }
    return true;
}

bool buildPanelFEmbedGenerationPlan(const std::string& corpus_chunks_path,
                                    const std::string& adjudication_packet_path,
                                    const EmbedModelIdentity& model,
                                    EmbedGenerationPlan* out,
                                    std::string* err) {
    if (!out) {
        if (err) *err = "out null";
        return false;
    }
    *out = EmbedGenerationPlan{};
    out->model = model;
    if (out->model.embedding_version.empty()) {
        out->model.embedding_version = std::string("panel_f_embed_") + out->model.backend_id +
                                       "_dim" + std::to_string(out->model.dim);
    }
    out->label_seal_note =
        "eligibility/evidence_key/categories/judgments excluded from embed inputs";
    out->corpus_chunks_sha256 = sha256FileHex(corpus_chunks_path);
    out->adjudication_packet_sha256 = sha256FileHex(adjudication_packet_path);
    if (out->corpus_chunks_sha256.empty() || out->adjudication_packet_sha256.empty()) {
        if (err) *err = "cannot hash corpus or adjudication packet";
        return false;
    }

    out->unresolved_decisions["nomic_task_prefixes"] =
        "Production EmbeddingEngine does not apply search_query:/search_document:. "
        "Plan default apply_nomic_task_prefixes=false to preserve intended semantics. "
        "Enabling prefixes requires owner approval (methodology change).";
    out->unresolved_decisions["llama_embed_n_ctx_declared"] =
        "Declared llama_n_ctx/llama_n_ubatch are operator-pinned plan fields (compose default "
        "512). They are not observed runtime values. Official live/freeze requires "
        "runtime_capacity_verified after an authorized isolated research-server probe "
        "(probe deferred).";
    out->unresolved_decisions["model_file_volume_pin"] =
        std::string("Observed host gguf SHA256=") + kObservedNomicGgufSha256 +
        " at thoth-model-transfer/nomic-embed-text.gguf; confirm docker volume /models "
        "mount matches before live generation.";

    // Chunks → Document role
    {
        std::ifstream in(corpus_chunks_path);
        if (!in) {
            if (err) *err = "cannot open corpus: " + corpus_chunks_path;
            return false;
        }
        std::string line;
        while (std::getline(in, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            nlohmann::json j = nlohmann::json::parse(line, nullptr, false);
            if (j.is_discarded() || !j.contains("chunk_id") || !j.contains("text")) {
                if (err) *err = "malformed corpus line";
                return false;
            }
            EmbedInputRecord rec;
            rec.role = EmbedRole::Document;
            rec.source_id = j["chunk_id"].get<std::string>();
            rec.embedding_id = "E:" + rec.source_id;
            rec.raw_text = j["text"].get<std::string>();
            if (rec.raw_text.empty()) {
                if (err) *err = "empty chunk text: " + rec.source_id;
                return false;
            }
            // Never accept label-like fields if present.
            if (j.contains("essential") || j.contains("supporting") || j.contains("label")) {
                if (err) *err = "refusing corpus row with label-like fields: " + rec.source_id;
                return false;
            }
            rec.content_sha256 = Thoth::sha256Hex(rec.raw_text);
            bool trunc = false;
            const std::string trunc_text = truncateForEmbed(rec.raw_text, &trunc);
            rec.truncated = trunc;
            rec.truncated_sha256 = Thoth::sha256Hex(trunc_text);
            rec.dedupe_key = makeDedupeKey(rec.role, rec.content_sha256);
            out->inputs.push_back(std::move(rec));
            ++out->n_chunk_inputs;
        }
    }

    // Queries / goals — NL only from adjudication packet
    {
        std::ifstream in(adjudication_packet_path);
        if (!in) {
            if (err) *err = "cannot open adjudication packet: " + adjudication_packet_path;
            return false;
        }
        std::string line;
        while (std::getline(in, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            nlohmann::json j = nlohmann::json::parse(line, nullptr, false);
            if (j.is_discarded() || !j.contains("blind_id")) {
                if (err) *err = "malformed adjudication line";
                return false;
            }
            // Fail-closed if label fields sneak into packet rows used for embed.
            for (const char* banned :
                 {"essential_groups", "supporting_chunk_ids", "answerability", "category",
                  "disposition", "missing_requirements"}) {
                if (j.contains(banned)) {
                    if (err) {
                        *err = std::string("adjudication row contains banned field for embed: ") +
                               banned;
                    }
                    return false;
                }
            }
            const std::string blind = j["blind_id"].get<std::string>();
            const std::string query = j.value("query", "");
            const std::string goal = j.value("goal", "");
            if (query.empty() || goal.empty()) {
                if (err) *err = "empty query/goal for " + blind;
                return false;
            }

            auto push_qg = [&](EmbedRole role, const std::string& text, const std::string& eid) {
                EmbedInputRecord rec;
                rec.role = role;
                rec.source_id = blind;
                rec.embedding_id = eid;
                rec.raw_text = text;
                rec.content_sha256 = Thoth::sha256Hex(text);
                bool trunc = false;
                const std::string trunc_text = truncateForEmbed(text, &trunc);
                rec.truncated = trunc;
                rec.truncated_sha256 = Thoth::sha256Hex(trunc_text);
                rec.dedupe_key = makeDedupeKey(role, rec.content_sha256);
                out->inputs.push_back(std::move(rec));
            };
            push_qg(EmbedRole::Query, query, "Q:" + blind);
            push_qg(EmbedRole::Goal, goal, "G:" + blind);
            ++out->n_query_inputs;
            ++out->n_goal_inputs;
        }
    }

    if (out->n_chunk_inputs != 882 || out->n_query_inputs != 100 || out->n_goal_inputs != 100) {
        if (err) {
            *err = "unexpected counts chunks=" + std::to_string(out->n_chunk_inputs) +
                   " queries=" + std::to_string(out->n_query_inputs) +
                   " goals=" + std::to_string(out->n_goal_inputs);
        }
        return false;
    }

    // Role-aware dedupe groups
    std::unordered_map<std::string, size_t> key_to_idx;
    for (const auto& rec : out->inputs) {
        auto it = key_to_idx.find(rec.dedupe_key);
        if (it == key_to_idx.end()) {
            EmbedDedupeGroup g;
            g.dedupe_key = rec.dedupe_key;
            g.role = rec.role;
            g.content_sha256 = rec.content_sha256;
            bool trunc = false;
            std::string body = truncateForEmbed(rec.raw_text, &trunc);
            body = applyOptionalPrefix(rec.role, body, out->model.apply_nomic_task_prefixes);
            g.representative_text = std::move(body);
            g.truncated_sha256 = Thoth::sha256Hex(g.representative_text);
            g.embedding_ids.push_back(rec.embedding_id);
            key_to_idx[rec.dedupe_key] = out->dedupe_groups.size();
            out->dedupe_groups.push_back(std::move(g));
        } else {
            out->dedupe_groups[it->second].embedding_ids.push_back(rec.embedding_id);
        }
    }
    out->n_unique_generation_calls = static_cast<int>(out->dedupe_groups.size());
    return true;
}

nlohmann::json embedModelIdentityToJson(const EmbedModelIdentity& m) {
    return nlohmann::json{
        {"model_name", m.model_name},
        {"backend_id", m.backend_id},
        {"model_file_sha256", m.model_file_sha256},
        {"dim", m.dim},
        {"max_char_limit", m.max_char_limit},
        {"batch_size", m.batch_size},
        {"llama_n_ctx", m.llama_n_ctx},
        {"llama_n_ubatch", m.llama_n_ubatch},
        {"llama_n_ctx_capacity_role", "declared"},
        {"llama_n_ubatch_capacity_role", "declared"},
        {"runtime_capacity_verified", m.runtime_capacity_verified},
        {"verified_llama_n_ctx", m.verified_llama_n_ctx},
        {"verified_llama_n_ubatch", m.verified_llama_n_ubatch},
        {"runtime_capacity_verify_status", m.runtime_capacity_verify_status},
        {"apply_nomic_task_prefixes", m.apply_nomic_task_prefixes},
        {"client_l2_normalize", m.client_l2_normalize},
        {"pooling", m.pooling},
        {"normalization", m.normalization},
        {"embedding_version", m.embedding_version},
    };
}

nlohmann::json embedProgressIdentityToJson(const EmbedProgressIdentity& id) {
    return nlohmann::json{
        {"schema", id.schema},
        {"model", embedModelIdentityToJson(id.model)},
        {"corpus_chunks_sha256", id.corpus_chunks_sha256},
        {"adjudication_packet_sha256", id.adjudication_packet_sha256},
        {"n_unique_generation_calls", id.n_unique_generation_calls},
        {"n_chunk_inputs", id.n_chunk_inputs},
        {"n_query_inputs", id.n_query_inputs},
        {"n_goal_inputs", id.n_goal_inputs},
        {"plan_dedupe_fingerprint", id.plan_dedupe_fingerprint},
    };
}

static EmbedModelIdentity embedModelIdentityFromJson(const nlohmann::json& j) {
    EmbedModelIdentity m;
    m.model_name = j.value("model_name", kDefaultEmbedModelName);
    m.backend_id = j.value("backend_id", kDefaultEmbedBackendId);
    m.model_file_sha256 = j.value("model_file_sha256", "");
    m.dim = j.value("dim", kExternalEmbedDim);
    m.max_char_limit = j.value("max_char_limit", kEmbedMaxCharLimit);
    m.batch_size = j.value("batch_size", kEmbedBatchSize);
    m.llama_n_ctx = j.value("llama_n_ctx", 512);
    m.llama_n_ubatch = j.value("llama_n_ubatch", 512);
    m.runtime_capacity_verified = j.value("runtime_capacity_verified", false);
    m.verified_llama_n_ctx = j.value("verified_llama_n_ctx", 0);
    m.verified_llama_n_ubatch = j.value("verified_llama_n_ubatch", 0);
    m.runtime_capacity_verify_status =
        j.value("runtime_capacity_verify_status", kRuntimeCapacityUnverified);
    m.apply_nomic_task_prefixes = j.value("apply_nomic_task_prefixes", false);
    m.client_l2_normalize = j.value("client_l2_normalize", true);
    m.pooling = j.value("pooling", kDefaultPooling);
    m.normalization = j.value("normalization", kDefaultNormalization);
    m.embedding_version = j.value("embedding_version", "");
    return m;
}

static EmbedProgressIdentity embedProgressIdentityFromJson(const nlohmann::json& j) {
    EmbedProgressIdentity id;
    id.schema = j.value("schema", "");
    if (j.contains("model") && j["model"].is_object()) {
        id.model = embedModelIdentityFromJson(j["model"]);
    }
    id.corpus_chunks_sha256 = j.value("corpus_chunks_sha256", "");
    id.adjudication_packet_sha256 = j.value("adjudication_packet_sha256", "");
    id.n_unique_generation_calls = j.value("n_unique_generation_calls", 0);
    id.n_chunk_inputs = j.value("n_chunk_inputs", 0);
    id.n_query_inputs = j.value("n_query_inputs", 0);
    id.n_goal_inputs = j.value("n_goal_inputs", 0);
    id.plan_dedupe_fingerprint = j.value("plan_dedupe_fingerprint", "");
    return id;
}

EmbedProgressIdentity embedProgressIdentityFromPlan(const EmbedGenerationPlan& plan) {
    EmbedProgressIdentity id;
    id.schema = kEmbedProgressSchema;
    id.model = plan.model;
    id.corpus_chunks_sha256 = plan.corpus_chunks_sha256;
    id.adjudication_packet_sha256 = plan.adjudication_packet_sha256;
    id.n_unique_generation_calls = plan.n_unique_generation_calls;
    id.n_chunk_inputs = plan.n_chunk_inputs;
    id.n_query_inputs = plan.n_query_inputs;
    id.n_goal_inputs = plan.n_goal_inputs;
    std::vector<std::string> keys;
    keys.reserve(plan.dedupe_groups.size());
    for (const auto& g : plan.dedupe_groups) keys.push_back(g.dedupe_key);
    std::sort(keys.begin(), keys.end());
    std::ostringstream oss;
    for (size_t i = 0; i < keys.size(); ++i) {
        if (i) oss << '\n';
        oss << keys[i];
    }
    id.plan_dedupe_fingerprint = Thoth::sha256Hex(oss.str());
    return id;
}

std::string embedProgressIdentityFingerprint(const EmbedProgressIdentity& id) {
    // Canonical dump — field order fixed by embedProgressIdentityToJson.
    return Thoth::sha256Hex(embedProgressIdentityToJson(id).dump());
}

bool embedProgressIdentitiesEqual(const EmbedProgressIdentity& a,
                                  const EmbedProgressIdentity& b,
                                  std::string* mismatch_field) {
    auto fail = [&](const char* field) {
        if (mismatch_field) *mismatch_field = field;
        return false;
    };
    if (a.schema != b.schema) return fail("schema");
    if (a.model.model_name != b.model.model_name) return fail("model.model_name");
    if (a.model.backend_id != b.model.backend_id) return fail("model.backend_id");
    if (a.model.model_file_sha256 != b.model.model_file_sha256) {
        return fail("model.model_file_sha256");
    }
    if (a.model.dim != b.model.dim) return fail("model.dim");
    if (a.model.max_char_limit != b.model.max_char_limit) return fail("model.max_char_limit");
    if (a.model.batch_size != b.model.batch_size) return fail("model.batch_size");
    if (a.model.llama_n_ctx != b.model.llama_n_ctx) return fail("model.llama_n_ctx");
    if (a.model.llama_n_ubatch != b.model.llama_n_ubatch) return fail("model.llama_n_ubatch");
    if (a.model.runtime_capacity_verified != b.model.runtime_capacity_verified) {
        return fail("model.runtime_capacity_verified");
    }
    if (a.model.verified_llama_n_ctx != b.model.verified_llama_n_ctx) {
        return fail("model.verified_llama_n_ctx");
    }
    if (a.model.verified_llama_n_ubatch != b.model.verified_llama_n_ubatch) {
        return fail("model.verified_llama_n_ubatch");
    }
    if (a.model.runtime_capacity_verify_status != b.model.runtime_capacity_verify_status) {
        return fail("model.runtime_capacity_verify_status");
    }
    if (a.model.apply_nomic_task_prefixes != b.model.apply_nomic_task_prefixes) {
        return fail("model.apply_nomic_task_prefixes");
    }
    if (a.model.client_l2_normalize != b.model.client_l2_normalize) {
        return fail("model.client_l2_normalize");
    }
    if (a.model.pooling != b.model.pooling) return fail("model.pooling");
    if (a.model.normalization != b.model.normalization) return fail("model.normalization");
    if (a.model.embedding_version != b.model.embedding_version) {
        return fail("model.embedding_version");
    }
    if (a.corpus_chunks_sha256 != b.corpus_chunks_sha256) return fail("corpus_chunks_sha256");
    if (a.adjudication_packet_sha256 != b.adjudication_packet_sha256) {
        return fail("adjudication_packet_sha256");
    }
    if (a.n_unique_generation_calls != b.n_unique_generation_calls) {
        return fail("n_unique_generation_calls");
    }
    if (a.n_chunk_inputs != b.n_chunk_inputs) return fail("n_chunk_inputs");
    if (a.n_query_inputs != b.n_query_inputs) return fail("n_query_inputs");
    if (a.n_goal_inputs != b.n_goal_inputs) return fail("n_goal_inputs");
    if (a.plan_dedupe_fingerprint != b.plan_dedupe_fingerprint) {
        return fail("plan_dedupe_fingerprint");
    }
    return true;
}

std::string embedVectorContentSha256(const std::vector<float>& v) {
    // Match FrozenEmbeddingCache float formatting for deterministic research seals.
    std::ostringstream oss;
    oss << v.size() << ':';
    for (float x : v) oss << x << ',';
    return Thoth::sha256Hex(oss.str());
}

std::string embedProgressRowIntegritySha256(const std::string& identity_fp,
                                            const std::string& dedupe_key,
                                            const std::string& content_sha256,
                                            const std::string& truncated_sha256,
                                            const std::string& vector_sha256) {
    std::ostringstream oss;
    oss << identity_fp << '\n'
        << dedupe_key << '\n'
        << content_sha256 << '\n'
        << truncated_sha256 << '\n'
        << vector_sha256;
    return Thoth::sha256Hex(oss.str());
}

bool requireVerifiedRuntimeCapacityForOfficialLive(const EmbedModelIdentity& m,
                                                   std::string* err) {
    if (!m.runtime_capacity_verified) {
        if (err) {
            *err = "official live embedding/freeze requires verified effective runtime "
                   "capacity (HTTP observation + operator attestation); declared "
                   "llama_n_ctx/llama_n_ubatch alone are insufficient";
        }
        return false;
    }
    if (m.verified_llama_n_ctx <= 0 || m.verified_llama_n_ubatch <= 0) {
        if (err) *err = "verified runtime capacities must be positive";
        return false;
    }
    if (m.verified_llama_n_ctx != m.llama_n_ctx ||
        m.verified_llama_n_ubatch != m.llama_n_ubatch) {
        if (err) {
            *err = "verified runtime capacity differs from declared plan capacity "
                   "(fail-closed; never silently substitute declared for verified)";
        }
        return false;
    }
    return true;
}

namespace {

std::string toLowerAscii(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string trimTrailingSlash(std::string s) {
    while (!s.empty() && s.back() == '/') s.pop_back();
    return s;
}

float vectorL2(const std::vector<float>& v) {
    float n = 0.f;
    for (float x : v) n += x * x;
    return std::sqrt(n);
}

bool postTokenizeCount(const std::string& embed_base_url,
                       const std::string& text,
                       int* n_tokens,
                       std::string* err) {
    if (!n_tokens) {
        if (err) *err = "n_tokens null";
        return false;
    }
    const std::string url = Thoth::inferenceUrl(embed_base_url, "/tokenize");
    nlohmann::json body = {{"content", text}};
    const auto http = Thoth::inferenceHttpPost(url, body.dump(), 120);
    if (!http.ok) {
        if (err) *err = "tokenize failed: " + (http.error.empty() ? http.body : http.error);
        return false;
    }
    nlohmann::json j = nlohmann::json::parse(http.body, nullptr, false);
    if (j.is_discarded() || !j.contains("tokens") || !j["tokens"].is_array()) {
        if (err) *err = "tokenize response missing tokens[]";
        return false;
    }
    *n_tokens = static_cast<int>(j["tokens"].size());
    return true;
}

std::string buildSyntheticTextForMinTokens(const std::string& embed_base_url,
                                           int min_tokens,
                                           std::string* err) {
    // Deterministic expandable vocabulary; binary-search char length via /tokenize.
    std::string base;
    base.reserve(static_cast<size_t>(min_tokens) * 8);
    const char* words[] = {"alpha", "beta", "gamma", "delta", "epsilon",
                           "zeta",  "eta",  "theta", "iota",  "kappa"};
    for (int i = 0; i < 4000; ++i) {
        for (const char* w : words) {
            base += w;
            base += std::to_string(i);
            base.push_back(' ');
        }
    }
    int lo = 256;
    int hi = static_cast<int>(base.size());
    std::string best;
    while (lo <= hi) {
        const int mid = lo + (hi - lo) / 2;
        const std::string cand = base.substr(0, static_cast<size_t>(mid));
        int n = 0;
        if (!postTokenizeCount(embed_base_url, cand, &n, err)) return {};
        if (n >= min_tokens) {
            best = cand;
            hi = mid - 1;
        } else {
            lo = mid + 1;
        }
    }
    if (best.empty()) {
        if (err) *err = "failed to synthesize text with >= " + std::to_string(min_tokens) + " tokens";
        return {};
    }
    return best;
}

}  // namespace

bool isForbiddenNonResearchEmbedUrl(const std::string& url) {
    const std::string u = toLowerAscii(url);
    if (u.empty()) return true;
    if (u.find("11434") != std::string::npos) return true;
    if (u.find("ollama") != std::string::npos) return true;
    if (u.find(":8081") != std::string::npos) return true;
    if (u.find("llama-embed-server") != std::string::npos) return true;
    return false;
}

bool normalizeResearchEmbedBaseUrl(const std::string& raw, std::string* out, std::string* err) {
    if (!out) {
        if (err) *err = "out null";
        return false;
    }
    std::string u = trimTrailingSlash(raw);
    if (u.empty()) {
        if (err) *err = "empty embed base URL";
        return false;
    }
    if (isForbiddenNonResearchEmbedUrl(u)) {
        if (err) {
            *err = "refusing non-research embed URL (production :8081 / Ollama / "
                   "compose service name forbidden): " +
                   u;
        }
        return false;
    }
    const std::string allow = trimTrailingSlash(kResearchEmbedBaseUrlDefault);
    if (toLowerAscii(u) != toLowerAscii(allow)) {
        if (err) {
            *err = "research embed URL must be exactly " + allow + " (got " + u + ")";
        }
        return false;
    }
    *out = allow;
    return true;
}

bool observeResearchEmbedRuntime(const std::string& embed_base_url,
                                 EmbedRuntimeObservation* out,
                                 std::string* err) {
    if (!out) {
        if (err) *err = "out null";
        return false;
    }
    std::string url;
    if (!normalizeResearchEmbedBaseUrl(embed_base_url, &url, err)) return false;
    *out = EmbedRuntimeObservation{};
    out->embed_base_url = url;

    {
        const auto health = Thoth::inferenceHttpGet(Thoth::inferenceUrl(url, "/health"), 10);
        if (!health.ok) {
            if (err) {
                *err = "research embed health failed: " +
                       (health.error.empty() ? health.body : health.error);
            }
            return false;
        }
        out->health_ok = true;
    }
    {
        const auto props = Thoth::inferenceHttpGet(Thoth::inferenceUrl(url, "/props"), 10);
        if (!props.ok) {
            if (err) {
                *err = "research embed /props failed: " +
                       (props.error.empty() ? props.body : props.error);
            }
            return false;
        }
        nlohmann::json j = nlohmann::json::parse(props.body, nullptr, false);
        if (j.is_discarded()) {
            if (err) *err = "research embed /props JSON parse failed";
            return false;
        }
        if (j.contains("default_generation_settings") &&
            j["default_generation_settings"].contains("n_ctx")) {
            out->observed_n_ctx = j["default_generation_settings"]["n_ctx"].get<int>();
        }
        out->observed_total_slots = j.value("total_slots", 0);
        out->observed_model_path = j.value("model_path", "");
        out->observed_build_info = j.value("build_info", "");
    }
    {
        const auto slots = Thoth::inferenceHttpGet(Thoth::inferenceUrl(url, "/slots"), 10);
        if (slots.ok) {
            nlohmann::json j = nlohmann::json::parse(slots.body, nullptr, false);
            if (!j.is_discarded() && j.is_array()) {
                out->observed_total_slots = static_cast<int>(j.size());
                if (!j.empty() && j[0].contains("n_ctx")) {
                    const int slot_ctx = j[0]["n_ctx"].get<int>();
                    if (out->observed_n_ctx > 0 && slot_ctx != out->observed_n_ctx) {
                        if (err) {
                            *err = "slot n_ctx differs from /props n_ctx (fail-closed)";
                        }
                        return false;
                    }
                    if (out->observed_n_ctx <= 0) out->observed_n_ctx = slot_ctx;
                }
            }
        }
    }
    // Observable probe: dimensionality + L2 of a short embedding.
    {
        Thoth::LlamaServerClient client(url, url);
        Thoth::InferenceEmbedRequest req;
        req.model = kDefaultEmbedModelName;
        req.inputs = {"grag_core_validation runtime observe probe"};
        const auto emb = client.embed(req);
        if (!emb.ok || emb.embeddings.empty()) {
            if (err) *err = "observe probe embed failed: " + emb.error;
            return false;
        }
        const auto& v = emb.embeddings.front();
        out->observed_probe_dim = static_cast<int>(v.size());
        out->observed_probe_l2 = vectorL2(v);
        out->observed_probe_l2_unit = std::fabs(out->observed_probe_l2 - 1.f) < 1e-3f;
    }
    if (out->observed_n_ctx <= 0 || out->observed_total_slots <= 0) {
        if (err) *err = "observation missing n_ctx or total_slots";
        return false;
    }
    return true;
}

bool verifyAndBindResearchEmbedRuntime(const EmbedRuntimeObservation& observed,
                                       const EmbedRuntimeAttestation& attested,
                                       int declared_n_ctx,
                                       int declared_n_ubatch,
                                       EmbedRuntimeVerification* out,
                                       EmbedModelIdentity* model_inout,
                                       std::string* err) {
    if (!out || !model_inout) {
        if (err) *err = "out/model null";
        return false;
    }
    *out = EmbedRuntimeVerification{};
    out->observation = observed;
    out->attestation = attested;
    out->declared_llama_n_ctx = declared_n_ctx;
    out->declared_llama_n_ubatch = declared_n_ubatch;
    out->verified = false;

    std::string url;
    if (!normalizeResearchEmbedBaseUrl(observed.embed_base_url, &url, err)) return false;
    if (!observed.health_ok) {
        if (err) *err = "observation health_ok=false";
        return false;
    }
    // Observable checks — use observed values only.
    if (observed.observed_n_ctx != declared_n_ctx) {
        if (err) {
            *err = "observed n_ctx=" + std::to_string(observed.observed_n_ctx) +
                   " != declared " + std::to_string(declared_n_ctx);
        }
        return false;
    }
    if (observed.observed_n_ctx != kResearchRequiredNCtx) {
        if (err) *err = "observed n_ctx must be 2048 for research freeze path";
        return false;
    }
    if (observed.observed_total_slots != kResearchRequiredParallelSlots) {
        if (err) {
            *err = "observed total_slots=" + std::to_string(observed.observed_total_slots) +
                   " != required 1";
        }
        return false;
    }
    if (observed.observed_probe_dim != kExternalEmbedDim || !observed.observed_probe_l2_unit) {
        if (err) {
            *err = "observe probe failed dim/L2 check dim=" +
                   std::to_string(observed.observed_probe_dim) +
                   " l2=" + std::to_string(observed.observed_probe_l2);
        }
        return false;
    }

    // Attestation checks — never fill from declared.
    if (attested.attested_llama_n_ubatch <= 0 || attested.attested_llama_n_batch <= 0) {
        if (err) {
            *err = "operator attestation required for n_ubatch/n_batch (not exposed by /props; "
                   "refusing to copy declared values)";
        }
        return false;
    }
    if (attested.attested_llama_n_ubatch != declared_n_ubatch) {
        if (err) {
            *err = "attested n_ubatch=" + std::to_string(attested.attested_llama_n_ubatch) +
                   " != declared " + std::to_string(declared_n_ubatch);
        }
        return false;
    }
    if (attested.attested_llama_n_ubatch != kResearchRequiredNUbatch ||
        attested.attested_llama_n_batch != kResearchRequiredNBatch) {
        if (err) *err = "attested batch capacities must be 2048/2048";
        return false;
    }
    if (!attested.attested_embd_normalize_2 ||
        toLowerAscii(attested.attested_normalization) != "l2") {
        if (err) *err = "attestation must declare embd_normalize=2 / normalization=l2";
        return false;
    }
    if (toLowerAscii(attested.attested_pooling) != "mean") {
        if (err) *err = "attestation must declare pooling=mean";
        return false;
    }
    if (!attested.attested_nomic_prefixes_off) {
        if (err) *err = "attestation must declare nomic prefixes OFF";
        return false;
    }
    if (attested.attested_model_file_sha256 != kObservedNomicGgufSha256) {
        if (err) *err = "attested model SHA256 mismatch vs pinned Nomic GGUF";
        return false;
    }
    if (attested.attested_image_digest != kPinnedLlamaCppServerImageDigest) {
        if (err) *err = "attested image digest mismatch vs pinned llama.cpp server image";
        return false;
    }

    // Bind verified_* from observation/attestation only — never from declared.
    model_inout->verified_llama_n_ctx = observed.observed_n_ctx;
    model_inout->verified_llama_n_ubatch = attested.attested_llama_n_ubatch;
    model_inout->runtime_capacity_verified = true;
    model_inout->runtime_capacity_verify_status =
        std::string("verified_obs_n_ctx=") + std::to_string(observed.observed_n_ctx) +
        ";verified_attest_n_ubatch=" + std::to_string(attested.attested_llama_n_ubatch) +
        ";slots=" + std::to_string(observed.observed_total_slots) +
        ";endpoint=" + url +
        ";build=" + observed.observed_build_info;
    model_inout->model_file_sha256 = attested.attested_model_file_sha256;
    model_inout->pooling = attested.attested_pooling;
    model_inout->normalization = attested.attested_normalization;
    model_inout->client_l2_normalize = true;
    model_inout->apply_nomic_task_prefixes = false;
    model_inout->dim = observed.observed_probe_dim;
    model_inout->backend_id = std::string("llama_cpp:research:") + url;
    if (model_inout->llama_n_ctx != declared_n_ctx ||
        model_inout->llama_n_ubatch != declared_n_ubatch) {
        // Keep declared fields as the plan's declared intent; caller should set them.
        model_inout->llama_n_ctx = declared_n_ctx;
        model_inout->llama_n_ubatch = declared_n_ubatch;
    }

    out->verified = true;
    out->status = model_inout->runtime_capacity_verify_status;
    out->observation.embed_base_url = url;
    return requireVerifiedRuntimeCapacityForOfficialLive(*model_inout, err);
}

bool writeEmbedRuntimeVerification(const EmbedRuntimeVerification& v,
                                   const std::string& path,
                                   std::string* err) {
    nlohmann::json j = {
        {"schema", v.schema},
        {"verified", v.verified},
        {"status", v.status},
        {"declared_llama_n_ctx", v.declared_llama_n_ctx},
        {"declared_llama_n_ubatch", v.declared_llama_n_ubatch},
        {"observation",
         {{"embed_base_url", v.observation.embed_base_url},
          {"health_ok", v.observation.health_ok},
          {"observed_n_ctx", v.observation.observed_n_ctx},
          {"observed_total_slots", v.observation.observed_total_slots},
          {"observed_model_path", v.observation.observed_model_path},
          {"observed_build_info", v.observation.observed_build_info},
          {"observed_probe_dim", v.observation.observed_probe_dim},
          {"observed_probe_l2", v.observation.observed_probe_l2},
          {"observed_probe_l2_unit", v.observation.observed_probe_l2_unit}}},
        {"attestation",
         {{"attested_llama_n_batch", v.attestation.attested_llama_n_batch},
          {"attested_llama_n_ubatch", v.attestation.attested_llama_n_ubatch},
          {"attested_pooling", v.attestation.attested_pooling},
          {"attested_normalization", v.attestation.attested_normalization},
          {"attested_embd_normalize_2", v.attestation.attested_embd_normalize_2},
          {"attested_nomic_prefixes_off", v.attestation.attested_nomic_prefixes_off},
          {"attested_model_file_sha256", v.attestation.attested_model_file_sha256},
          {"attested_image_digest", v.attestation.attested_image_digest},
          {"attested_container_name", v.attestation.attested_container_name}}},
    };
    return writeAll(path, j.dump(2) + "\n", err);
}

bool loadEmbedRuntimeVerification(const std::string& path,
                                  EmbedRuntimeVerification* out,
                                  std::string* err) {
    if (!out) {
        if (err) *err = "out null";
        return false;
    }
    const std::string body = readAll(path, err);
    if (body.empty() && err && !err->empty()) return false;
    nlohmann::json j = nlohmann::json::parse(body, nullptr, false);
    if (j.is_discarded()) {
        if (err) *err = "bad runtime verification JSON";
        return false;
    }
    *out = EmbedRuntimeVerification{};
    out->schema = j.value("schema", "");
    out->verified = j.value("verified", false);
    out->status = j.value("status", "");
    out->declared_llama_n_ctx = j.value("declared_llama_n_ctx", 0);
    out->declared_llama_n_ubatch = j.value("declared_llama_n_ubatch", 0);
    if (j.contains("observation") && j["observation"].is_object()) {
        const auto& o = j["observation"];
        out->observation.embed_base_url = o.value("embed_base_url", "");
        out->observation.health_ok = o.value("health_ok", false);
        out->observation.observed_n_ctx = o.value("observed_n_ctx", 0);
        out->observation.observed_total_slots = o.value("observed_total_slots", 0);
        out->observation.observed_model_path = o.value("observed_model_path", "");
        out->observation.observed_build_info = o.value("observed_build_info", "");
        out->observation.observed_probe_dim = o.value("observed_probe_dim", 0);
        out->observation.observed_probe_l2 = o.value("observed_probe_l2", 0.f);
        out->observation.observed_probe_l2_unit = o.value("observed_probe_l2_unit", false);
    }
    if (j.contains("attestation") && j["attestation"].is_object()) {
        const auto& a = j["attestation"];
        out->attestation.attested_llama_n_batch = a.value("attested_llama_n_batch", 0);
        out->attestation.attested_llama_n_ubatch = a.value("attested_llama_n_ubatch", 0);
        out->attestation.attested_pooling = a.value("attested_pooling", "");
        out->attestation.attested_normalization = a.value("attested_normalization", "");
        out->attestation.attested_embd_normalize_2 = a.value("attested_embd_normalize_2", false);
        out->attestation.attested_nomic_prefixes_off =
            a.value("attested_nomic_prefixes_off", false);
        out->attestation.attested_model_file_sha256 = a.value("attested_model_file_sha256", "");
        out->attestation.attested_image_digest = a.value("attested_image_digest", "");
        out->attestation.attested_container_name = a.value("attested_container_name", "");
    }
    if (out->schema != kResearchEmbedRuntimeSchema || !out->verified) {
        if (err) *err = "runtime verification artifact not verified or wrong schema";
        return false;
    }
    return true;
}

EmbedBatchFn makeLlamaServerEmbedBatchFn(const std::string& embed_base_url,
                                         const std::string& model_name) {
    const std::string url = trimTrailingSlash(embed_base_url);
    const std::string model = model_name.empty() ? kDefaultEmbedModelName : model_name;
    return [url, model](const std::vector<std::string>& truncated_texts,
                        std::vector<std::vector<float>>* vectors_out,
                        std::string* err) -> bool {
        if (!vectors_out) {
            if (err) *err = "vectors_out null";
            return false;
        }
        std::string norm;
        if (!normalizeResearchEmbedBaseUrl(url, &norm, err)) return false;
        Thoth::LlamaServerClient client(norm, norm);
        Thoth::InferenceEmbedRequest req;
        req.model = model;
        req.inputs = truncated_texts;
        const auto emb = client.embed(req);
        if (!emb.ok) {
            if (err) *err = emb.error;
            return false;
        }
        if (emb.embeddings.size() != truncated_texts.size()) {
            if (err) *err = "llama embed batch size mismatch";
            return false;
        }
        *vectors_out = emb.embeddings;
        return true;
    };
}

bool requirePanelFLiveGenerationAuthorized(const EmbedGenerationPlan& plan,
                                           bool panel_f_live_authorized,
                                           std::string* err) {
    const bool looks_panel_f =
        plan.n_chunk_inputs == 882 || plan.inputs.size() == 1082u ||
        plan.n_unique_generation_calls == 1062;
    if (!looks_panel_f) return true;
    if (panel_f_live_authorized) return true;
    if (err) {
        *err = "Panel F live embedding generation is not authorized in this phase "
               "(require separate --authorize-panel-f-live-embed authorization)";
    }
    return false;
}

bool runLiveEmbedSyntheticProbe(const std::string& embed_base_url,
                                const EmbedRuntimeVerification& runtime,
                                std::string* err) {
    if (!runtime.verified) {
        if (err) *err = "synthetic probe requires verified runtime identity";
        return false;
    }
    std::string url;
    if (!normalizeResearchEmbedBaseUrl(embed_base_url, &url, err)) return false;
    if (toLowerAscii(trimTrailingSlash(runtime.observation.embed_base_url)) !=
        toLowerAscii(url)) {
        if (err) *err = "probe URL mismatch vs verified runtime identity";
        return false;
    }

    auto batch_fn = makeLlamaServerEmbedBatchFn(url, kDefaultEmbedModelName);

    // 1) Short single
    {
        std::vector<std::vector<float>> vecs;
        if (!batch_fn({"synthetic short probe"}, &vecs, err)) return false;
        std::string verr;
        if (!validateEmbedVector(vecs[0], kExternalEmbedDim, &verr)) {
            if (err) *err = "short probe vector invalid: " + verr;
            return false;
        }
        if (std::fabs(vectorL2(vecs[0]) - 1.f) > 1e-3f) {
            if (err) *err = "short probe not L2-unit after server return";
            return false;
        }
    }
    // 2) Batch of 5
    {
        std::vector<std::string> texts = {"b0", "b1", "b2", "b3", "b4"};
        std::vector<std::vector<float>> vecs;
        if (!batch_fn(texts, &vecs, err)) return false;
        if (vecs.size() != texts.size()) {
            if (err) *err = "batch probe size mismatch";
            return false;
        }
        for (const auto& v : vecs) {
            std::string verr;
            if (!validateEmbedVector(v, kExternalEmbedDim, &verr)) {
                if (err) *err = "batch probe vector invalid: " + verr;
                return false;
            }
        }
    }
    // 3) >512 tokens (prod capacity) — must succeed on research 2048
    {
        std::string over512 = buildSyntheticTextForMinTokens(url, 513, err);
        if (over512.empty()) return false;
        int n = 0;
        if (!postTokenizeCount(url, over512, &n, err)) return false;
        if (n <= 512) {
            if (err) *err = "failed to build >512 token probe (got " + std::to_string(n) + ")";
            return false;
        }
        std::vector<std::vector<float>> vecs;
        if (!batch_fn({over512}, &vecs, err)) return false;
        std::string verr;
        if (!validateEmbedVector(vecs[0], kExternalEmbedDim, &verr)) {
            if (err) *err = ">512 probe invalid: " + verr;
            return false;
        }
    }
    // 4) >=1112 tokens (corpus max target) — prove full-token processing, not
    // mere HTTP success under a silent 512-token truncate.
    {
        std::string long_in =
            buildSyntheticTextForMinTokens(url, kCorpusMaxTokenTarget, err);
        if (long_in.empty()) return false;
        int n = 0;
        if (!postTokenizeCount(url, long_in, &n, err)) return false;
        if (n < kCorpusMaxTokenTarget) {
            if (err) {
                *err = "1112-token probe too short: tokens=" + std::to_string(n);
            }
            return false;
        }
        // Max prefix with <=512 tokens.
        int lo = 1;
        int hi = static_cast<int>(long_in.size());
        std::string pref512;
        while (lo <= hi) {
            const int mid = lo + (hi - lo) / 2;
            const std::string cand = long_in.substr(0, static_cast<size_t>(mid));
            int tn = 0;
            if (!postTokenizeCount(url, cand, &tn, err)) return false;
            if (tn <= 512) {
                pref512 = cand;
                lo = mid + 1;
            } else {
                hi = mid - 1;
            }
        }
        int pref_n = 0;
        if (!postTokenizeCount(url, pref512, &pref_n, err)) return false;
        if (pref_n > 512 || pref_n < 500) {
            if (err) {
                *err = "failed to isolate ~512-token prefix (got " + std::to_string(pref_n) +
                       ")";
            }
            return false;
        }
        std::vector<std::vector<float>> full_vecs;
        std::vector<std::vector<float>> pref_vecs;
        if (!batch_fn({long_in}, &full_vecs, err)) return false;
        if (!batch_fn({pref512}, &pref_vecs, err)) return false;
        std::string verr;
        if (!validateEmbedVector(full_vecs[0], kExternalEmbedDim, &verr)) {
            if (err) *err = "1112-token probe invalid: " + verr;
            return false;
        }
        if (full_vecs[0] == pref_vecs[0]) {
            if (err) {
                *err = "1112-token embedding equals 512-prefix embedding (server likely "
                       "truncated; full-token processing not demonstrated)";
            }
            return false;
        }
        double dot = 0.0;
        for (size_t i = 0; i < full_vecs[0].size(); ++i) {
            dot += static_cast<double>(full_vecs[0][i]) * static_cast<double>(pref_vecs[0][i]);
        }
        if (dot > 0.999) {
            if (err) {
                *err = "1112 vs 512-prefix cosine too high (" + std::to_string(dot) +
                       "); full-token processing not demonstrated";
            }
            return false;
        }
    }
    if (err) err->clear();
    return true;
}

bool runResearchEmbedEndpointIsolationFixture(std::string* err) {
    auto expect_forbid = [&](const std::string& u) -> bool {
        if (!isForbiddenNonResearchEmbedUrl(u)) {
            if (err) *err = "expected forbidden: " + u;
            return false;
        }
        return true;
    };
    if (!expect_forbid("http://127.0.0.1:8081")) return false;
    if (!expect_forbid("http://127.0.0.1:11434")) return false;
    if (!expect_forbid("http://ollama:11434")) return false;
    if (!expect_forbid("http://llama-embed-server:8081")) return false;
    std::string norm;
    std::string local;
    if (normalizeResearchEmbedBaseUrl("http://127.0.0.1:8081", &norm, &local)) {
        if (err) *err = "8081 should not normalize as research";
        return false;
    }
    if (!normalizeResearchEmbedBaseUrl("http://127.0.0.1:8083/", &norm, err)) return false;
    if (norm != kResearchEmbedBaseUrlDefault) {
        if (err) *err = "normalize mismatch";
        return false;
    }
    // Declared must not silently become verified.
    EmbedModelIdentity m;
    m.llama_n_ctx = 2048;
    m.llama_n_ubatch = 2048;
    m.runtime_capacity_verified = false;
    m.verified_llama_n_ctx = m.llama_n_ctx;  // poisoned attempt
    m.verified_llama_n_ubatch = m.llama_n_ubatch;
    if (requireVerifiedRuntimeCapacityForOfficialLive(m, &local)) {
        if (err) *err = "unverified flag must fail even if verified_* copied from declared";
        return false;
    }
    if (err) err->clear();
    return true;
}

EmbedProgressRow makeBoundProgressRow(const EmbedProgressIdentity& identity,
                                     const EmbedDedupeGroup& group,
                                     std::vector<float> vector,
                                     std::string* err) {
    EmbedProgressRow row;
    if (group.content_sha256.empty() || group.dedupe_key.empty()) {
        if (err) *err = "makeBoundProgressRow: empty content identity or dedupe_key";
        return {};
    }
    row.vector = std::move(vector);
    row.content_sha256 = group.content_sha256;
    row.truncated_sha256 = group.truncated_sha256.empty()
                                ? Thoth::sha256Hex(group.representative_text)
                                : group.truncated_sha256;
    if (row.truncated_sha256.empty()) {
        if (err) *err = "makeBoundProgressRow: empty truncated_sha256";
        return {};
    }
    row.vector_sha256 = embedVectorContentSha256(row.vector);
    const std::string id_fp = embedProgressIdentityFingerprint(identity);
    row.row_integrity_sha256 = embedProgressRowIntegritySha256(
        id_fp, group.dedupe_key, row.content_sha256, row.truncated_sha256, row.vector_sha256);
    return row;
}

nlohmann::json embedGenerationPlanToJson(const EmbedGenerationPlan& plan) {
    nlohmann::json j;
    j["schema"] = "grag_core_validation_embed_plan_v1";
    j["model"] = embedModelIdentityToJson(plan.model);
    j["progress_identity"] = embedProgressIdentityToJson(embedProgressIdentityFromPlan(plan));
    j["corpus_chunks_sha256"] = plan.corpus_chunks_sha256;
    j["adjudication_packet_sha256"] = plan.adjudication_packet_sha256;
    j["label_seal_note"] = plan.label_seal_note;
    j["n_chunk_inputs"] = plan.n_chunk_inputs;
    j["n_query_inputs"] = plan.n_query_inputs;
    j["n_goal_inputs"] = plan.n_goal_inputs;
    j["n_unique_generation_calls"] = plan.n_unique_generation_calls;
    j["unresolved_decisions"] = plan.unresolved_decisions;
    j["dedupe_groups"] = nlohmann::json::array();
    for (const auto& g : plan.dedupe_groups) {
        j["dedupe_groups"].push_back({
            {"dedupe_key", g.dedupe_key},
            {"role", embedRoleName(g.role)},
            {"content_sha256", g.content_sha256},
            {"truncated_sha256",
             g.truncated_sha256.empty() ? Thoth::sha256Hex(g.representative_text)
                                       : g.truncated_sha256},
            {"representative_text_sha256", Thoth::sha256Hex(g.representative_text)},
            {"n_ids", g.embedding_ids.size()},
            {"embedding_ids", g.embedding_ids},
        });
    }
    return j;
}

bool writeEmbedGenerationPlan(const EmbedGenerationPlan& plan,
                              const std::string& path,
                              std::string* err) {
    return writeAll(path, embedGenerationPlanToJson(plan).dump(2) + "\n", err);
}

bool loadEmbedGenerationPlan(const std::string& path,
                             EmbedGenerationPlan* out,
                             std::string* err) {
    const std::string body = readAll(path, err);
    if (body.empty() && err && !err->empty()) return false;
    nlohmann::json j = nlohmann::json::parse(body, nullptr, false);
    if (j.is_discarded()) {
        if (err) *err = "bad plan JSON";
        return false;
    }
    *out = EmbedGenerationPlan{};
    if (j.contains("model") && j["model"].is_object()) {
        out->model = embedModelIdentityFromJson(j["model"]);
    }
    out->corpus_chunks_sha256 = j.value("corpus_chunks_sha256", "");
    out->adjudication_packet_sha256 = j.value("adjudication_packet_sha256", "");
    out->label_seal_note = j.value("label_seal_note", "");
    out->n_unique_generation_calls = j.value("n_unique_generation_calls", 0);
    out->n_chunk_inputs = j.value("n_chunk_inputs", 0);
    out->n_query_inputs = j.value("n_query_inputs", 0);
    out->n_goal_inputs = j.value("n_goal_inputs", 0);
    if (j.contains("dedupe_groups") && j["dedupe_groups"].is_array()) {
        for (const auto& gjson : j["dedupe_groups"]) {
            EmbedDedupeGroup g;
            g.dedupe_key = gjson.value("dedupe_key", "");
            const std::string role = gjson.value("role", "document");
            if (role == "query") g.role = EmbedRole::Query;
            else if (role == "goal") g.role = EmbedRole::Goal;
            else g.role = EmbedRole::Document;
            g.content_sha256 = gjson.value("content_sha256", "");
            g.truncated_sha256 = gjson.value("truncated_sha256", "");
            if (g.truncated_sha256.empty()) {
                g.truncated_sha256 = gjson.value("representative_text_sha256", "");
            }
            if (gjson.contains("embedding_ids") && gjson["embedding_ids"].is_array()) {
                for (const auto& id : gjson["embedding_ids"]) {
                    g.embedding_ids.push_back(id.get<std::string>());
                }
            }
            // representative_text intentionally omitted from plan JSON — rehydrate
            // from corpus/packet via rehydrateEmbedGenerationPlanFromSources.
            out->dedupe_groups.push_back(std::move(g));
        }
    }
    return true;
}

bool rehydrateEmbedGenerationPlanFromSources(const EmbedGenerationPlan& frozen_plan,
                                             const std::string& corpus_chunks_path,
                                             const std::string& adjudication_packet_path,
                                             EmbedGenerationPlan* out,
                                             std::string* err) {
    if (!out) {
        if (err) *err = "out null";
        return false;
    }
    EmbedModelIdentity model = frozen_plan.model;
    // Rehydration must not inherit a stale verified flag from a plan file.
    model.runtime_capacity_verified = false;
    model.verified_llama_n_ctx = 0;
    model.verified_llama_n_ubatch = 0;
    model.runtime_capacity_verify_status = kRuntimeCapacityUnverified;

    EmbedGenerationPlan rebuilt;
    if (!buildPanelFEmbedGenerationPlan(corpus_chunks_path, adjudication_packet_path, model,
                                        &rebuilt, err)) {
        return false;
    }

    auto fail = [&](const std::string& msg) {
        if (err) *err = "rehydrate mismatch: " + msg;
        return false;
    };
    if (rebuilt.corpus_chunks_sha256 != frozen_plan.corpus_chunks_sha256) {
        return fail("corpus_chunks_sha256");
    }
    if (rebuilt.adjudication_packet_sha256 != frozen_plan.adjudication_packet_sha256) {
        return fail("adjudication_packet_sha256");
    }
    if (rebuilt.n_chunk_inputs != frozen_plan.n_chunk_inputs) return fail("n_chunk_inputs");
    if (rebuilt.n_query_inputs != frozen_plan.n_query_inputs) return fail("n_query_inputs");
    if (rebuilt.n_goal_inputs != frozen_plan.n_goal_inputs) return fail("n_goal_inputs");
    if (rebuilt.n_unique_generation_calls != frozen_plan.n_unique_generation_calls) {
        return fail("n_unique_generation_calls");
    }
    if (static_cast<int>(rebuilt.inputs.size()) !=
        rebuilt.n_chunk_inputs + rebuilt.n_query_inputs + rebuilt.n_goal_inputs) {
        return fail("materialized input count internal");
    }
    // When frozen plan carries inputs, require exact materialized count agreement.
    if (!frozen_plan.inputs.empty() &&
        frozen_plan.inputs.size() != rebuilt.inputs.size()) {
        return fail("materialized inputs size vs frozen");
    }
    if (rebuilt.dedupe_groups.size() != frozen_plan.dedupe_groups.size()) {
        return fail("dedupe_groups size");
    }

    const auto frozen_id = embedProgressIdentityFromPlan(frozen_plan);
    const auto rebuilt_id = embedProgressIdentityFromPlan(rebuilt);
    std::string field;
    // Compare identity ignoring runtime verification fields by aligning model verified_*.
    EmbedProgressIdentity frozen_cmp = frozen_id;
    EmbedProgressIdentity rebuilt_cmp = rebuilt_id;
    frozen_cmp.model.runtime_capacity_verified = false;
    rebuilt_cmp.model.runtime_capacity_verified = false;
    frozen_cmp.model.verified_llama_n_ctx = 0;
    rebuilt_cmp.model.verified_llama_n_ctx = 0;
    frozen_cmp.model.verified_llama_n_ubatch = 0;
    rebuilt_cmp.model.verified_llama_n_ubatch = 0;
    frozen_cmp.model.runtime_capacity_verify_status = kRuntimeCapacityUnverified;
    rebuilt_cmp.model.runtime_capacity_verify_status = kRuntimeCapacityUnverified;
    if (!embedProgressIdentitiesEqual(frozen_cmp, rebuilt_cmp, &field)) {
        return fail(std::string("progress identity at ") + field);
    }

    // Exact per-group agreement (order-independent by dedupe_key).
    std::map<std::string, const EmbedDedupeGroup*> frozen_by_key;
    for (const auto& g : frozen_plan.dedupe_groups) frozen_by_key[g.dedupe_key] = &g;
    for (const auto& g : rebuilt.dedupe_groups) {
        auto it = frozen_by_key.find(g.dedupe_key);
        if (it == frozen_by_key.end()) return fail("unexpected dedupe_key " + g.dedupe_key);
        const EmbedDedupeGroup& f = *it->second;
        if (f.role != g.role) return fail("role for " + g.dedupe_key);
        if (f.content_sha256 != g.content_sha256) return fail("content_sha256 for " + g.dedupe_key);
        const std::string want_trunc =
            f.truncated_sha256.empty() ? "" : f.truncated_sha256;
        if (!want_trunc.empty() && want_trunc != g.truncated_sha256) {
            return fail("truncated_sha256 for " + g.dedupe_key);
        }
        if (f.embedding_ids != g.embedding_ids) {
            return fail("embedding_ids for " + g.dedupe_key);
        }
        if (g.representative_text.empty()) return fail("empty representative_text");
        frozen_by_key.erase(it);
    }
    if (!frozen_by_key.empty()) {
        return fail("missing frozen dedupe_key " + frozen_by_key.begin()->first);
    }

    *out = std::move(rebuilt);
    // Preserve declared model identity from frozen plan (including declared capacities).
    out->model = frozen_plan.model;
    out->model.runtime_capacity_verified = false;
    out->model.verified_llama_n_ctx = 0;
    out->model.verified_llama_n_ubatch = 0;
    out->model.runtime_capacity_verify_status = kRuntimeCapacityUnverified;
    return true;
}

bool loadAndRehydrateEmbedGenerationPlan(const std::string& plan_path,
                                         const std::string& corpus_chunks_path,
                                         const std::string& adjudication_packet_path,
                                         EmbedGenerationPlan* out,
                                         std::string* err) {
    EmbedGenerationPlan frozen;
    if (!loadEmbedGenerationPlan(plan_path, &frozen, err)) return false;
    return rehydrateEmbedGenerationPlanFromSources(frozen, corpus_chunks_path,
                                                   adjudication_packet_path, out, err);
}

bool loadEmbedProgress(const std::string& path,
                       const EmbedGenerationPlan& plan,
                       EmbedProgressStore* out,
                       std::string* err) {
    if (!out) {
        if (err) *err = "out null";
        return false;
    }
    const EmbedProgressIdentity expected = embedProgressIdentityFromPlan(plan);
    *out = EmbedProgressStore{};
    out->path = path;
    out->identity = expected;
    out->has_header = false;

    std::unordered_map<std::string, const EmbedDedupeGroup*> allowed;
    for (const auto& g : plan.dedupe_groups) allowed[g.dedupe_key] = &g;

    std::ifstream in(path);
    if (!in) {
        // Missing progress file is OK (fresh run).
        return true;
    }

    const std::string want_id_fp = embedProgressIdentityFingerprint(expected);
    std::string line;
    bool saw_header = false;
    bool saw_vector = false;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        nlohmann::json j = nlohmann::json::parse(line, nullptr, false);
        if (j.is_discarded()) {
            if (err) *err = "corrupted progress JSONL (parse failure)";
            return false;
        }
        const std::string rtype = j.value("record_type", "");
        if (rtype == "progress_header") {
            if (saw_header || saw_vector) {
                if (err) *err = "progress header must be first and unique";
                return false;
            }
            if (!j.contains("identity") || !j["identity"].is_object()) {
                if (err) *err = "progress header missing identity";
                return false;
            }
            EmbedProgressIdentity got = embedProgressIdentityFromJson(j["identity"]);
            std::string field;
            if (!embedProgressIdentitiesEqual(got, expected, &field)) {
                if (err) {
                    *err = "progress identity mismatch at " + field +
                           " (fail-closed; refusing to mix provenance)";
                }
                return false;
            }
            const std::string got_fp = j.value("identity_sha256", "");
            if (got_fp.empty() || got_fp != want_id_fp) {
                if (err) {
                    *err = "progress identity_sha256 mismatch or missing (fail-closed)";
                }
                return false;
            }
            out->identity = got;
            out->has_header = true;
            saw_header = true;
            continue;
        }
        if (rtype.empty() || rtype == "vector") {
            if (!saw_header) {
                if (err) {
                    *err = "legacy or headerless progress artifact rejected "
                           "(no silent reuse; delete or regenerate under progress_v1)";
                }
                return false;
            }
            if (!j.contains("dedupe_key") || !j.contains("vector") ||
                !j.contains("content_sha256") || !j.contains("truncated_sha256") ||
                !j.contains("vector_sha256") || !j.contains("row_integrity_sha256") ||
                !j.contains("identity_sha256")) {
                if (err) {
                    *err = "malformed progress vector row (missing integrity fields)";
                }
                return false;
            }
            const std::string key = j.at("dedupe_key").get<std::string>();
            if (out->by_dedupe_key.count(key)) {
                if (err) *err = "duplicate progress dedupe_key rejected: " + key;
                return false;
            }
            auto ait = allowed.find(key);
            if (ait == allowed.end()) {
                if (err) {
                    *err = "unexpected progress dedupe_key rejected (foreign row): " + key;
                }
                return false;
            }
            const EmbedDedupeGroup& g = *ait->second;
            const std::string want_trunc = g.truncated_sha256.empty()
                                              ? Thoth::sha256Hex(g.representative_text)
                                              : g.truncated_sha256;
            EmbedProgressRow row;
            row.vector = j.at("vector").get<std::vector<float>>();
            row.content_sha256 = j.at("content_sha256").get<std::string>();
            row.truncated_sha256 = j.at("truncated_sha256").get<std::string>();
            row.vector_sha256 = j.at("vector_sha256").get<std::string>();
            row.row_integrity_sha256 = j.at("row_integrity_sha256").get<std::string>();
            const std::string row_id_fp = j.at("identity_sha256").get<std::string>();
            if (row_id_fp != want_id_fp) {
                if (err) {
                    *err = "progress row identity_sha256 mismatch for key " + key +
                           " (foreign/incompatible row)";
                }
                return false;
            }
            if (row.content_sha256 != g.content_sha256 ||
                row.truncated_sha256 != want_trunc) {
                if (err) {
                    *err = "progress row content identity mismatch for key " + key;
                }
                return false;
            }
            std::string verr;
            if (!validateEmbedVector(row.vector, plan.model.dim, &verr)) {
                if (err) *err = "progress vector invalid for " + key + ": " + verr;
                return false;
            }
            const std::string recomputed_vec = embedVectorContentSha256(row.vector);
            if (recomputed_vec != row.vector_sha256) {
                if (err) {
                    *err = "progress vector_sha256 mismatch (altered or corrupted): " + key;
                }
                return false;
            }
            const std::string recomputed_row = embedProgressRowIntegritySha256(
                want_id_fp, key, row.content_sha256, row.truncated_sha256, row.vector_sha256);
            if (recomputed_row != row.row_integrity_sha256) {
                if (err) {
                    *err = "progress row_integrity_sha256 mismatch (altered/incompatible): " +
                           key;
                }
                return false;
            }
            out->by_dedupe_key.emplace(key, std::move(row));
            saw_vector = true;
            continue;
        }
        if (err) *err = "unknown progress record_type: " + rtype;
        return false;
    }
    if (!saw_header) {
        if (!saw_vector) return true;
        if (err) *err = "progress file has vectors without header";
        return false;
    }
    return true;
}

bool saveEmbedProgress(const EmbedProgressStore& store, std::string* err) {
    if (store.path.empty()) {
        if (err) *err = "empty progress path";
        return false;
    }
    if (store.identity.schema != kEmbedProgressSchema) {
        if (err) *err = "refusing to save progress without progress_v1 identity";
        return false;
    }
    if (store.identity.model.model_file_sha256.empty()) {
        if (err) *err = "refusing to save progress without model_file_sha256";
        return false;
    }
    const std::string id_fp = embedProgressIdentityFingerprint(store.identity);
    std::ostringstream oss;
    nlohmann::json header = {
        {"record_type", "progress_header"},
        {"schema", store.identity.schema},
        {"identity", embedProgressIdentityToJson(store.identity)},
        {"identity_sha256", id_fp},
    };
    oss << header.dump() << '\n';
    for (const auto& [key, row] : store.by_dedupe_key) {
        if (row.content_sha256.empty() || row.truncated_sha256.empty() ||
            row.vector_sha256.empty() || row.row_integrity_sha256.empty()) {
            if (err) *err = "refusing to save unbound progress row: " + key;
            return false;
        }
        const std::string want_vec = embedVectorContentSha256(row.vector);
        if (want_vec != row.vector_sha256) {
            if (err) *err = "refusing to save progress with stale vector_sha256: " + key;
            return false;
        }
        const std::string want_row = embedProgressRowIntegritySha256(
            id_fp, key, row.content_sha256, row.truncated_sha256, row.vector_sha256);
        if (want_row != row.row_integrity_sha256) {
            if (err) *err = "refusing to save progress with stale row_integrity: " + key;
            return false;
        }
        nlohmann::json j = {{"record_type", "vector"},
                            {"dedupe_key", key},
                            {"content_sha256", row.content_sha256},
                            {"truncated_sha256", row.truncated_sha256},
                            {"vector", row.vector},
                            {"dim", row.vector.size()},
                            {"vector_sha256", row.vector_sha256},
                            {"identity_sha256", id_fp},
                            {"row_integrity_sha256", row.row_integrity_sha256}};
        oss << j.dump() << '\n';
    }
    return writeAll(store.path, oss.str(), err);
}

EmbedWorkloadEstimate estimateEmbedWorkload(const EmbedGenerationPlan& plan) {
    EmbedWorkloadEstimate e;
    e.unique_calls = plan.n_unique_generation_calls;
    e.materialized_ids = static_cast<int>(plan.inputs.size());
    e.batches_at_10 = (e.unique_calls + 9) / 10;
    e.vector_payload_mb =
        (static_cast<double>(e.materialized_ids) * plan.model.dim * sizeof(float)) / (1024.0 * 1024.0);
    // JSON decimal floats ~12 bytes/float rough.
    e.approx_json_cache_mb =
        (static_cast<double>(e.materialized_ids) * plan.model.dim * 12.0) / (1024.0 * 1024.0);
    return e;
}

bool runEmbedGeneration(const EmbedGenerationPlan& plan,
                        const EmbedRunConfig& cfg,
                        EmbeddingCacheDocument* cache_out,
                        std::string* err,
                        EmbedBatchFn live_fn) {
    if (!cache_out) {
        if (err) *err = "cache_out null";
        return false;
    }
    if (cfg.allow_live_embed && !cfg.use_mock_provider) {
        if (!requireVerifiedRuntimeCapacityForOfficialLive(plan.model, err)) return false;
        if (!live_fn) {
            if (err) {
                *err = "live embed refused: no live provider injected (real generation not "
                       "authorized in this phase)";
            }
            return false;
        }
    }
    if (cfg.allow_live_embed && cfg.use_mock_provider) {
        if (err) *err = "invalid config: allow_live_embed with use_mock_provider";
        return false;
    }

    const EmbedProgressIdentity expected_id = embedProgressIdentityFromPlan(plan);
    if (expected_id.model.model_file_sha256.empty()) {
        if (err) *err = "plan missing model_file_sha256 (required for progress/cache identity)";
        return false;
    }
    EmbedProgressStore progress;
    progress.identity = expected_id;
    progress.path = cfg.progress_path;
    if (!cfg.progress_path.empty()) {
        if (!loadEmbedProgress(cfg.progress_path, plan, &progress, err)) return false;
        progress.path = cfg.progress_path;
        progress.identity = expected_id;
    }

    std::map<std::string, std::vector<float>> keyed;
    std::vector<const EmbedDedupeGroup*> pending;
    for (const auto& g : plan.dedupe_groups) {
        auto it = progress.by_dedupe_key.find(g.dedupe_key);
        if (it != progress.by_dedupe_key.end()) {
            const EmbedProgressRow& row = it->second;
            // Mock path: reject altered-but-self-consistent rows by recomputing.
            // Epsilon absorbs JSON float round-trip; sign-flip / large drift still fails.
            // After acceptance, use the canonical mock vector (not JSON-rounded bits) so
            // interrupt/resume fingerprints match uninterrupted generation.
            if (cfg.use_mock_provider) {
                const auto expect_vec =
                    canonicalMockEmbedVector(g.representative_text, plan.model.dim);
                if (row.vector.size() != expect_vec.size()) {
                    if (err) *err = "progress mock vector size mismatch: " + g.dedupe_key;
                    return false;
                }
                constexpr float kMockResumeEps = 1e-5f;
                for (size_t i = 0; i < expect_vec.size(); ++i) {
                    if (std::fabs(row.vector[i] - expect_vec[i]) > kMockResumeEps) {
                        if (err) {
                            *err = "progress vector altered vs mock recompute: " + g.dedupe_key;
                        }
                        return false;
                    }
                }
                keyed[g.dedupe_key] = expect_vec;
            } else {
                keyed[g.dedupe_key] = row.vector;
            }
        } else {
            pending.push_back(&g);
        }
    }

    auto embed_one_batch = [&](const std::vector<const EmbedDedupeGroup*>& batch) -> bool {
        std::vector<std::string> texts;
        texts.reserve(batch.size());
        for (const auto* g : batch) texts.push_back(g->representative_text);
        std::vector<std::vector<float>> vecs;
        if (cfg.use_mock_provider) {
            vecs.reserve(texts.size());
            for (const auto& t : texts) {
                vecs.push_back(canonicalMockEmbedVector(t, plan.model.dim));
            }
        } else {
            if (!live_fn(texts, &vecs, err)) return false;
        }
        if (vecs.size() != batch.size()) {
            if (err) *err = "embed batch size mismatch";
            return false;
        }
        for (size_t i = 0; i < batch.size(); ++i) {
            if (!cfg.use_mock_provider) {
                // Mirror EmbeddingEngine: L2 normalize after live provider return.
                float norm = 0.f;
                for (float x : vecs[i]) {
                    if (!std::isfinite(x)) {
                        if (err) *err = "non-finite embed component";
                        return false;
                    }
                    norm += x * x;
                }
                norm = std::sqrt(norm);
                if (!(norm > 1e-9f)) {
                    if (err) *err = "zero-norm embed for " + batch[i]->dedupe_key;
                    return false;
                }
                for (float& x : vecs[i]) x /= norm;
            }
            std::string verr;
            if (!validateEmbedVector(vecs[i], plan.model.dim, &verr)) {
                if (err) *err = verr;
                return false;
            }
            EmbedDedupeGroup g = *batch[i];
            if (g.truncated_sha256.empty()) {
                g.truncated_sha256 = Thoth::sha256Hex(g.representative_text);
            }
            std::string bind_err;
            EmbedProgressRow row =
                makeBoundProgressRow(expected_id, g, vecs[i], &bind_err);
            if (row.row_integrity_sha256.empty()) {
                if (err) *err = bind_err.empty() ? "failed to bind progress row" : bind_err;
                return false;
            }
            keyed[batch[i]->dedupe_key] = row.vector;
            progress.by_dedupe_key[batch[i]->dedupe_key] = std::move(row);
        }
        if (!cfg.progress_path.empty() && !saveEmbedProgress(progress, err)) return false;
        return true;
    };

    for (size_t i = 0; i < pending.size(); i += static_cast<size_t>(plan.model.batch_size)) {
        std::vector<const EmbedDedupeGroup*> batch;
        for (size_t j = i;
             j < pending.size() && batch.size() < static_cast<size_t>(plan.model.batch_size); ++j) {
            batch.push_back(pending[j]);
        }
        if (!embed_one_batch(batch)) return false;
    }

    // Materialize EmbeddingCacheDocument for score-from-cache.
    *cache_out = EmbeddingCacheDocument{};
    cache_out->embedding_version = plan.model.embedding_version;
    cache_out->backend_id = plan.model.backend_id;
    cache_out->cache.embedding_version = plan.model.embedding_version;

    for (const auto& g : plan.dedupe_groups) {
        const auto& vec = keyed.at(g.dedupe_key);
        for (const auto& eid : g.embedding_ids) {
            EmbeddingManifestEntry e;
            e.embedding_id = eid;
            e.content_sha256 = g.content_sha256;  // raw content sha (pre-prefix)
            e.dim = vec.size();
            cache_out->manifest.push_back(e);
            cache_out->cache.put(eid, vec);
        }
    }
    cache_out->content_fingerprint = recomputeEmbeddingCacheFingerprint(*cache_out);
    if (!validateEmbeddingCacheIntegrity(*cache_out, err)) return false;

    if (!cfg.output_cache_path.empty()) {
        if (!writeAll(cfg.output_cache_path, embeddingCacheToJson(*cache_out).dump() + "\n", err)) {
            return false;
        }
    }
    return true;
}

bool runMockEmbedFreezeCompatibilityFixture(std::string* err) {
    // Mini sealed-shaped inputs (not the real 882) proving plan→mock embed→cache→score APIs.
    const std::string chunk_path = "/tmp/gcv_embed_compat_chunks.jsonl";
    const std::string pkt_path = "/tmp/gcv_embed_compat_pkt.jsonl";
    {
        std::ofstream c(chunk_path);
        c << "{\"chunk_id\":\"c0\",\"doc_id\":\"d0\",\"text\":\"alpha document text\"}\n";
        c << "{\"chunk_id\":\"c1\",\"doc_id\":\"d0\",\"text\":\"beta document text\"}\n";
    }
    {
        std::ofstream p(pkt_path);
        p << "{\"blind_id\":\"BLIND-001\",\"query\":\"shared query\",\"goal\":\"goal A\"}\n";
        p << "{\"blind_id\":\"BLIND-002\",\"query\":\"shared query\",\"goal\":\"goal B\"}\n";
    }

    EmbedModelIdentity model;
    model.dim = 32;  // mock small dim for fixture speed
    model.model_file_sha256 = kObservedNomicGgufSha256;
    model.embedding_version = "mock_embed_compat_v1";
    model.backend_id = "mock:synthetic_hash";

    EmbedGenerationPlan plan;
    // Relax count check by using a local builder path: call build then patch counts...
    // buildPanelFEmbedGenerationPlan enforces 882/100/100 — so for fixture use a manual plan.
    plan.model = model;
    plan.corpus_chunks_sha256 = sha256FileHex(chunk_path);
    plan.adjudication_packet_sha256 = sha256FileHex(pkt_path);
    plan.label_seal_note = "fixture";
    auto add = [&](EmbedRole role, const std::string& eid, const std::string& src,
                   const std::string& text) {
        EmbedInputRecord r;
        r.role = role;
        r.embedding_id = eid;
        r.source_id = src;
        r.raw_text = text;
        r.content_sha256 = Thoth::sha256Hex(text);
        r.truncated_sha256 = r.content_sha256;
        r.dedupe_key = makeDedupeKey(role, r.content_sha256);
        plan.inputs.push_back(r);
    };
    add(EmbedRole::Document, "E:c0", "c0", "alpha document text");
    add(EmbedRole::Document, "E:c1", "c1", "beta document text");
    add(EmbedRole::Query, "Q:BLIND-001", "BLIND-001", "shared query");
    add(EmbedRole::Query, "Q:BLIND-002", "BLIND-002", "shared query");
    add(EmbedRole::Goal, "G:BLIND-001", "BLIND-001", "goal A");
    add(EmbedRole::Goal, "G:BLIND-002", "BLIND-002", "goal B");
    plan.n_chunk_inputs = 2;
    plan.n_query_inputs = 2;
    plan.n_goal_inputs = 2;

    std::unordered_map<std::string, size_t> idx;
    for (const auto& rec : plan.inputs) {
        auto it = idx.find(rec.dedupe_key);
        if (it == idx.end()) {
            EmbedDedupeGroup g;
            g.dedupe_key = rec.dedupe_key;
            g.role = rec.role;
            g.content_sha256 = rec.content_sha256;
            g.representative_text = rec.raw_text;
            g.truncated_sha256 = Thoth::sha256Hex(g.representative_text);
            g.embedding_ids = {rec.embedding_id};
            idx[rec.dedupe_key] = plan.dedupe_groups.size();
            plan.dedupe_groups.push_back(std::move(g));
        } else {
            plan.dedupe_groups[it->second].embedding_ids.push_back(rec.embedding_id);
        }
    }
    plan.n_unique_generation_calls = static_cast<int>(plan.dedupe_groups.size());
    if (plan.n_unique_generation_calls != 5) {
        if (err) *err = "expected 5 unique calls (shared query deduped)";
        return false;
    }

    EmbedRunConfig cfg;
    cfg.use_mock_provider = true;
    cfg.allow_live_embed = false;
    cfg.progress_path = "/tmp/gcv_embed_compat_progress.jsonl";
    cfg.output_cache_path = "/tmp/gcv_embed_compat_cache.json";
    ::remove(cfg.progress_path.c_str());

    EmbeddingCacheDocument cache;
    if (!runEmbedGeneration(plan, cfg, &cache, err)) return false;
    if (!validateEmbeddingCacheIntegrity(cache, err)) return false;

    // Shared query must yield identical vectors for both Q ids.
    const auto* q1 = cache.cache.get("Q:BLIND-001");
    const auto* q2 = cache.cache.get("Q:BLIND-002");
    if (!q1 || !q2 || *q1 != *q2) {
        if (err) *err = "deduped query vectors diverge";
        return false;
    }

    std::vector<RunnableCase> cases(2);
    for (int i = 0; i < 2; ++i) {
        auto& rc = cases[static_cast<size_t>(i)];
        rc.eligibility.blind_id = (i == 0) ? "BLIND-001" : "BLIND-002";
        rc.eligibility.primary_eligible = true;
        rc.metrics_defined = true;
        rc.prompt.query = "shared query";
        rc.prompt.goal = (i == 0) ? "goal A" : "goal B";
        rc.spec.case_id = rc.eligibility.blind_id;
        rc.spec.query_embedding_id = "Q:" + rc.eligibility.blind_id;
        rc.spec.goal_embedding_id = "G:" + rc.eligibility.blind_id;
        rc.spec.corpus = {{"c0", "E:c0"}, {"c1", "E:c1"}};
        rc.spec.essential_chunk_ids = {"c0"};
        rc.spec.evidence_groups = {{"E1", {"c0"}}};
    }
    if (!requireCacheCoversCases(cache, cases, err)) return false;

    CorpusLoadResult corpus;
    corpus.chunk_texts["c0"] = "alpha document text";
    corpus.chunk_texts["c1"] = "beta document text";
    if (!requireCacheContentBinding(cache, corpus, cases, err)) return false;

    // Resume: second run should load progress and succeed.
    EmbeddingCacheDocument cache2;
    if (!runEmbedGeneration(plan, cfg, &cache2, err)) return false;
    if (cache.content_fingerprint != cache2.content_fingerprint) {
        if (err) *err = "resume fingerprint mismatch";
        return false;
    }

    // Live path without provider must refuse.
    EmbedRunConfig live = cfg;
    live.use_mock_provider = false;
    live.allow_live_embed = true;
    EmbeddingCacheDocument denied;
    if (runEmbedGeneration(plan, live, &denied, err)) {
        if (err) *err = "live embed should have refused";
        return false;
    }
    if (err) err->clear();
    return true;
}

namespace {

EmbedGenerationPlan makeMiniMockPlan(const std::string& chunk_path,
                                     const std::string& pkt_path,
                                     EmbedModelIdentity model) {
    EmbedGenerationPlan plan;
    plan.model = std::move(model);
    plan.corpus_chunks_sha256 = sha256FileHex(chunk_path);
    plan.adjudication_packet_sha256 = sha256FileHex(pkt_path);
    plan.label_seal_note = "fixture";
    auto add = [&](EmbedRole role, const std::string& eid, const std::string& src,
                   const std::string& text) {
        EmbedInputRecord r;
        r.role = role;
        r.embedding_id = eid;
        r.source_id = src;
        r.raw_text = text;
        r.content_sha256 = Thoth::sha256Hex(text);
        r.truncated_sha256 = r.content_sha256;
        r.dedupe_key = makeDedupeKey(role, r.content_sha256);
        plan.inputs.push_back(r);
    };
    add(EmbedRole::Document, "E:c0", "c0", "alpha document text");
    add(EmbedRole::Document, "E:c1", "c1", "beta document text");
    add(EmbedRole::Query, "Q:BLIND-001", "BLIND-001", "shared query");
    add(EmbedRole::Query, "Q:BLIND-002", "BLIND-002", "shared query");
    add(EmbedRole::Goal, "G:BLIND-001", "BLIND-001", "goal A");
    add(EmbedRole::Goal, "G:BLIND-002", "BLIND-002", "goal B");
    plan.n_chunk_inputs = 2;
    plan.n_query_inputs = 2;
    plan.n_goal_inputs = 2;
    std::unordered_map<std::string, size_t> idx;
    for (const auto& rec : plan.inputs) {
        auto it = idx.find(rec.dedupe_key);
        if (it == idx.end()) {
            EmbedDedupeGroup g;
            g.dedupe_key = rec.dedupe_key;
            g.role = rec.role;
            g.content_sha256 = rec.content_sha256;
            g.representative_text = rec.raw_text;
            g.truncated_sha256 = Thoth::sha256Hex(g.representative_text);
            g.embedding_ids = {rec.embedding_id};
            idx[rec.dedupe_key] = plan.dedupe_groups.size();
            plan.dedupe_groups.push_back(std::move(g));
        } else {
            plan.dedupe_groups[it->second].embedding_ids.push_back(rec.embedding_id);
        }
    }
    plan.n_unique_generation_calls = static_cast<int>(plan.dedupe_groups.size());
    return plan;
}

}  // namespace

bool runMockEmbedProgressIdentityFixture(std::string* err) {
    const std::string chunk_path = "/tmp/gcv_embed_id_chunks.jsonl";
    const std::string pkt_path = "/tmp/gcv_embed_id_pkt.jsonl";
    {
        std::ofstream c(chunk_path);
        c << "{\"chunk_id\":\"c0\",\"doc_id\":\"d0\",\"text\":\"alpha document text\"}\n";
        c << "{\"chunk_id\":\"c1\",\"doc_id\":\"d0\",\"text\":\"beta document text\"}\n";
    }
    {
        std::ofstream p(pkt_path);
        p << "{\"blind_id\":\"BLIND-001\",\"query\":\"shared query\",\"goal\":\"goal A\"}\n";
        p << "{\"blind_id\":\"BLIND-002\",\"query\":\"shared query\",\"goal\":\"goal B\"}\n";
    }

    EmbedModelIdentity model;
    model.dim = 32;
    model.model_file_sha256 = kObservedNomicGgufSha256;
    model.embedding_version = "mock_embed_identity_v1";
    model.backend_id = "mock:synthetic_hash";
    model.llama_n_ctx = 2048;
    model.llama_n_ubatch = 2048;
    model.pooling = kDefaultPooling;
    model.normalization = kDefaultNormalization;
    model.client_l2_normalize = true;
    model.apply_nomic_task_prefixes = false;

    EmbedGenerationPlan plan = makeMiniMockPlan(chunk_path, pkt_path, model);
    if (plan.n_unique_generation_calls != 5) {
        if (err) *err = "expected 5 unique calls";
        return false;
    }

    const std::string progress_path = "/tmp/gcv_embed_id_progress.jsonl";
    const std::string cache_full = "/tmp/gcv_embed_id_cache_full.json";
    const std::string cache_resume = "/tmp/gcv_embed_id_cache_resume.json";
    ::remove(progress_path.c_str());
    ::remove(cache_full.c_str());
    ::remove(cache_resume.c_str());

    // Uninterrupted baseline.
    EmbedRunConfig cfg_full;
    cfg_full.use_mock_provider = true;
    cfg_full.progress_path = progress_path;
    cfg_full.output_cache_path = cache_full;
    EmbeddingCacheDocument full;
    if (!runEmbedGeneration(plan, cfg_full, &full, err)) return false;

    // Interrupt: wipe progress, generate first 2 unique keys only via partial save.
    ::remove(progress_path.c_str());
    {
        EmbedProgressIdentity id = embedProgressIdentityFromPlan(plan);
        EmbedProgressStore partial;
        partial.path = progress_path;
        partial.identity = id;
        for (int i = 0; i < 2; ++i) {
            const auto& g = plan.dedupe_groups[static_cast<size_t>(i)];
            std::string bind_err;
            EmbedProgressRow row = makeBoundProgressRow(
                id, g, mockEmbedVector(g.representative_text, plan.model.dim), &bind_err);
            if (row.row_integrity_sha256.empty()) {
                if (err) *err = bind_err.empty() ? "partial bind failed" : bind_err;
                return false;
            }
            partial.by_dedupe_key[g.dedupe_key] = std::move(row);
        }
        if (!saveEmbedProgress(partial, err)) return false;
    }
    EmbedRunConfig cfg_resume = cfg_full;
    cfg_resume.output_cache_path = cache_resume;
    EmbeddingCacheDocument resumed;
    if (!runEmbedGeneration(plan, cfg_resume, &resumed, err)) return false;
    if (full.content_fingerprint != resumed.content_fingerprint) {
        if (err) *err = "interrupted resume fingerprint != uninterrupted";
        return false;
    }

    // Identity mismatch: change model SHA in a copy of progress header → fail-closed.
    {
        EmbedProgressIdentity bad = embedProgressIdentityFromPlan(plan);
        bad.model.model_file_sha256 =
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        EmbedProgressStore poisoned;
        poisoned.path = "/tmp/gcv_embed_id_bad_sha.jsonl";
        poisoned.identity = bad;
        std::string bind_err;
        poisoned.by_dedupe_key[plan.dedupe_groups[0].dedupe_key] = makeBoundProgressRow(
            bad, plan.dedupe_groups[0],
            mockEmbedVector(plan.dedupe_groups[0].representative_text, 32), &bind_err);
        if (!saveEmbedProgress(poisoned, err)) return false;
        EmbedRunConfig cfg_bad = cfg_full;
        cfg_bad.progress_path = poisoned.path;
        EmbeddingCacheDocument ignored;
        std::string local;
        if (runEmbedGeneration(plan, cfg_bad, &ignored, &local)) {
            if (err) *err = "mismatched model SHA should fail";
            return false;
        }
        if (local.find("identity mismatch") == std::string::npos &&
            local.find("model_file_sha256") == std::string::npos) {
            if (err) *err = "expected identity mismatch error, got: " + local;
            return false;
        }
    }

    // Prefix policy mismatch.
    {
        EmbedProgressIdentity bad = embedProgressIdentityFromPlan(plan);
        bad.model.apply_nomic_task_prefixes = true;
        EmbedProgressStore poisoned;
        poisoned.path = "/tmp/gcv_embed_id_bad_prefix.jsonl";
        poisoned.identity = bad;
        if (!saveEmbedProgress(poisoned, err)) return false;
        EmbedRunConfig cfg_bad = cfg_full;
        cfg_bad.progress_path = poisoned.path;
        EmbeddingCacheDocument ignored;
        std::string local;
        if (runEmbedGeneration(plan, cfg_bad, &ignored, &local)) {
            if (err) *err = "prefix mismatch should fail";
            return false;
        }
        if (local.find("apply_nomic_task_prefixes") == std::string::npos &&
            local.find("identity mismatch") == std::string::npos) {
            if (err) *err = "expected prefix mismatch, got: " + local;
            return false;
        }
    }

    // Duplicate dedupe_key rejected.
    {
        const std::string dup_path = "/tmp/gcv_embed_id_dup.jsonl";
        EmbedProgressIdentity id = embedProgressIdentityFromPlan(plan);
        EmbedProgressStore one;
        one.path = dup_path;
        one.identity = id;
        std::string bind_err;
        one.by_dedupe_key[plan.dedupe_groups[0].dedupe_key] = makeBoundProgressRow(
            id, plan.dedupe_groups[0],
            mockEmbedVector(plan.dedupe_groups[0].representative_text, 32), &bind_err);
        if (!saveEmbedProgress(one, err)) return false;
        {
            std::ifstream in(dup_path);
            std::string line;
            std::getline(in, line);  // header
            std::string row_line;
            std::getline(in, row_line);
            std::ofstream o(dup_path, std::ios::app);
            o << row_line << '\n';  // duplicate vector row
        }
        EmbedProgressStore junk;
        std::string local;
        if (loadEmbedProgress(dup_path, plan, &junk, &local)) {
            if (err) *err = "duplicate dedupe_key should fail";
            return false;
        }
        if (local.find("duplicate") == std::string::npos) {
            if (err) *err = "expected duplicate rejection, got: " + local;
            return false;
        }
    }

    // Unexpected / foreign dedupe_key rejected.
    {
        const std::string foreign_path = "/tmp/gcv_embed_id_foreign.jsonl";
        EmbedProgressIdentity id = embedProgressIdentityFromPlan(plan);
        EmbedProgressStore store;
        store.path = foreign_path;
        store.identity = id;
        EmbedDedupeGroup foreign = plan.dedupe_groups[0];
        foreign.dedupe_key = "document|ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff";
        foreign.content_sha256 =
            "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff";
        foreign.truncated_sha256 = foreign.content_sha256;
        std::string bind_err;
        store.by_dedupe_key[foreign.dedupe_key] = makeBoundProgressRow(
            id, foreign, mockEmbedVector("foreign text", 32), &bind_err);
        if (!saveEmbedProgress(store, err)) return false;
        EmbedProgressStore junk;
        std::string local;
        if (loadEmbedProgress(foreign_path, plan, &junk, &local)) {
            if (err) *err = "unexpected dedupe_key should fail";
            return false;
        }
        if (local.find("unexpected") == std::string::npos &&
            local.find("foreign") == std::string::npos) {
            if (err) *err = "expected unexpected-key rejection, got: " + local;
            return false;
        }
    }

    // Altered vector (still dim/finite) with stale integrity → reject.
    {
        const std::string alt_path = "/tmp/gcv_embed_id_altered.jsonl";
        EmbedProgressIdentity id = embedProgressIdentityFromPlan(plan);
        EmbedProgressStore store;
        store.path = alt_path;
        store.identity = id;
        std::string bind_err;
        EmbedProgressRow row = makeBoundProgressRow(
            id, plan.dedupe_groups[0],
            mockEmbedVector(plan.dedupe_groups[0].representative_text, 32), &bind_err);
        // Flip a component; leave hashes stale.
        if (!row.vector.empty()) row.vector[0] = -row.vector[0];
        // Re-L2 so validateEmbedVector still passes if hashes were ignored.
        float norm = 0.f;
        for (float x : row.vector) norm += x * x;
        norm = std::sqrt(norm);
        for (float& x : row.vector) x /= norm;
        store.by_dedupe_key[plan.dedupe_groups[0].dedupe_key] = row;
        // Bypass saveEmbedProgress stale checks: write header + raw row JSON.
        {
            const std::string id_fp = embedProgressIdentityFingerprint(id);
            nlohmann::json header = {{"record_type", "progress_header"},
                                     {"schema", id.schema},
                                     {"identity", embedProgressIdentityToJson(id)},
                                     {"identity_sha256", id_fp}};
            nlohmann::json j = {{"record_type", "vector"},
                                {"dedupe_key", plan.dedupe_groups[0].dedupe_key},
                                {"content_sha256", row.content_sha256},
                                {"truncated_sha256", row.truncated_sha256},
                                {"vector", row.vector},
                                {"dim", row.vector.size()},
                                {"vector_sha256", row.vector_sha256},
                                {"identity_sha256", id_fp},
                                {"row_integrity_sha256", row.row_integrity_sha256}};
            std::ofstream o(alt_path);
            o << header.dump() << '\n' << j.dump() << '\n';
        }
        EmbedProgressStore junk;
        std::string local;
        if (loadEmbedProgress(alt_path, plan, &junk, &local)) {
            if (err) *err = "altered vector should fail integrity";
            return false;
        }
        if (local.find("vector_sha256") == std::string::npos &&
            local.find("altered") == std::string::npos) {
            if (err) *err = "expected altered-vector rejection, got: " + local;
            return false;
        }
    }

    // Altered vector with recomputed self-hashes still fails mock recompute on resume.
    {
        const std::string alt2 = "/tmp/gcv_embed_id_altered_rehash.jsonl";
        EmbedProgressIdentity id = embedProgressIdentityFromPlan(plan);
        EmbedProgressStore store;
        store.path = alt2;
        store.identity = id;
        auto evil = mockEmbedVector(plan.dedupe_groups[0].representative_text, 32);
        if (!evil.empty()) evil[0] = -evil[0];
        float norm = 0.f;
        for (float x : evil) norm += x * x;
        norm = std::sqrt(norm);
        for (float& x : evil) x /= norm;
        std::string bind_err;
        store.by_dedupe_key[plan.dedupe_groups[0].dedupe_key] =
            makeBoundProgressRow(id, plan.dedupe_groups[0], evil, &bind_err);
        if (!saveEmbedProgress(store, err)) return false;
        EmbedRunConfig cfg_bad = cfg_full;
        cfg_bad.progress_path = alt2;
        EmbeddingCacheDocument ignored;
        std::string local;
        if (runEmbedGeneration(plan, cfg_bad, &ignored, &local)) {
            if (err) *err = "rehashed altered vector should fail mock recompute";
            return false;
        }
        if (local.find("altered") == std::string::npos &&
            local.find("mock recompute") == std::string::npos) {
            if (err) *err = "expected mock-recompute rejection, got: " + local;
            return false;
        }
    }

    // Declared vs verified: mock OK unverified; official live gate rejects.
    {
        std::string local;
        if (requireVerifiedRuntimeCapacityForOfficialLive(plan.model, &local)) {
            if (err) *err = "unverified plan should fail official-live gate";
            return false;
        }
        if (local.find("verified") == std::string::npos) {
            if (err) *err = "expected verified-runtime gate message, got: " + local;
            return false;
        }
        EmbedRunConfig live = cfg_full;
        live.use_mock_provider = false;
        live.allow_live_embed = true;
        EmbeddingCacheDocument denied;
        if (runEmbedGeneration(plan, live, &denied, &local)) {
            if (err) *err = "live without verified runtime should refuse";
            return false;
        }
        EmbedModelIdentity verified = plan.model;
        verified.runtime_capacity_verified = true;
        verified.verified_llama_n_ctx = verified.llama_n_ctx;
        verified.verified_llama_n_ubatch = verified.llama_n_ubatch;
        verified.runtime_capacity_verify_status = "fixture_synthetic_verified";
        if (!requireVerifiedRuntimeCapacityForOfficialLive(verified, &local)) {
            if (err) *err = "matching verified capacities should pass gate: " + local;
            return false;
        }
        verified.verified_llama_n_ctx = verified.llama_n_ctx - 1;
        if (requireVerifiedRuntimeCapacityForOfficialLive(verified, &local)) {
            if (err) *err = "mismatched verified vs declared should fail";
            return false;
        }
    }

    // Corrupted JSONL (valid header first so parse failure is reached).
    {
        const std::string bad_path = "/tmp/gcv_embed_id_corrupt.jsonl";
        {
            EmbedProgressIdentity id = embedProgressIdentityFromPlan(plan);
            EmbedProgressStore hdr_only;
            hdr_only.path = bad_path;
            hdr_only.identity = id;
            if (!saveEmbedProgress(hdr_only, err)) return false;
            std::ofstream o(bad_path, std::ios::app);
            o << "{not-json\n";
        }
        EmbedProgressStore junk;
        std::string local;
        if (loadEmbedProgress(bad_path, plan, &junk, &local)) {
            if (err) *err = "corrupt progress should fail";
            return false;
        }
        if (local.find("corrupt") == std::string::npos) {
            if (err) *err = "expected corrupt error, got: " + local;
            return false;
        }
    }

    // Legacy headerless progress rejected.
    {
        const std::string legacy = "/tmp/gcv_embed_id_legacy.jsonl";
        {
            std::ofstream o(legacy);
            o << "{\"dedupe_key\":\"query|abc\",\"vector\":[0.1,0.2],\"dim\":2}\n";
        }
        EmbedProgressStore junk;
        std::string local;
        if (loadEmbedProgress(legacy, plan, &junk, &local)) {
            if (err) *err = "legacy progress should fail";
            return false;
        }
        if (local.find("legacy") == std::string::npos) {
            if (err) *err = "expected legacy rejection, got: " + local;
            return false;
        }
    }

    if (err) err->clear();
    return true;
}

bool runMockEmbedFromPlanRehydrateFixture(std::string* err) {
    const char* corpus_env = std::getenv("GCV_CORPUS_CHUNKS");
    const char* packet_env = std::getenv("GCV_ADJUDICATION_PACKET");
    const std::string corpus =
        corpus_env ? corpus_env
                   : "/home/steve/egar_research_sealed/grag_core_validation_v1_20261215/"
                     "panel_f_corpus/chunks.jsonl";
    const std::string packet =
        packet_env ? packet_env
                   : "/home/steve/egar_research_sealed/grag_core_validation_v1_20261216_panel_f_labels/"
                     "cases/adjudication_packet.jsonl";
    {
        std::ifstream c(corpus);
        std::ifstream p(packet);
        if (!c || !p) {
            if (err) {
                *err = "SKIP sealed corpus/packet absent (set GCV_CORPUS_CHUNKS / "
                       "GCV_ADJUDICATION_PACKET)";
            }
            // Treat missing sealed paths as soft-skip success for hosts without seals.
            if (err) err->clear();
            return true;
        }
    }
    if (sha256FileHex(corpus) != kCorpusChunksSha256) {
        if (err) *err = "corpus SHA is not authoritative kCorpusChunksSha256";
        return false;
    }

    EmbedModelIdentity model;
    model.model_file_sha256 = kObservedNomicGgufSha256;
    model.apply_nomic_task_prefixes = false;
    model.llama_n_ctx = kResearchRequiredNCtx;
    model.llama_n_ubatch = kResearchRequiredNUbatch;
    model.dim = 32;  // mock speed; identity still binds dim
    model.embedding_version = "mock_rehydrate_v1";
    model.backend_id = "mock:rehydrate";

    EmbedGenerationPlan built;
    if (!buildPanelFEmbedGenerationPlan(corpus, packet, model, &built, err)) return false;
    if (built.n_chunk_inputs != 882 || built.inputs.size() != 1082u ||
        built.n_unique_generation_calls != 1062) {
        if (err) {
            *err = "unexpected counts chunks=" + std::to_string(built.n_chunk_inputs) +
                   " materialized=" + std::to_string(built.inputs.size()) +
                   " unique=" + std::to_string(built.n_unique_generation_calls);
        }
        return false;
    }

    // Shared query dedupe: some query group must cover >=2 embedding ids.
    bool shared_query = false;
    for (const auto& g : built.dedupe_groups) {
        if (g.role == EmbedRole::Query && g.embedding_ids.size() >= 2) {
            shared_query = true;
            break;
        }
    }
    if (!shared_query) {
        if (err) *err = "expected at least one shared query dedupe group";
        return false;
    }

    // Embedding inputs are NL-only: no structured label/evidence fields in records.
    // (Corpus/adjudication builders already fail-closed on banned JSON keys.)
    for (const auto& rec : built.inputs) {
        if (rec.embedding_id.rfind("E:", 0) != 0 && rec.embedding_id.rfind("Q:", 0) != 0 &&
            rec.embedding_id.rfind("G:", 0) != 0) {
            if (err) *err = "unexpected embedding_id scheme: " + rec.embedding_id;
            return false;
        }
    }

    const std::string plan_path = "/tmp/gcv_rehydrate_plan.json";
    if (!writeEmbedGenerationPlan(built, plan_path, err)) return false;
    // Confirm plan artifact has no representative_text field.
    {
        const std::string body = readAll(plan_path, err);
        if (body.find("representative_text\"") != std::string::npos &&
            body.find("representative_text_sha256") == std::string::npos) {
            // allow representative_text_sha256 only
        }
        if (body.find("\"representative_text\":") != std::string::npos) {
            if (err) *err = "plan artifact must not embed representative_text corpus";
            return false;
        }
    }

    EmbedGenerationPlan hydrated;
    if (!loadAndRehydrateEmbedGenerationPlan(plan_path, corpus, packet, &hydrated, err)) {
        return false;
    }
    if (hydrated.n_unique_generation_calls != 1062 || hydrated.inputs.size() != 1082u) {
        if (err) *err = "rehydrated counts wrong";
        return false;
    }
    for (size_t i = 0; i < built.dedupe_groups.size(); ++i) {
        if (built.dedupe_groups[i].representative_text !=
            hydrated.dedupe_groups[i].representative_text) {
            // Order may differ — compare by key.
            break;
        }
    }
    {
        std::map<std::string, std::string> a, b;
        for (const auto& g : built.dedupe_groups) a[g.dedupe_key] = g.representative_text;
        for (const auto& g : hydrated.dedupe_groups) b[g.dedupe_key] = g.representative_text;
        if (a != b) {
            if (err) *err = "rehydrated representative_text mismatch vs fresh build";
            return false;
        }
    }

    // Altered corpus fails closed.
    {
        const std::string bad_corpus = "/tmp/gcv_rehydrate_bad_chunks.jsonl";
        {
            std::ifstream in(corpus);
            std::ofstream out(bad_corpus);
            std::string line;
            bool patched = false;
            while (std::getline(in, line)) {
                if (!patched && !line.empty()) {
                    nlohmann::json j = nlohmann::json::parse(line, nullptr, false);
                    if (!j.is_discarded() && j.contains("text")) {
                        j["text"] = j["text"].get<std::string>() + " ALTERED_SOURCE";
                        out << j.dump() << '\n';
                        patched = true;
                        continue;
                    }
                }
                out << line << '\n';
            }
            if (!patched) {
                if (err) *err = "failed to patch corpus for altered-source test";
                return false;
            }
        }
        EmbedGenerationPlan rejected;
        std::string local;
        if (loadAndRehydrateEmbedGenerationPlan(plan_path, bad_corpus, packet, &rejected,
                                                &local)) {
            if (err) *err = "altered corpus should fail rehydrate";
            return false;
        }
        if (local.find("rehydrate mismatch") == std::string::npos &&
            local.find("corpus_chunks_sha256") == std::string::npos &&
            local.find("content_sha256") == std::string::npos &&
            local.find("progress identity") == std::string::npos) {
            if (err) *err = "expected rehydrate mismatch, got: " + local;
            return false;
        }
    }

    // Mock embed-from-plan: uninterrupted vs interrupt/resume.
    const std::string progress = "/tmp/gcv_rehydrate_progress.jsonl";
    const std::string cache_full = "/tmp/gcv_rehydrate_cache_full.json";
    const std::string cache_resume = "/tmp/gcv_rehydrate_cache_resume.json";
    ::remove(progress.c_str());
    ::remove(cache_full.c_str());
    ::remove(cache_resume.c_str());

    EmbedRunConfig cfg;
    cfg.use_mock_provider = true;
    cfg.allow_live_embed = false;
    cfg.progress_path = progress;
    cfg.output_cache_path = cache_full;
    EmbeddingCacheDocument full;
    if (!runEmbedGeneration(hydrated, cfg, &full, err)) return false;
    if (full.manifest.size() != 1082u) {
        if (err) *err = "manifest size != 1082";
        return false;
    }
    if (!validateEmbeddingCacheIntegrity(full, err)) return false;

    // Interrupt after 50 unique keys.
    ::remove(progress.c_str());
    {
        EmbedProgressIdentity id = embedProgressIdentityFromPlan(hydrated);
        EmbedProgressStore partial;
        partial.path = progress;
        partial.identity = id;
        for (int i = 0; i < 50; ++i) {
            const auto& g = hydrated.dedupe_groups[static_cast<size_t>(i)];
            std::string bind_err;
            EmbedProgressRow row = makeBoundProgressRow(
                id, g, mockEmbedVector(g.representative_text, hydrated.model.dim), &bind_err);
            if (row.row_integrity_sha256.empty()) {
                if (err) *err = bind_err.empty() ? "partial bind failed" : bind_err;
                return false;
            }
            partial.by_dedupe_key[g.dedupe_key] = std::move(row);
        }
        if (!saveEmbedProgress(partial, err)) return false;
    }
    cfg.output_cache_path = cache_resume;
    EmbeddingCacheDocument resumed;
    if (!runEmbedGeneration(hydrated, cfg, &resumed, err)) return false;
    if (full.content_fingerprint != resumed.content_fingerprint) {
        if (err) *err = "rehydrate interrupt/resume fingerprint mismatch";
        return false;
    }

    // Score-loader compatibility: reload cache JSON.
    EmbeddingCacheDocument loaded;
    {
        const std::string body = readAll(cache_full, err);
        if (body.empty() && err && !err->empty()) return false;
        if (!embeddingCacheFromJson(nlohmann::json::parse(body), &loaded, err)) return false;
    }
    if (!validateEmbeddingCacheIntegrity(loaded, err)) return false;
    if (loaded.content_fingerprint != full.content_fingerprint) {
        if (err) *err = "reloaded cache fingerprint mismatch";
        return false;
    }

    if (err) err->clear();
    return true;
}

}  // namespace GragCoreValidation
}  // namespace Thoth
