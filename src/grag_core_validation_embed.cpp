/*
 * Copyright (c) 2025 Steve Meierotto
 *
 * Thoth — GRAG-CORE-VALIDATION-v1 research-only embedding plan / freeze path
 *
 * Licensed under the MIT License (see LICENSE in project root)
 */

#include "../include/grag_core_validation_embed.h"

#include "../include/benchmark_environment.h"

#include <algorithm>
#include <cmath>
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
                   "capacity (server probe deferred until isolated research server "
                   "authorized; declared llama_n_ctx/llama_n_ubatch alone are insufficient)";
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
                   "(fail-closed)";
        }
        return false;
    }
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
    out->n_unique_generation_calls = j.value("n_unique_generation_calls", 0);
    out->n_chunk_inputs = j.value("n_chunk_inputs", 0);
    out->n_query_inputs = j.value("n_query_inputs", 0);
    out->n_goal_inputs = j.value("n_goal_inputs", 0);
    return true;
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
            if (cfg.use_mock_provider) {
                const auto expect_vec = mockEmbedVector(g.representative_text, plan.model.dim);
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
            }
            keyed[g.dedupe_key] = row.vector;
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
            for (const auto& t : texts) vecs.push_back(mockEmbedVector(t, plan.model.dim));
        } else {
            if (!live_fn(texts, &vecs, err)) return false;
        }
        if (vecs.size() != batch.size()) {
            if (err) *err = "embed batch size mismatch";
            return false;
        }
        for (size_t i = 0; i < batch.size(); ++i) {
            // Mirror EmbeddingEngine: L2 normalize after provider return.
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

}  // namespace GragCoreValidation
}  // namespace Thoth
