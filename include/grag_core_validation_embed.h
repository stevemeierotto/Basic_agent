/*
 * Copyright (c) 2025 Steve Meierotto
 *
 * Thoth — GRAG-CORE-VALIDATION-v1 research-only embedding plan / freeze path
 * (docs/GRAG_CORE_VALIDATION_PROTOCOL.md §2.4)
 *
 * Licensed under the MIT License (see LICENSE in project root)
 */

#pragma once

#include "grag_core_validation_runner.h"

#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace Thoth {
namespace GragCoreValidation {

/**
 * Production EmbeddingEngine semantics mirrored for Panel F freeze planning
 * (external/basic_agent/src/embedding_engine.cpp):
 * - Model name default: nomic-embed-text:v1.5
 * - Dimension: 768 (External)
 * - Truncation: first 8000 UTF-8 bytes/chars (std::string::substr)
 * - Post-process: L2 normalize (norm > 1e-9); zero-norm rejected by freeze validator
 * - No search_query: / search_document: prefixes in production code paths
 *
 * Nomic asymmetric prefixes are intentionally NOT applied here. Introducing them
 * would be a methodology/policy change requiring owner approval.
 */

inline constexpr const char* kDefaultEmbedModelName = "nomic-embed-text:v1.5";
inline constexpr const char* kDefaultEmbedBackendId = "llama_cpp:nomic-embed-text:v1.5";
inline constexpr int kExternalEmbedDim = 768;
inline constexpr std::size_t kEmbedMaxCharLimit = 8000;  // EmbeddingEngine MAX_CHAR_LIMIT
inline constexpr int kEmbedBatchSize = 10;               // EmbeddingEngine MAX_BATCH_SIZE
inline constexpr const char* kEmbedProgressSchema = "grag_core_validation_embed_progress_v1";
inline constexpr const char* kDefaultPooling = "mean";           // GGUF nomic-bert.pooling_type=1
inline constexpr const char* kDefaultNormalization = "l2";     // server embd_normalize=2 + client L2
inline constexpr const char* kRuntimeCapacityUnverified =
    "unverified; server probe deferred until isolated research server authorized";

/** Observed Anubis host model file (thoth-model-transfer); confirm volume mount at run time. */
inline constexpr const char* kObservedNomicGgufSha256 =
    "d4e388894e09cf3816e8b0896d81d265b55e7a9fff9ab03fe8bf4ef5e11295ac";

enum class EmbedRole { Query, Goal, Document };

inline const char* embedRoleName(EmbedRole r) {
    switch (r) {
        case EmbedRole::Query: return "query";
        case EmbedRole::Goal: return "goal";
        case EmbedRole::Document: return "document";
    }
    return "unknown";
}

struct EmbedModelIdentity {
    std::string model_name = kDefaultEmbedModelName;
    std::string backend_id = kDefaultEmbedBackendId;
    std::string model_file_sha256;  // gguf pin when known
    int dim = kExternalEmbedDim;
    std::size_t max_char_limit = kEmbedMaxCharLimit;
    int batch_size = kEmbedBatchSize;
    /**
     * Declared (operator-pinned) llama embed capacities. Bound into progress identity.
     * These are NOT observed runtime values until runtime_capacity_verified is true.
     */
    int llama_n_ctx = 512;
    int llama_n_ubatch = 512;
    /**
     * Verified effective runtime capacities from an authorized server probe.
     * Required before official live embedding generation or freeze.
     * Probe itself is deferred until the isolated research server is authorized.
     */
    bool runtime_capacity_verified = false;
    int verified_llama_n_ctx = 0;
    int verified_llama_n_ubatch = 0;
    std::string runtime_capacity_verify_status = kRuntimeCapacityUnverified;
    bool apply_nomic_task_prefixes = false;  // locked default: match production (off)
    bool client_l2_normalize = true;         // EmbeddingEngine / freeze path post-process
    std::string pooling = kDefaultPooling;
    std::string normalization = kDefaultNormalization;
    std::string embedding_version;  // freeze identity string
};

/**
 * Complete provenance bound into progress artifacts. Resume fails closed unless
 * every field matches the active generation plan.
 */
struct EmbedProgressIdentity {
    std::string schema = kEmbedProgressSchema;
    EmbedModelIdentity model;
    std::string corpus_chunks_sha256;
    std::string adjudication_packet_sha256;
    int n_unique_generation_calls = 0;
    int n_chunk_inputs = 0;
    int n_query_inputs = 0;
    int n_goal_inputs = 0;
    /** SHA256 over sorted dedupe_key list — input-plan identity. */
    std::string plan_dedupe_fingerprint;
};

struct EmbedInputRecord {
    EmbedRole role = EmbedRole::Document;
    std::string embedding_id;   // Q:blind / G:blind / E:chunk_id
    std::string source_id;      // blind_id or chunk_id
    std::string raw_text;       // NL only — never labels
    std::string content_sha256; // sha of raw_text
    std::string truncated_sha256;
    bool truncated = false;
    std::string dedupe_key;  // role + content_sha256
};

struct EmbedDedupeGroup {
    std::string dedupe_key;
    EmbedRole role = EmbedRole::Document;
    std::string content_sha256;
    std::string truncated_sha256;   // sha of representative_text (post-truncate/prefix)
    std::string representative_text;  // truncated form used for embedding
    std::vector<std::string> embedding_ids;
};

struct EmbedGenerationPlan {
    EmbedModelIdentity model;
    std::string corpus_chunks_sha256;
    std::string adjudication_packet_sha256;
    std::string label_seal_note;  // labels intentionally excluded
    int n_chunk_inputs = 0;
    int n_query_inputs = 0;
    int n_goal_inputs = 0;
    int n_unique_generation_calls = 0;
    std::vector<EmbedInputRecord> inputs;       // one per embedding_id (1082)
    std::vector<EmbedDedupeGroup> dedupe_groups;  // unique role+content
    std::map<std::string, std::string> unresolved_decisions;
};

/** Apply production truncation (first kEmbedMaxCharLimit bytes). */
std::string truncateForEmbed(const std::string& text, bool* truncated_out = nullptr);

/** Build L2-normalized mock unit vector (deterministic; for pipeline proof only). */
std::vector<float> mockEmbedVector(const std::string& truncated_text, int dim);

/** Validate a single vector for freeze acceptance. */
bool validateEmbedVector(const std::vector<float>& v, int expect_dim, std::string* err);

/**
 * Load sealed corpus + adjudication prompts into an embed plan.
 * Does not read eligibility, evidence keys, categories, or judgments into texts.
 */
bool buildPanelFEmbedGenerationPlan(const std::string& corpus_chunks_path,
                                    const std::string& adjudication_packet_path,
                                    const EmbedModelIdentity& model,
                                    EmbedGenerationPlan* out,
                                    std::string* err);

nlohmann::json embedModelIdentityToJson(const EmbedModelIdentity& m);
nlohmann::json embedProgressIdentityToJson(const EmbedProgressIdentity& id);
EmbedProgressIdentity embedProgressIdentityFromPlan(const EmbedGenerationPlan& plan);
std::string embedProgressIdentityFingerprint(const EmbedProgressIdentity& id);
bool embedProgressIdentitiesEqual(const EmbedProgressIdentity& a,
                                  const EmbedProgressIdentity& b,
                                  std::string* mismatch_field = nullptr);

/** Deterministic SHA256 of vector payload (same float formatting as cache fingerprints). */
std::string embedVectorContentSha256(const std::vector<float>& v);

/** Row bind: identity_fp + dedupe_key + content + truncated + vector SHAs. */
std::string embedProgressRowIntegritySha256(const std::string& identity_fp,
                                            const std::string& dedupe_key,
                                            const std::string& content_sha256,
                                            const std::string& truncated_sha256,
                                            const std::string& vector_sha256);

/**
 * Official live embedding / freeze gate: declared capacities must be matched by
 * verified effective runtime values. Server probe remains deferred.
 */
bool requireVerifiedRuntimeCapacityForOfficialLive(const EmbedModelIdentity& m,
                                                   std::string* err);

nlohmann::json embedGenerationPlanToJson(const EmbedGenerationPlan& plan);
bool writeEmbedGenerationPlan(const EmbedGenerationPlan& plan,
                              const std::string& path,
                              std::string* err);
bool loadEmbedGenerationPlan(const std::string& path,
                             EmbedGenerationPlan* out,
                             std::string* err);

/** One bound progress vector row. */
struct EmbedProgressRow {
    std::vector<float> vector;
    std::string content_sha256;
    std::string truncated_sha256;
    std::string vector_sha256;
    std::string row_integrity_sha256;
};

/** Progress store: header identity + bound rows (resumable). */
struct EmbedProgressStore {
    EmbedProgressIdentity identity;
    std::map<std::string, EmbedProgressRow> by_dedupe_key;
    std::string path;
    bool has_header = false;
};

/** Build a fully bound row for save / fixture injection. */
EmbedProgressRow makeBoundProgressRow(const EmbedProgressIdentity& identity,
                                     const EmbedDedupeGroup& group,
                                     std::vector<float> vector,
                                     std::string* err = nullptr);

/**
 * Load progress against the active plan.
 * Missing file → empty store ready for fresh run.
 * Legacy / headerless / identity mismatch / duplicate keys / unexpected keys /
 * integrity failures → fail-closed (no silent reuse).
 */
bool loadEmbedProgress(const std::string& path,
                       const EmbedGenerationPlan& plan,
                       EmbedProgressStore* out,
                       std::string* err);
bool saveEmbedProgress(const EmbedProgressStore& store, std::string* err);

using EmbedBatchFn = std::function<bool(const std::vector<std::string>& truncated_texts,
                                        std::vector<std::vector<float>>* vectors_out,
                                        std::string* err)>;

struct EmbedRunConfig {
    bool allow_live_embed = false;  // real inference — refused unless true AND provider set
    bool use_mock_provider = true;  // synthetic vectors for verification
    std::string progress_path;
    std::string output_cache_path;
};

/**
 * Execute plan with mock or injected provider. Real live EmbeddingEngine calls are
 * refused unless allow_live_embed, verified runtime capacity, and a non-null live_fn
 * are supplied (live path not authorized in this phase).
 */
bool runEmbedGeneration(const EmbedGenerationPlan& plan,
                        const EmbedRunConfig& cfg,
                        EmbeddingCacheDocument* cache_out,
                        std::string* err,
                        EmbedBatchFn live_fn = nullptr);

/** Estimate workload (no I/O). */
struct EmbedWorkloadEstimate {
    int unique_calls = 0;
    int materialized_ids = 0;
    int batches_at_10 = 0;
    double vector_payload_mb = 0.0;
    double approx_json_cache_mb = 0.0;
};

EmbedWorkloadEstimate estimateEmbedWorkload(const EmbedGenerationPlan& plan);

/**
 * End-to-end: build plan from synthetic mini corpus/prompts, mock-embed, score-from-cache
 * compatible load via requireCacheCoversCases / validateEmbeddingCacheIntegrity.
 */
bool runMockEmbedFreezeCompatibilityFixture(std::string* err);

/**
 * Deterministic regressions: interrupt/resume, identity mismatch, duplicate/unexpected
 * keys, altered/foreign rows, declared-vs-verified runtime gate, corrupt/legacy reject,
 * resume == uninterrupted fingerprint.
 */
bool runMockEmbedProgressIdentityFixture(std::string* err);

}  // namespace GragCoreValidation
}  // namespace Thoth
