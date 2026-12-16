/*
 * Copyright (c) 2025 Steve Meierotto
 *
 * Thoth — GRAG-CORE-VALIDATION-v1 research-only benchmark runner
 * (docs/GRAG_CORE_VALIDATION_PROTOCOL.md + Panel F eligibility addendum)
 *
 * Licensed under the MIT License (see LICENSE in project root)
 */

#pragma once

#include "grag_core_validation.h"

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace Thoth {
namespace GragCoreValidation {

/** Expected pins (eligibility addendum / freeze record). */
inline constexpr const char* kProtocolSha256 =
    "9614cd095f398935a4203bcfa0577b1c43d4fd0af1bd5e1dc46478de0d6a7552";
inline constexpr const char* kEligibilityAddendumSha256 =
    "e305897743e8ea5498f2b2fccb291080fe0c074cbefce5a84b8063b399c989e8";
inline constexpr const char* kCorpusChunksSha256 =
    "0f8f492117cbf444305ecaae6ee9d0da13fc315b82dc7eb769b9c873c303c106";
inline constexpr const char* kEvidenceKeySha256 =
    "337c7b3d37e6a2f4da8508f7cb0902108c0aa4b8cfd056201030ca8c31206d99";
inline constexpr const char* kCorpusFreezeId = "panel_f_corpus_claude_qc_0f8f492117cbf444";
inline constexpr const char* kLabelFreezeId = "panel_f_evidence_key_v2_337c7b3d37e6a2f4";
inline constexpr int kPrimaryCaseCount = 99;
inline constexpr int kBootstrapUnitCount = 79;
inline constexpr int kMInterfSafeguardPairCount = 9;

/**
 * Locked statistical execution parameters
 * (docs/GRAG_CORE_VALIDATION_STATISTICAL_EXECUTION_SPEC.md — LOCKED).
 * Compatible with locked protocol §6.1 / §6.5 / §7 and eligibility addendum §1.2.
 */
inline constexpr int kOfficialBootstrapReplicates = 20000;
inline constexpr uint64_t kOfficialBootstrapSeed = 20261216ull;
inline constexpr float kOfficialCiNominalAlpha = 0.05f;  // 95% percentile CI
inline constexpr float kOfficialCiLowerQuantile = 0.025f;
inline constexpr float kOfficialCiUpperQuantile = 0.975f;
/** Salt for M-INTERF safeguard stream (different sampling frame from primary). */
inline constexpr uint64_t kMInterfBootstrapSeedSalt = 0x4d493535ull;
/**
 * Non-official synthetic CLI / fixture smoke only. MUST NOT be used for
 * Panel F acceptance classification. See requireOfficialStatisticalConfig().
 */
inline constexpr int kSyntheticSelfTestReplicates = 200;

/** True iff seed and B match the locked official statistical configuration. */
inline bool isOfficialStatisticalConfig(uint64_t seed, int replicates) {
    return seed == kOfficialBootstrapSeed && replicates == kOfficialBootstrapReplicates;
}

/** Refuse non-official seed/B for acceptance execution paths. */
bool requireOfficialStatisticalConfig(uint64_t seed, int replicates, std::string* err);

struct SealPins {
    std::string protocol_sha256;
    std::string eligibility_addendum_sha256;
    std::string corpus_chunks_sha256;
    std::string evidence_key_sha256;
    std::string corpus_freeze_id;
    std::string label_freeze_id;
};

struct EligibilityRow {
    std::string blind_id;
    std::string case_id;
    std::string category;
    std::string match_group_id;
    std::string match_role;
    std::string answerability;
    std::string disposition;
    int n_essential_groups = 0;
    bool primary_eligible = false;
    std::string relevance_metrics;  // score_... | undefined_unscored_control
    bool gce_member = false;
    bool m_interf_safeguard_eligible = false;
};

struct BlindPrompt {
    std::string blind_id;
    std::string query;
    std::string goal;
};

struct EvidenceKeyRecord {
    std::string blind_id;
    std::string answerability;
    std::string disposition;
    std::vector<EvidenceGroup> essential_groups;
    std::vector<std::string> supporting_chunk_ids;  // never used for ranking
    std::vector<std::string> missing_requirements;
};

struct ChunkText {
    std::string chunk_id;
    std::string text;
};

/**
 * Ready case for scoring. Labels never enter embedding text fields —
 * only query/goal/chunk natural language (or synthetic ids) are embeddable.
 */
struct RunnableCase {
    EligibilityRow eligibility;
    BlindPrompt prompt;
    EvidenceKeyRecord key;
    CaseSpec spec;  // populated only when primary_eligible
    bool metrics_defined = false;
};

struct BootstrapUnit {
    std::string unit_id;
    std::string stratum_category;
    std::vector<std::string> case_ids;  // blind_ids; size 1 or 2
    bool gce_unit = false;
    bool m_interf_safeguard_unit = false;
};

struct CaseArmRegimeResult {
    std::string blind_id;
    Arm arm = Arm::A0;
    Regime regime = Regime::R_FULL;
    bool metrics_defined = false;
    bool isolation_ok = false;
    std::string isolation_detail;
    CoverageMetrics coverage;
    EvidenceDynamics dynamics;  // vs A0 same regime
    std::vector<std::string> top_k_ids;
    RankResult rank;
};

struct AggregateContrast {
    std::string contrast_id;  // P1 or P2
    Regime regime = Regime::R_FULL;
    int n_cases = 0;
    float mean_delta_ndcg = 0.f;
    float ci_low = 0.f;
    float ci_high = 0.f;
    bool safeguards_pass = false;
    bool category_safeguard_pass = false;
    bool m_interf_safeguard_pass = false;
    bool ties_visibility_ok = false;  // win/loss/tie table emitted
    bool isolation_pass = false;
    bool freeze_ok = false;
    OutcomeClass outcome = OutcomeClass::Inconclusive;
    std::map<std::string, float> category_mean_delta;
    float m_interf_mean_delta = 0.f;
    int m_interf_n_cases = 0;
    int bootstrap_replicates = 0;
    int wins = 0;
    int losses = 0;
    int ties = 0;  // case-level |Δ| < kTieEpsilon (0.001)
};

struct PanelFEvalBundle {
    SealPins pins;
    std::vector<RunnableCase> cases;
    std::vector<BootstrapUnit> primary_units;
    std::vector<BootstrapUnit> m_interf_safeguard_units;
    std::vector<CaseArmRegimeResult> per_case;
    std::vector<AggregateContrast> aggregates;
    std::string cache_fingerprint;
    std::string embedding_version;
};

struct EmbeddingManifestEntry {
    std::string embedding_id;
    std::string content_sha256;  // sha of embeddable text only
    std::size_t dim = 0;
};

struct EmbeddingCacheDocument {
    std::string embedding_version;
    std::string content_fingerprint;
    std::vector<EmbeddingManifestEntry> manifest;
    FrozenEmbeddingCache cache;
};

/** File SHA256 hex. */
std::string sha256FileHex(const std::string& path);

bool pinsMatchExpected(const SealPins& pins, std::string* err);

/**
 * Load eligibility JSONL + evidence key + adjudication packet.
 * Does not read supporting labels into ranking fields.
 */
bool loadPanelFCases(const std::string& eligibility_jsonl,
                     const std::string& evidence_key_jsonl,
                     const std::string& adjudication_packet_jsonl,
                     const std::vector<ChunkRef>& corpus_refs,
                     std::vector<RunnableCase>* out,
                     std::string* err);

/** Build 79 primary units and 9 M-INTERF safeguard pair units. */
bool buildBootstrapUnits(const std::vector<RunnableCase>& cases,
                         std::vector<BootstrapUnit>* primary_units,
                         std::vector<BootstrapUnit>* m_interf_units,
                         std::string* err);

/**
 * Synthetic embed orchestration: deterministic unit vectors from text hash.
 * Never consumes essential/supporting label text — caller must pass NL only.
 * Live inference is refused (returns false).
 */
bool synthesizeEmbeddingCache(const std::vector<std::pair<std::string, std::string>>& id_to_text,
                              int dim,
                              const std::string& embedding_version,
                              EmbeddingCacheDocument* out,
                              std::string* err);

bool refuseLiveEmbedding(std::string* err);

/** Persist / reload cache document (vectors + fingerprint). */
nlohmann::json embeddingCacheToJson(const EmbeddingCacheDocument& doc);
bool embeddingCacheFromJson(const nlohmann::json& j, EmbeddingCacheDocument* out, std::string* err);

/**
 * Recompute fingerprint from vectors + version; reject corruption / mismatch.
 * Does not inspect relevance labels.
 */
bool validateEmbeddingCacheIntegrity(const EmbeddingCacheDocument& doc, std::string* err);

/** Recompute content fingerprint from current vectors + embedding_version. */
std::string recomputeEmbeddingCacheFingerprint(const EmbeddingCacheDocument& doc);

/** Evaluate one primary-eligible case across arms/regimes. */
std::vector<CaseArmRegimeResult> evaluateCase(const FrozenEmbeddingCache& cache,
                                              const RunnableCase& rc,
                                              int top_k = kDefaultTopK,
                                              int recall_k = kDefaultRecallK);

/**
 * Shared primary (or any stratified) bootstrap plan: identical paired unit draws
 * for all contrasts that share the sampling frame (P1/P2, R-FULL/R-POOL).
 * Each replicate stores expanded case_ids (pairs → 2 cases).
 */
struct BootstrapDrawPlan {
    uint64_t seed = 0;
    int replicates = 0;
    std::vector<std::vector<std::string>> replicate_case_ids;
};

BootstrapDrawPlan planStratifiedCaseWeightedDraws(const std::vector<BootstrapUnit>& units,
                                                  uint64_t seed,
                                                  int replicates);

BootstrapDrawPlan planMInterfPairDraws(const std::vector<BootstrapUnit>& m_interf_units,
                                       uint64_t seed,
                                       int replicates);

void meanDeltaCIFromPlan(const BootstrapDrawPlan& plan,
                         const std::map<std::string, float>& case_delta,
                         float* mean_out,
                         float* ci_low,
                         float* ci_high);

/** Linear interpolated percentile on sorted sample; p in [0,1]. */
float percentileLinearSorted(std::vector<float> xs, float p);

/**
 * Case-weighted stratified cluster bootstrap CI for mean case-level delta.
 * primary_units must be the 79-unit partition; deltas keyed by blind_id.
 */
void bootstrapMeanDeltaCI(const std::vector<BootstrapUnit>& primary_units,
                          const std::map<std::string, float>& case_delta,
                          uint64_t seed,
                          int replicates,
                          float* mean_out,
                          float* ci_low,
                          float* ci_high);

/** M-INTERF safeguard: bootstrap over the nine pair units only. */
void bootstrapMInterfMeanDeltaCI(const std::vector<BootstrapUnit>& m_interf_units,
                                 const std::map<std::string, float>& case_delta,
                                 uint64_t seed,
                                 int replicates,
                                 float* mean_out,
                                 float* ci_low,
                                 float* ci_high);

bool checkCategorySafeguard(const std::map<std::string, float>& category_mean_delta,
                            float delta_fail = kDeltaFail);

bool checkMInterfSafeguard(float m_interf_mean_delta, float delta_fail = kDeltaFail);

AggregateContrast classifyContrast(const std::string& contrast_id,
                                   Regime regime,
                                   const std::vector<RunnableCase>& cases,
                                   const std::map<std::string, float>& case_delta,
                                   const std::vector<BootstrapUnit>& primary_units,
                                   const std::vector<BootstrapUnit>& m_interf_units,
                                   bool isolation_pass,
                                   bool freeze_ok,
                                   uint64_t bootstrap_seed = kOfficialBootstrapSeed,
                                   int bootstrap_replicates = kOfficialBootstrapReplicates,
                                   const BootstrapDrawPlan* shared_primary_plan = nullptr,
                                   const BootstrapDrawPlan* shared_m_interf_plan = nullptr);

/**
 * Classify P1 and P2 under one regime with identical primary (and M-INTERF)
 * paired resampling draws.
 */
std::vector<AggregateContrast> classifyContrastsSharedDraws(
    Regime regime,
    const std::vector<RunnableCase>& cases,
    const std::map<std::string, float>& p1_delta,
    const std::map<std::string, float>& p2_delta,
    const std::vector<BootstrapUnit>& primary_units,
    const std::vector<BootstrapUnit>& m_interf_units,
    bool isolation_pass,
    bool freeze_ok,
    uint64_t bootstrap_seed = kOfficialBootstrapSeed,
    int bootstrap_replicates = kOfficialBootstrapReplicates);

/** Panel H secondary: document-level hit if any top-k chunk's doc_id matches expected. */
struct PanelHCase {
    std::string case_id;
    std::string query_embedding_id;
    std::string goal_embedding_id;
    std::vector<ChunkRef> corpus;
    std::string expected_source_doc;  // filename / doc_id continuity
    std::map<std::string, std::string> chunk_to_doc;
};

float panelHDocumentHitAtK(const std::vector<std::string>& top_k_ids,
                            const PanelHCase& hc,
                            int k = kDefaultTopK);

/**
 * Verify label-seal directory pins without mutating seals.
 * Expects frozen_key/panel_f_proposed_key_v2.jsonl and pins/ copies.
 */
bool verifyLabelSealLayout(const std::string& label_seal_dir,
                           const std::string& corpus_chunks_path,
                           SealPins* pins_out,
                           std::string* err);

/** End-to-end synthetic miniature Panel F (no live IO). */
PanelFEvalBundle runSyntheticPanelFFixture(
    uint64_t bootstrap_seed = kOfficialBootstrapSeed,
    int bootstrap_replicates = kOfficialBootstrapReplicates);

nlohmann::json panelFEvalBundleToJson(const PanelFEvalBundle& b);

}  // namespace GragCoreValidation
}  // namespace Thoth
