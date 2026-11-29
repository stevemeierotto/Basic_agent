/*
 * Copyright (c) 2026 Steve Meierotto
 *
 * Thoth — GRAG C-direction offline pilot harness helpers (protocol v1.0)
 *
 * Licensed under the MIT License (see LICENSE in project root)
 */

#pragma once

#include "json.hpp"
#include "retrieval_config.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Thoth {
namespace CDirectionPilot {

/** Locked protocol constants (C_DIRECTION_OFFLINE_PILOT_PROTOCOL.md v1.0). */
inline constexpr const char* kProtocolId = "C_DIRECTION_OFFLINE_PILOT_v1.0";
inline constexpr float kDirectionThreshold = 0.3f;
inline constexpr float kFixedAlpha = 0.5f;
inline constexpr float kWq = 0.4f;
inline constexpr float kWd = 0.4f;
inline constexpr float kWt = 0.0f;
inline constexpr float kWk = 0.3f;
inline constexpr float kEpsilon = 0.001f;
inline constexpr float kDeltaMin = 0.05f;
inline constexpr int kTopK = 5;
inline constexpr int kBootstrapReplicates = 2000;
inline constexpr std::uint32_t kRandomSeeds[5] = {101u, 202u, 303u, 404u, 505u};

enum class Label { Missing, Known, Distractor };

struct ChunkFixture {
    std::string id;
    std::string text;
};

struct StageFixture {
    int stage_id = 0;
    std::string c_repr; // "zero_vector" | "text"
    std::string c_text; // empty when zero_vector
    std::vector<std::string> acquired_chunk_ids;
    std::unordered_map<std::string, Label> labels;
    bool h1_eligible = false;
    bool h3_geometry_only = false;
};

struct ContaminationFixture {
    int stage_id_ref = 0;
    std::string c_text;
};

struct ProblemFixture {
    std::string problem_id;
    std::string domain;
    std::string goal;
    std::string query;
    std::vector<ChunkFixture> chunks;
    std::vector<std::string> acquisition_order;
    std::vector<std::string> initial_known_ids;
    std::vector<std::string> distractor_ids;
    std::vector<StageFixture> stages;
    ContaminationFixture contamination;
    std::string unrelated_c_text;
    std::string unrelated_from_problem_id;
};

struct ManifestEntry {
    std::string problem_id;
    std::string domain;
    std::string file;
    std::string sha256;
};

struct Manifest {
    std::string protocol_id;
    std::string protocol_path;
    std::string locked_date;
    int problem_count = 0;
    std::vector<ManifestEntry> problems;
};

/** Phase-1 RetrievalConfig: production Hybrid weights with wt=0. */
RetrievalConfig makePhase1Config();

/**
 * Rescale D so |D'| = fixed_alpha * tau (protocol §2).
 * Preserves direction: cos(D', x) == cos(D, x) when |D| > 0.
 * Returns empty and sets degenerate=true when |D|==0.
 */
std::vector<float> rescaleDirectionFixedAlpha(const std::vector<float>& direction,
                                              float tau = kDirectionThreshold,
                                              float fixed_alpha = kFixedAlpha,
                                              bool* degenerate = nullptr);

/** Deterministic unit vector from seed (protocol seeds). */
std::vector<float> randomUnitDirection(std::size_t dim, std::uint32_t seed);

/** Scale unit (or any) vector to match |ref| (norm-matched random D). */
std::vector<float> matchDirectionNorm(const std::vector<float>& ref,
                                      const std::vector<float>& direction);

float vectorL2Norm(const std::vector<float>& v);

/**
 * Harness-only injection: GragScorer treats empty C as D = G.
 * Pass D_scaled as goal_embedding and empty current to force D without
 * modifying production GragScorer.
 */
inline std::vector<float> emptyCurrentEmbedding() { return {}; }

Label parseLabel(const std::string& s);
std::string labelToString(Label l);

Manifest loadManifest(const std::string& fixture_dir, std::string* error = nullptr);
ProblemFixture loadProblemFile(const std::string& path, std::string* error = nullptr);

/** Verify every manifest SHA-256 against file bytes. */
bool verifyManifestIntegrity(const std::string& fixture_dir, std::string* error = nullptr);

/**
 * Recompute labels from acquisition_order / initial_known / distractors and
 * compare to sealed stage labels (transition correctness).
 */
bool validateStageTransitions(const ProblemFixture& problem, std::string* error = nullptr);

/** Stages with h1_eligible (excludes terminal / geometry-only). */
std::vector<const StageFixture*> h1EligibleStages(const ProblemFixture& problem);

/**
 * Missing-evidence-only nDCG@k: relevance 1 iff MISSING under stage labels.
 * ranked_ids: best-first chunk ids covering the full pool (or at least top portion).
 */
float missingOnlyNdcgAtK(const std::vector<std::string>& ranked_ids,
                         const std::unordered_map<std::string, Label>& labels,
                         int k = kTopK);

struct SignCounts {
    int n_plus = 0;
    int n_zero = 0;
    int n_minus = 0;
};

struct H1Aggregate {
    float mean_delta = 0.0f;
    float median_delta = 0.0f;
    float ci_low = 0.0f;
    float ci_high = 0.0f;
    SignCounts signs;
    std::string decision; // encouraging | inconclusive | discouraging
};

/**
 * Protocol §9: per-problem deltas → mean, signs (ε), bootstrap CI, decision vs Δ_min.
 * bootstrap_seed makes CI deterministic.
 */
H1Aggregate summarizeH1(const std::vector<float>& per_problem_deltas,
                        float delta_min = kDeltaMin,
                        float epsilon = kEpsilon,
                        int bootstrap_replicates = kBootstrapReplicates,
                        std::uint32_t bootstrap_seed = 42u);

/** Primary comparison arms must share this weight fingerprint. */
bool primaryWeightsMatched(const RetrievalConfig& a, const RetrievalConfig& b);

nlohmann::json problemToJson(const ProblemFixture& p); // debug / round-trip aid

} // namespace CDirectionPilot
} // namespace Thoth
