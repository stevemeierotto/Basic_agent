/*
 * Copyright (c) 2026 Steve Meierotto
 *
 * Thoth — GRAG C-direction pilot execute path (protocol v1.0)
 *
 * Licensed under the MIT License (see LICENSE in project root)
 */

#pragma once

#include "c_direction_pilot.h"
#include "embedding_engine.h"

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace Thoth {
namespace CDirectionPilot {

/** Pluggable embedder — live Nomic or deterministic mock for tests. */
class EmbedProvider {
public:
    virtual ~EmbedProvider() = default;
    virtual std::vector<float> embed(const std::string& text) = 0;
    virtual int dimension() const = 0;
    virtual std::string backendName() const = 0;
};

/** Deterministic unit vectors from content hash (execution-path tests only). */
class HashEmbedProvider : public EmbedProvider {
public:
    explicit HashEmbedProvider(int dim = 32);
    std::vector<float> embed(const std::string& text) override;
    int dimension() const override { return dim_; }
    std::string backendName() const override { return "hash_mock"; }

private:
    int dim_;
};

/** Wraps EmbeddingEngine (External/Nomic or other). */
class EngineEmbedProvider : public EmbedProvider {
public:
    explicit EngineEmbedProvider(EmbeddingEngine* engine);
    std::vector<float> embed(const std::string& text) override;
    int dimension() const override;
    std::string backendName() const override;

private:
    EmbeddingEngine* engine_;
};

/**
 * Content-addressed embedding cache (SHA-256 of UTF-8 text → vector).
 * Persists to JSON for reuse across runs; never mutates fixture texts.
 */
class EmbeddingCache {
public:
    explicit EmbeddingCache(EmbedProvider* provider);

    std::vector<float> getOrEmbed(const std::string& text);
    bool loadFromFile(const std::string& path, std::string* error = nullptr);
    bool saveToFile(const std::string& path, std::string* error = nullptr) const;
    std::size_t size() const { return entries_.size(); }
    EmbedProvider* provider() const { return provider_; }

private:
    EmbedProvider* provider_;
    std::unordered_map<std::string, std::vector<float>> entries_;
};

struct ExecuteOptions {
    std::string fixture_dir = "tests/fixtures/grag_c_direction";
    std::string cache_path;   // optional persist path
    std::string output_jsonl; // required for execute
    bool run_phase1 = true;
    bool run_phase2 = true;
    bool run_formatting_appendix = true;
    bool verify_manifest = true;
};

struct ExecuteSummary {
    bool ok = false;
    std::string error;
    H1Aggregate phase1_h1;
    float phase2_mean_delta = 0.0f;
    float phase2_alpha_saturation_rate = 0.0f;
    bool phase2_sign_agrees_with_phase1 = false;
    float mean_suppression_delta = 0.0f; // contam - known at mid stage
    std::string suppression_note;
    int problems_scored = 0;
    int arm_rows_written = 0;
    std::string backend;
};

/**
 * Full protocol execute path: all arms, JSONL rows, H1 aggregate.
 * Does not call generative LLMs. Embeddings come only from EmbedProvider/cache.
 */
ExecuteSummary runPilotExecute(EmbedProvider& provider,
                               const ExecuteOptions& options,
                               std::vector<ProblemFixture> problems = {});

/** Build sealed production G JSON (formatting appendix F1). */
std::string productionGoalJson(const std::string& goal);

/** Build sealed production stub C JSON (formatting appendix F2). */
std::string productionStubCJson(const std::string& goal);

/**
 * Score one arm via GragScorer over a fixed candidate pool.
 * fixed_alpha_mode: rescale D and inject via empty-C trick; else adaptive G/C.
 */
struct ArmScore {
    std::vector<std::string> ranked_ids;
    float missing_ndcg = 0.0f;
    float alpha = 0.0f;
    float direction_magnitude = 0.0f;
    bool direction_degenerate = false;
    bool h1_metric_valid = false; // false when no MISSING (terminal)
};

ArmScore scoreDirectionalArm(const ProblemFixture& problem,
                             const std::unordered_map<std::string, Label>& labels,
                             const std::vector<float>& query_embedding,
                             const std::vector<std::vector<float>>& chunk_embeddings,
                             const std::vector<float>& goal_embedding,
                             const std::vector<float>& current_embedding,
                             bool fixed_alpha_mode,
                             bool query_only,
                             EmbeddingEngine* tfidf_engine,
                             const std::string& query_text);

ArmScore scoreInjectedDirection(const ProblemFixture& problem,
                                const std::unordered_map<std::string, Label>& labels,
                                const std::vector<float>& query_embedding,
                                const std::vector<std::vector<float>>& chunk_embeddings,
                                const std::vector<float>& direction_unscaled,
                                bool fixed_alpha_mode,
                                EmbeddingEngine* tfidf_engine,
                                const std::string& query_text);

} // namespace CDirectionPilot
} // namespace Thoth
