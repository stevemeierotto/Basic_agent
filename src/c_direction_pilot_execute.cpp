/*
 * Copyright (c) 2026 Steve Meierotto
 *
 * Thoth — GRAG C-direction pilot execute path (protocol v1.0)
 *
 * Licensed under the MIT License (see LICENSE in project root)
 */

#include "../include/c_direction_pilot_execute.h"
#include "../include/alp_sha256.h"
#include "../include/grag_diagnostics.h"
#include "../include/grag_scorer.h"

#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace Thoth {
namespace CDirectionPilot {
namespace {

std::vector<std::pair<CodeChunk, float>> makeCandidates(
    const ProblemFixture& problem,
    const std::vector<float>& query_embedding,
    const std::vector<std::vector<float>>& chunk_embeddings) {
    std::vector<std::pair<CodeChunk, float>> out;
    out.reserve(problem.chunks.size());
    for (std::size_t i = 0; i < problem.chunks.size(); ++i) {
        CodeChunk ch;
        ch.fileName = problem.chunks[i].id;
        ch.symbolName = problem.chunks[i].id;
        ch.code = problem.chunks[i].text;
        ch.startLine = 1;
        ch.endLine = 1;
        ch.embedding = chunk_embeddings[i];
        const float qsim =
            GragScorer::cosine_similarity(query_embedding, chunk_embeddings[i]);
        out.push_back({std::move(ch), qsim});
    }
    return out;
}

std::unique_ptr<EmbeddingEngine> makeTfidfForProblem(const ProblemFixture& problem) {
    auto eng = std::make_unique<EmbeddingEngine>(EmbeddingEngine::Method::TfIdf);
    for (const auto& c : problem.chunks) {
        eng->updateVocabulary(c.text);
    }
    eng->updateVocabulary(problem.query);
    return eng;
}

nlohmann::json armRow(const std::string& problem_id,
                      int stage_id,
                      const std::string& phase,
                      const std::string& arm,
                      const ArmScore& score,
                      const RetrievalConfig& cfg) {
    return {
        {"type", "arm_score"},
        {"protocol_id", kProtocolId},
        {"problem_id", problem_id},
        {"stage_id", stage_id},
        {"phase", phase},
        {"arm", arm},
        {"missing_ndcg@5", score.missing_ndcg},
        {"h1_metric_valid", score.h1_metric_valid},
        {"alpha", score.alpha},
        {"direction_magnitude", score.direction_magnitude},
        {"direction_degenerate", score.direction_degenerate},
        {"ranked_ids", score.ranked_ids},
        {"weights",
         {{"wq", cfg.wq},
          {"wd", cfg.wd},
          {"wt", cfg.wt},
          {"wk", cfg.keyword_weight},
          {"tau", cfg.direction_threshold}}},
    };
}

void appendJsonl(std::ofstream& out, const nlohmann::json& row) {
    out << row.dump() << "\n";
}

int countMissing(const std::unordered_map<std::string, Label>& labels) {
    int n = 0;
    for (const auto& kv : labels) {
        if (kv.second == Label::Missing) {
            ++n;
        }
    }
    return n;
}

} // namespace

HashEmbedProvider::HashEmbedProvider(int dim) : dim_(dim) {
    if (dim_ < 4) {
        dim_ = 4;
    }
}

std::vector<float> HashEmbedProvider::embed(const std::string& text) {
    // Use sha256Hex (linked via basic_agent); avoid sha256Bytes which lives only
    // in the alp_migration static archive.
    const std::string hex = Thoth::sha256Hex(text);
    std::vector<float> v(static_cast<std::size_t>(dim_), 0.0f);
    for (std::size_t i = 0; i < v.size(); ++i) {
        const unsigned char b = static_cast<unsigned char>(hex[i % hex.size()]);
        v[i] = (static_cast<float>(b) / 255.0f) * 2.0f - 1.0f;
    }
    // Mix in length so near-duplicate texts still differ slightly
    v[0] += 0.01f * static_cast<float>(text.size() % 97);
    float n = vectorL2Norm(v);
    if (n <= 1e-12f) {
        v[0] = 1.0f;
        n = 1.0f;
    }
    for (float& x : v) {
        x /= n;
    }
    return v;
}

EngineEmbedProvider::EngineEmbedProvider(EmbeddingEngine* engine) : engine_(engine) {}

std::vector<float> EngineEmbedProvider::embed(const std::string& text) {
    if (!engine_) {
        return {};
    }
    return engine_->embed(text);
}

int EngineEmbedProvider::dimension() const {
    return engine_ ? engine_->getDimension() : 0;
}

std::string EngineEmbedProvider::backendName() const {
    if (!engine_) {
        return "null";
    }
    return engine_->getModelName();
}

EmbeddingCache::EmbeddingCache(EmbedProvider* provider) : provider_(provider) {}

std::vector<float> EmbeddingCache::getOrEmbed(const std::string& text) {
    const std::string key = Thoth::sha256Hex(text);
    auto it = entries_.find(key);
    if (it != entries_.end()) {
        return it->second;
    }
    if (!provider_) {
        return {};
    }
    auto v = provider_->embed(text);
    entries_[key] = v;
    return v;
}

bool EmbeddingCache::loadFromFile(const std::string& path, std::string* error) {
    try {
        std::ifstream in(path);
        if (!in) {
            if (error) {
                *error = "cannot open cache " + path;
            }
            return false;
        }
        nlohmann::json j;
        in >> j;
        if (!j.is_object()) {
            if (error) {
                *error = "cache root not object";
            }
            return false;
        }
        for (auto it = j.begin(); it != j.end(); ++it) {
            if (!it.value().is_array()) {
                continue;
            }
            std::vector<float> v;
            for (const auto& x : it.value()) {
                v.push_back(x.get<float>());
            }
            entries_[it.key()] = std::move(v);
        }
        return true;
    } catch (const std::exception& ex) {
        if (error) {
            *error = ex.what();
        }
        return false;
    }
}

bool EmbeddingCache::saveToFile(const std::string& path, std::string* error) const {
    try {
        nlohmann::json j = nlohmann::json::object();
        for (const auto& kv : entries_) {
            j[kv.first] = kv.second;
        }
        std::ofstream out(path);
        if (!out) {
            if (error) {
                *error = "cannot write cache " + path;
            }
            return false;
        }
        out << j.dump();
        return true;
    } catch (const std::exception& ex) {
        if (error) {
            *error = ex.what();
        }
        return false;
    }
}

std::string productionGoalJson(const std::string& goal) {
    nlohmann::json g;
    g["schema_version"] = 2;
    g["type"] = "goal";
    g["content"] = goal;
    return g.dump();
}

std::string productionStubCJson(const std::string& goal) {
    nlohmann::json state;
    state["schema_version"] = 2;
    state["goal"] = goal;
    state["completed_steps_summary"] = "none";
    state["remaining_steps_summary"] = "none";
    state["constraints"] = "none";
    state["known_blockers"] = "none";
    return state.dump();
}

ArmScore scoreDirectionalArm(const ProblemFixture& problem,
                             const std::unordered_map<std::string, Label>& labels,
                             const std::vector<float>& query_embedding,
                             const std::vector<std::vector<float>>& chunk_embeddings,
                             const std::vector<float>& goal_embedding,
                             const std::vector<float>& current_embedding,
                             bool fixed_alpha_mode,
                             bool query_only,
                             EmbeddingEngine* tfidf_engine,
                             const std::string& query_text) {
    ArmScore out;
    out.h1_metric_valid = countMissing(labels) >= 1;

    auto cfg = makePhase1Config();
    if (query_only) {
        cfg.grag_directional = false;
        cfg.wd = 0.0f;
    }

    std::vector<float> g_use = goal_embedding;
    std::vector<float> c_use = current_embedding;
    if (query_only) {
        // Force D empty so diagnostics.alpha reflects non-directional scoring.
        g_use.clear();
        c_use.clear();
    } else if (fixed_alpha_mode) {
        auto D = GragScorer::compute_direction(goal_embedding, current_embedding);
        bool deg = false;
        auto Ds = rescaleDirectionFixedAlpha(D, kDirectionThreshold, kFixedAlpha, &deg);
        out.direction_degenerate = deg;
        if (deg) {
            cfg.grag_directional = false;
            g_use.clear();
            c_use.clear();
        } else {
            // Inject D' as goal with empty C so scorer uses D=G_injected.
            g_use = std::move(Ds);
            c_use = emptyCurrentEmbedding();
            out.direction_magnitude = vectorL2Norm(g_use);
        }
    } else {
        auto D = GragScorer::compute_direction(goal_embedding, current_embedding);
        out.direction_magnitude = vectorL2Norm(D);
    }

    auto candidates = makeCandidates(problem, query_embedding, chunk_embeddings);
    GragDiagnostics diag;
    auto ranked = GragScorer::rescore(candidates,
                                      query_embedding,
                                      g_use,
                                      c_use,
                                      /*trajectory*/ {},
                                      cfg,
                                      diag,
                                      {},
                                      tfidf_engine,
                                      query_text,
                                      nullptr);
    out.alpha = diag.alpha;
    if (!fixed_alpha_mode) {
        out.direction_magnitude = diag.direction_magnitude;
    }
    out.ranked_ids.reserve(ranked.size());
    for (const auto& [ch, _] : ranked) {
        out.ranked_ids.push_back(ch.fileName);
    }
    if (out.h1_metric_valid) {
        out.missing_ndcg = missingOnlyNdcgAtK(out.ranked_ids, labels, kTopK);
    } else {
        out.missing_ndcg = 0.0f;
    }
    return out;
}

ArmScore scoreInjectedDirection(const ProblemFixture& problem,
                                const std::unordered_map<std::string, Label>& labels,
                                const std::vector<float>& query_embedding,
                                const std::vector<std::vector<float>>& chunk_embeddings,
                                const std::vector<float>& direction_unscaled,
                                bool fixed_alpha_mode,
                                EmbeddingEngine* tfidf_engine,
                                const std::string& query_text) {
    // Treat unscaled D as G with empty C (zero-C style), optionally rescale.
    return scoreDirectionalArm(problem,
                               labels,
                               query_embedding,
                               chunk_embeddings,
                               direction_unscaled,
                               emptyCurrentEmbedding(),
                               fixed_alpha_mode,
                               false,
                               tfidf_engine,
                               query_text);
}

ExecuteSummary runPilotExecute(EmbedProvider& provider,
                               const ExecuteOptions& options,
                               std::vector<ProblemFixture> problems) {
    ExecuteSummary summary;
    summary.backend = provider.backendName();

    std::string err;
    if (problems.empty()) {
        if (options.verify_manifest
            && !verifyManifestIntegrity(options.fixture_dir, &err)) {
            summary.error = "manifest: " + err;
            return summary;
        }
        const auto manifest = loadManifest(options.fixture_dir, &err);
        if (!err.empty()) {
            summary.error = err;
            return summary;
        }
        for (const auto& e : manifest.problems) {
            err.clear();
            auto p = loadProblemFile(options.fixture_dir + "/" + e.file, &err);
            if (!err.empty() || p.problem_id.empty()) {
                summary.error = "load " + e.file + ": " + err;
                return summary;
            }
            if (!validateStageTransitions(p, &err)) {
                summary.error = "transitions " + e.file + ": " + err;
                return summary;
            }
            problems.push_back(std::move(p));
        }
    }

    if (options.output_jsonl.empty()) {
        summary.error = "output_jsonl path required";
        return summary;
    }

    EmbeddingCache cache(&provider);
    if (!options.cache_path.empty()) {
        std::string cache_err;
        // Missing cache file is OK on first run.
        cache.loadFromFile(options.cache_path, &cache_err);
    }

    std::ofstream jsonl(options.output_jsonl);
    if (!jsonl) {
        summary.error = "cannot open output " + options.output_jsonl;
        return summary;
    }

    appendJsonl(jsonl,
                {{"type", "run_header"},
                 {"protocol_id", kProtocolId},
                 {"backend", provider.backendName()},
                 {"dim", provider.dimension()},
                 {"problem_count", static_cast<int>(problems.size())},
                 {"fixed_alpha", kFixedAlpha},
                 {"tau", kDirectionThreshold},
                 {"delta_min", kDeltaMin},
                 {"top_k", kTopK},
                 {"random_seeds", std::vector<int>{101, 202, 303, 404, 505}}});

    const auto phase1_cfg = makePhase1Config();
    std::vector<float> per_problem_delta_phase1;
    std::vector<float> per_problem_delta_phase2;
    std::vector<float> suppression_deltas;
    int phase2_alpha_sat = 0;
    int phase2_alpha_n = 0;

    for (const auto& problem : problems) {
        auto tfidf = makeTfidfForProblem(problem);

        const auto G = cache.getOrEmbed(problem.goal);
        const auto Q = cache.getOrEmbed(problem.query);
        std::vector<std::vector<float>> chunk_embs;
        chunk_embs.reserve(problem.chunks.size());
        for (const auto& c : problem.chunks) {
            chunk_embs.push_back(cache.getOrEmbed(c.text));
        }

        // Pre-embed C texts for stages and diagnostics
        std::unordered_map<int, std::vector<float>> c_by_stage;
        for (const auto& st : problem.stages) {
            if (st.c_repr == "text" && !st.c_text.empty()) {
                c_by_stage[st.stage_id] = cache.getOrEmbed(st.c_text);
            }
        }
        const auto C_contam = cache.getOrEmbed(problem.contamination.c_text);
        const auto C_unrel = cache.getOrEmbed(problem.unrelated_c_text);

        std::vector<float> stage_deltas_p1; // k>=1 H1
        std::vector<float> stage_deltas_p2;

        auto score_and_log = [&](const std::string& phase,
                                 int stage_id,
                                 const std::string& arm,
                                 const ArmScore& score,
                                 const RetrievalConfig& cfg) {
            appendJsonl(jsonl, armRow(problem.problem_id, stage_id, phase, arm, score, cfg));
            ++summary.arm_rows_written;
        };

        for (const auto& st : problem.stages) {
            const bool terminal = st.h3_geometry_only || countMissing(st.labels) == 0;

            // --- Phase 1 ---
            if (options.run_phase1) {
                // P0 query-only
                {
                    auto s = scoreDirectionalArm(problem, st.labels, Q, chunk_embs, G,
                                                 emptyCurrentEmbedding(), true, true,
                                                 tfidf.get(), problem.query);
                    score_and_log("phase1_fixed_alpha", st.stage_id, "P0", s, phase1_cfg);
                }
                // P1 zero-C
                ArmScore s_p1;
                {
                    s_p1 = scoreDirectionalArm(problem, st.labels, Q, chunk_embs, G,
                                               emptyCurrentEmbedding(), true, false,
                                               tfidf.get(), problem.query);
                    score_and_log("phase1_fixed_alpha", st.stage_id, "P1", s_p1, phase1_cfg);
                }
                // P2 populated (stage 0 ≡ P1)
                ArmScore s_p2 = s_p1;
                if (st.stage_id == 0 || st.c_repr == "zero_vector") {
                    score_and_log("phase1_fixed_alpha", st.stage_id, "P2", s_p2, phase1_cfg);
                } else {
                    const auto& C = c_by_stage.at(st.stage_id);
                    s_p2 = scoreDirectionalArm(problem, st.labels, Q, chunk_embs, G, C, true,
                                               false, tfidf.get(), problem.query);
                    score_and_log("phase1_fixed_alpha", st.stage_id, "P2", s_p2, phase1_cfg);
                }

                if (terminal) {
                    // H3 geometry only — do not include in H1 deltas
                    auto D = GragScorer::compute_direction(
                        G, st.stage_id == 0 ? emptyCurrentEmbedding()
                                            : c_by_stage.at(st.stage_id));
                    nlohmann::json geo = {
                        {"type", "h3_geometry"},
                        {"problem_id", problem.problem_id},
                        {"stage_id", st.stage_id},
                        {"direction_magnitude", vectorL2Norm(D)},
                    };
                    appendJsonl(jsonl, geo);
                } else if (st.stage_id >= 1 && st.h1_eligible) {
                    const float delta = s_p2.missing_ndcg - s_p1.missing_ndcg;
                    stage_deltas_p1.push_back(delta);
                    appendJsonl(jsonl,
                                {{"type", "h1_stage_delta"},
                                 {"phase", "phase1_fixed_alpha"},
                                 {"problem_id", problem.problem_id},
                                 {"stage_id", st.stage_id},
                                 {"delta", delta},
                                 {"p1_ndcg", s_p1.missing_ndcg},
                                 {"p2_ndcg", s_p2.missing_ndcg}});
                }

                // P3 / P4 at contamination stage
                if (st.stage_id == problem.contamination.stage_id_ref && st.h1_eligible) {
                    auto s_p3 = scoreDirectionalArm(problem, st.labels, Q, chunk_embs, G,
                                                    C_contam, true, false, tfidf.get(),
                                                    problem.query);
                    score_and_log("phase1_fixed_alpha", st.stage_id, "P3", s_p3, phase1_cfg);
                    auto s_p4 = scoreDirectionalArm(problem, st.labels, Q, chunk_embs, G,
                                                    C_unrel, true, false, tfidf.get(),
                                                    problem.query);
                    score_and_log("phase1_fixed_alpha", st.stage_id, "P4", s_p4, phase1_cfg);
                    const float dsup = s_p3.missing_ndcg - s_p2.missing_ndcg;
                    suppression_deltas.push_back(dsup);
                    appendJsonl(jsonl,
                                {{"type", "h4_suppression_delta"},
                                 {"problem_id", problem.problem_id},
                                 {"stage_id", st.stage_id},
                                 {"delta_contam_minus_known", dsup}});
                }

                // P5 random controls for H1 stages k>=1
                if (st.stage_id >= 1 && st.h1_eligible) {
                    const auto C = c_by_stage.at(st.stage_id);
                    const auto D_p2 = GragScorer::compute_direction(G, C);
                    std::vector<float> seed_scores;
                    for (std::uint32_t seed : kRandomSeeds) {
                        auto unit = randomUnitDirection(
                            static_cast<std::size_t>(provider.dimension() > 0
                                                         ? provider.dimension()
                                                         : static_cast<int>(G.size())),
                            seed);
                        auto matched = matchDirectionNorm(D_p2, unit);
                        auto s_p5 = scoreInjectedDirection(problem, st.labels, Q, chunk_embs,
                                                           matched, true, tfidf.get(),
                                                           problem.query);
                        const std::string arm =
                            std::string("P5_seed_") + std::to_string(seed);
                        score_and_log("phase1_fixed_alpha", st.stage_id, arm, s_p5,
                                      phase1_cfg);
                        seed_scores.push_back(s_p5.missing_ndcg);
                    }
                    float mean_r = 0.0f;
                    for (float x : seed_scores) {
                        mean_r += x;
                    }
                    mean_r /= static_cast<float>(seed_scores.size());
                    float var = 0.0f;
                    for (float x : seed_scores) {
                        const float d = x - mean_r;
                        var += d * d;
                    }
                    const float sd =
                        std::sqrt(var / static_cast<float>(seed_scores.size()));
                    appendJsonl(jsonl,
                                {{"type", "h4_random_summary"},
                                 {"problem_id", problem.problem_id},
                                 {"stage_id", st.stage_id},
                                 {"p2_ndcg", s_p2.missing_ndcg},
                                 {"p5_mean_ndcg", mean_r},
                                 {"p5_sd", sd},
                                 {"delta_p2_minus_p5mean", s_p2.missing_ndcg - mean_r}});
                }
            }

            // --- Phase 2 adaptive (H1 stages + contam/random diagnostics) ---
            if (options.run_phase2 && st.stage_id >= 1 && st.h1_eligible) {
                const auto& C = c_by_stage.at(st.stage_id);
                auto s_p1 = scoreDirectionalArm(problem, st.labels, Q, chunk_embs, G,
                                                emptyCurrentEmbedding(), false, false,
                                                tfidf.get(), problem.query);
                auto s_p2 = scoreDirectionalArm(problem, st.labels, Q, chunk_embs, G, C,
                                                false, false, tfidf.get(), problem.query);
                score_and_log("phase2_adaptive_alpha", st.stage_id, "P1", s_p1, phase1_cfg);
                score_and_log("phase2_adaptive_alpha", st.stage_id, "P2", s_p2, phase1_cfg);
                stage_deltas_p2.push_back(s_p2.missing_ndcg - s_p1.missing_ndcg);
                ++phase2_alpha_n;
                if (s_p2.alpha > 0.99f) {
                    ++phase2_alpha_sat;
                }
                if (st.stage_id == problem.contamination.stage_id_ref) {
                    auto s_p3 = scoreDirectionalArm(problem, st.labels, Q, chunk_embs, G,
                                                    C_contam, false, false, tfidf.get(),
                                                    problem.query);
                    score_and_log("phase2_adaptive_alpha", st.stage_id, "P3", s_p3,
                                  phase1_cfg);
                }
                const auto D_p2 = GragScorer::compute_direction(G, C);
                for (std::uint32_t seed : kRandomSeeds) {
                    auto unit = randomUnitDirection(G.size(), seed);
                    auto matched = matchDirectionNorm(D_p2, unit);
                    auto s_p5 = scoreInjectedDirection(problem, st.labels, Q, chunk_embs,
                                                       matched, false, tfidf.get(),
                                                       problem.query);
                    score_and_log("phase2_adaptive_alpha", st.stage_id,
                                  std::string("P5_seed_") + std::to_string(seed), s_p5,
                                  phase1_cfg);
                }
            }
        }

        if (options.run_formatting_appendix) {
            // Mid H1 stage for F2
            int mid = problem.contamination.stage_id_ref;
            const StageFixture* mid_st = nullptr;
            for (const auto& st : problem.stages) {
                if (st.stage_id == mid) {
                    mid_st = &st;
                    break;
                }
            }
            if (mid_st && mid_st->h1_eligible) {
                const auto G_prod = cache.getOrEmbed(productionGoalJson(problem.goal));
                auto s_f1_plain = scoreDirectionalArm(
                    problem, mid_st->labels, Q, chunk_embs, G, emptyCurrentEmbedding(),
                    true, false, tfidf.get(), problem.query);
                auto s_f1_prod = scoreDirectionalArm(
                    problem, mid_st->labels, Q, chunk_embs, G_prod,
                    emptyCurrentEmbedding(), true, false, tfidf.get(), problem.query);
                score_and_log("appendix_formatting", mid, "F1_plain_G", s_f1_plain,
                              phase1_cfg);
                score_and_log("appendix_formatting", mid, "F1_production_G", s_f1_prod,
                              phase1_cfg);

                const auto C_plain = c_by_stage.at(mid);
                const auto C_stub =
                    cache.getOrEmbed(productionStubCJson(problem.goal));
                auto s_f2_plain = scoreDirectionalArm(problem, mid_st->labels, Q,
                                                      chunk_embs, G, C_plain, true, false,
                                                      tfidf.get(), problem.query);
                auto s_f2_stub = scoreDirectionalArm(problem, mid_st->labels, Q,
                                                     chunk_embs, G, C_stub, true, false,
                                                     tfidf.get(), problem.query);
                score_and_log("appendix_formatting", mid, "F2_plain_C", s_f2_plain,
                              phase1_cfg);
                score_and_log("appendix_formatting", mid, "F2_stub_C", s_f2_stub,
                              phase1_cfg);
            }
        }

        if (!stage_deltas_p1.empty()) {
            float sum = 0.0f;
            for (float d : stage_deltas_p1) {
                sum += d;
            }
            per_problem_delta_phase1.push_back(
                sum / static_cast<float>(stage_deltas_p1.size()));
        }
        if (!stage_deltas_p2.empty()) {
            float sum = 0.0f;
            for (float d : stage_deltas_p2) {
                sum += d;
            }
            per_problem_delta_phase2.push_back(
                sum / static_cast<float>(stage_deltas_p2.size()));
        }
        ++summary.problems_scored;
    }

    summary.phase1_h1 = summarizeH1(per_problem_delta_phase1);
    if (!per_problem_delta_phase2.empty()) {
        float sum = 0.0f;
        for (float d : per_problem_delta_phase2) {
            sum += d;
        }
        summary.phase2_mean_delta =
            sum / static_cast<float>(per_problem_delta_phase2.size());
        summary.phase2_sign_agrees_with_phase1 =
            (summary.phase1_h1.mean_delta > 0.0f && summary.phase2_mean_delta > 0.0f)
            || (summary.phase1_h1.mean_delta < 0.0f && summary.phase2_mean_delta < 0.0f)
            || (std::fabs(summary.phase1_h1.mean_delta) < kEpsilon
                && std::fabs(summary.phase2_mean_delta) < kEpsilon);
    }
    if (phase2_alpha_n > 0) {
        summary.phase2_alpha_saturation_rate =
            static_cast<float>(phase2_alpha_sat) / static_cast<float>(phase2_alpha_n);
    }
    if (!suppression_deltas.empty()) {
        float sum = 0.0f;
        for (float d : suppression_deltas) {
            sum += d;
        }
        summary.mean_suppression_delta =
            sum / static_cast<float>(suppression_deltas.size());
        if (summary.mean_suppression_delta > kDeltaMin) {
            summary.suppression_note =
                "H1 encouraging but suppression diagnostic failed";
        }
    }

    appendJsonl(jsonl,
                {{"type", "summary_h1"},
                 {"phase", "phase1_fixed_alpha"},
                 {"mean_delta", summary.phase1_h1.mean_delta},
                 {"median_delta", summary.phase1_h1.median_delta},
                 {"ci_low", summary.phase1_h1.ci_low},
                 {"ci_high", summary.phase1_h1.ci_high},
                 {"n_plus", summary.phase1_h1.signs.n_plus},
                 {"n_zero", summary.phase1_h1.signs.n_zero},
                 {"n_minus", summary.phase1_h1.signs.n_minus},
                 {"decision", summary.phase1_h1.decision},
                 {"delta_min", kDeltaMin},
                 {"mean_suppression_delta", summary.mean_suppression_delta},
                 {"suppression_note", summary.suppression_note},
                 {"phase2_mean_delta", summary.phase2_mean_delta},
                 {"phase2_alpha_saturation_rate", summary.phase2_alpha_saturation_rate},
                 {"phase2_sign_agrees", summary.phase2_sign_agrees_with_phase1}});

    if (!options.cache_path.empty()) {
        std::string cache_err;
        cache.saveToFile(options.cache_path, &cache_err);
    }

    // Primary weights fingerprint check logged once
    appendJsonl(jsonl,
                {{"type", "weight_fingerprint"},
                 {"matched_self", primaryWeightsMatched(phase1_cfg, makePhase1Config())},
                 {"wq", phase1_cfg.wq},
                 {"wd", phase1_cfg.wd},
                 {"wt", phase1_cfg.wt},
                 {"wk", phase1_cfg.keyword_weight}});

    summary.ok = true;
    return summary;
}

} // namespace CDirectionPilot
} // namespace Thoth
