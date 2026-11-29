/*
 * Copyright (c) 2026 Steve Meierotto
 *
 * Thoth — GRAG C-direction offline pilot CLI (protocol v1.0)
 *
 * Default: fixture integrity + transition checks only.
 * Full embed/score experiment requires explicit --execute.
 *
 * Licensed under the MIT License (see LICENSE in project root)
 */

#include "../include/c_direction_pilot.h"
#include "../include/c_direction_pilot_execute.h"
#include "../include/config.h"
#include "../include/embedding_engine.h"
#include "../include/inference_backend_probe.h"
#include "../include/json.hpp"

#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace {

void printUsage() {
    std::cerr
        << "Usage:\n"
        << "  run_c_direction_ablation [--fixtures DIR] [--verify-only]\n"
        << "  run_c_direction_ablation --execute --output PATH.jsonl\n"
        << "      [--fixtures DIR] [--cache PATH.json] [--mock-hash-dim N]\n"
        << "  run_c_direction_ablation --recompute-stats FROM.jsonl --stats-output TO.json\n"
        << "\n"
        << "Default (--verify-only): verify locked fixture manifest + stage transitions.\n"
        << "Does not embed or score.\n"
        << "\n"
        << "--execute: acquire embeddings (Nomic External by default), score all arms,\n"
        << "  write JSONL + H1 summary. Use --mock-hash-dim for offline smoke only.\n"
        << "\n"
        << "--recompute-stats: rebuild H1 aggregate (incl. repaired bootstrap CI) from an\n"
        << "  existing JSONL's h1_stage_delta rows. Does not embed, score, or modify FROM.\n";
}

int runVerifyOnly(const std::string& fixtures) {
    std::string err;
    if (!Thoth::CDirectionPilot::verifyManifestIntegrity(fixtures, &err)) {
        std::cerr << "FAIL manifest: " << err << "\n";
        return 1;
    }
    std::cout << "PASS: fixture manifest integrity ("
              << Thoth::CDirectionPilot::kProtocolId << ")\n";

    const auto manifest = Thoth::CDirectionPilot::loadManifest(fixtures, &err);
    if (!err.empty()) {
        std::cerr << "FAIL load manifest: " << err << "\n";
        return 1;
    }
    for (const auto& e : manifest.problems) {
        err.clear();
        const std::string path = fixtures + "/" + e.file;
        const auto problem = Thoth::CDirectionPilot::loadProblemFile(path, &err);
        if (!err.empty() || problem.problem_id.empty()) {
            std::cerr << "FAIL load " << e.file << ": " << err << "\n";
            return 1;
        }
        if (!Thoth::CDirectionPilot::validateStageTransitions(problem, &err)) {
            std::cerr << "FAIL transitions " << e.file << ": " << err << "\n";
            return 1;
        }
        const auto h1 = Thoth::CDirectionPilot::h1EligibleStages(problem);
        for (const auto* st : h1) {
            if (st->h3_geometry_only) {
                std::cerr << "FAIL: geometry-only stage marked h1_eligible in "
                          << e.file << "\n";
                return 1;
            }
        }
        std::cout << "PASS: transitions " << problem.problem_id
                  << " h1_stages=" << h1.size() << "\n";
    }

    std::cout << "C-direction pilot verify-only complete. No embeds/scores run.\n";
    return 0;
}

int runRecomputeStats(const std::string& from_jsonl, const std::string& stats_output) {
    std::ifstream in(from_jsonl);
    if (!in) {
        std::cerr << "ERROR: cannot open " << from_jsonl << "\n";
        return 1;
    }

    nlohmann::json original_summary;
    std::map<std::string, std::vector<float>> per_problem;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) {
            continue;
        }
        nlohmann::json row = nlohmann::json::parse(line);
        if (row.value("type", "") == "summary_h1") {
            original_summary = row;
        }
        if (row.value("type", "") == "h1_stage_delta"
            && row.value("phase", "") == "phase1_fixed_alpha") {
            per_problem[row.at("problem_id").get<std::string>()].push_back(
                row.at("delta").get<float>());
        }
    }
    if (per_problem.empty()) {
        std::cerr << "ERROR: no phase1 h1_stage_delta rows in " << from_jsonl << "\n";
        return 1;
    }

    std::vector<float> means;
    nlohmann::json per_problem_json = nlohmann::json::array();
    for (const auto& kv : per_problem) {
        float sum = 0.0f;
        for (float d : kv.second) {
            sum += d;
        }
        const float mean = sum / static_cast<float>(kv.second.size());
        means.push_back(mean);
        per_problem_json.push_back({
            {"problem_id", kv.first},
            {"stage_deltas", kv.second},
            {"mean_delta", mean},
        });
    }

    const auto corrected = Thoth::CDirectionPilot::summarizeH1(
        means, Thoth::CDirectionPilot::kDeltaMin, Thoth::CDirectionPilot::kEpsilon,
        Thoth::CDirectionPilot::kBootstrapReplicates, 42u);

    nlohmann::json out = {
        {"type", "corrected_h1_stats"},
        {"protocol_id", Thoth::CDirectionPilot::kProtocolId},
        {"source_jsonl", from_jsonl},
        {"note",
         "H1 aggregate recomputed from preserved h1_stage_delta rows with mt19937 "
         "bootstrap; original JSONL was not modified."},
        {"bootstrap",
         {{"engine", "std::mt19937 + uniform_int_distribution"},
          {"seed", 42},
          {"replicates", Thoth::CDirectionPilot::kBootstrapReplicates}}},
        {"per_problem", per_problem_json},
        {"corrected",
         {{"mean_delta", corrected.mean_delta},
          {"median_delta", corrected.median_delta},
          {"ci_low", corrected.ci_low},
          {"ci_high", corrected.ci_high},
          {"n_plus", corrected.signs.n_plus},
          {"n_zero", corrected.signs.n_zero},
          {"n_minus", corrected.signs.n_minus},
          {"decision", corrected.decision},
          {"delta_min", Thoth::CDirectionPilot::kDeltaMin}}},
    };
    if (!original_summary.is_null()) {
        out["original_summary_h1"] = original_summary;
        out["ci_repair"] = {
            {"original_ci_low", original_summary.value("ci_low", 0.0f)},
            {"original_ci_high", original_summary.value("ci_high", 0.0f)},
            {"corrected_ci_low", corrected.ci_low},
            {"corrected_ci_high", corrected.ci_high},
            {"original_ci_collapsed",
             original_summary.contains("ci_low") && original_summary.contains("ci_high")
                 && std::fabs(original_summary["ci_low"].get<float>()
                              - original_summary["ci_high"].get<float>())
                     < 1e-9f},
        };
    }

    std::ofstream ofs(stats_output);
    if (!ofs) {
        std::cerr << "ERROR: cannot write " << stats_output << "\n";
        return 1;
    }
    ofs << out.dump(2) << "\n";

    std::cout << "Recomputed H1 stats from " << from_jsonl << "\n"
              << "  problems: " << means.size() << "\n"
              << "  mean_delta: " << corrected.mean_delta << "\n"
              << "  median_delta: " << corrected.median_delta << "\n"
              << "  corrected CI: [" << corrected.ci_low << ", " << corrected.ci_high
              << "]\n"
              << "  signs +/-/0: " << corrected.signs.n_plus << "/"
              << corrected.signs.n_minus << "/" << corrected.signs.n_zero << "\n"
              << "  decision: " << corrected.decision << "\n"
              << "  wrote: " << stats_output << "\n";
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    std::string fixtures = "tests/fixtures/grag_c_direction";
    bool verify_only = true;
    bool execute = false;
    bool recompute_stats = false;
    std::string output_jsonl;
    std::string cache_path;
    std::string recompute_from;
    std::string stats_output;
    int mock_hash_dim = 0; // >0 selects HashEmbedProvider (tests/smoke only)

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--fixtures" && i + 1 < argc) {
            fixtures = argv[++i];
        } else if (a == "--verify-only") {
            verify_only = true;
        } else if (a == "--execute") {
            execute = true;
            verify_only = false;
        } else if (a == "--recompute-stats" && i + 1 < argc) {
            recompute_stats = true;
            verify_only = false;
            recompute_from = argv[++i];
        } else if (a == "--stats-output" && i + 1 < argc) {
            stats_output = argv[++i];
        } else if (a == "--output" && i + 1 < argc) {
            output_jsonl = argv[++i];
        } else if (a == "--cache" && i + 1 < argc) {
            cache_path = argv[++i];
        } else if (a == "--mock-hash-dim" && i + 1 < argc) {
            mock_hash_dim = std::stoi(argv[++i]);
        } else if (a == "-h" || a == "--help") {
            printUsage();
            return 0;
        } else {
            std::cerr << "Unknown argument: " << a << "\n";
            printUsage();
            return 2;
        }
    }

    if (recompute_stats) {
        if (stats_output.empty()) {
            std::cerr << "ERROR: --recompute-stats requires --stats-output PATH.json\n";
            return 2;
        }
        return runRecomputeStats(recompute_from, stats_output);
    }

    if (!execute || verify_only) {
        return runVerifyOnly(fixtures);
    }

    if (output_jsonl.empty()) {
        std::cerr << "ERROR: --execute requires --output PATH.jsonl\n";
        printUsage();
        return 2;
    }

    Thoth::CDirectionPilot::ExecuteOptions opts;
    opts.fixture_dir = fixtures;
    opts.output_jsonl = output_jsonl;
    opts.cache_path = cache_path;
    opts.verify_manifest = true;
    opts.run_phase1 = true;
    opts.run_phase2 = true;
    opts.run_formatting_appendix = true;

    std::unique_ptr<Thoth::CDirectionPilot::EmbedProvider> provider;
    std::unique_ptr<EmbeddingEngine> engine;
    Config config;

    if (mock_hash_dim > 0) {
        provider = std::make_unique<Thoth::CDirectionPilot::HashEmbedProvider>(
            mock_hash_dim);
        std::cout << "WARN: using HashEmbedProvider dim=" << mock_hash_dim
                  << " (not a protocol pilot result)\n";
    } else {
        auto snap = Thoth::probeInferenceBackend();
        if (!snap.reachable) {
            std::cerr << "ERROR: inference/embed backend not reachable"
                      << (snap.backend_name.empty() ? "" : (" (" + snap.backend_name + ")"))
                      << ". "
                      << (snap.error.empty() ? "" : snap.error + " ")
                      << "Start llama-server embed endpoint, or pass --mock-hash-dim N "
                         "for offline smoke only.\n";
            return 1;
        }
        engine = std::make_unique<EmbeddingEngine>(EmbeddingEngine::Method::External,
                                                   &config);
        provider =
            std::make_unique<Thoth::CDirectionPilot::EngineEmbedProvider>(engine.get());
        std::cout << "Using External embed backend model=" << engine->getModelName()
                  << " dim=" << engine->getDimension() << "\n";
    }

    const auto summary =
        Thoth::CDirectionPilot::runPilotExecute(*provider, opts, {});
    if (!summary.ok) {
        std::cerr << "ERROR: execute failed: " << summary.error << "\n";
        return 1;
    }

    std::cout << "C-direction pilot execute complete.\n"
              << "  protocol: " << Thoth::CDirectionPilot::kProtocolId << "\n"
              << "  backend: " << summary.backend << "\n"
              << "  problems: " << summary.problems_scored << "\n"
              << "  arm_rows: " << summary.arm_rows_written << "\n"
              << "  H1 mean_delta: " << summary.phase1_h1.mean_delta << "\n"
              << "  H1 CI: [" << summary.phase1_h1.ci_low << ", "
              << summary.phase1_h1.ci_high << "]\n"
              << "  H1 decision: " << summary.phase1_h1.decision << "\n"
              << "  signs +/-/0: " << summary.phase1_h1.signs.n_plus << "/"
              << summary.phase1_h1.signs.n_minus << "/"
              << summary.phase1_h1.signs.n_zero << "\n"
              << "  phase2 mean_delta: " << summary.phase2_mean_delta
              << " alpha_sat=" << summary.phase2_alpha_saturation_rate
              << " sign_agrees=" << (summary.phase2_sign_agrees_with_phase1 ? "yes" : "no")
              << "\n"
              << "  mean_suppression_delta: " << summary.mean_suppression_delta << "\n";
    if (!summary.suppression_note.empty()) {
        std::cout << "  note: " << summary.suppression_note << "\n";
    }
    std::cout << "  jsonl: " << output_jsonl << "\n";
    return 0;
}
