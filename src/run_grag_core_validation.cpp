/*
 * Copyright (c) 2025 Steve Meierotto
 *
 * Research-only GRAG-CORE-VALIDATION-v1 harness entry.
 * Synthetic self-test, seal verify, score-from-cache, embed plan preparation.
 * Live embedding generation / inference remain refused without separate auth.
 *
 * Licensed under the MIT License (see LICENSE in project root)
 */

#include "grag_core_validation.h"
#include "grag_core_validation_embed.h"
#include "grag_core_validation_runner.h"

#include <cstring>
#include <iostream>
#include <string>

namespace {

void printBanner() {
    std::cerr
        << "run_grag_core_validation: research-only (live embed generation not authorized)\n"
        << "  protocol: GRAG-CORE-VALIDATION-v1 (locked)\n"
        << "  library: grag_core_validation (not linked into libbasic_agent)\n"
        << "  modes: --synthetic-self-test | --verify-seal | --score-from-cache\n"
        << "         --prepare-embed-plan | --mock-embed-compat-fixture\n"
        << "         --mock-embed-progress-identity\n";
}

void printHelp() {
    std::cerr
        << "Usage:\n"
        << "  run_grag_core_validation --help\n"
        << "  run_grag_core_validation --synthetic-self-test\n"
        << "  run_grag_core_validation --verify-seal <label_seal_dir>\n"
        << "      [--corpus-chunks <path/to/chunks.jsonl>]\n"
        << "  run_grag_core_validation --score-from-cache --output-dir <dir>\n"
        << "      --synthetic-panel-fixture\n"
        << "      OR --label-seal <dir> --corpus-chunks <chunks.jsonl>\n"
        << "         --embedding-cache <cache.json>\n"
        << "  run_grag_core_validation --prepare-embed-plan\n"
        << "      --corpus-chunks <chunks.jsonl>\n"
        << "      --adjudication-packet <adjudication_packet.jsonl>\n"
        << "      --output-plan <plan.json>\n"
        << "  run_grag_core_validation --mock-embed-compat-fixture\n"
        << "  run_grag_core_validation --mock-embed-progress-identity\n"
        << "\n"
        << "Live embedding generation is refused in this binary until separately authorized.\n"
        << "\n"
        << "Exit codes:\n"
        << "  0  success\n"
        << "  1  verification / scoring failure (fail-closed)\n"
        << "  2  refused (live embed or incomplete request)\n";
}

std::string argValue(int argc, char** argv, const char* key) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], key) == 0) return argv[i + 1];
    }
    return {};
}

bool hasFlag(int argc, char** argv, const char* key) {
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], key) == 0) return true;
    }
    return false;
}

}  // namespace

int main(int argc, char** argv) {
    printBanner();

    if (argc < 2 || std::strcmp(argv[1], "--help") == 0 || std::strcmp(argv[1], "-h") == 0) {
        printHelp();
        return 2;
    }

    if (std::strcmp(argv[1], "--synthetic-self-test") == 0) {
        using namespace Thoth::GragCoreValidation;
        const auto bundle = runSyntheticPanelFFixture(
            kOfficialBootstrapSeed, kSyntheticSelfTestReplicates);
        std::string official_err;
        if (requireOfficialStatisticalConfig(kOfficialBootstrapSeed, kSyntheticSelfTestReplicates,
                                             &official_err)) {
            std::cerr << "ERROR: synthetic self-test must not satisfy official config\n";
            return 1;
        }
        (void)official_err;
        std::cout << panelFEvalBundleToJson(bundle).dump(2) << '\n';
        std::cerr << "synthetic-self-test: OK\n";
        return 0;
    }

    if (std::strcmp(argv[1], "--verify-seal") == 0) {
        if (argc < 3) {
            std::cerr << "ERROR: --verify-seal requires <label_seal_dir>\n";
            return 2;
        }
        const std::string corpus_chunks = argValue(argc, argv, "--corpus-chunks");
        Thoth::GragCoreValidation::SealPins pins;
        std::string err;
        if (!Thoth::GragCoreValidation::verifyLabelSealLayout(argv[2], corpus_chunks, &pins,
                                                             &err)) {
            std::cerr << "ERROR: seal verify failed: " << err << '\n';
            return 1;
        }
        std::cout << "{\"label_freeze_id\":\"" << pins.label_freeze_id << "\"}\n";
        std::cerr << "verify-seal: OK\n";
        return 0;
    }

    if (std::strcmp(argv[1], "--score-from-cache") == 0) {
        using namespace Thoth::GragCoreValidation;
        ScoreFromCacheConfig cfg;
        cfg.output_dir = argValue(argc, argv, "--output-dir");
        cfg.label_seal_dir = argValue(argc, argv, "--label-seal");
        cfg.corpus_chunks_path = argValue(argc, argv, "--corpus-chunks");
        cfg.embedding_cache_path = argValue(argc, argv, "--embedding-cache");
        cfg.synthetic_panel_fixture = hasFlag(argc, argv, "--synthetic-panel-fixture");
        cfg.require_official_stats = true;
        cfg.bootstrap_seed = kOfficialBootstrapSeed;
        cfg.bootstrap_replicates = kOfficialBootstrapReplicates;
        cfg.enforce_corpus_sha_pin = !cfg.synthetic_panel_fixture;
        if (cfg.output_dir.empty()) {
            std::cerr << "ERROR: --score-from-cache requires --output-dir\n";
            return 2;
        }
        if (!cfg.synthetic_panel_fixture &&
            (cfg.label_seal_dir.empty() || cfg.corpus_chunks_path.empty() ||
             cfg.embedding_cache_path.empty())) {
            std::cerr << "ERROR: missing sealed score-from-cache inputs\n";
            return 2;
        }
        if (hasFlag(argc, argv, "--embed") || hasFlag(argc, argv, "--live-embed") ||
            hasFlag(argc, argv, "--allow-live-embed")) {
            std::string live_err;
            refuseLiveEmbedding(&live_err);
            std::cerr << "ERROR: " << live_err << '\n';
            return 2;
        }
        ScoreFromCacheResult result;
        std::string err;
        if (!runScoreFromCache(cfg, &result, &err)) {
            std::cerr << "ERROR: score-from-cache failed: " << err << '\n';
            return 1;
        }
        if (!writeScoreFromCachePackage(result, cfg.output_dir, &err)) {
            std::cerr << "ERROR: package write failed: " << err << '\n';
            return 1;
        }
        std::cout << "{\"synthetic_fixture\":"
                  << (result.synthetic_fixture ? "true" : "false")
                  << ",\"official_benchmark_result\":"
                  << (result.official_benchmark_result ? "true" : "false")
                  << ",\"output_dir\":\"" << cfg.output_dir << "\"}\n";
        std::cerr << "score-from-cache: OK\n";
        return 0;
    }

    if (std::strcmp(argv[1], "--prepare-embed-plan") == 0) {
        using namespace Thoth::GragCoreValidation;
        const std::string corpus = argValue(argc, argv, "--corpus-chunks");
        const std::string packet = argValue(argc, argv, "--adjudication-packet");
        const std::string out_plan = argValue(argc, argv, "--output-plan");
        if (corpus.empty() || packet.empty() || out_plan.empty()) {
            std::cerr << "ERROR: --prepare-embed-plan requires --corpus-chunks, "
                         "--adjudication-packet, --output-plan\n";
            return 2;
        }
        EmbedModelIdentity model;
        model.model_file_sha256 = kObservedNomicGgufSha256;
        model.apply_nomic_task_prefixes = false;  // production semantics
        EmbedGenerationPlan plan;
        std::string err;
        if (!buildPanelFEmbedGenerationPlan(corpus, packet, model, &plan, &err)) {
            std::cerr << "ERROR: prepare-embed-plan failed: " << err << '\n';
            return 1;
        }
        if (!writeEmbedGenerationPlan(plan, out_plan, &err)) {
            std::cerr << "ERROR: write plan failed: " << err << '\n';
            return 1;
        }
        const auto est = estimateEmbedWorkload(plan);
        std::cout << "{\n"
                  << "  \"n_unique_generation_calls\": " << plan.n_unique_generation_calls << ",\n"
                  << "  \"n_materialized_ids\": " << plan.inputs.size() << ",\n"
                  << "  \"batches_at_10\": " << est.batches_at_10 << ",\n"
                  << "  \"vector_payload_mb\": " << est.vector_payload_mb << ",\n"
                  << "  \"approx_json_cache_mb\": " << est.approx_json_cache_mb << ",\n"
                  << "  \"apply_nomic_task_prefixes\": "
                  << (plan.model.apply_nomic_task_prefixes ? "true" : "false") << ",\n"
                  << "  \"model_file_sha256\": \"" << plan.model.model_file_sha256 << "\",\n"
                  << "  \"output_plan\": \"" << out_plan << "\"\n"
                  << "}\n";
        std::cerr << "prepare-embed-plan: OK (no embeddings generated)\n";
        return 0;
    }

    if (std::strcmp(argv[1], "--mock-embed-compat-fixture") == 0) {
        std::string err;
        if (!Thoth::GragCoreValidation::runMockEmbedFreezeCompatibilityFixture(&err)) {
            std::cerr << "ERROR: mock embed compat failed: " << err << '\n';
            return 1;
        }
        std::cout << "{\"mock_embed_compat\":true}\n";
        std::cerr << "mock-embed-compat-fixture: OK\n";
        return 0;
    }

    if (std::strcmp(argv[1], "--mock-embed-progress-identity") == 0) {
        std::string err;
        if (!Thoth::GragCoreValidation::runMockEmbedProgressIdentityFixture(&err)) {
            std::cerr << "ERROR: mock embed progress identity failed: " << err << '\n';
            return 1;
        }
        std::cout << "{\"mock_embed_progress_identity\":true}\n";
        std::cerr << "mock-embed-progress-identity: OK\n";
        return 0;
    }

    // Explicit refusal of live embed generation entrypoints.
    if (hasFlag(argc, argv, "--allow-live-embed") || hasFlag(argc, argv, "--generate-embeddings") ||
        std::strcmp(argv[1], "--embed-from-plan") == 0) {
        std::string live_err;
        Thoth::GragCoreValidation::refuseLiveEmbedding(&live_err);
        std::cerr << "ERROR: " << live_err
                  << "\n       Real embedding generation requires separate owner authorization.\n";
        return 2;
    }

    std::string live_err;
    Thoth::GragCoreValidation::refuseLiveEmbedding(&live_err);
    std::cerr << "ERROR: refusing arguments — " << live_err << '\n'
              << "       See --help for supported modes.\n";
    return 2;
}
