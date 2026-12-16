/*
 * Copyright (c) 2025 Steve Meierotto
 *
 * Research-only GRAG-CORE-VALIDATION-v1 harness entry.
 * Synthetic self-test, seal verify, and score-from-cache (frozen vectors only).
 * Live embedding generation / inference remain refused.
 *
 * Licensed under the MIT License (see LICENSE in project root)
 */

#include "grag_core_validation.h"
#include "grag_core_validation_runner.h"

#include <cstring>
#include <iostream>
#include <string>

namespace {

void printBanner() {
    std::cerr
        << "run_grag_core_validation: research-only (no live embedding generation)\n"
        << "  protocol: GRAG-CORE-VALIDATION-v1 (locked)\n"
        << "  library: grag_core_validation (not linked into libbasic_agent)\n"
        << "  modes: --synthetic-self-test | --verify-seal | --score-from-cache\n"
        << "  live embed generation: REFUSED\n";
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
        << "\n"
        << "  --score-from-cache with --synthetic-panel-fixture exercises official\n"
        << "  statistical config (B=20000, seed=20261216) on synthetic data only;\n"
        << "  artifacts are tagged official_benchmark_result=false.\n"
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
        const auto j = panelFEvalBundleToJson(bundle);
        std::cout << j.dump(2) << '\n';
        if (bundle.primary_units.size() != 4 || bundle.m_interf_safeguard_units.size() != 1) {
            std::cerr << "ERROR: unexpected miniature fixture unit counts\n";
            return 1;
        }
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
        std::cout << "{\n"
                  << "  \"label_freeze_id\": \"" << pins.label_freeze_id << "\",\n"
                  << "  \"evidence_key_sha256\": \"" << pins.evidence_key_sha256 << "\",\n"
                  << "  \"protocol_sha256\": \"" << pins.protocol_sha256 << "\",\n"
                  << "  \"eligibility_addendum_sha256\": \"" << pins.eligibility_addendum_sha256
                  << "\",\n"
                  << "  \"corpus_chunks_sha256\": \"" << pins.corpus_chunks_sha256 << "\",\n"
                  << "  \"corpus_freeze_id\": \"" << pins.corpus_freeze_id << "\"\n"
                  << "}\n";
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
            std::cerr << "ERROR: real score-from-cache requires --label-seal, "
                         "--corpus-chunks, --embedding-cache\n"
                      << "       (or use --synthetic-panel-fixture)\n";
            return 2;
        }

        // Refuse any attempt to request live embedding generation flags.
        if (hasFlag(argc, argv, "--embed") || hasFlag(argc, argv, "--live-embed")) {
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

        std::cout << "{\n"
                  << "  \"synthetic_fixture\": " << (result.synthetic_fixture ? "true" : "false")
                  << ",\n"
                  << "  \"official_statistical_config\": "
                  << (result.official_statistical_config ? "true" : "false") << ",\n"
                  << "  \"official_benchmark_result\": "
                  << (result.official_benchmark_result ? "true" : "false") << ",\n"
                  << "  \"n_cases\": " << result.cases.size() << ",\n"
                  << "  \"n_primary_units\": " << result.primary_units.size() << ",\n"
                  << "  \"n_m_interf_units\": " << result.m_interf_units.size() << ",\n"
                  << "  \"bootstrap_replicates\": " << result.primary_draw_plan.replicates << ",\n"
                  << "  \"package_content_fingerprint\": \"" << result.package_content_fingerprint
                  << "\",\n"
                  << "  \"output_dir\": \"" << cfg.output_dir << "\"\n"
                  << "}\n";
        std::cerr << "score-from-cache: OK\n";
        return 0;
    }

    std::string live_err;
    Thoth::GragCoreValidation::refuseLiveEmbedding(&live_err);
    std::cerr << "ERROR: refusing arguments — " << live_err << '\n'
              << "       See --help for supported modes.\n";
    return 2;
}
