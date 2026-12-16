/*
 * Copyright (c) 2025 Steve Meierotto
 *
 * Research-only GRAG-CORE-VALIDATION-v1 harness entry.
 * Synthetic self-test and seal pin verification only.
 * Live embeddings / Panel F scoring execution remain refused.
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
        << "run_grag_core_validation: research-only (no live Panel F execution)\n"
        << "  protocol: GRAG-CORE-VALIDATION-v1 (locked)\n"
        << "  library: grag_core_validation (not linked into libbasic_agent)\n"
        << "  modes: --synthetic-self-test | --verify-seal <label_seal_dir>\n"
        << "         [--corpus-chunks <chunks.jsonl>]\n"
        << "  live embed / full benchmark: REFUSED\n";
}

void printHelp() {
    std::cerr
        << "Usage:\n"
        << "  run_grag_core_validation --help\n"
        << "  run_grag_core_validation --synthetic-self-test\n"
        << "  run_grag_core_validation --verify-seal <label_seal_dir>\n"
        << "      [--corpus-chunks <path/to/chunks.jsonl>]\n"
        << "\n"
        << "Exit codes:\n"
        << "  0  synthetic self-test or seal verify succeeded\n"
        << "  1  verification / self-test failure\n"
        << "  2  refused (live execution or incomplete request)\n";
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
        // Explicit non-official B: synthetic self-test only. Acceptance paths must
        // call requireOfficialStatisticalConfig(seed, B) and refuse B≠20000.
        const auto bundle = runSyntheticPanelFFixture(
            Thoth::GragCoreValidation::kOfficialBootstrapSeed,
            Thoth::GragCoreValidation::kSyntheticSelfTestReplicates);
        std::string official_err;
        if (Thoth::GragCoreValidation::requireOfficialStatisticalConfig(
                Thoth::GragCoreValidation::kOfficialBootstrapSeed,
                Thoth::GragCoreValidation::kSyntheticSelfTestReplicates, &official_err)) {
            std::cerr << "ERROR: synthetic self-test must not satisfy official config\n";
            return 1;
        }
        (void)official_err;
        const auto j = panelFEvalBundleToJson(bundle);
        std::cout << j.dump(2) << '\n';

        if (bundle.primary_units.size() != 4) {
            // AMB pair + UNA safeguard + GCE pair + REQ singleton = 4 units
            std::cerr << "ERROR: expected 4 synthetic primary units, got "
                      << bundle.primary_units.size() << '\n';
            return 1;
        }
        if (bundle.m_interf_safeguard_units.size() != 1) {
            std::cerr << "ERROR: expected 1 synthetic M-INTERF safeguard unit\n";
            return 1;
        }
        bool found_unscored = false;
        for (const auto& row : bundle.per_case) {
            if (row.blind_id == "S-DIST-018") {
                found_unscored = true;
                if (row.metrics_defined) {
                    std::cerr << "ERROR: unscored control must leave metrics undefined\n";
                    return 1;
                }
            }
        }
        if (!found_unscored) {
            std::cerr << "ERROR: missing unscored control rows\n";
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
        std::string corpus_chunks;
        for (int i = 3; i + 1 < argc; ++i) {
            if (std::strcmp(argv[i], "--corpus-chunks") == 0) {
                corpus_chunks = argv[++i];
            }
        }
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

    // Any other argument path is treated as attempted live / incomplete execution.
    std::string live_err;
    Thoth::GragCoreValidation::refuseLiveEmbedding(&live_err);
    std::cerr << "ERROR: refusing arguments — " << live_err << '\n'
              << "       Use --synthetic-self-test or --verify-seal only.\n";
    return 2;
}
