/*
 * Copyright (c) 2025 Steve Meierotto
 *
 * Research-only GRAG-CORE-VALIDATION-v1 harness entry (scaffold).
 * Does not embed, construct corpora, or execute Panel F benchmarks.
 *
 * Exit status is never a validation outcome: this binary refuses to run
 * incomplete experimental work and exits non-zero so CI/operators cannot
 * treat scaffold success as SUPPORT/NULL/FAIL adjudication.
 *
 * Licensed under the MIT License (see LICENSE in project root)
 */

#include "grag_core_validation.h"

#include <cstring>
#include <iostream>
#include <string>

namespace {

bool looksLikeExecutionRequest(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        if (!a) continue;
        if (std::strcmp(a, "--help") == 0 || std::strcmp(a, "-h") == 0) {
            continue;
        }
        // Any other flag/path is treated as an attempted incomplete run.
        return true;
    }
    return false;
}

void printBanner() {
    std::cerr
        << "run_grag_core_validation: research-only SCAFFOLD (incomplete)\n"
        << "  protocol: GRAG-CORE-VALIDATION-v1 (locked)\n"
        << "  Panel F / embed / live benchmark execution: NOT AVAILABLE\n"
        << "  library: grag_core_validation (not linked into libbasic_agent)\n"
        << "  arms declared: "
        << Thoth::GragCoreValidation::armName(Thoth::GragCoreValidation::Arm::A0)
        << '/' << Thoth::GragCoreValidation::armName(Thoth::GragCoreValidation::Arm::A1)
        << '/' << Thoth::GragCoreValidation::armName(Thoth::GragCoreValidation::Arm::A2)
        << '\n'
        << "  This process does NOT execute validation and does NOT report\n"
        << "  SUPPORT / NULL / CAUTION / FAIL / INCONCLUSIVE outcomes.\n";
}

}  // namespace

int main(int argc, char** argv) {
    printBanner();

    if (argc >= 2 && (std::strcmp(argv[1], "--help") == 0 || std::strcmp(argv[1], "-h") == 0)) {
        std::cerr
            << "Usage: run_grag_core_validation [--help]\n"
            << "  Scaffold only. Exit code 2 = not a validation result.\n";
        return 2;
    }

    if (looksLikeExecutionRequest(argc, argv)) {
        std::cerr
            << "ERROR: refusing arguments — incomplete harness cannot run\n"
            << "       Panel F / corpus / embedding / benchmark work.\n";
        return 2;
    }

    std::cerr << "EXIT 2: scaffold only; no validation was performed.\n";
    return 2;
}
