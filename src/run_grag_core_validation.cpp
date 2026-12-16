/*
 * Copyright (c) 2025 Steve Meierotto
 *
 * Research-only GRAG-CORE-VALIDATION-v1 harness entry.
 * Synthetic self-test, seal verify, score-from-cache, embed plan preparation,
 * research runtime verification, and authorized synthetic live probes.
 * Panel F live embedding generation remains separately gated.
 *
 * Licensed under the MIT License (see LICENSE in project root)
 */

#include "grag_core_validation.h"
#include "grag_core_validation_embed.h"
#include "grag_core_validation_runner.h"

#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>

namespace {

void printBanner() {
    std::cerr
        << "run_grag_core_validation: research-only harness\n"
        << "  protocol: GRAG-CORE-VALIDATION-v1 (locked)\n"
        << "  library: grag_core_validation (not linked into libbasic_agent)\n"
        << "  research embed default: " << Thoth::GragCoreValidation::kResearchEmbedBaseUrlDefault
        << "\n"
        << "  modes: --synthetic-self-test | --verify-seal | --score-from-cache\n"
        << "         --prepare-embed-plan | --mock-embed-compat-fixture\n"
        << "         --mock-embed-progress-identity | --research-embed-isolation-fixture\n"
        << "         --verify-research-embed-runtime | --live-embed-synthetic-probe\n"
        << "         --mock-embed-from-plan-rehydrate\n"
        << "         --embed-from-plan (--use-mock-embed OR --authorize-research-live-embed;\n"
        << "          Panel F live additionally requires --authorize-panel-f-live-embed)\n";
}

void printHelp() {
    std::cerr
        << "Usage:\n"
        << "  run_grag_core_validation --help\n"
        << "  run_grag_core_validation --synthetic-self-test\n"
        << "  run_grag_core_validation --verify-seal <label_seal_dir>\n"
        << "  run_grag_core_validation --score-from-cache --output-dir <dir> ...\n"
        << "  run_grag_core_validation --prepare-embed-plan ...\n"
        << "  run_grag_core_validation --mock-embed-compat-fixture\n"
        << "  run_grag_core_validation --mock-embed-progress-identity\n"
        << "  run_grag_core_validation --research-embed-isolation-fixture\n"
        << "  run_grag_core_validation --verify-research-embed-runtime\n"
        << "      --embed-base-url http://127.0.0.1:8083\n"
        << "      --attested-n-batch 2048 --attested-n-ubatch 2048\n"
        << "      --attested-model-sha256 <gguf-sha>\n"
        << "      --attested-image-digest sha256:823b6f...\n"
        << "      --attested-pooling mean --attested-normalization l2\n"
        << "      --attested-embd-normalize-2 --attested-prefixes-off\n"
        << "      --attested-container-name thoth-gcv-embed-research\n"
        << "      --declared-n-ctx 2048 --declared-n-ubatch 2048\n"
        << "      --output-runtime-identity <runtime.json>\n"
        << "  run_grag_core_validation --live-embed-synthetic-probe\n"
        << "      --authorize-research-live-embed\n"
        << "      --embed-base-url http://127.0.0.1:8083\n"
        << "      --runtime-identity <runtime.json>\n"
        << "  run_grag_core_validation --mock-embed-from-plan-rehydrate\n"
        << "  run_grag_core_validation --embed-from-plan --use-mock-embed\n"
        << "      --plan <plan.json> --corpus-chunks <chunks.jsonl>\n"
        << "      --adjudication-packet <packet.jsonl>\n"
        << "      --progress <progress.jsonl> --output-cache <cache.json>\n"
        << "  run_grag_core_validation --embed-from-plan\n"
        << "      --authorize-research-live-embed\n"
        << "      --plan <plan.json> --corpus-chunks <chunks.jsonl>\n"
        << "      --adjudication-packet <packet.jsonl>\n"
        << "      --progress <progress.jsonl> --output-cache <cache.json>\n"
        << "      --embed-base-url http://127.0.0.1:8083\n"
        << "      --runtime-identity <runtime.json>\n"
        << "      [--authorize-panel-f-live-embed]  # NOT authorized in this phase\n"
        << "\n"
        << "Never uses THOTH_EMBED_BASE_URL / production :8081 / Ollama.\n"
        << "\n"
        << "Exit codes:\n"
        << "  0  success\n"
        << "  1  verification / scoring failure (fail-closed)\n"
        << "  2  refused (unauthorized / incomplete request)\n";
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

int parseIntArg(int argc, char** argv, const char* key, int default_value) {
    const std::string v = argValue(argc, argv, key);
    if (v.empty()) return default_value;
    return std::atoi(v.c_str());
}

}  // namespace

int main(int argc, char** argv) {
    printBanner();

    if (argc < 2 || std::strcmp(argv[1], "--help") == 0 || std::strcmp(argv[1], "-h") == 0) {
        printHelp();
        return 2;
    }

    // Hard refuse accidental env-based production embed selection for live modes.
    if (hasFlag(argc, argv, "--authorize-research-live-embed") ||
        std::strcmp(argv[1], "--verify-research-embed-runtime") == 0 ||
        std::strcmp(argv[1], "--live-embed-synthetic-probe") == 0 ||
        std::strcmp(argv[1], "--embed-from-plan") == 0) {
        if (std::getenv("THOTH_INFERENCE_BACKEND") != nullptr) {
            const char* be = std::getenv("THOTH_INFERENCE_BACKEND");
            if (be && std::string(be) == "ollama") {
                std::cerr << "ERROR: refusing research live path while "
                             "THOTH_INFERENCE_BACKEND=ollama\n";
                return 2;
            }
        }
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
        model.apply_nomic_task_prefixes = false;
        model.llama_n_ctx = parseIntArg(argc, argv, "--declared-n-ctx", kResearchRequiredNCtx);
        model.llama_n_ubatch =
            parseIntArg(argc, argv, "--declared-n-ubatch", kResearchRequiredNUbatch);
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
                  << "  \"declared_llama_n_ctx\": " << plan.model.llama_n_ctx << ",\n"
                  << "  \"declared_llama_n_ubatch\": " << plan.model.llama_n_ubatch << ",\n"
                  << "  \"runtime_capacity_verified\": "
                  << (plan.model.runtime_capacity_verified ? "true" : "false") << ",\n"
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

    if (std::strcmp(argv[1], "--research-embed-isolation-fixture") == 0) {
        std::string err;
        if (!Thoth::GragCoreValidation::runResearchEmbedEndpointIsolationFixture(&err)) {
            std::cerr << "ERROR: research embed isolation failed: " << err << '\n';
            return 1;
        }
        std::cout << "{\"research_embed_isolation\":true}\n";
        std::cerr << "research-embed-isolation-fixture: OK\n";
        return 0;
    }

    if (std::strcmp(argv[1], "--mock-embed-from-plan-rehydrate") == 0) {
        std::string err;
        if (!Thoth::GragCoreValidation::runMockEmbedFromPlanRehydrateFixture(&err)) {
            std::cerr << "ERROR: mock embed-from-plan rehydrate failed: " << err << '\n';
            return 1;
        }
        std::cout << "{\"mock_embed_from_plan_rehydrate\":true}\n";
        std::cerr << "mock-embed-from-plan-rehydrate: OK\n";
        return 0;
    }

    if (std::strcmp(argv[1], "--verify-research-embed-runtime") == 0) {
        using namespace Thoth::GragCoreValidation;
        const std::string raw_url = argValue(argc, argv, "--embed-base-url");
        const std::string out_path = argValue(argc, argv, "--output-runtime-identity");
        if (raw_url.empty() || out_path.empty()) {
            std::cerr << "ERROR: requires --embed-base-url and --output-runtime-identity\n";
            return 2;
        }
        // Refuse silently using production env embed URL.
        if (const char* env_embed = std::getenv("THOTH_EMBED_BASE_URL")) {
            if (std::string(env_embed).find("8081") != std::string::npos) {
                std::cerr << "NOTE: ignoring THOTH_EMBED_BASE_URL (production); "
                             "research path uses --embed-base-url only\n";
            }
        }
        EmbedRuntimeAttestation att;
        att.attested_llama_n_batch = parseIntArg(argc, argv, "--attested-n-batch", 0);
        att.attested_llama_n_ubatch = parseIntArg(argc, argv, "--attested-n-ubatch", 0);
        att.attested_model_file_sha256 = argValue(argc, argv, "--attested-model-sha256");
        att.attested_image_digest = argValue(argc, argv, "--attested-image-digest");
        att.attested_pooling = argValue(argc, argv, "--attested-pooling");
        att.attested_normalization = argValue(argc, argv, "--attested-normalization");
        att.attested_container_name = argValue(argc, argv, "--attested-container-name");
        att.attested_embd_normalize_2 = hasFlag(argc, argv, "--attested-embd-normalize-2");
        att.attested_nomic_prefixes_off = hasFlag(argc, argv, "--attested-prefixes-off");
        const int declared_ctx =
            parseIntArg(argc, argv, "--declared-n-ctx", kResearchRequiredNCtx);
        const int declared_ub =
            parseIntArg(argc, argv, "--declared-n-ubatch", kResearchRequiredNUbatch);

        EmbedRuntimeObservation obs;
        std::string err;
        if (!observeResearchEmbedRuntime(raw_url, &obs, &err)) {
            std::cerr << "ERROR: observe failed: " << err << '\n';
            return 1;
        }
        EmbedModelIdentity model;
        model.llama_n_ctx = declared_ctx;
        model.llama_n_ubatch = declared_ub;
        model.model_file_sha256 = kObservedNomicGgufSha256;
        EmbedRuntimeVerification ver;
        if (!verifyAndBindResearchEmbedRuntime(obs, att, declared_ctx, declared_ub, &ver, &model,
                                               &err)) {
            std::cerr << "ERROR: verify/bind failed: " << err << '\n';
            return 1;
        }
        if (!writeEmbedRuntimeVerification(ver, out_path, &err)) {
            std::cerr << "ERROR: write runtime identity failed: " << err << '\n';
            return 1;
        }
        std::cout << "{\"verified\":true,\"observed_n_ctx\":" << obs.observed_n_ctx
                  << ",\"observed_slots\":" << obs.observed_total_slots
                  << ",\"verified_n_ctx\":" << model.verified_llama_n_ctx
                  << ",\"verified_n_ubatch\":" << model.verified_llama_n_ubatch
                  << ",\"output\":\"" << out_path << "\"}\n";
        std::cerr << "verify-research-embed-runtime: OK\n";
        return 0;
    }

    if (std::strcmp(argv[1], "--live-embed-synthetic-probe") == 0) {
        using namespace Thoth::GragCoreValidation;
        if (!hasFlag(argc, argv, "--authorize-research-live-embed")) {
            std::cerr << "ERROR: requires --authorize-research-live-embed\n";
            return 2;
        }
        const std::string raw_url = argValue(argc, argv, "--embed-base-url");
        const std::string runtime_path = argValue(argc, argv, "--runtime-identity");
        if (raw_url.empty() || runtime_path.empty()) {
            std::cerr << "ERROR: requires --embed-base-url and --runtime-identity\n";
            return 2;
        }
        EmbedRuntimeVerification ver;
        std::string err;
        if (!loadEmbedRuntimeVerification(runtime_path, &ver, &err)) {
            std::cerr << "ERROR: load runtime identity failed: " << err << '\n';
            return 1;
        }
        if (!runLiveEmbedSyntheticProbe(raw_url, ver, &err)) {
            std::cerr << "ERROR: synthetic live probe failed: " << err << '\n';
            return 1;
        }
        std::cout << "{\"live_embed_synthetic_probe\":true,"
                     "\"max_token_target\":"
                  << kCorpusMaxTokenTarget << "}\n";
        std::cerr << "live-embed-synthetic-probe: OK\n";
        return 0;
    }

    if (std::strcmp(argv[1], "--embed-from-plan") == 0) {
        using namespace Thoth::GragCoreValidation;
        const bool use_mock = hasFlag(argc, argv, "--use-mock-embed");
        const bool auth_live = hasFlag(argc, argv, "--authorize-research-live-embed");
        if (!use_mock && !auth_live) {
            std::cerr << "ERROR: --embed-from-plan requires --use-mock-embed or "
                         "--authorize-research-live-embed\n";
            return 2;
        }
        if (use_mock && auth_live) {
            std::cerr << "ERROR: refuse combining --use-mock-embed with live authorization\n";
            return 2;
        }
        const std::string plan_path = argValue(argc, argv, "--plan");
        const std::string corpus = argValue(argc, argv, "--corpus-chunks");
        const std::string packet = argValue(argc, argv, "--adjudication-packet");
        const std::string progress_path = argValue(argc, argv, "--progress");
        const std::string cache_path = argValue(argc, argv, "--output-cache");
        if (plan_path.empty() || corpus.empty() || packet.empty() || progress_path.empty() ||
            cache_path.empty()) {
            std::cerr << "ERROR: --embed-from-plan requires --plan --corpus-chunks "
                         "--adjudication-packet --progress --output-cache\n";
            return 2;
        }

        EmbedGenerationPlan plan;
        std::string err;
        if (!loadAndRehydrateEmbedGenerationPlan(plan_path, corpus, packet, &plan, &err)) {
            std::cerr << "ERROR: rehydrate plan failed: " << err << '\n';
            return 1;
        }

        EmbedRunConfig cfg;
        cfg.progress_path = progress_path;
        cfg.output_cache_path = cache_path;
        EmbedBatchFn live_fn = nullptr;

        if (use_mock) {
            cfg.allow_live_embed = false;
            cfg.use_mock_provider = true;
        } else {
            if (!requirePanelFLiveGenerationAuthorized(
                    plan, hasFlag(argc, argv, "--authorize-panel-f-live-embed"), &err)) {
                std::cerr << "ERROR: " << err << '\n';
                return 2;
            }
            const std::string raw_url = argValue(argc, argv, "--embed-base-url");
            const std::string runtime_path = argValue(argc, argv, "--runtime-identity");
            if (raw_url.empty() || runtime_path.empty()) {
                std::cerr << "ERROR: live --embed-from-plan requires --embed-base-url and "
                             "--runtime-identity\n";
                return 2;
            }
            EmbedRuntimeVerification ver_file;
            if (!loadEmbedRuntimeVerification(runtime_path, &ver_file, &err)) {
                std::cerr << "ERROR: runtime identity: " << err << '\n';
                return 1;
            }
            EmbedRuntimeObservation fresh;
            if (!observeResearchEmbedRuntime(raw_url, &fresh, &err)) {
                std::cerr << "ERROR: re-observe failed: " << err << '\n';
                return 1;
            }
            plan.model.llama_n_ctx = ver_file.declared_llama_n_ctx;
            plan.model.llama_n_ubatch = ver_file.declared_llama_n_ubatch;
            EmbedRuntimeVerification ver;
            if (!verifyAndBindResearchEmbedRuntime(fresh, ver_file.attestation,
                                                   ver_file.declared_llama_n_ctx,
                                                   ver_file.declared_llama_n_ubatch, &ver,
                                                   &plan.model, &err)) {
                std::cerr << "ERROR: re-bind failed: " << err << '\n';
                return 1;
            }
            cfg.allow_live_embed = true;
            cfg.use_mock_provider = false;
            live_fn = makeLlamaServerEmbedBatchFn(raw_url, plan.model.model_name);
        }

        EmbeddingCacheDocument cache;
        if (!runEmbedGeneration(plan, cfg, &cache, &err, live_fn)) {
            std::cerr << "ERROR: embed-from-plan failed: " << err << '\n';
            return 1;
        }
        std::cout << "{\"embed_from_plan\":true,\"use_mock_embed\":"
                  << (use_mock ? "true" : "false")
                  << ",\"n_manifest\":" << cache.manifest.size()
                  << ",\"n_unique\":" << plan.n_unique_generation_calls
                  << ",\"content_fingerprint\":\"" << cache.content_fingerprint << "\"}\n";
        std::cerr << "embed-from-plan: OK\n";
        return 0;
    }

    // Legacy unauthorized live flags.
    if (hasFlag(argc, argv, "--allow-live-embed") || hasFlag(argc, argv, "--generate-embeddings")) {
        std::string live_err;
        Thoth::GragCoreValidation::refuseLiveEmbedding(&live_err);
        std::cerr << "ERROR: " << live_err
                  << "\n       Use --authorize-research-live-embed with an explicit mode.\n";
        return 2;
    }

    std::string live_err;
    Thoth::GragCoreValidation::refuseLiveEmbedding(&live_err);
    std::cerr << "ERROR: refusing arguments — " << live_err << '\n'
              << "       See --help for supported modes.\n";
    return 2;
}
