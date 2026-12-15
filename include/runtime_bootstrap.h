/*
 * Copyright (c) 2025 Steve Meierotto
 *
 * Thoth — runtime bootstrap and startup diagnostics (Plan E)
 *
 * Licensed under the MIT License (see LICENSE in project root)
 */
#pragma once

#include "inference_endpoint.h"
#include "json.hpp"

#include <string>
#include <vector>

class Config;

namespace Thoth {

/** Load .env once (idempotent). Shell-exported variables are not overwritten. */
void bootstrapRuntimeEnvironment();

/**
 * Provenance for workspace + retrieval_config resolution (P4a).
 * Does not alter load/non-migration semantics — records what already happened.
 *
 * Deferred (not in P4a): align standalone basic_agent/main.cpp with the plugin
 * path so it also resolves retrieval_config before logging identity. Left as a
 * separate architectural decision; pre-P4a main loads config.json only and does
 * not load/create retrieval_config.json.
 */
struct RetrievalConfigProvenance {
    std::string workspace_path;
    /** "THOTH_WORKSPACE_PATH" or "project_default" */
    std::string workspace_selection_source;
    std::string project_root;
    std::string retrieval_config_path;
    /**
     * persisted_file | defaults_written | load_failed_defaults_retained |
     * not_resolved
     */
    std::string retrieval_config_source;
    bool retrieval_file_existed = false;
    /** True only when an existing file loaded successfully. */
    bool retrieval_weights_from_persisted = false;
    /** "persisted_retrieval_config" or "compiled_defaults" */
    std::string retrieval_weights_governed_by;
    float wq = 0.f;
    float wd = 0.f;
    float wt = 0.f;
    float keyword_weight = 0.f;
    /** From Config object; not currently stored in retrieval_config.json. */
    float graph_weight = 0.f;
    std::string graph_weight_source = "config_object_not_in_retrieval_file";
};

/** Workspace root selection: env override vs project_default. Pure / testable. */
std::string workspaceSelectionSource();

/**
 * Load or create workspace retrieval_config.json; return provenance for logging.
 * Preserves existing load / save-defaults-if-missing / non-migration behavior.
 */
RetrievalConfigProvenance resolveAndLoadRetrievalConfig(Config& config);

/** Metadata-only JSON for RUNTIME_CONFIG_IDENTITY (no secrets). */
nlohmann::json runtimeConfigIdentityMetadata(const RetrievalConfigProvenance& provenance);

/**
 * Log resolved runtime identity. When provenance is provided, always writes a
 * durable StructuredLogger RUNTIME_CONFIG_IDENTITY record. Verbose stderr paths
 * remain gated by runtimeConfigDiagnosticsEnabled.
 */
void logResolvedRuntimeConfig(const Config* config = nullptr,
                              const RetrievalConfigProvenance* retrieval = nullptr);

struct InferenceMisconfigWarning {
    std::string code;
    std::string message;
};

/**
 * Detect backend/URL mismatches (e.g. ollama backend with llama-server URLs).
 * Pure function — safe for unit tests.
 */
std::vector<InferenceMisconfigWarning> detectInferenceBackendMisconfigs(
    const std::string& backend_name,
    const InferenceEndpointConfig& endpoints);

/** Log misconfiguration warnings to stderr (always, one line each). */
void logInferenceBackendMisconfigWarnings(const Config* config = nullptr);

struct EmbeddingProbeSnapshot {
    std::string status;  // ok | failed | skipped | unknown
    std::string backend;
    std::string embed_base_url;
    std::string model;
    int dimension = 0;
    std::string error;
};

/** Run embedding probe once; caches result for /ready. */
EmbeddingProbeSnapshot probeEmbeddingBackend(const Config* config = nullptr);

/** Last probe result from startup (status unknown if never probed). */
EmbeddingProbeSnapshot getLastEmbeddingProbeSnapshot();

/** JSON object for /ready embedding block. */
nlohmann::json embeddingProbeJson(const EmbeddingProbeSnapshot& snapshot);

/**
 * Probe the configured embedding endpoint once at startup.
 * Always logs success or failure; verbose detail when diagnostics are enabled.
 */
void logEmbeddingStartupProbe(const Config* config = nullptr);

/** Returns true when THOTH_LOG_CONFIG=1 or config verbosity >= 2. */
bool runtimeConfigDiagnosticsEnabled(const Config* config = nullptr);

/**
 * Defensive RAII guard — declare as the first member of runtime-owning classes
 * so bootstrap runs before other members that read THOTH_* environment variables.
 */
struct RuntimeBootstrapGuard {
    RuntimeBootstrapGuard() { bootstrapRuntimeEnvironment(); }
};

} // namespace Thoth
