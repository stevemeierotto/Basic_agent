/*
 * Copyright (c) 2026 Steve Meierotto
 *
 * Thoth — F.1 read-only lifecycle observation projection
 *
 * Licensed under the MIT License (see LICENSE in project root)
 *
 * Diagnostic only. Runtime cognition must not depend on these joins.
 * Execution success, objective satisfaction, and learning value stay separate.
 * Unknown, unmeasured, and inapplicable states are preserved.
 * Complete lineage does not override metrics_partial or imply complete
 * computational measurements. Missing extraction records stay unmeasured
 * unless the records themselves show that extraction was disabled.
 */
#pragma once

#include "json.hpp"

#include <string>
#include <vector>

namespace Thoth {
namespace LifecycleObservation {

/** Observation availability. These labels are not success or failure. */
inline constexpr const char* kMeasured = "measured";
inline constexpr const char* kUnknown = "unknown";
inline constexpr const char* kUnmeasured = "unmeasured";
inline constexpr const char* kInapplicable = "inapplicable";

/** Read-only JSONL load status. A clean file does not establish telemetry completeness. */
struct JsonlSourceLoad {
    std::string path;
    bool path_provided = false;
    bool file_available = false;
    int skipped_malformed = 0;
    int loaded_object_rows = 0;
};

struct Sources {
    std::vector<nlohmann::json> trajectories;
    std::vector<nlohmann::json> cognitive_metrics;
    std::vector<nlohmann::json> generation_calls;
    std::vector<nlohmann::json> retrieval_diagnostics;
    std::vector<nlohmann::json> embedding_calls;
    JsonlSourceLoad cognitive_metrics_load;
    JsonlSourceLoad generation_calls_load;
    JsonlSourceLoad retrieval_diagnostics_load;
    JsonlSourceLoad embedding_calls_load;
    bool loads_recorded = false;
    bool trajectories_supplied = false;
};

/**
 * Project already-loaded records. Does not write files, memory, or scores.
 * Duplicate metrics_id / generation_id / request_id / plan_id rows are collapsed.
 * First cognitive-metrics row wins. Embedding request counts are observed from
 * owned log rows. Complete totals stay unmeasured unless completeness is
 * established. A clean JSONL source does not establish telemetry completeness.
 * Completeness restrictions apply only to measurements that depend on an
 * unavailable or malformed source. Independently supported observations stay.
 * Summed request duration is not wall-clock time. Unowned rows are not attached
 * to the currently active plan.
 */
nlohmann::json project(const Sources& sources);

/** Read-only JSONL load. Malformed lines are skipped and counted, never rewritten. */
std::vector<nlohmann::json> loadJsonlReadOnly(const std::string& path,
                                              int* skipped_malformed = nullptr);

Sources loadSourcesReadOnly(const std::string& metrics_jsonl,
                            const std::string& generation_calls_jsonl,
                            const std::string& retrieval_diagnostics_jsonl,
                            const std::vector<nlohmann::json>& trajectories,
                            const std::string& embedding_calls_jsonl = {});

std::string planIdFromTrajectory(const nlohmann::json& trajectory);
std::string trajectoryIdForPlan(const std::string& plan_id);

} // namespace LifecycleObservation
} // namespace Thoth
