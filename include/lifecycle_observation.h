/*
 * Copyright (c) 2026 Steve Meierotto
 *
 * Thoth — F.1 read-only lifecycle observation projection
 *
 * Licensed under the MIT License (see LICENSE in project root)
 *
 * Diagnostic only. Runtime cognition must not depend on these joins.
 * Execution success, objective satisfaction, and learning value stay separate.
 * Verification status is distinct from verified satisfaction. An unverified
 * axis leaves verified satisfaction unmeasured. A verified axis preserves its
 * recorded polarity. Conflicting verification does not produce an authoritative
 * judgment. AssessmentContinuation classification is diagnostic only and does
 * not treat unavailable satisfaction as a blocked objective.
 * Chunk delivery and omission use source_step_id, chunk_index, and
 * content_sha256. Duplicate content does not collapse acquisition
 * occurrences. Incomplete acquisition, count/content mismatches, and
 * malformed or unresolved delivery references keep established observations
 * without claiming complete omission totals. Explicit computation omission is
 * distinct from absent delivery records. Delivery is not semantic reliance or
 * actual contribution.
 * Correction observations distinguish assessment, initiation, action
 * completion, substantive change, and verified resolution. Accepted revision
 * does not establish substantive plan change. Recovery-step presence does not
 * establish successful retrieval. Outcome changes require comparable
 * before-and-after observations. Predecessor and successor correction
 * relationships are preserved without aggregate correction counts.
 * generated_reasoning records model-generated conclusions. It is not proof of
 * meaningful or correct reasoning. Incomplete-output qualifications stay on
 * the recorded conclusion. Intermediate-conclusion delivery classifications,
 * source identity, and recorded character counts are checked for consistency.
 * Conflicting records are preserved without authoritative delivery
 * measurements. Unknown, unmeasured, and inapplicable states are preserved.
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

/** F.4.3 trajectory-store load status. Ignored unless recorded. */
struct TrajectorySourceLoad {
    bool recorded = false;
    std::string path;
    bool available = false;
    long long expected_rows = 0;
    long long loaded_rows = 0;
    int skipped_malformed = 0;
    int skipped_missing_id = 0;
    std::string error;

    bool complete() const {
        return available && error.empty() && expected_rows == loaded_rows
            && skipped_malformed == 0 && skipped_missing_id == 0;
    }
};

/** One predecessor link read outside the trajectory store. */
struct PredecessorLink {
    std::string predecessor_plan_id;
    std::string predecessor_trajectory_id;
    std::string source;
};

/** A known successor plan that has no stored trajectory. */
struct UnrecordedSuccessor {
    std::string plan_id;
    std::vector<PredecessorLink> links;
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

    // F.4.3 assembly inputs. Off by default.
    TrajectorySourceLoad trajectories_load;
    std::vector<UnrecordedSuccessor> unrecorded_successors;
    /** Adds record_origin, member_plan_ids, lineage_issues, and a stable cycle root. */
    bool assembly_fields = false;
    /** Optional already-loaded plan and checkpoint snapshots for F.5.3 joins. */
    std::vector<nlohmann::json> plan_snapshots;
    std::vector<nlohmann::json> checkpoint_snapshots;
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
 * Delivered retrieval counts come only from trajectory steps or cognitive
 * metrics. A retrieval step without a count leaves the total unmeasured and
 * keeps the observed counts in a separate, incomplete field.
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
