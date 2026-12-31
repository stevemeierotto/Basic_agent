/*
 * Copyright (c) 2026 Steve Meierotto
 *
 * Thoth — F.4.3 read-only lifecycle assembly
 *
 * Licensed under the MIT License (see LICENSE in project root)
 */
#include "../include/lifecycle_assembly.h"

#include "../include/cognitive_metrics.h"
#include "../include/embedding_call_log.h"
#include "../include/file_handler.h"
#include "../include/generation_call_log.h"
#include "../include/lifecycle_observation.h"
#include "../include/memory_snapshot.h"
#include "../include/sqlite_memory_repository.h"

#include <algorithm>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <map>
#include <set>
#include <system_error>
#include <utility>

namespace fs = std::filesystem;

namespace Thoth {
namespace LifecycleAssembly {
namespace {

using Json = nlohmann::json;
namespace Obs = LifecycleObservation;

constexpr const char* kDiagnosticsExcluded =
    "excluded_unreliable_plan_ownership_and_candidate_counts";

std::string stringField(const Json& obj, const char* key) {
    if (!obj.is_object() || !obj.contains(key) || !obj[key].is_string()) return {};
    return obj[key].get<std::string>();
}

const Json& objectField(const Json& obj, const char* key) {
    static const Json empty = Json::object();
    if (!obj.is_object() || !obj.contains(key) || !obj[key].is_object()) return empty;
    return obj[key];
}

Json parseJson(const std::string& text) {
    return Json::parse(text, nullptr, /*allow_exceptions=*/false);
}

fs::path canonicalPath(const fs::path& path) {
    return fs::weakly_canonical(fs::absolute(path));
}

bool isInside(const fs::path& candidate, const std::string& root) {
    if (root.empty()) return false;
    const fs::path base = canonicalPath(root);
    auto c = candidate.begin();
    for (auto b = base.begin(); b != base.end(); ++b, ++c) {
        if (b->empty()) return true; // trailing separator
        if (c == candidate.end() || *b != *c) return false;
    }
    return true;
}

/** Private temporary directory removed on every exit path. */
class PrivateTempDir {
public:
    PrivateTempDir() = default;
    PrivateTempDir(const PrivateTempDir&) = delete;
    PrivateTempDir& operator=(const PrivateTempDir&) = delete;
    ~PrivateTempDir() {
        if (path_.empty()) return;
        std::error_code ec;
        fs::remove_all(path_, ec);
    }

    bool create(const InspectionPaths& paths, std::string& error) {
        const fs::path base = canonicalPath(fs::temp_directory_path());
        if (isInside(base, paths.workspace) || isInside(base, paths.logs)) {
            error = "temporary directory is inside the workspace or logs directory: "
                + base.string();
            return false;
        }
        std::string pattern = (base / "thoth-inspect-XXXXXX").string();
        if (!mkdtemp(pattern.data())) {
            error = "could not create a temporary directory under " + base.string();
            return false;
        }
        path_ = pattern;
        return true;
    }

    std::string path() const { return path_.string(); }

private:
    fs::path path_;
};

MemoryRecords readMemoryRecords(const InspectionPaths& paths) {
    MemoryRecords records;
    try {
        std::error_code ec;
        if (!fs::is_regular_file(paths.database, ec)) {
            records.error = "memory database is missing: " + paths.database;
            return records;
        }
        PrivateTempDir temp;
        if (!temp.create(paths, records.error)) return records;
        MemorySnapshot snapshot;
        if (!createConsistentMemorySnapshot(paths.database, temp.path(), nullptr, snapshot,
                                            records.error)) {
            if (records.error.empty()) records.error = "memory snapshot failed";
            return records;
        }
        records.error.clear();
        SQLiteMemoryRepository repository(snapshot.database_path);
        records.expected_trajectories = snapshot.counts.trajectories;
        records.trajectories = repository.getAllTrajectories();
        records.plans = repository.getAllCognatePlans();
        records.active_plans = repository.getAllActivePlans();
        records.available = true;
    } catch (const std::exception& ex) {
        records = MemoryRecords{};
        records.error = std::string("memory read failed: ") + ex.what();
    }
    return records;
}

struct LinkSource {
    int rows = 0;
    int malformed = 0;
    int links = 0;

    Json toJson() const {
        return {{"rows_checked", rows},
                {"malformed_rows", malformed},
                {"links_found", links},
                {"row_count_independently_verified", false}};
    }
};

/** Returns false when a present link field has the wrong shape. */
bool collectLink(const Json& holder,
                 const char* key,
                 const char* source,
                 const std::map<std::string, std::string>& plan_by_trajectory,
                 std::vector<Obs::PredecessorLink>& out) {
    if (!holder.contains(key) || holder[key].is_null()) return true;
    const Json& capture = holder[key];
    if (!capture.is_object()) return false;
    for (const char* field : {"predecessor_plan_id", "predecessor_trajectory_id"}) {
        if (capture.contains(field) && !capture[field].is_string()) return false;
    }
    Obs::PredecessorLink link;
    link.predecessor_plan_id = stringField(capture, "predecessor_plan_id");
    link.predecessor_trajectory_id = stringField(capture, "predecessor_trajectory_id");
    link.source = source;
    if (link.predecessor_plan_id.empty() && link.predecessor_trajectory_id.empty()) return true;
    if (link.predecessor_plan_id.empty()) {
        const auto known = plan_by_trajectory.find(link.predecessor_trajectory_id);
        if (known != plan_by_trajectory.end()) link.predecessor_plan_id = known->second;
    }
    out.push_back(std::move(link));
    return true;
}

/** Empty path for anything that is not a regular file, so it is never opened. */
std::string readableLogPath(const std::string& path) {
    std::error_code ec;
    return fs::is_regular_file(path, ec) ? path : std::string();
}

void markUnreadable(const std::string& path, Obs::JsonlSourceLoad& load) {
    if (load.path_provided || path.empty()) return;
    load.path = path;
    load.path_provided = true;
    load.file_available = false;
}

} // namespace

InspectionPaths resolveInspectionPaths() {
    FileHandler files;
    InspectionPaths paths;
    paths.workspace = files.resolveAgentWorkspacePath();
    paths.logs = files.resolveLogsPath();
    paths.database = files.resolveAgentWorkspacePath("memory.db");
    paths.cognitive_metrics = CognitiveMetricsLogger::resolveLogFilePathReadOnly();
    paths.generation_calls = GenerationCallLog::logFilePathReadOnly();
    paths.embedding_calls = EmbeddingCallLog::logFilePathReadOnly();
    return paths;
}

Inspection inspectLifecycle(const std::string& id) {
    const InspectionPaths paths = resolveInspectionPaths();
    return inspectLifecycleRecords(id, paths, readMemoryRecords(paths));
}

Inspection inspectLifecycleRecords(const std::string& id,
                                   const InspectionPaths& paths,
                                   const MemoryRecords& records) {
    Obs::TrajectorySourceLoad load;
    load.recorded = true;
    load.path = paths.database;
    load.available = records.available;
    load.error = records.error;

    std::vector<Json> trajectories;
    std::set<std::string> recorded_plans;
    std::map<std::string, std::string> plan_by_trajectory;
    if (records.available) {
        load.expected_rows = records.expected_trajectories;
        load.loaded_rows = static_cast<long long>(records.trajectories.size());
        if (load.expected_rows != load.loaded_rows && load.error.empty()) {
            load.error = "trajectory row count mismatch";
        }
        std::vector<const MemoryRepository::CognateTrajectoryRecord*> rows;
        for (const auto& row : records.trajectories) rows.push_back(&row);
        std::stable_sort(rows.begin(), rows.end(), [](const auto* a, const auto* b) {
            if (a->created_at != b->created_at) return a->created_at < b->created_at;
            return a->trajectory_id < b->trajectory_id;
        });
        for (const auto* row : rows) {
            Json trajectory = parseJson(row->trajectory_json);
            if (!trajectory.is_object()) {
                ++load.skipped_malformed;
                continue;
            }
            const std::string plan_id = Obs::planIdFromTrajectory(trajectory);
            if (plan_id.empty()) {
                ++load.skipped_missing_id;
                continue;
            }
            recorded_plans.insert(plan_id);
            if (!row->trajectory_id.empty()) plan_by_trajectory.emplace(row->trajectory_id, plan_id);
            const std::string inner = stringField(trajectory, "trajectory_id");
            if (!inner.empty()) plan_by_trajectory.emplace(inner, plan_id);
            trajectories.push_back(std::move(trajectory));
        }
    }

    std::map<std::string, std::vector<Obs::PredecessorLink>> links;
    LinkSource plan_links;
    LinkSource checkpoint_links;
    auto checkable = [&](const std::string& plan_id) {
        return !plan_id.empty() && !recorded_plans.count(plan_id);
    };
    auto keep = [&](const std::string& plan_id, std::vector<Obs::PredecessorLink>& found,
                    bool ok, LinkSource& source) {
        if (!ok) ++source.malformed;
        source.links += static_cast<int>(found.size());
        for (auto& link : found) links[plan_id].push_back(std::move(link));
    };
    if (records.available) {
        for (const auto& row : records.plans) {
            if (!checkable(row.plan_id)) continue;
            ++plan_links.rows;
            const Json plan = parseJson(row.plan_json);
            std::vector<Obs::PredecessorLink> found;
            const bool ok = plan.is_object()
                && collectLink(plan, "experience_capture", "plans.experience_capture",
                               plan_by_trajectory, found);
            keep(row.plan_id, found, ok, plan_links);
        }
        for (const auto& row : records.active_plans) {
            if (!checkable(row.plan_id)) continue;
            ++checkpoint_links.rows;
            const Json checkpoint = parseJson(row.steps_json);
            std::vector<Obs::PredecessorLink> found;
            bool ok = checkpoint.is_object();
            if (ok) {
                if (checkpoint.contains("working_trajectory")
                    && !checkpoint["working_trajectory"].is_null()
                    && !checkpoint["working_trajectory"].is_object()) {
                    ok = false;
                } else {
                    ok = collectLink(objectField(checkpoint, "working_trajectory"), "capture",
                                     "active_plans.working_trajectory.capture",
                                     plan_by_trajectory, found);
                }
                // The checkpoint's own copy of the plan capture, when still present.
                if (!collectLink(checkpoint, "experience_capture",
                                 "active_plans.experience_capture", plan_by_trajectory, found)) {
                    ok = false;
                }
            }
            keep(row.plan_id, found, ok, checkpoint_links);
        }
    }

    std::vector<Json> plan_snapshots;
    std::vector<Json> checkpoint_snapshots;
    if (records.available) {
        for (const auto& row : records.plans) {
            if (row.plan_id.empty()) continue;
            Json plan = parseJson(row.plan_json);
            if (!plan.is_object()) continue;
            if (stringField(plan, "plan_id").empty()) plan["plan_id"] = row.plan_id;
            plan_snapshots.push_back(std::move(plan));
        }
        for (const auto& row : records.active_plans) {
            if (row.plan_id.empty()) continue;
            Json checkpoint = parseJson(row.steps_json);
            if (!checkpoint.is_object()) continue;
            if (stringField(checkpoint, "plan_id").empty()) checkpoint["plan_id"] = row.plan_id;
            checkpoint_snapshots.push_back(std::move(checkpoint));
        }
    }

    Obs::Sources sources = Obs::loadSourcesReadOnly(
        readableLogPath(paths.cognitive_metrics), readableLogPath(paths.generation_calls),
        /*retrieval_diagnostics_jsonl=*/"", trajectories,
        readableLogPath(paths.embedding_calls));
    markUnreadable(paths.cognitive_metrics, sources.cognitive_metrics_load);
    markUnreadable(paths.generation_calls, sources.generation_calls_load);
    markUnreadable(paths.embedding_calls, sources.embedding_calls_load);
    sources.trajectories_load = load;
    sources.assembly_fields = true;
    sources.plan_snapshots = std::move(plan_snapshots);
    sources.checkpoint_snapshots = std::move(checkpoint_snapshots);
    for (auto& [plan_id, found] : links) {
        sources.unrecorded_successors.push_back({plan_id, std::move(found)});
    }

    const Json projection = Obs::project(sources);

    std::map<std::string, const Json*> attempts;
    for (const auto& attempt : projection["attempts"]) {
        attempts[stringField(attempt, "plan_id")] = &attempt;
    }
    std::string selected;
    if (!id.empty()) {
        if (attempts.count(id)) {
            selected = id;
        } else {
            for (const auto& [plan_id, attempt] : attempts) {
                if (stringField(*attempt, "trajectory_id") == id) {
                    selected = plan_id;
                    break;
                }
            }
            if (selected.empty() && plan_by_trajectory.count(id)) {
                selected = plan_by_trajectory[id];
            }
        }
    }
    const Json* lifecycle = nullptr;
    if (!selected.empty()) {
        for (const auto& life : projection["lifecycles"]) {
            const auto& members = life["member_plan_ids"];
            if (std::find(members.begin(), members.end(), Json(selected)) != members.end()) {
                lifecycle = &life;
                break;
            }
        }
    }

    Inspection result;
    Json& doc = result.document;
    doc = Json::object();
    doc["schema"] = "thoth.lifecycle_inspection.f4_3";
    doc["projection_schema"] = projection["schema"];
    doc["runtime_cognition_depends_on_projection"] = false;
    if (lifecycle) {
        doc["status"] = "found";
        result.exit_code = kExitFound;
    } else if (load.complete()) {
        doc["status"] = "not_found";
        result.exit_code = kExitNotFound;
    } else {
        doc["status"] = "indeterminate";
        result.exit_code = kExitIndeterminate;
    }
    doc["requested_id"] = id;
    doc["matched_plan_id"] = lifecycle ? Json(selected) : Json(nullptr);
    doc["paths"] = {
        {"workspace", paths.workspace},
        {"logs", paths.logs},
        {"memory_db", paths.database},
        {"cognitive_metrics", paths.cognitive_metrics},
        {"generation_calls", paths.generation_calls},
        {"embedding_calls", paths.embedding_calls},
    };
    doc["lifecycle"] = lifecycle ? *lifecycle : Json(nullptr);

    Json selected_attempts = Json::array();
    Json log_only = Json::array();
    Json unrecorded = Json::array();
    if (lifecycle) {
        for (const auto& member : (*lifecycle)["member_plan_ids"]) {
            const Json& attempt = *attempts.at(member.get<std::string>());
            const std::string origin = stringField(attempt, "record_origin");
            if (origin == "log_only") log_only.push_back(member);
            if (origin == "unrecorded_successor") unrecorded.push_back(member);
            selected_attempts.push_back(attempt);
        }
    }
    doc["attempts"] = selected_attempts;

    Json source_status = projection["sources"];
    source_status["retrieval_diagnostics"]["reason"] = kDiagnosticsExcluded;
    source_status["successor_links"] = {
        {"availability", records.available ? "available" : "unavailable"},
        {"plans", plan_links.toJson()},
        {"active_plans", checkpoint_links.toJson()},
    };
    doc["sources"] = source_status;
    doc["measurement_limitations"] = projection["measurement_limitations"];
    doc["unowned_generation_calls"] = projection["unowned_generation_calls"];
    doc["unowned_embedding_requests"] = projection["unowned_embedding_requests"];
    doc["unowned_scope"] = "whole_log";

    Json source_issues = Json::array();
    auto issue = [&](const char* source, const char* kind) {
        source_issues.push_back({{"source", source}, {"issue", kind}});
    };
    if (!load.available) {
        issue("trajectories", "unavailable");
    } else {
        if (load.expected_rows != load.loaded_rows) issue("trajectories", "row_count_mismatch");
        if (load.skipped_malformed > 0) issue("trajectories", "malformed_rows");
        if (load.skipped_missing_id > 0) issue("trajectories", "rows_missing_plan_id");
    }
    if (plan_links.malformed > 0) issue("plans", "malformed_rows");
    if (checkpoint_links.malformed > 0) issue("active_plans", "malformed_rows");
    for (const auto& [name, log] :
         {std::pair<const char*, const Obs::JsonlSourceLoad*>{"cognitive_metrics",
                                                              &sources.cognitive_metrics_load},
          {"generation_calls", &sources.generation_calls_load},
          {"embedding_calls", &sources.embedding_calls_load}}) {
        if (!log->file_available) issue(name, "unavailable");
        else if (log->skipped_malformed > 0) issue(name, "malformed_rows");
    }

    doc["inspection_flags"] = {
        {"log_only_attempts", log_only},
        {"unrecorded_successors", unrecorded},
        {"predecessor_link_conflicts",
         lifecycle && lifecycle->contains("predecessor_link_conflicts")
             ? (*lifecycle)["predecessor_link_conflicts"] : Json::array()},
        {"source_issues", source_issues},
        {"retrieval_diagnostics_excluded", {{"excluded", true}, {"reason", kDiagnosticsExcluded}}},
        {"logs_may_include_other_workspaces", true},
        {"database_and_logs_atomic_snapshot", false},
    };
    return result;
}

std::string serializeInspection(const Json& document) {
    return document.dump(2, ' ', false, Json::error_handler_t::replace);
}

} // namespace LifecycleAssembly
} // namespace Thoth
