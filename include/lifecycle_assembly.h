/*
 * Copyright (c) 2026 Steve Meierotto
 *
 * Thoth — F.4.3 read-only lifecycle assembly
 *
 * Licensed under the MIT License (see LICENSE in project root)
 *
 * Diagnostic only. Runtime cognition must not depend on this assembly.
 */
#pragma once

#include "json.hpp"
#include "memory_repository.h"

#include <string>
#include <vector>

namespace Thoth {
namespace LifecycleAssembly {

inline constexpr int kExitFound = 0;
inline constexpr int kExitError = 1;
inline constexpr int kExitNotFound = 2;
inline constexpr int kExitIndeterminate = 3;

struct InspectionPaths {
    std::string workspace;
    std::string logs;
    std::string database;
    std::string cognitive_metrics;
    std::string generation_calls;
    std::string embedding_calls;
};

/** Rows read from a private snapshot of memory.db. */
struct MemoryRecords {
    bool available = false;
    std::string error;
    long long expected_trajectories = 0;
    std::vector<MemoryRepository::CognateTrajectoryRecord> trajectories;
    std::vector<MemoryRepository::CognatePlanRecord> plans;
    std::vector<MemoryRepository::ActivePlanRecord> active_plans;
};

struct Inspection {
    nlohmann::json document;
    int exit_code = kExitError;
};

/** Engine path precedence, without creating directories. */
InspectionPaths resolveInspectionPaths();

/**
 * Inspect one goal lifecycle by plan id or trajectory id.
 * Reads memory.db through a private snapshot under the system temporary
 * directory, which is removed before returning. Source files are not modified
 * and no inference client is created. The engine that owns the workspace
 * should be stopped.
 */
Inspection inspectLifecycle(const std::string& id);

/** Same inspection over explicit paths and already-read memory rows. */
Inspection inspectLifecycleRecords(const std::string& id,
                                   const InspectionPaths& paths,
                                   const MemoryRecords& records);

/** Serialize with invalid UTF-8 replaced. */
std::string serializeInspection(const nlohmann::json& document);

} // namespace LifecycleAssembly
} // namespace Thoth
