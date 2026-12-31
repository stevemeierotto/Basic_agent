/*
 * Copyright (c) 2026 Steve Meierotto
 *
 * Thoth — append-only embedding-request telemetry
 *
 * Licensed under the MIT License (see LICENSE in project root)
 */
#include "../include/embedding_call_log.h"

#include "../include/json.hpp"
#include "file_handler.h"

#include <chrono>
#include <cstdlib>
#include <fstream>
#include <mutex>

namespace Thoth {

namespace {

bool containsForbiddenPayload(const nlohmann::json& line) {
    return line.contains("prompt") || line.contains("text") || line.contains("inputs")
           || line.contains("input") || line.contains("embedding") || line.contains("embeddings")
           || line.contains("vector") || line.contains("vectors") || line.contains("completion");
}

} // namespace

static std::string resolveSharedLogPath(bool create) {
    if (const char* overridePath = std::getenv("THOTH_EMBEDDING_CALLS_LOG")) {
        if (*overridePath) {
            return overridePath;
        }
    }
    FileHandler fh;
    return create ? fh.getLogsPath("embedding_calls.jsonl") : fh.resolveLogsPath("embedding_calls.jsonl");
}

std::string EmbeddingCallLog::logFilePath() {
    return resolveSharedLogPath(true);
}

std::string EmbeddingCallLog::logFilePathReadOnly() {
    return resolveSharedLogPath(false);
}

bool EmbeddingCallLog::append(const EmbeddingRequestRecord& record) {
    if (record.request_id.empty() || record.input_count <= 0) {
        return false;
    }

    nlohmann::json line = {
        {"event", "EMBEDDING_REQUEST"},
        {"timestamp_ms",
         std::chrono::duration_cast<std::chrono::milliseconds>(
             std::chrono::system_clock::now().time_since_epoch())
             .count()},
        {"request_id", record.request_id},
        {"input_count", record.input_count},
        {"provider_ok", record.provider_ok},
        {"elapsed_ms", record.elapsed_ms},
        {"output_usable", record.output_usable},
        {"fallback_used", record.fallback_used},
        {"method", record.method},
    };
    if (!record.provider_error.empty()) {
        line["provider_error"] = record.provider_error;
    }
    if (!record.owner.task_id.empty()) {
        line["task_id"] = record.owner.task_id;
    }
    if (!record.owner.plan_id.empty()) {
        line["plan_id"] = record.owner.plan_id;
    }
    if (!record.owner.session_id.empty()) {
        line["session_id"] = record.owner.session_id;
    }
    if (containsForbiddenPayload(line)) {
        return false;
    }

    static std::mutex writeMutex;
    std::lock_guard<std::mutex> lock(writeMutex);
    std::ofstream out(logFilePath(), std::ios::app);
    if (!out.is_open()) {
        return false;
    }
    out << line.dump() << '\n';
    return static_cast<bool>(out);
}

} // namespace Thoth
