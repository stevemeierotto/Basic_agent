/*
 * Copyright (c) 2026 Steve Meierotto
 *
 * Thoth — opt-in experimental prompt capture (CV / isolated labs)
 *
 * Licensed under the MIT License (see LICENSE in the project root)
 */
#include "../include/experimental_prompt_capture.h"

#include "../include/alp_sha256.h"
#include "../include/json.hpp"
#include "file_handler.h"

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>

namespace Thoth {
namespace ExperimentalPromptCapture {
namespace {

bool envTruthy(const char* key) {
    const char* v = std::getenv(key);
    if (!v || !*v) return false;
    return std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0
        || std::strcmp(v, "TRUE") == 0 || std::strcmp(v, "on") == 0
        || std::strcmp(v, "ON") == 0;
}

bool shouldCaptureCallType(const std::string& call_type) {
    return call_type == "plan" || call_type == "plan_retry"
        || call_type == "revision" || call_type == "revision_retry"
        || call_type == "synthesis" || call_type == "experience_eval";
}

std::mutex& writeMutex() {
    static std::mutex mu;
    return mu;
}

}  // namespace

void maybeCaptureSubmittedPrompt(const std::string& prompt,
                                 const GenerationOutcome& outcome,
                                 const std::string& inference_mode) {
    if (!envTruthy("THOTH_EXPERIMENTAL_PROMPT_CAPTURE")) {
        return;
    }
    if (!shouldCaptureCallType(outcome.context.call_type)) {
        return;
    }

    nlohmann::json line = {
        {"event", "EXPERIMENTAL_PROMPT_CAPTURE"},
        {"timestamp_ms",
         std::chrono::duration_cast<std::chrono::milliseconds>(
             std::chrono::system_clock::now().time_since_epoch())
             .count()},
        {"generation_id", outcome.generation_id},
        {"call_type", outcome.context.call_type},
        {"attempt", outcome.context.attempt},
        {"reflection", outcome.context.reflection},
        {"inference_mode", inference_mode},
        {"prompt_chars", static_cast<int>(prompt.size())},
        {"prompt_sha256", sha256Hex(prompt)},
        {"prompt", prompt},
    };
    if (!outcome.context.task_id.empty()) {
        line["task_id"] = outcome.context.task_id;
    }
    if (!outcome.context.plan_id.empty()) {
        line["plan_id"] = outcome.context.plan_id;
    }
    if (!outcome.context.session_id.empty()) {
        line["session_id"] = outcome.context.session_id;
    }

    FileHandler fh;
    const std::string path = fh.getLogsPath("experimental_prompts.jsonl");
    std::lock_guard<std::mutex> lock(writeMutex());
    std::ofstream out(path, std::ios::app);
    if (!out.is_open()) {
        return;
    }
    out << line.dump() << '\n';
}

}  // namespace ExperimentalPromptCapture
}  // namespace Thoth
