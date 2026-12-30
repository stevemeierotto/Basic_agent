/*
 * Copyright (c) 2026 Steve Meierotto
 *
 * Thoth — embedding-request ownership and request identity
 *
 * Licensed under the MIT License (see LICENSE in project root)
 */
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace Thoth {

/** Copied by value onto the thread that performs the provider embed. */
struct EmbeddingOwnerContext {
    std::string plan_id;
    std::string session_id;
    std::string task_id;
};

/**
 * Thread-local stack so a launching thread can carry plan/session/task ids
 * onto a worker. Worker threads do not inherit the launching stack.
 * Missing ids stay empty. Callers must not fill them from the currently
 * active plan.
 */
class EmbeddingOwnerScope {
public:
    explicit EmbeddingOwnerScope(EmbeddingOwnerContext context);
    ~EmbeddingOwnerScope();

    EmbeddingOwnerScope(const EmbeddingOwnerScope&) = delete;
    EmbeddingOwnerScope& operator=(const EmbeddingOwnerScope&) = delete;

    static EmbeddingOwnerContext current();

private:
    static std::vector<EmbeddingOwnerContext>& stack();
};

struct EmbeddingRequestRecord {
    std::string request_id;
    int input_count = 0;
    bool provider_ok = false;
    std::string provider_error;
    std::int64_t elapsed_ms = 0;
    bool output_usable = false;
    bool fallback_used = false;
    std::string method;
    EmbeddingOwnerContext owner;
};

/** Unique across process restarts. Not a provider id. */
std::string makeEmbeddingRequestId();

/**
 * Owner used for a provider request on this thread.
 * Prefers EmbeddingOwnerScope. If that scope is empty, copies ids already
 * installed on this thread by GenerationCallScope. Never reads the
 * controller's currently active plan.
 */
EmbeddingOwnerContext currentEmbeddingOwner();

} // namespace Thoth
