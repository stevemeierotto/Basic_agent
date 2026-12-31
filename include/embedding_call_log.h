/*
 * Copyright (c) 2026 Steve Meierotto
 *
 * Thoth — append-only embedding-request telemetry
 *
 * Licensed under the MIT License (see LICENSE in project root)
 *
 * Sibling of GenerationCallLog. Rows are not written to generation_calls.jsonl
 * so generation-only readers keep historical counts.
 */
#pragma once

#include "embedding_call.h"

namespace Thoth {

class EmbeddingCallLog {
public:
    /** Writes one metadata line. Returns false if the record would store text or vectors. */
    static bool append(const EmbeddingRequestRecord& record);

    static std::string logFilePath();
    /** Same path as logFilePath(), without creating the logs directory. */
    static std::string logFilePathReadOnly();
};

} // namespace Thoth
