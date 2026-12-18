/*
 * Copyright (c) 2025 Steve Meierotto
 *
 * Thoth — shared memory consolidation constants
 *
 * Licensed under the MIT License (see LICENSE in project root)
 */
#ifndef THOTH_MEMORY_CONSOLIDATION_CONFIG_H
#define THOTH_MEMORY_CONSOLIDATION_CONFIG_H

namespace Thoth::MemoryConsolidation {

constexpr int kWarmMemoryEmbeddingVersion = 1;
constexpr int kSummaryVersion = 1;
// Most-recent warm rows scanned by embedding search before cosine ranking.
constexpr int kWarmMemorySearchWindow = 100;

} // namespace Thoth::MemoryConsolidation

#endif
