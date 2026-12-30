/*
 * Copyright (c) 2026 Steve Meierotto
 *
 * Thoth — embedding-request ownership and request identity
 *
 * Licensed under the MIT License (see LICENSE in project root)
 */
#include "../include/embedding_call.h"

#include "../include/alp_uuid.h"
#include "../include/generation_call.h"

namespace Thoth {

std::string makeEmbeddingRequestId() {
    return std::string("emb-") + AlpUuid::generateV4();
}

std::vector<EmbeddingOwnerContext>& EmbeddingOwnerScope::stack() {
    thread_local std::vector<EmbeddingOwnerContext> value;
    return value;
}

EmbeddingOwnerScope::EmbeddingOwnerScope(EmbeddingOwnerContext context) {
    stack().push_back(std::move(context));
}

EmbeddingOwnerScope::~EmbeddingOwnerScope() {
    if (!stack().empty()) {
        stack().pop_back();
    }
}

EmbeddingOwnerContext EmbeddingOwnerScope::current() {
    if (stack().empty()) {
        return {};
    }
    return stack().back();
}

EmbeddingOwnerContext currentEmbeddingOwner() {
    EmbeddingOwnerContext owner = EmbeddingOwnerScope::current();
    if (!owner.plan_id.empty() || !owner.session_id.empty() || !owner.task_id.empty()) {
        return owner;
    }
    const GenerationCallContext generation = GenerationCallScope::current();
    owner.plan_id = generation.plan_id;
    owner.session_id = generation.session_id;
    owner.task_id = generation.task_id;
    return owner;
}

} // namespace Thoth
