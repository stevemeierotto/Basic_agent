/*
 * Copyright (c) 2025 Steve Meierotto
 *
 * Thoth — Plan H mock inference client for unit tests
 *
 * Licensed under the MIT License (see LICENSE in project root)
 */
#pragma once

#include "inference_client.h"

#include <functional>

namespace Thoth {

class MockInferenceClient final : public InferenceClient {
public:
    std::function<InferenceGenerateResult(const InferenceGenerateRequest&)> on_generate;
    std::function<InferenceGenerateResult(const InferenceChatRequest&)> on_generate_chat;
    std::function<InferenceEmbedResult(const InferenceEmbedRequest&)> on_embed;
    std::function<InferenceHealthResult()> on_health;
    std::string backend_name = "mock";

    InferenceGenerateResult generate(const InferenceGenerateRequest& request) override;
    InferenceGenerateResult generateChat(const InferenceChatRequest& request) override;
    InferenceEmbedResult embed(const InferenceEmbedRequest& request) override;
    InferenceHealthResult health() override;
    std::string backendName() const override { return backend_name; }
};

/** Flatten chat messages for mock bridges that only implement generate(). */
InferenceGenerateRequest chatRequestAsGenerateRequest(const InferenceChatRequest& request);

} // namespace Thoth
