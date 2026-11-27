/*
 * Copyright (c) 2025 Steve Meierotto
 *
 * Thoth — Plan H mock inference client
 *
 * Licensed under the MIT License (see LICENSE in project root)
 */

#include "../include/mock_inference_client.h"

namespace Thoth {

InferenceGenerateRequest chatRequestAsGenerateRequest(const InferenceChatRequest& request) {
    InferenceGenerateRequest gen;
    gen.model = request.model;
    gen.temperature = request.temperature;
    gen.top_p = request.top_p;
    gen.max_tokens = request.max_tokens;
    gen.stop_sequences = request.stop_sequences;
    gen.seed = request.seed;
    gen.timeout_seconds = request.timeout_seconds;
    if (request.messages.size() == 1) {
        gen.prompt = request.messages.front().content;
    } else {
        for (const auto& message : request.messages) {
            if (!gen.prompt.empty()) {
                gen.prompt.push_back('\n');
            }
            gen.prompt += message.role;
            gen.prompt += ": ";
            gen.prompt += message.content;
        }
    }
    return gen;
}

InferenceGenerateResult MockInferenceClient::generate(const InferenceGenerateRequest& request) {
    if (on_generate) {
        return on_generate(request);
    }
    InferenceGenerateResult result;
    result.ok = true;
    result.text = "mock-response";
    return result;
}

InferenceGenerateResult MockInferenceClient::generateChat(const InferenceChatRequest& request) {
    if (on_generate_chat) {
        return on_generate_chat(request);
    }
    // Compatibility bridge for tests that only wired on_generate.
    return generate(chatRequestAsGenerateRequest(request));
}

InferenceEmbedResult MockInferenceClient::embed(const InferenceEmbedRequest& request) {
    if (on_embed) {
        return on_embed(request);
    }
    InferenceEmbedResult result;
    result.ok = true;
    result.embeddings.assign(request.inputs.size(), std::vector<float>(768, 0.1f));
    return result;
}

InferenceHealthResult MockInferenceClient::health() {
    if (on_health) {
        return on_health();
    }
    InferenceHealthResult result;
    result.reachable = true;
    return result;
}

} // namespace Thoth
