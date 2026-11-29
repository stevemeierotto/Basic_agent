/*
 * Copyright (c) 2026 Steve Meierotto
 *
 * Thoth — opt-in experimental prompt capture (CV / isolated labs)
 *
 * Licensed under the MIT License (see LICENSE in the project root)
 */
#pragma once

#include "generation_call.h"

#include <string>

namespace Thoth {
namespace ExperimentalPromptCapture {

/**
 * When THOTH_EXPERIMENTAL_PROMPT_CAPTURE is truthy (1/true/on/TRUE), append one
 * JSONL record to $THOTH_LOGS_PATH/experimental_prompts.jsonl for selected
 * generateCall types. Default OFF. Does not touch memory.db or generation_calls.
 *
 * Records the prompt string at the shared LLMInterface::generateCall boundary
 * (the same text submitted as completions `prompt` or chat user content).
 */
void maybeCaptureSubmittedPrompt(const std::string& prompt,
                                 const GenerationOutcome& outcome,
                                 const std::string& inference_mode);

}  // namespace ExperimentalPromptCapture
}  // namespace Thoth
