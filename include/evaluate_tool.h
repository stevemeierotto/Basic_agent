/*
 * Copyright (c) 2026 Steve Meierotto
 *
 * Thoth — Deterministic evaluate tool (arithmetic / compare / Boolean)
 *
 * Side-effect-free. Does not verify operand provenance or domain interpretation.
 * Implemented according to TOOLS.md v1.0.
 *
 * Licensed under the MIT License (see LICENSE in the project root)
 */
#pragma once

#include "itool.h"

/**
 * @brief Bounded deterministic computation: arithmetic, comparisons, Booleans.
 *
 * Batch is atomic: any invalid operation fails the entire call with status=error.
 * Args are JSON literals by default. Named intra-batch refs
 * {kind:batch_op,op_id,field:result} are accepted only when the caller sets
 * allow_intra_batch_refs=true (WorkflowEngine does so iff operand binding is ON).
 * Refs resolve in the same left-to-right pass (no second arithmetic engine).
 * Cross-step framework_op is resolved before the tool.
 * Registered for ToolRegistry execution; not advertised in chat/planner prompts (Stage 1).
 */
class EvaluateTool : public ITool {
public:
    static constexpr const char* kName = "evaluate";

    std::string name() const override { return kName; }

    std::string description() const override {
        return "Deterministic arithmetic, numeric comparison, and Boolean ops on explicit "
               "operands. Verifies math only — not document provenance or domain meaning. "
               "Batch fails atomically on any invalid operation.";
    }

    nlohmann::json input_schema() const override;
    bool requires_confirmation() const override { return false; }
    nlohmann::json execute(const nlohmann::json& input) const override;
};
