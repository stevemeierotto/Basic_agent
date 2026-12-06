/*
 * Copyright (c) 2025 Steve Meierotto
 *
 * Thoth — Semantic validation and limited structural repair for LLM plans (C1)
 *
 * Licensed under the MIT License (see LICENSE in project root)
 */
#ifndef THOTH_PLAN_VALIDATOR_H
#define THOTH_PLAN_VALIDATOR_H

#include <string>
#include "plan.h"

namespace Thoth {

struct PlanValidationResult {
    bool valid = false;
    bool depends_on_repaired = false;
    std::string reason;
};

/** Goal-plan tool authorization. Never grants unrestricted external tools. */
enum class ToolPlanPolicy {
    None = 0,          /**< Reject all TOOL/NODE (production default). */
    EvaluateOnly = 1,  /**< Allow TOOL iff payload tool name is exactly evaluate. */
};

class PlanValidator {
public:
    /**
     * Validate a plan for corpus Q&A execution.
     * Structural repair: empty LLM depends_on is wired to every preceding step.
     * EvaluateOnly: also wires each evaluate TOOL into the nearest subsequent LLM
     * depends_on when missing, and requires literal JSON number/boolean operands
     * unless allow_operand_binding is true (Stage 4b.1: literals XOR framework_op refs).
     * After all automatic wiring, unknown depends_on and dependency cycles are
     * revalidated (fail closed). Forward depends_on edges are allowed unless they
     * form a cycle after repair.
     * Rejects TOOL/NODE under None; EvaluateOnly allows evaluate only.
     * Explicit depends_on lists are otherwise preserved. Missing steps or wrong types → invalid.
     */
    static PlanValidationResult validateAndRepair(
        Plan& plan,
        ToolPlanPolicy policy = ToolPlanPolicy::None,
        bool allow_operand_binding = false);

    /**
     * Compatibility wrapper. false → None; true → EvaluateOnly
     * (unrestricted tool allowance is intentionally not available).
     */
    static PlanValidationResult validateAndRepair(Plan& plan, bool allow_tool_steps);

    /** Canonical RETRIEVAL → LLM fallback — constructed in C++, no LLM call. */
    static Plan createFallbackPlan(const std::string& plan_id, const std::string& goal);
};

} // namespace Thoth

#endif // THOTH_PLAN_VALIDATOR_H
