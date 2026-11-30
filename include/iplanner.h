/*
 * Copyright (c) 2025 Steve Meierotto
 * 
 * Thoth — ExecutiveController Phase 1
 *
 * Licensed under the MIT License (see LICENSE in project root)
 */

#pragma once

#include <string>
#include "plan.h"
#include "json.hpp"

class IPlanner {
public:
    virtual Plan create_plan(const std::string& goal) = 0;
    /**
     * Slice C: same as create_plan(goal) with mandatory continuation core context.
     * Default ignores context (test/script planners). LLMPlanner delivers it as
     * protected core and fails closed if undeliverable.
     */
    virtual Plan create_plan(const std::string& goal,
                             const std::string& continuation_core_context) {
        (void)continuation_core_context;
        return create_plan(goal);
    }
    /**
     * Continuation brief (protected) plus truncatable predecessor lineage digest.
     * Default forwards brief only; lineage is dropped unless overridden (LLMPlanner).
     */
    virtual Plan create_plan(const std::string& goal,
                             const std::string& continuation_core_context,
                             const std::string& predecessor_lineage_context) {
        (void)predecessor_lineage_context;
        return create_plan(goal, continuation_core_context);
    }
    virtual Plan revise_plan(const Plan& existing_plan,
                             const nlohmann::json& step_result) = 0;
    virtual ~IPlanner() = default;
};
