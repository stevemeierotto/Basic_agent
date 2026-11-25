/*
 * Copyright (c) 2025 Steve Meierotto
 *
 * Thoth — Planner prompt memory budgets (C1)
 *
 * Core instructions are never truncated; experience competes for the remainder.
 *
 * Licensed under the MIT License (see LICENSE in project root)
 */
#ifndef THOTH_PLANNER_INJECTION_CONFIG_H
#define THOTH_PLANNER_INJECTION_CONFIG_H

#include <cstddef>

namespace Thoth {

namespace PlannerInjection {

/** Guaranteed (never truncated) section budgets. */
inline constexpr std::size_t kMaxRulesChars = 4096;
inline constexpr std::size_t kMaxSchemaChars = 2048;
inline constexpr std::size_t kMaxGoalChars = 1024;

/** Optional experience slots — dropped entirely when over total budget. */
inline constexpr std::size_t kMaxPlanReuseChars = 1024;
inline constexpr std::size_t kMaxStrategyContextChars = 512;
/**
 * Combined trajectory + plan-reuse section cap applied in buildPlanPrompt.
 * Application character budget (not model n_ctx). Sized so a full prior-synthesis
 * excerpt (kMaxPriorSynthesisChars) plus headers/labels can pass through before
 * assemblePlannerPrompt applies the total prompt remaining-budget gate.
 * Validated against assemblePlannerPrompt: total budget is at least
 * kMinPlanPromptBudget (8192); core Rules/Schema/Goal are never truncated.
 */
inline constexpr std::size_t kMaxTrajectoryChars = 5120;
/**
 * Max characters taken from a stored LLM step result.data.response.
 * Application character budget (not model n_ctx). Raised from Apollo-era 768 so
 * typical diagnostic syntheses (~2–3k chars) are not front-truncated; synthesis
 * path still competes for remaining synthesis_max_context_chars.
 */
inline constexpr std::size_t kMaxPriorSynthesisChars = 4096;

/** Minimum total planner prompt budget (chars). */
inline constexpr std::size_t kMinPlanPromptBudget = 8192;

/** Minimum cosine similarity to inject a promoted strategy (description embedding). */
inline constexpr float kMinStrategySimilarity = 0.40f;

/** Max trajectories injected into planner (planner channel). */
inline constexpr int kMaxTrajectoryInject = 1;

} // namespace PlannerInjection

struct PlannerPromptMetrics {
    std::size_t rules_bytes = 0;
    std::size_t schema_bytes = 0;
    std::size_t goal_bytes = 0;
    std::size_t strategy_bytes = 0;
    std::size_t trajectory_bytes = 0;
    std::size_t plan_reuse_bytes = 0;
    std::size_t total_bytes = 0;
    bool experience_dropped = false;
};

} // namespace Thoth

#endif // THOTH_PLANNER_INJECTION_CONFIG_H
