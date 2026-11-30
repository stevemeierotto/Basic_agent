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

/**
 * Soft authoring thresholds for Rules/Schema (not truncation boundaries).
 * Oversized custom templates stay intact; metrics/logs flag the exceedance.
 * If assembled core (Rules+Schema+Goal) exceeds the planner budget, the planner
 * fail-closes to the programmatic fallback instead of calling the LLM.
 */
inline constexpr std::size_t kMaxRulesChars = 4096;
inline constexpr std::size_t kMaxSchemaChars = 2048;
/** Goal line capacity (marked truncation). Raised for Anubis reflection/long goals. */
inline constexpr std::size_t kMaxGoalChars = 2048;

/** Optional experience slots — dropped entirely when over total budget. */
inline constexpr std::size_t kMaxPlanReuseChars = 1024;
/**
 * Strategy hint slot (marked truncation). Raised for richer future strategy text;
 * selection/promotion rules are unchanged.
 */
inline constexpr std::size_t kMaxStrategyContextChars = 2048;
/**
 * Combined trajectory + plan-reuse section cap applied in buildPlanPrompt.
 * Application character budget (not model n_ctx). Sized so a full prior-synthesis
 * excerpt (kMaxPriorSynthesisChars) plus headers/labels can pass through before
 * assemblePlannerPrompt applies the total prompt remaining-budget gate.
 * Validated against assemblePlannerPrompt: total budget is at least
 * kMinPlanPromptBudget (16384); core Rules/Schema/Goal are never truncated.
 */
inline constexpr std::size_t kMaxTrajectoryChars = 5120;
/**
 * Max characters taken from a stored LLM step result.data.response.
 * Application character budget (not model n_ctx). Raised from Apollo-era 768 so
 * typical diagnostic syntheses (~2–3k chars) are not front-truncated; synthesis
 * path still competes for remaining synthesis_max_context_chars.
 */
inline constexpr std::size_t kMaxPriorSynthesisChars = 4096;

/** Minimum total planner prompt budget (chars). Anubis floor (was Apollo-era 8192). */
inline constexpr std::size_t kMinPlanPromptBudget = 16384;

/** Minimum cosine similarity to inject a promoted strategy (description embedding). */
inline constexpr float kMinStrategySimilarity = 0.40f;

/** Max trajectories injected into planner (planner channel). */
inline constexpr int kMaxTrajectoryInject = 1;

} // namespace PlannerInjection

struct PlannerPromptMetrics {
    std::size_t rules_bytes = 0;
    std::size_t schema_bytes = 0;
    std::size_t goal_bytes = 0;
    /** Slice C mandatory continuation brief (core; never experience-dropped). */
    std::size_t continuation_bytes = 0;
    /** Truncatable predecessor lineage digest (not protected core). */
    std::size_t lineage_bytes = 0;
    bool lineage_truncated = false;
    std::size_t strategy_bytes = 0;
    std::size_t trajectory_bytes = 0;
    std::size_t plan_reuse_bytes = 0;
    std::size_t total_bytes = 0;
    bool experience_dropped = false;
    bool rules_soft_threshold_exceeded = false;
    bool schema_soft_threshold_exceeded = false;
    /** True when Rules+Schema+Goal[+continuation] blocks alone exceed the assembly budget. */
    bool core_exceeds_budget = false;
    /**
     * True when a non-empty mandatory continuation brief was requested but could
     * not fit in protected core (fail closed — do not plan without it).
     */
    bool continuation_context_undeliverable = false;
};

} // namespace Thoth

#endif // THOTH_PLANNER_INJECTION_CONFIG_H
