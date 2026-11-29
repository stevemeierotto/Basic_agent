/*
 * Copyright (c) 2026 Steve Meierotto
 *
 * Thoth — experimental fixed-plan load/validate for EGAR-LX pilots
 *
 * Licensed under the MIT License (see LICENSE in project root)
 */
#ifndef THOTH_FIXED_PLAN_RUN_H
#define THOTH_FIXED_PLAN_RUN_H

#include "plan.h"

#include <string>

namespace Thoth {

/** Trim leading/trailing ASCII whitespace for goal identity checks. */
std::string normalizeFixedPlanGoalText(const std::string& text);

/**
 * Validate an experimental frozen RETRIEVAL → LLM plan against expected_goal.
 * On failure sets error and returns false. Does not modify plan.
 */
bool validateFixedExperimentalPlan(const Plan& plan,
                                   const std::string& expected_goal,
                                   std::string& error);

/**
 * Load Plan::from_json from a local file and validate.
 * Fail-closed: parse or validation errors return false and do not invent a plan.
 */
bool loadFixedExperimentalPlanFile(const std::string& path,
                                   const std::string& expected_goal,
                                   Plan& out,
                                   std::string& error);

/** Stable SHA-256 of plan.to_json().dump() after load/normalize. */
std::string fixedExperimentalPlanSha256(const Plan& plan);

/** RETRIEVAL payload.query, or empty. */
std::string fixedExperimentalRetrievalQuery(const Plan& plan);

/** LLM payload.prompt if nonempty, else description. */
std::string fixedExperimentalSynthesisTask(const Plan& plan);

} // namespace Thoth

#endif
