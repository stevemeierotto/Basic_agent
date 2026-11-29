/*
 * Copyright (c) 2026 Steve Meierotto
 *
 * Thoth — one-shot EGAR-LX fixed-evidence goal file
 *
 * Licensed under the MIT License (see LICENSE in project root)
 */
#ifndef THOTH_FIXED_EVIDENCE_GOAL_RUN_H
#define THOTH_FIXED_EVIDENCE_GOAL_RUN_H

#include "plan.h"

#include <string>

namespace Thoth {

class ExecutiveController;

/**
 * Read one local goal file. The returned text is the file contents.
 * A missing path, a non-file, an unreadable file, a NUL byte, or a
 * whitespace-only file sets error and returns false. This does not
 * execute a goal and does not consume the one-goal slot.
 */
bool readFixedEvidenceGoalFile(const std::string& path,
                               std::string& goal,
                               std::string& error);

/**
 * Run one goal through ExecutiveController::execute_fixed_evidence_goal
 * and wait until that goal reaches a terminal state.
 *
 * Return contract:
 * - true  → the controller reached a terminal state (COMPLETED, FAILED, or
 *           ABORTED). Inspect terminal_state for which.
 * - false → the goal did not start, or did not reach a terminal state.
 *           terminal_state is cleared; error explains why.
 *
 * true does NOT mean successful execution. Callers that need a successful
 * spine completion must also require terminal_state == "COMPLETED"
 * (see fixedEvidenceExecutionSucceeded). Experimental fixed-plan entry
 * points (EngineRuntime / CLI with a plan path) apply that distinction.
 *
 * The first call in the process consumes the slot. A later call returns
 * false and does not start another goal. Empty text does not consume the
 * slot. An absent or invalid evidence directory does not consume the slot
 * and does not enable containment. Production Run, /goal, chat, --serve,
 * and --execute do not call this.
 */
bool runFixedEvidenceGoal(ExecutiveController& controller,
                          const std::string& goal,
                          const std::string& evidence_directory,
                          std::string& error,
                          std::string& terminal_state,
                          const Plan* fixed_experimental_plan = nullptr);

/** Read path, then runFixedEvidenceGoal. Same return contract. */
bool runFixedEvidenceGoalFile(ExecutiveController& controller,
                              const std::string& path,
                              const std::string& evidence_directory,
                              std::string& error,
                              std::string& terminal_state,
                              const Plan* fixed_experimental_plan = nullptr);

/**
 * Load/validate optional --fixed-plan file, then run fixed-evidence goal.
 * When fixed_plan_path is nonempty, invalid plans fail closed (no live planning).
 * Same return contract as runFixedEvidenceGoal (terminal ≠ successful).
 */
bool runFixedEvidenceGoalFileWithOptionalFixedPlan(ExecutiveController& controller,
                                                   const std::string& goal_path,
                                                   const std::string& evidence_directory,
                                                   const std::string& fixed_plan_path,
                                                   std::string& error,
                                                   std::string& terminal_state);

/**
 * True only when runFixedEvidenceGoal (or file variants) returned true and
 * terminal_state is COMPLETED. Use this for experimental success checks.
 */
bool fixedEvidenceExecutionSucceeded(bool reached_terminal,
                                     const std::string& terminal_state);

} // namespace Thoth

#endif
