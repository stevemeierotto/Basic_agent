/*
 * Copyright (c) 2025 Steve Meierotto
 * 
 * Thoth — WorkflowEngine Implementation Phase 1.7 (Error Handling Audit)
 *
 * Licensed under the MIT License (see LICENSE in project root)
 */

#include "../include/workflow_engine.h"
#include "../include/llm_timeout_policy.h"
#include "../include/agent_context_retrieval.h"
#include "../include/tools.h"
#include "../include/rag.h"
#include "../include/e2_strict_retrieval.h"
#include "../include/e2_strict_enforcement.h"
#include "../include/episodic_learning_eval.h"
#include "../include/decision_trace.h"
#include "../include/config.h"
#include "../include/runtime_latency_config.h"
#include "../include/generation_budget.h"
#include "../include/generation_call_log.h"
#include "../include/embedding_call.h"
#include "../include/goal_text_utils.h"
#include "../include/fixed_evidence_containment.h"
#include "../include/alp_sha256.h"
#include "../include/grag_diagnostics.h"
#include "../include/memory.h"
#include "../include/step_metrics_repository.h"
#include "../include/llm_interface.h"
#include "../include/synthesis_output_guard.h"
#include "../include/planner_injection_config.h"
#include "../include/plan_reuse_config.h"
#include "../include/experience_provenance.h"
#include "../include/experience_capture.h"
#include "../include/predecessor_lineage.h"
#include "../include/grag_scorer.h"
#include "../include/logger.h"
#include "../include/retrieval_step_query.h"
#include "../include/evaluate_step_operands.h"
#include "../include/utf8_text.h"
#include <chrono>
#include <algorithm>
#include <iostream>
#include <iterator>
#include <sstream>
#include <cstdlib>
#include <thread>
#include <unordered_map>
#include <unordered_set>

namespace Thoth {

namespace {

/** Experimental synthesis EGAR path. Unset / unknown → off (production default). */
enum class SynthesisTrajectoryInjectionMode { Off, On, Sham };

SynthesisTrajectoryInjectionMode parseSynthesisTrajectoryInjectionMode() {
    const char* raw = std::getenv("THOTH_SYNTHESIS_TRAJECTORY_INJECTION");
    if (raw == nullptr || raw[0] == '\0') {
        return SynthesisTrajectoryInjectionMode::Off;
    }
    const std::string value(raw);
    if (value == "off") {
        return SynthesisTrajectoryInjectionMode::Off;
    }
    if (value == "on") {
        return SynthesisTrajectoryInjectionMode::On;
    }
    if (value == "sham") {
        return SynthesisTrajectoryInjectionMode::Sham;
    }
    return SynthesisTrajectoryInjectionMode::Off;
}

const char* synthesisTrajectoryInjectionModeName(SynthesisTrajectoryInjectionMode mode) {
    switch (mode) {
        case SynthesisTrajectoryInjectionMode::Off: return "off";
        case SynthesisTrajectoryInjectionMode::On: return "on";
        case SynthesisTrajectoryInjectionMode::Sham: return "sham";
    }
    return "off";
}

/**
 * Experimental FIXED-PLAN / synthesis termination control.
 * THOTH_SYNTHESIS_STOP_ON_ANSWER=1 → pass {"\nStop."} to generateCall.
 * Unset / any other value → empty stop list (production default).
 * Does not alter prompts, response text, or completion classification.
 */
std::vector<std::string> synthesisStopSequencesFromEnv() {
    const char* raw = std::getenv("THOTH_SYNTHESIS_STOP_ON_ANSWER");
    if (raw == nullptr || raw[0] == '\0') {
        return {};
    }
    if (std::string(raw) != "1") {
        return {};
    }
    return {"\nStop."};
}

constexpr const char* kPriorSynthesisExcerptMarker =
    "Prior synthesis (unverified experience, excerpt): ";

std::string makeShamNonDiagnosticPlaceholder(std::size_t length) {
    static constexpr const char* kToken = "SHAM_NON_DIAGNOSTIC_PLACEHOLDER ";
    if (length == 0) {
        return {};
    }
    std::string out;
    out.reserve(length);
    while (out.size() < length) {
        out.append(kToken);
    }
    out.resize(length);
    return out;
}

/** Keep wrapper/metadata; replace only the diagnostic excerpt body (length-matched). */
std::string applyShamPriorSynthesisExcerpt(const std::string& formatted) {
    const auto pos = formatted.find(kPriorSynthesisExcerptMarker);
    if (pos == std::string::npos) {
        return formatted;
    }
    const std::size_t start = pos + std::char_traits<char>::length(kPriorSynthesisExcerptMarker);
    std::string head = formatted.substr(0, start);
    std::string excerpt = formatted.substr(start);
    bool trailingNewline = false;
    if (!excerpt.empty() && excerpt.back() == '\n') {
        trailingNewline = true;
        excerpt.pop_back();
    }
    std::string sham = makeShamNonDiagnosticPlaceholder(excerpt.size());
    if (trailingNewline) {
        sham.push_back('\n');
    }
    return head + sham;
}

struct SynthesisExperienceAudit {
    std::string mode = "off";
    bool experience_injected = false;
    bool experience_dropped_for_budget = false;
    std::string skip_reason;
    std::string trajectory_id;
    std::string prior_goal;
    std::string plan_origin;
    bool learning_eligible = false;
    float unboosted_similarity = 0.0f;
    float min_unboosted_similarity = Thoth::PlannerTrajectory::kMinSimilarityFloor;
    bool synthesis_included = false;
    int synthesis_excerpt_chars = 0;
    std::string lesson_role;
    float success_score = 0.0f;
    int experience_chars = 0;

    nlohmann::json toJson() const {
        return {
            {"mode", mode},
            {"experience_injected", experience_injected},
            {"experience_dropped_for_budget", experience_dropped_for_budget},
            {"skip_reason", skip_reason},
            {"trajectory_id", trajectory_id},
            {"prior_goal", prior_goal},
            {"plan_origin", plan_origin},
            {"learning_eligible", learning_eligible},
            {"unboosted_similarity", unboosted_similarity},
            {"min_unboosted_similarity", min_unboosted_similarity},
            {"synthesis_included", synthesis_included},
            {"synthesis_excerpt_chars", synthesis_excerpt_chars},
            {"lesson_role", lesson_role},
            {"success_score", success_score},
            {"experience_chars", experience_chars},
        };
    }
};

std::string synthesisFooterText() {
    // SYNTH-FOOTER-AB-1 temporary experimental selector. Remove after the A/B
    // experiment closes: keep only the revised footer (default when unset).
    // THOTH_SYNTHESIS_FOOTER_VARIANT=legacy|revised — unset and unknown → revised.
    const char* footerVariantEnv = std::getenv("THOTH_SYNTHESIS_FOOTER_VARIANT");
    const bool useLegacyFooter =
        footerVariantEnv != nullptr && std::string(footerVariantEnv) == "legacy";
    if (useLegacyFooter) {
        return std::string(
                   "Follow the answer format and stopping point requested in the current goal. ")
            + "Stop when that requested answer is complete. "
            + "Do not continue past it with extra command variations. "
            + "When the goal requests a longer explanation, write that explanation and then stop.";
    }
    return std::string("Follow the answer format requested in the current goal. ")
        + "Answer every section requested in the current goal before stopping. "
        + "Once those sections are complete, stop. "
        + "Do not invent additional instruction lists or rules. "
        + "Do not add meta-commentary about satisfying the goal or meeting the requested format. "
        + "Do not continue past the completed answer with extra elaboration, alternatives, or "
          "command variations.";
}

/**
 * Build optional [Prior Experience — unverified] section.
 * Reuses planner retrieval + formatTrajectoryInjection. Does not alter ranking.
 */
std::string buildSynthesisExperienceSection(SynthesisTrajectoryInjectionMode mode,
                                            const std::string& currentGoal,
                                            const StepExecutionContext& context,
                                            Memory* memory,
                                            RAGPipeline* rag,
                                            std::size_t remainingBudget,
                                            SynthesisExperienceAudit& audit) {
    audit.mode = synthesisTrajectoryInjectionModeName(mode);
    audit.min_unboosted_similarity = Thoth::PlannerTrajectory::kMinSimilarityFloor;

    if (mode == SynthesisTrajectoryInjectionMode::Off) {
        audit.skip_reason = "flag_off";
        return {};
    }
    if (remainingBudget == 0) {
        audit.skip_reason = "budget";
        audit.experience_dropped_for_budget = true;
        return {};
    }
    if (!memory || !rag || !rag->engine) {
        audit.skip_reason = "no_runtime";
        return {};
    }

    std::vector<float> goal_embedding = context.goal_embedding;
    if (goal_embedding.empty() || !rag->engine->acceptsStoredEmbedding(goal_embedding)) {
        goal_embedding = rag->engine->embed(currentGoal);
        if (!rag->engine->acceptsStoredEmbedding(goal_embedding)) {
            goal_embedding.clear();
        }
    }
    if (goal_embedding.empty()) {
        audit.skip_reason = "no_embedding";
        return {};
    }

    const std::string live_pin = rag->engine->makeCompatibilityId();
    auto trajectories = memory->retrieveSimilarTrajectories(
        goal_embedding, Thoth::PlannerInjection::kMaxTrajectoryInject, live_pin);
    if (trajectories.empty()) {
        audit.skip_reason = "no_match";
        return {};
    }

    const auto& t = trajectories.front();
    audit.trajectory_id = t.trajectory_id;
    audit.prior_goal = t.goal;
    audit.plan_origin = Thoth::normalizePlanOrigin(t.plan_origin);
    audit.learning_eligible = Thoth::learningEligibleOrigin(t.plan_origin);
    audit.success_score = t.success_score;
    audit.lesson_role =
        Thoth::trajectoryLessonRoleName(Thoth::classifyTrajectoryLessonRole(t.success_score));

    if (!audit.learning_eligible) {
        audit.skip_reason = "not_learning_eligible";
        return {};
    }

    const std::string cleanedCurrent = Thoth::cleanGoalForStorage(currentGoal);
    const std::string cleanedPrior = Thoth::cleanGoalForStorage(t.goal);
    if (!cleanedCurrent.empty() && cleanedCurrent == cleanedPrior) {
        audit.skip_reason = "same_goal";
        return {};
    }

    float unboosted_similarity = 0.0f;
    if (!goal_embedding.empty() && !t.embedding.empty()
        && goal_embedding.size() == t.embedding.size()) {
        unboosted_similarity = GragScorer::cosine_similarity(goal_embedding, t.embedding);
    }
    audit.unboosted_similarity = unboosted_similarity;

    const bool include_prior_synthesis =
        unboosted_similarity >= Thoth::PlannerTrajectory::kMinSimilarityFloor;
    if (!include_prior_synthesis) {
        audit.skip_reason = "below_floor";
        return {};
    }

    std::string formatted = Thoth::formatTrajectoryInjection(
        t.goal,
        t.success_score,
        t.trajectory_json,
        true,
        Thoth::PlannerInjection::kMaxPriorSynthesisChars);
    const bool synthesis_included =
        formatted.find(kPriorSynthesisExcerptMarker) != std::string::npos;
    audit.synthesis_included = synthesis_included;
    if (!synthesis_included) {
        audit.skip_reason = "no_excerpt";
        return {};
    }
    audit.synthesis_excerpt_chars = static_cast<int>(
        Thoth::extractPriorSynthesisExcerpt(t.trajectory_json,
                                            Thoth::PlannerInjection::kMaxPriorSynthesisChars)
            .size());

    if (mode == SynthesisTrajectoryInjectionMode::Sham) {
        formatted = applyShamPriorSynthesisExcerpt(formatted);
    }

    std::ostringstream section;
    section << "[Prior Experience — unverified]\n";
    section << formatted;
    if (formatted.empty() || formatted.back() != '\n') {
        section << "\n";
    }
    section << "Prefer [Retrieved Context] when it conflicts with prior experience.\n";
    section << "Prior experience is not evidence that the past diagnosis was correct.\n\n";
    const std::string block = section.str();
    if (block.size() > remainingBudget) {
        audit.skip_reason = "budget";
        audit.experience_dropped_for_budget = true;
        audit.experience_chars = static_cast<int>(block.size());
        return {};
    }

    audit.experience_injected = true;
    audit.experience_chars = static_cast<int>(block.size());
    audit.skip_reason.clear();
    return block;
}

void logSynthesisTrajectoryInjection(const SynthesisExperienceAudit& audit) {
    if (audit.mode == "off") {
        return;
    }
    StructuredLogger::instance().log(
        LogLevel::Info,
        "workflow",
        "SYNTHESIS_TRAJECTORY_INJECTION",
        audit.experience_injected ? "Injected trajectory experience into synthesis prompt"
                                  : "Skipped synthesis trajectory experience injection",
        audit.toJson());
}

std::string extractToolName(const nlohmann::json& payload) {
    std::string name = payload.value("tool", "");
    if (name.empty()) {
        name = payload.value("tool_name", "");
    }
    return name;
}

nlohmann::json extractToolArgs(const nlohmann::json& payload) {
    nlohmann::json args = nlohmann::json::object();
    if (payload.contains("args") && payload["args"].is_object()) {
        args = payload["args"];
    } else {
        static const char* skipKeys[] = {"tool", "tool_name", "query", "top_k", "plan_id", "args"};
        for (auto it = payload.begin(); it != payload.end(); ++it) {
            bool skip = false;
            for (const char* key : skipKeys) {
                if (it.key() == key) {
                    skip = true;
                    break;
                }
            }
            if (!skip) {
                args[it.key()] = it.value();
            }
        }
    }
    if (payload.contains("operation") && payload["operation"].is_string()) {
        args["operation"] = payload["operation"];
    }
    return args;
}

bool objectHasToolMarker(const nlohmann::json& value) {
    return value.is_object() && (value.contains("tool") || value.contains("tool_name"));
}

std::string markerText(const nlohmann::json& value) {
    if (value.is_string()) {
        return value.get<std::string>();
    }
    return value.dump();
}

std::string markerLabel(const nlohmann::json& object) {
    if (!object.is_object()) {
        return {};
    }
    if (object.contains("tool")) {
        return markerText(object["tool"]);
    }
    if (object.contains("tool_name")) {
        return markerText(object["tool_name"]);
    }
    return {};
}

bool toolExecutionMarkerPresent(const PlanStep& step) {
    if (objectHasToolMarker(step.payload)) {
        return true;
    }
    if (step.tool.is_string()) {
        return true;
    }
    if (objectHasToolMarker(step.tool)) {
        return true;
    }
    return !step.tool.is_null() && !step.tool.is_object() && !step.tool.is_string();
}

std::string safeRequestedToolName(const PlanStep& step) {
    if (objectHasToolMarker(step.payload)) {
        return markerLabel(step.payload);
    }
    if (step.tool.is_string()) {
        return step.tool.get<std::string>();
    }
    if (objectHasToolMarker(step.tool)) {
        return markerLabel(step.tool);
    }
    if (!step.tool.is_null() && !step.tool.is_object() && !step.tool.is_string()) {
        return step.tool.dump();
    }
    return {};
}

bool mockLLMEnabled() {
    const char* mock = std::getenv("THOTH_MOCK_LLM");
    return mock && (std::string(mock) == "1" || std::string(mock) == "true");
}

bool mockLLMDelayEnabled(int& delayMsOut) {
    const char* mock = std::getenv("THOTH_MOCK_LLM_DELAY_MS");
    if (!mock || !*mock) {
        return false;
    }
    try {
        delayMsOut = std::max(0, std::stoi(mock));
        return delayMsOut > 0;
    } catch (...) {
        return false;
    }
}

static bool llmResponseIsError(const std::string& response) {
    return response.find("[Error]") != std::string::npos;
}

bool mockStepTimeoutEnabled() {
    const char* mock = std::getenv("THOTH_MOCK_STEP_TIMEOUT");
    return mock && (std::string(mock) == "1" || std::string(mock) == "true");
}

bool mockEpisodicEnabled() {
    const char* mock = std::getenv("THOTH_MOCK_EPISODIC");
    return mock && (std::string(mock) == "1" || std::string(mock) == "true");
}

bool priorRetrievalContainsToken(const std::vector<PriorStepContext>& priorSteps,
                                 const std::string& token) {
    if (token.empty()) {
        return true;
    }
    for (const auto& prior : priorSteps) {
        if (static_cast<StepType>(prior.step_type) != StepType::RETRIEVAL) {
            continue;
        }
        if (!prior.result.contains("data") || !prior.result["data"].is_object()) {
            continue;
        }
        const auto& data = prior.result["data"];
        if (!data.contains("chunks") || !data["chunks"].is_array()) {
            continue;
        }
        for (const auto& chunk : data["chunks"]) {
            if (!chunk.is_object()) {
                continue;
            }
            const std::string file = chunk.value("file", "");
            const std::string content = chunk.value("content", "");
            if (content.find(token) != std::string::npos) {
                return true;
            }
            if (!file.empty() && file.find(token) != std::string::npos) {
                return true;
            }
        }
    }
    return false;
}

/**
 * Successful evaluate records delivered to a dependent LLM step.
 * Records are atomic: each is either full or omitted, never text-truncated.
 */
struct ComputationProvenance {
    nlohmann::json included = nlohmann::json::array();
    std::string delivery = "none";
};

std::unordered_set<std::string> dependencyClosure(
    const PlanStep& consumer,
    const std::vector<PriorStepContext>& priorSteps) {
    std::unordered_map<std::string, const PriorStepContext*> byId;
    for (const auto& prior : priorSteps) {
        byId[prior.step_id] = &prior;
    }

    std::unordered_set<std::string> closure;
    std::vector<std::string> pending(consumer.depends_on.begin(), consumer.depends_on.end());
    while (!pending.empty()) {
        std::string id = std::move(pending.back());
        pending.pop_back();
        if (!closure.insert(id).second) {
            continue;
        }
        const auto it = byId.find(id);
        if (it == byId.end()) {
            continue;
        }
        for (const auto& dependency : it->second->depends_on) {
            pending.push_back(dependency);
        }
    }
    return closure;
}

std::string buildVerifiedComputationsSection(
    const PlanStep& consumer,
    const std::vector<PriorStepContext>& priorSteps,
    std::size_t remainingBudget,
    ComputationProvenance& provenance) {
    provenance.included = nlohmann::json::array();
    provenance.delivery = "none";

    const auto closure = dependencyClosure(consumer, priorSteps);
    struct Candidate {
        std::string step_id;
        nlohmann::json record;
        std::string serialized;
        std::string content_sha;
    };
    std::vector<Candidate> candidates;
    for (const auto& prior : priorSteps) {
        if (closure.find(prior.step_id) == closure.end()
            || static_cast<StepType>(prior.step_type) != StepType::TOOL
            || prior.tool_name != "evaluate"
            || !prior.result.is_object()
            || prior.result.value("status", "") != "success"
            || !prior.result.contains("goal_plan_authorization")
            || !prior.result["goal_plan_authorization"].is_object()
            || !prior.result["goal_plan_authorization"].value("authorized", false)
            || prior.result["goal_plan_authorization"].value("policy", "")
                != "evaluate_only"
            || !prior.result.contains("data")
            || !prior.result["data"].is_object()) {
            continue;
        }
        const auto& data = prior.result["data"];
        if (data.value("kind", "") != "framework_computation"
            || !data.contains("ops")
            || !data["ops"].is_array()) {
            continue;
        }

        nlohmann::json record = {
            {"source_step_id", prior.step_id},
            {"kind", "framework_computation"},
            {"verification_scope",
             data.value("verification_scope", "arithmetic_comparison_boolean_only")},
            {"disclaimer",
             data.value(
                 "disclaimer",
                 "Results verify only the supplied operations; operand provenance and "
                 "domain interpretation are not independently verified.")},
            {"operations", data["ops"]},
        };
        const std::string serialized = record.dump();
        candidates.push_back(
            {prior.step_id, record, serialized, Thoth::sha256Hex(serialized)});
    }
    if (candidates.empty()) {
        return {};
    }

    static constexpr const char* kHeader =
        "[Verified computations — deterministic framework]\n"
        "These records reproduce deterministic operations on caller-supplied operands. "
        "They do not independently verify operand provenance, document identity, or "
        "domain/policy interpretation.\n\n";
    const std::size_t headerBytes = std::char_traits<char>::length(kHeader);
    bool anyFull = false;
    bool anyOmitted = false;
    std::ostringstream body;
    std::size_t used = headerBytes;

    for (const auto& candidate : candidates) {
        const std::string prefix =
            std::string("--- computation_step:") + candidate.step_id + " ---\n";
        const std::string piece = prefix + candidate.serialized + "\n\n";
        const bool fits = remainingBudget >= headerBytes
            && used + piece.size() <= remainingBudget;
        provenance.included.push_back({
            {"type", "framework_computation"},
            {"source_step_id", candidate.step_id},
            {"content_sha256", candidate.content_sha},
            {"verification_scope",
             candidate.record.value("verification_scope", "")},
            {"delivery", fits ? "full" : "omitted"},
            {"source_chars", static_cast<int>(candidate.serialized.size())},
            {"delivered_chars", fits ? static_cast<int>(candidate.serialized.size()) : 0},
        });
        if (fits) {
            body << piece;
            used += piece.size();
            anyFull = true;
        } else {
            anyOmitted = true;
        }
    }

    if (!anyFull) {
        provenance.delivery = "omitted";
        return {};
    }
    provenance.delivery = anyOmitted ? "partial" : "full";
    return std::string(kHeader) + body.str();
}

/**
 * Prior in-episode LLM conclusions for later LLM synthesis.
 * Evidence budget is never reduced for this section. Empty text when there are
 * no candidates or none fit — preserves byte-identical single-LLM prompts.
 * When every conclusion fits, plan order is preserved. Under leftover-budget
 * pressure, successful conclusions from the consumer's direct declared
 * dependencies are packed before other prior conclusions.
 *
 * delivery (overall / per entry): none | full | partial | omitted
 */
struct IntermediateConclusionProvenance {
    nlohmann::json included = nlohmann::json::array();
    std::string delivery = "none";
    bool truncated = false;
};

std::string extractPriorLlmResponseText(const PriorStepContext& prior) {
    if (static_cast<StepType>(prior.step_type) != StepType::LLM) {
        return {};
    }
    if (!prior.result.contains("data") || !prior.result["data"].is_object()) {
        return {};
    }
    const auto& data = prior.result["data"];
    if (!data.contains("response") || !data["response"].is_string()) {
        return {};
    }
    return data["response"].get<std::string>();
}

std::string fullIntermediateConclusionPiece(const std::string& step_id,
                                            const std::string& response) {
    std::ostringstream block;
    block << "--- prior_step:" << step_id << " (provisional) ---\n";
    block << response;
    if (!response.empty() && response.back() != '\n') {
        block << "\n";
    }
    block << "\n";
    return block.str();
}

std::string buildPriorIntermediateConclusionsSection(
    const PlanStep& consumer, const std::vector<PriorStepContext>& priorSteps,
    std::size_t remainingBudget, IntermediateConclusionProvenance& provenance) {
    provenance.included = nlohmann::json::array();
    provenance.delivery = "none";
    provenance.truncated = false;

    struct Candidate {
        std::string step_id;
        std::string response;
        std::string content_sha;
    };
    std::vector<Candidate> candidates;
    for (const auto& prior : priorSteps) {
        const std::string response = extractPriorLlmResponseText(prior);
        if (response.empty()) {
            continue;
        }
        candidates.push_back(
            {prior.step_id, response, Thoth::sha256Hex(response)});
    }
    if (candidates.empty()) {
        return {};
    }

    std::ostringstream header;
    header << "[Prior Intermediate Conclusions — provisional / model-generated]\n";
    header << "The following are earlier model conclusions from this episode. "
              "They are provisional, model-generated information — not retrieved evidence.\n";
    header << "When they conflict with [Retrieved Context], examine the conflict against "
              "the available evidence and reconsider the conclusions. "
              "Do not automatically accept either source.\n\n";
    const std::string headerText = header.str();

    auto pushOmittedAll = [&]() {
        for (const auto& c : candidates) {
            provenance.included.push_back({
                {"type", "prior_llm_step"},
                {"step_id", c.step_id},
                {"content_sha256", c.content_sha},
                {"delivery", "omitted"},
                {"source_chars", static_cast<int>(c.response.size())},
                {"delivered_chars", 0},
            });
        }
        provenance.delivery = "omitted";
        provenance.truncated = false;
    };

    if (remainingBudget == 0 || headerText.size() > remainingBudget) {
        pushOmittedAll();
        return {};
    }

    std::size_t allFullBytes = headerText.size();
    for (const auto& c : candidates) {
        allFullBytes += fullIntermediateConclusionPiece(c.step_id, c.response).size();
    }
    if (allFullBytes > remainingBudget) {
        std::unordered_set<std::string> direct(consumer.depends_on.begin(),
                                               consumer.depends_on.end());
        if (!direct.empty() && candidates.size() > 1) {
            std::vector<Candidate> preferred;
            std::vector<Candidate> rest;
            preferred.reserve(candidates.size());
            rest.reserve(candidates.size());
            for (auto& candidate : candidates) {
                if (direct.find(candidate.step_id) != direct.end()) {
                    preferred.push_back(std::move(candidate));
                } else {
                    rest.push_back(std::move(candidate));
                }
            }
            preferred.insert(preferred.end(), std::make_move_iterator(rest.begin()),
                             std::make_move_iterator(rest.end()));
            candidates.swap(preferred);
        }
    }

    std::ostringstream body;
    std::size_t used = headerText.size();
    bool anyFull = false;
    bool anyPartial = false;
    bool anyOmitted = false;
    bool stopAccepting = false;

    for (const auto& c : candidates) {
        if (stopAccepting) {
            provenance.included.push_back({
                {"type", "prior_llm_step"},
                {"step_id", c.step_id},
                {"content_sha256", c.content_sha},
                {"delivery", "omitted"},
                {"source_chars", static_cast<int>(c.response.size())},
                {"delivered_chars", 0},
            });
            anyOmitted = true;
            continue;
        }

        const std::string fullPiece = fullIntermediateConclusionPiece(c.step_id, c.response);

        if (used + fullPiece.size() <= remainingBudget) {
            body << fullPiece;
            used += fullPiece.size();
            provenance.included.push_back({
                {"type", "prior_llm_step"},
                {"step_id", c.step_id},
                {"content_sha256", c.content_sha},
                {"delivery", "full"},
                {"source_chars", static_cast<int>(c.response.size())},
                {"delivered_chars", static_cast<int>(c.response.size())},
            });
            anyFull = true;
            continue;
        }

        // Partial: emit as much of this conclusion as fits (header line + body).
        static constexpr const char* kTruncMarker = "\n...(truncated)...\n";
        const std::string linePrefix =
            std::string("--- prior_step:") + c.step_id + " (provisional) ---\n";
        if (used + linePrefix.size() + std::char_traits<char>::length(kTruncMarker) + 1
            > remainingBudget) {
            provenance.included.push_back({
                {"type", "prior_llm_step"},
                {"step_id", c.step_id},
                {"content_sha256", c.content_sha},
                {"delivery", "omitted"},
                {"source_chars", static_cast<int>(c.response.size())},
                {"delivered_chars", 0},
            });
            anyOmitted = true;
            stopAccepting = true;
            continue;
        }

        const std::size_t room = remainingBudget - used - linePrefix.size()
            - std::char_traits<char>::length(kTruncMarker);
        std::string delivered = Thoth::Utf8::truncatePrefix(c.response, room);
        std::ostringstream partialBlock;
        partialBlock << linePrefix << delivered << kTruncMarker;
        const std::string piece = partialBlock.str();
        if (used + piece.size() > remainingBudget || delivered.empty()) {
            provenance.included.push_back({
                {"type", "prior_llm_step"},
                {"step_id", c.step_id},
                {"content_sha256", c.content_sha},
                {"delivery", "omitted"},
                {"source_chars", static_cast<int>(c.response.size())},
                {"delivered_chars", 0},
            });
            anyOmitted = true;
            stopAccepting = true;
            continue;
        }

        body << piece;
        used += piece.size();
        provenance.included.push_back({
            {"type", "prior_llm_step"},
            {"step_id", c.step_id},
            {"content_sha256", c.content_sha},
            {"delivery", "partial"},
            {"source_chars", static_cast<int>(c.response.size())},
            {"delivered_chars", static_cast<int>(delivered.size())},
        });
        anyPartial = true;
        provenance.truncated = true;
        stopAccepting = true; // no room for further conclusions after a partial
    }

    const std::string bodyText = body.str();
    if (bodyText.empty()) {
        // Header alone is not useful; treat as full omit (rebuild clean omit list).
        provenance.included = nlohmann::json::array();
        pushOmittedAll();
        return {};
    }

    if (anyPartial || (anyFull && anyOmitted)) {
        provenance.delivery = "partial";
    } else if (anyFull && !anyOmitted && !anyPartial) {
        provenance.delivery = "full";
    } else {
        provenance.delivery = "partial";
    }

    return headerText + bodyText;
}

std::string buildRetrievedContext(const std::vector<PriorStepContext>& priorSteps,
                                  std::size_t maxChars,
                                  bool* truncatedOut,
                                  std::vector<std::string>* includedContentSha256Out,
                                  nlohmann::json* includedEvidenceOut,
                                  const std::string& recoveryFirstStepId = {}) {
    if (truncatedOut) {
        *truncatedOut = false;
    }
    if (includedContentSha256Out) {
        includedContentSha256Out->clear();
    }
    if (includedEvidenceOut) {
        *includedEvidenceOut = nlohmann::json::array();
    }
    std::vector<const PriorStepContext*> ordered;
    ordered.reserve(priorSteps.size());
    const PriorStepContext* recoveryPrior = nullptr;
    for (const auto& prior : priorSteps) {
        if (static_cast<StepType>(prior.step_type) != StepType::RETRIEVAL) {
            continue;
        }
        if (!recoveryFirstStepId.empty() && prior.step_id == recoveryFirstStepId) {
            recoveryPrior = &prior;
            continue;
        }
        ordered.push_back(&prior);
    }
    if (recoveryPrior) {
        ordered.insert(ordered.begin(), recoveryPrior);
    }
    std::ostringstream oss;
    std::size_t used = 0;
    for (const PriorStepContext* priorPtr : ordered) {
        const auto& prior = *priorPtr;
        if (!prior.result.contains("data") || !prior.result["data"].is_object()) {
            continue;
        }
        const auto& data = prior.result["data"];
        if (!data.contains("chunks") || !data["chunks"].is_array()) {
            continue;
        }
        const auto& chunks = data["chunks"];
        for (std::size_t chunk_index = 0; chunk_index < chunks.size(); ++chunk_index) {
            const auto& chunk = chunks[chunk_index];
            if (!chunk.is_object()) {
                continue;
            }
            const std::string file = chunk.value("file", "");
            const std::string content = chunk.value("content", "");
            if (content.empty()) {
                continue;
            }
            std::ostringstream block;
            if (!file.empty()) {
                block << "--- " << file << " ---\n";
            }
            block << content << "\n\n";
            const std::string piece = block.str();
            if (maxChars > 0 && used + piece.size() > maxChars) {
                if (truncatedOut) {
                    *truncatedOut = true;
                }
                return oss.str();
            }
            oss << piece;
            used += piece.size();
            // Observation only: same inclusion decision as the prompt text above.
            const std::string content_sha = Thoth::sha256Hex(content);
            if (includedContentSha256Out) {
                includedContentSha256Out->push_back(content_sha);
            }
            if (includedEvidenceOut) {
                includedEvidenceOut->push_back(Thoth::ExperienceCapture::makeIncludedEvidenceRef(
                    prior.step_id, content_sha, file, static_cast<int>(chunk_index)));
            }
        }
    }
    return oss.str();
}

std::string buildLLMSynthesisPrompt(const PlanStep& step,
                                    const StepExecutionContext& context,
                                    Config* config,
                                    Memory* memory,
                                    RAGPipeline* rag,
                                    bool* contextTruncatedOut,
                                    std::vector<std::string>* includedContentSha256Out,
                                    SynthesisExperienceAudit* experienceAuditOut,
                                    nlohmann::json* includedEvidenceOut,
                                    ComputationProvenance* computationOut,
                                    IntermediateConclusionProvenance* intermediateOut,
                                    nlohmann::json* predecessorLineageProvOut) {
    std::string goal = context.goal;
    if (!goal.empty()) {
        auto [cleanGoal, _] = Thoth::splitPlanReuseInjection(goal);
        goal = cleanGoal;
    }

    std::string instruction;
    if (step.payload.is_object()) {
        instruction = step.payload.value("prompt", "");
    }
    if (instruction.empty()) {
        instruction = step.description;
    }
    if (instruction.empty()) {
        instruction = "Synthesize a concise answer for the goal using the retrieved context.";
    }

    std::ostringstream goalPart;
    if (!goal.empty()) {
        goalPart << "Goal: " << goal << "\n\n";
    }

    std::size_t maxContext = Thoth::RuntimeLatency::kDefaultSynthesisMaxContextChars;
    if (config && config->synthesis_max_context_chars > 0) {
        maxContext = static_cast<std::size_t>(config->synthesis_max_context_chars);
    }
    bool truncated = false;
    // Evidence budget unchanged: never shrink retrieved context to make room for experience.
    std::string recoveryFirstStepId;
    if (!context.information_gap_recovery_retrieval_step_id.empty() &&
        std::find(step.depends_on.begin(), step.depends_on.end(),
                  context.information_gap_recovery_retrieval_step_id) != step.depends_on.end()) {
        recoveryFirstStepId = context.information_gap_recovery_retrieval_step_id;
    }
    const std::string retrieved =
        buildRetrievedContext(context.prior_steps, maxContext, &truncated, includedContentSha256Out,
                              includedEvidenceOut, recoveryFirstStepId);
    if (contextTruncatedOut) {
        *contextTruncatedOut = truncated;
    }

    std::ostringstream retrievedPart;
    if (!retrieved.empty()) {
        retrievedPart << "[Retrieved Context]\n" << retrieved;
    } else {
        retrievedPart << "[Retrieved Context]\nNo relevant documents found.\n\n";
    }

    std::ostringstream taskFooterPart;
    taskFooterPart << "[Task]\n" << instruction << "\n\n";
    taskFooterPart << "Respond in natural language. Do not emit JSON or tool calls.\n";
    taskFooterPart << synthesisFooterText();

    const std::string goalText = goalPart.str();
    const std::string retrievedText = retrievedPart.str();
    const std::string taskFooterText = taskFooterPart.str();
    const std::size_t baseBytes = goalText.size() + retrievedText.size() + taskFooterText.size();

    // Leftover after fresh retrieval: dependency-scoped framework computations
    // first, then existing intermediate conclusions / checkpoint / lineage / experience.
    // Computation records are atomic (full or omitted), never misleadingly truncated.
    const std::size_t remainingAfterBase =
        (maxContext > baseBytes) ? (maxContext - baseBytes) : 0;
    ComputationProvenance computationProv;
    const std::string computationText = buildVerifiedComputationsSection(
        step, context.prior_steps, remainingAfterBase, computationProv);
    if (computationOut) {
        *computationOut = computationProv;
    }

    const std::size_t remainingAfterComputation =
        (remainingAfterBase > computationText.size())
            ? (remainingAfterBase - computationText.size())
            : 0;

    IntermediateConclusionProvenance intermediateProv;
    const std::string intermediateText = buildPriorIntermediateConclusionsSection(
        step, context.prior_steps, remainingAfterComputation, intermediateProv);
    if (intermediateOut) {
        *intermediateOut = intermediateProv;
    }

    const std::size_t remainingAfterIntermediate =
        (remainingAfterComputation > intermediateText.size())
            ? (remainingAfterComputation - intermediateText.size())
            : 0;

    // Option A: truncatable in-episode checkpoint after intermediates, before lineage.
    // Full accepted assessment stays on trajectory; context.in_episode_progress_brief
    // is already delivery-bounded by the executive.
    std::string checkpointText;
    const std::string& checkpointSource = context.in_episode_progress_brief;
    if (!checkpointSource.empty() && remainingAfterIntermediate > 0) {
        if (checkpointSource.size() <= remainingAfterIntermediate) {
            checkpointText = checkpointSource;
        } else {
            checkpointText =
                Thoth::capInjectionText(checkpointSource, remainingAfterIntermediate);
        }
        if (!checkpointText.empty() && checkpointText.back() != '\n') {
            if (checkpointText.size() < remainingAfterIntermediate) {
                checkpointText.push_back('\n');
            }
        }
    }
    const std::size_t remainingAfterCheckpoint =
        (remainingAfterIntermediate > checkpointText.size())
            ? (remainingAfterIntermediate - checkpointText.size())
            : 0;

    // Lineage delivery uses the same none|full|partial|omitted vocabulary as
    // intermediate conclusions (source_chars / delivered_chars / truncated).
    std::string lineageText;
    nlohmann::json lineageProv = context.predecessor_lineage_provenance.is_object()
        ? context.predecessor_lineage_provenance
        : nlohmann::json::object();
    const std::string& lineageSource = context.predecessor_lineage;
    const int lineageSourceChars = static_cast<int>(lineageSource.size());
    lineageProv["source_chars"] = lineageSourceChars;
    if (lineageSource.empty()) {
        lineageProv["delivery"] = "none";
        lineageProv["synthesis_delivery"] = "none";
        lineageProv["delivered_chars"] = 0;
        lineageProv["truncated"] = false;
    } else if (remainingAfterCheckpoint == 0) {
        lineageProv["delivery"] = "omitted";
        lineageProv["synthesis_delivery"] = "omitted";
        lineageProv["delivered_chars"] = 0;
        lineageProv["truncated"] = false;
    } else {
        const std::size_t lineageCap = std::min(
            remainingAfterCheckpoint, Thoth::PredecessorLineage::kMaxLineageChars);
        if (lineageSource.size() <= lineageCap) {
            lineageText = lineageSource;
            if (!lineageText.empty() && lineageText.back() != '\n') {
                lineageText.push_back('\n');
            }
            // Trailing newline may push one char over cap — treat as full if body fit.
            if (lineageText.size() > lineageCap) {
                lineageText = Thoth::capInjectionText(lineageSource, lineageCap);
                lineageProv["delivery"] = "partial";
                lineageProv["synthesis_delivery"] = "partial";
                lineageProv["truncated"] = true;
            } else {
                lineageProv["delivery"] = "full";
                lineageProv["synthesis_delivery"] = "full";
                lineageProv["truncated"] = false;
            }
        } else {
            lineageText = Thoth::capInjectionText(lineageSource, lineageCap);
            if (!lineageText.empty() && lineageText.back() != '\n'
                && lineageText.size() < lineageCap) {
                lineageText.push_back('\n');
            }
            lineageProv["delivery"] = lineageText.empty() ? "omitted" : "partial";
            lineageProv["synthesis_delivery"] = lineageProv["delivery"];
            lineageProv["truncated"] = !lineageText.empty();
        }
        lineageProv["delivered_chars"] = static_cast<int>(lineageText.size());
        lineageProv["synthesis_bytes"] = lineageText.size();
    }

    SynthesisExperienceAudit audit;
    audit.mode = synthesisTrajectoryInjectionModeName(parseSynthesisTrajectoryInjectionMode());
    std::string experienceText;
    const auto mode = parseSynthesisTrajectoryInjectionMode();
    if (mode == SynthesisTrajectoryInjectionMode::Off) {
        audit.mode = "off";
        audit.skip_reason = "flag_off";
    } else {
        const std::size_t remaining =
            (remainingAfterCheckpoint > lineageText.size())
                ? (remainingAfterCheckpoint - lineageText.size())
                : 0;
        experienceText = buildSynthesisExperienceSection(
            mode, goal, context, memory, rag, remaining, audit);
    }
    logSynthesisTrajectoryInjection(audit);
    if (experienceAuditOut) {
        *experienceAuditOut = audit;
    }

    if (predecessorLineageProvOut) {
        *predecessorLineageProvOut = lineageProv;
    }

    std::ostringstream prompt;
    prompt << goalText << retrievedText << computationText << intermediateText << checkpointText
           << lineageText << experienceText << taskFooterText;
    return prompt.str();
}

} // namespace

static int64_t nowMs() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

WorkflowEngine::WorkflowEngine(
    std::shared_ptr<ToolRegistry> toolRegistry,
    std::shared_ptr<RAGPipeline> ragPipeline,
    std::shared_ptr<Memory> memory,
    std::shared_ptr<StepMetricsRepository> metricsRepo,
    LLMInterface* llm)
    : toolRegistry_(toolRegistry),
      ragPipeline_(ragPipeline),
      memory_(memory),
      metricsRepo_(metricsRepo),
      llm_(llm) {}

void WorkflowEngine::setConfig(Config* cfg) {
    config_ = cfg;
}

StepResult WorkflowEngine::executeStep(const PlanStep& step,
                                       const std::string& planId,
                                       const StepExecutionContext& context) {
    Thoth::EmbeddingOwnerContext owner;
    owner.plan_id = planId;
    owner.session_id = context.session_id;
    owner.task_id = context.task_id;
    Thoth::EmbeddingOwnerScope ownerScope(owner);

    StepResult result;
    result.step_id = step.step_id;
    int64_t startTime = nowMs();
    
    DecisionTraceLogger traceLogger;
    DecisionTrace trace = traceLogger.startTrace("workflow_step", step.description.size());
    traceLogger.addStage(trace, "dispatch", true, "Executing step: " + step.description, 
        {{"plan_id", planId}, {"step_id", step.step_id}, {"type", static_cast<int>(step.type)}});

    if (mockStepTimeoutEnabled() && step.step_id == "timeout-step") {
        result.success = false;
        result.error_message = "Step execution timed out after 1ms";
        result.latency_ms = nowMs() - startTime;
        result.data = {{"status", "failed"}, {"error_message", result.error_message}};
        traceLogger.finishTrace(trace, false, result.error_message);
        traceLogger.writeTrace(trace);
        return result;
    }

    // Phase A: synthesis/LLM steps do not retry (avoids stacked attempts under one soft deadline).
    int maxAttempts = (step.type == StepType::LLM)
                          ? 1
                          : (1 + step.failure_policy.max_retries);
    bool success = false;
    StepResult currentAttempt;
    currentAttempt.step_id = step.step_id;

    for (int attempt = 1; attempt <= maxAttempts; ++attempt) {
        result.final_retry_count = attempt - 1;

        currentAttempt.step_id = step.step_id;
        try {
            switch (step.type) {
                case StepType::TOOL:
                    currentAttempt = executeTool(step, context);
                    break;
                case StepType::RETRIEVAL:
                    currentAttempt = executeRetrieval(step, planId, context);
                    break;
                case StepType::LLM:
                    currentAttempt = executeLLM(step, planId, context);
                    break;
                case StepType::NODE:
                    currentAttempt = executeNode(step);
                    break;
                default:
                    currentAttempt.success = false;
                    currentAttempt.error_message = "Unknown step type";
                    break;
            }
        } catch (const std::exception& e) {
            currentAttempt.success = false;
            currentAttempt.error_message = std::string("Internal dispatcher exception: ") + e.what();
        } catch (...) {
            currentAttempt.success = false;
            currentAttempt.error_message = "Internal dispatcher unknown exception";
        }

        if (currentAttempt.success) {
            result.success = true;
            result.data = currentAttempt.data;
            success = true;
            break;
        } else {
            result.success = false;
            result.error_message = currentAttempt.error_message;
            result.data = currentAttempt.data;
            traceLogger.addStage(trace, "attempt_failed", false, "Attempt " + std::to_string(attempt) + " failed", 
                {{"error", result.error_message}});
            
            if (attempt == maxAttempts) {
                break;
            }
        }
    }

    // B2 — one structural field forward per invocation; no semantic mutation.
    result.run_block_reason = currentAttempt.run_block_reason;

    result.latency_ms = nowMs() - startTime;

    if (success) {
        traceLogger.finishTrace(trace, true, "Step completed successfully");
    } else {
        traceLogger.finishTrace(trace, false, "Step failed after " + std::to_string(maxAttempts) + " attempts: " + result.error_message);
    }

    traceLogger.writeTrace(trace);

    if (metricsRepo_) {
        try {
            StepMetricsRepository::StepMetricRecord metric;
            metric.step_id = step.step_id;
            metric.plan_id = "unknown";
            if (step.payload.contains("plan_id")) {
                metric.plan_id = step.payload["plan_id"];
            }
            metric.tool_name = (step.type == StepType::TOOL) ? extractToolName(step.payload) : "";
            if (metric.tool_name.empty()) {
                metric.tool_name = "unknown";
            }
            metric.latency_ms = result.latency_ms;
            metric.retry_count = result.final_retry_count;
            metric.status = success ? "success" : "failed";
            metric.timestamp_ms = nowMs();
            metricsRepo_->storeMetric(metric);
        } catch (...) {} 
    }

    return result;
}

std::future<StepResult> WorkflowEngine::executeStepAsync(const PlanStep& step,
                                                       const std::string& planId,
                                                       const StepExecutionContext& context) {
    return std::async(std::launch::async, [this, step, planId, context]() -> StepResult {
        try {
            auto executionFuture = std::async(std::launch::async, [this, step, planId, context]() {
                return this->executeStep(step, planId, context);
            });

            const int timeoutMs = LlmTimeoutPolicy::stepTimeoutMs(
                step.type, step.failure_policy.timeout_ms);

            auto status = executionFuture.wait_for(std::chrono::milliseconds(timeoutMs));

            if (status == std::future_status::ready) {
                return executionFuture.get();
            } else {
                StepResult timeoutResult;
                timeoutResult.step_id = step.step_id;
                timeoutResult.success = false;
                timeoutResult.error_message = "Step execution timed out after " + std::to_string(timeoutMs) + "ms";
                timeoutResult.latency_ms = timeoutMs;
                timeoutResult.data = {{"status", "failed"},
                                     {"error_message", timeoutResult.error_message},
                                     {"timeout_ms", timeoutMs}};
                return timeoutResult;
            }
        } catch (const std::exception& e) {
            StepResult res;
            res.step_id = step.step_id;
            res.success = false;
            res.error_message = std::string("Async execution exception: ") + e.what();
            return res;
        } catch (...) {
            StepResult res;
            res.step_id = step.step_id;
            res.success = false;
            res.error_message = "Async execution unknown exception";
            return res;
        }
    });
}

StepResult WorkflowEngine::executeTool(const PlanStep& step,
                                       const StepExecutionContext& context) {
    StepResult result;
    try {
        if (!toolRegistry_) {
            result.success = false;
            result.error_message = "ToolRegistry not available";
            return result;
        }

        // Containment denies all tools first — including evaluate (do not weaken).
        if (Thoth::FixedEvidenceContainment::enabled()) {
            const nlohmann::json toolOutput =
                toolRegistry_->executeTool(safeRequestedToolName(step), nlohmann::json::object());
            result.success = false;
            result.error_message = toolOutput.value("error_message", "fixed_evidence_containment");
            result.data = toolOutput;
            return result;
        }

        std::string toolName = extractToolName(step.payload);
        if (toolName.empty()) {
            toolName = safeRequestedToolName(step);
        }

        // Stage 2 dispatch-time authorization (resumed / revised / hand-built plans).
        // Flag OFF: evaluate is never authorized (other tools keep prior behavior).
        // Flag ON: evaluate-only — never blanket external-tool authorization.
        const bool evaluateOnly =
            config_ && config_->allow_evaluate_tool_in_plans;
        if (evaluateOnly) {
            if (toolName != "evaluate") {
                result.success = false;
                result.error_message =
                    "Only the evaluate tool is authorized for goal execution";
                result.data = {
                    {"status", "error"},
                    {"error_message", result.error_message},
                    {"tool", toolName},
                };
                return result;
            }
        } else if (toolName == "evaluate") {
            result.success = false;
            result.error_message =
                "evaluate TOOL steps are not authorized for goal execution";
            result.data = {
                {"status", "error"},
                {"error_message", result.error_message},
                {"tool", toolName},
            };
            return result;
        }

        nlohmann::json toolArgs = extractToolArgs(step.payload);
        nlohmann::json operandProvenance = nlohmann::json::object();
        if (toolName == "evaluate") {
            const bool allowBinding =
                config_ && config_->allow_evaluate_operand_binding;
            std::vector<EvaluateStepOperands::PriorStepView> prior_views;
            prior_views.reserve(context.prior_steps.size());
            for (const auto& prior : context.prior_steps) {
                prior_views.push_back(
                    {prior.step_id, prior.step_type, prior.result, prior.tool_name});
            }
            // Resolve against the plan step (refs live on payload.operations).
            std::string resolve_error;
            const auto resolved = EvaluateStepOperands::resolveEffectiveOperations(
                step, prior_views, allowBinding, resolve_error);
            if (!resolve_error.empty() || resolved.operations.empty()) {
                result.success = false;
                result.error_message =
                    resolve_error.empty() ? "evaluate operand resolution failed"
                                          : ("evaluate operand resolution failed: "
                                             + resolve_error);
                result.data = {
                    {"status", "error"},
                    {"error_message", result.error_message},
                    {"tool", toolName},
                };
                return result;
            }
            toolArgs["operations"] = resolved.operations;
            operandProvenance = EvaluateStepOperands::provenanceToJson(resolved);
            // Default-off policy: only the binding-enabled goal path may authorize
            // named intra-batch refs inside EvaluateTool (blocks direct registry bypass).
            if (allowBinding) {
                toolArgs["allow_intra_batch_refs"] = true;
            }
        }
        auto tools = toolRegistry_->getAvailableTools();
        const ITool* targetTool = nullptr;
        for (auto t : tools) {
            if (t->name() == toolName) {
                targetTool = t;
                break;
            }
        }

        if (!targetTool) {
            result.success = false;
            result.error_message = "Tool not found: " + toolName;
            return result;
        }

        std::string validationError;
        if (!validateInput(toolArgs, targetTool->input_schema(), validationError)) {
            result.success = false;
            result.error_message = "Input validation failed: " + validationError;
            return result;
        }

        if (config_) {
            toolRegistry_->bindRuntimeConfig(config_);
        }
        nlohmann::json toolOutput = toolRegistry_->executeTool(toolName, toolArgs);
        if (evaluateOnly && toolName == "evaluate"
            && toolOutput.value("status", "") == "success") {
            // Durable evidence that this result passed Stage 2 goal-plan dispatch.
            // Stage 3 will not deliver direct-registry or forged legacy successes
            // that lack this authorization provenance.
            toolOutput["goal_plan_authorization"] = {
                {"authorized", true},
                {"policy", "evaluate_only"},
            };
            if (!operandProvenance.is_null() && operandProvenance.is_object()) {
                if (operandProvenance.contains("operand_resolution")) {
                    EvaluateStepOperands::fillIntraBatchResolutionValues(
                        operandProvenance["operand_resolution"], toolOutput);
                    toolOutput["operand_resolution"] =
                        operandProvenance["operand_resolution"];
                }
                toolOutput["inputs_include_model_extracted"] =
                    operandProvenance.value("inputs_include_model_extracted", false);
                toolOutput["operand_binding_used"] =
                    operandProvenance.value("used_binding", false);
            }
        }

        if (toolOutput.contains("status") && toolOutput["status"].is_string()) {
            std::string status = toolOutput["status"];
            if (status == "success") {
                result.success = true;
                result.data = toolOutput;
            } else {
                result.success = false;
                result.error_message = toolOutput.value("error_message", "Tool reported failure");
                result.data = toolOutput;
            }
        } else {
            result.success = false;
            result.error_message = "Tool response missing status field";
            result.data = toolOutput;
        }
    } catch (const std::exception& e) {
        result.success = false;
        result.error_message = std::string("Tool execution exception: ") + e.what();
    } catch (...) {
        result.success = false;
        result.error_message = "Tool execution unknown exception";
    }

    return result;
}

StepResult WorkflowEngine::executeRetrieval(const PlanStep& step,
                                            const std::string& planId,
                                            const StepExecutionContext& context) {
    StepResult result;
    try {
        if (Thoth::FixedEvidenceContainment::enabled() && toolExecutionMarkerPresent(step)) {
            return executeTool(step);
        }

        if (!ragPipeline_) {
            result.success = false;
            result.error_message = "RAGPipeline not available";
            return result;
        }

        if (!extractToolName(step.payload).empty()) {
            return executeTool(step);
        }

        int topK = 5;
        if (step.payload.is_object()) {
            topK = step.payload.value("top_k", 5);
        }

        std::vector<RetrievalStepQuery::PriorStepView> prior_views;
        prior_views.reserve(context.prior_steps.size());
        for (const auto& prior : context.prior_steps) {
            prior_views.push_back({prior.step_id, prior.step_type, prior.result});
        }
        const RetrievalStepQuery::EffectiveQuery effective =
            RetrievalStepQuery::resolveEffectiveQuery(step, prior_views);
        const std::string query = effective.query;
        const nlohmann::json queryMeta = RetrievalStepQuery::provenanceToJson(effective);

        if (query.empty()) {
            result.success = false;
            result.error_message = "Empty retrieval query";
            result.data = queryMeta;
            result.data["status"] = "error";
            result.data["error_message"] = result.error_message;
            return result;
        }

        auto mergeQueryMeta = [&](nlohmann::json& data) {
            for (auto it = queryMeta.begin(); it != queryMeta.end(); ++it) {
                data[it.key()] = it.value();
            }
        };

        // A4.0b — Single dispatch decision point: STRICT → e2StrictRetrieve(); else RAG below.
        // Requirement-directed scoring does not alter STRICT; effective query still applies.
        if (context.e2_eval_config &&
            context.e2_eval_config->tier == E2EvalTier::STRICT) {
            if (!context.e2_strict_episode_log) {
                result.success = false;
                result.error_message = "STRICT retrieval missing sealed episode log";
                result.data = {{"status", "error"},
                               {"strict_e2_retrieval", true},
                               {"strict_retrieval_status",
                                e2ArmScoringStatusToString(
                                    E2ArmScoringStatus::FAILED_STRICT_BOUNDARY)},
                               {"error_message", result.error_message},
                               {"data", {{"chunks", nlohmann::json::array()}}},
                               {"retrieved_chunk_count", 0}};
                mergeQueryMeta(result.data);
                return result;
            }

            if (!ragPipeline_->indexManager || !ragPipeline_->engine) {
                result.success = false;
                result.error_message = "STRICT retrieval index or engine unavailable";
                result.data = {{"status", "error"},
                               {"strict_e2_retrieval", true},
                               {"strict_retrieval_status",
                                e2ArmScoringStatusToString(
                                    E2ArmScoringStatus::FAILED_RETRIEVAL)},
                               {"error_message", result.error_message},
                               {"data", {{"chunks", nlohmann::json::array()}}},
                               {"retrieved_chunk_count", 0}};
                mergeQueryMeta(result.data);
                return result;
            }

            E2StrictRetrievalInput strictInput;
            strictInput.query = query;
            strictInput.episode_log = context.e2_strict_episode_log;
            strictInput.config = *context.e2_eval_config;
            strictInput.index = ragPipeline_->indexManager;
            strictInput.engine = ragPipeline_->engine.get();
            strictInput.top_k = topK;

            const E2StrictRetrievalResult strictResult = e2StrictRetrieve(strictInput);
            const std::string statusStr = e2ArmScoringStatusToString(strictResult.status);

            nlohmann::json chunksJson = nlohmann::json::array();
            for (const auto& chunk : strictResult.chunks) {
                nlohmann::json chunkObj = retrievedChunkToJson(chunk);
                chunkObj["content"] = chunk.content;
                chunkObj["file"] = chunk.chunk_id;
                chunksJson.push_back(chunkObj);
            }

            if (strictResult.status != E2ArmScoringStatus::OK) {
                result.success = false;
                result.error_message =
                    strictResult.error_message.empty()
                        ? ("STRICT retrieval: " + statusStr)
                        : strictResult.error_message;
                result.data = {{"status", "error"},
                               {"strict_e2_retrieval", true},
                               {"strict_retrieval_status", statusStr},
                               {"error_message", result.error_message},
                               {"data", {{"chunks", nlohmann::json::array()}}},
                               {"retrieved_chunk_count", 0}};
                mergeQueryMeta(result.data);
                return result;
            }

            result.success = true;
            result.data = {{"status", "success"},
                           {"strict_e2_retrieval", true},
                           {"strict_retrieval_status", statusStr},
                           {"data", {{"chunks", chunksJson}}},
                           {"retrieved_chunk_count",
                            static_cast<int>(strictResult.chunks.size())}};
            mergeQueryMeta(result.data);
            return result;
        }

        GragDiagnostics diagnostics;
        const std::string active_context_key =
            memory_ ? memory_->getActiveSessionId() : std::string{};
        const Thoth::RetrievalScope retrievalScope = context.fixed_evidence_roots.empty()
            ? Thoth::resolveAgentContextRetrievalScope(active_context_key, ragPipeline_->indexManager)
            : Thoth::resolveFixedEvidenceRetrievalScope(
                  active_context_key, ragPipeline_->indexManager, context.fixed_evidence_roots);
        auto chunks = ragPipeline_->retrieveRelevant(
            query, {}, topK, "", planId, step.step_id,
            context.goal_embedding, context.current_embedding, context.trajectory_embedding,
            &diagnostics, &retrievalScope, nullptr, effective.suppress_directional,
            effective.ranking_kind);
        
        nlohmann::json chunksJson = nlohmann::json::array();
        for (const auto& chunk : chunks) {
            nlohmann::json chunkObj = {
                {"file", chunk.fileName},
                {"content", chunk.code}
            };
            chunksJson.push_back(chunkObj);
        }
        const nlohmann::json diagnosticsJson = diagnostics.to_json();

        if (chunks.empty()) {
            const bool indexPopulated =
                ragPipeline_->indexManager &&
                ragPipeline_->indexManager->chunkCount() > 0;

            if (!indexPopulated) {
                result.success = false;
                result.error_message = "No relevant chunks found for query: " + query;
                result.data = {{"status", "error"},
                               {"error_message", result.error_message},
                               {"retrieval_empty", true},
                               {"index_populated", false},
                               {"grag_alpha", diagnostics.alpha},
                               {"grag_routing_mode", diagnostics.routing_mode},
                               {"diagnostics", diagnosticsJson},
                               {"retrieved_chunk_count", 0}};
            } else {
                result.success = true;
                result.data = {{"status", "success"},
                               {"data", {{"chunks", nlohmann::json::array()}}},
                               {"retrieval_empty", true},
                               {"index_populated", true},
                               {"grag_alpha", diagnostics.alpha},
                               {"grag_routing_mode", diagnostics.routing_mode},
                               {"diagnostics", diagnosticsJson},
                               {"retrieved_chunk_count", 0}};
            }
        } else {
            result.success = true;
            result.data = {{"status", "success"},
                           {"data", {{"chunks", chunksJson}}},
                           {"grag_alpha", diagnostics.alpha},
                           {"grag_routing_mode", diagnostics.routing_mode},
                           {"diagnostics", diagnosticsJson},
                           {"retrieved_chunk_count", static_cast<int>(chunks.size())}};
        }
        mergeQueryMeta(result.data);
    } catch (const E2RuntimeHeuristicGuardViolation& e) {
        // B2 — sole semantic write site for run_block_reason (typed event → enum).
        result.success = false;
        result.run_block_reason = E2RunBlockReason::RUNTIME_HEURISTIC_GUARD;
        result.error_message = e.what();
    } catch (const std::exception& e) {
        result.success = false;
        result.error_message = std::string("Retrieval exception: ") + e.what();
    } catch (...) {
        result.success = false;
        result.error_message = "Retrieval unknown exception";
    }
    return result;
}

StepResult WorkflowEngine::executeLLM(const PlanStep& step,
                                      const std::string& planId,
                                      const StepExecutionContext& context) {
    (void)planId;
    StepResult result;

    try {
        bool contextTruncated = false;
        std::vector<std::string> includedContentSha256;
        nlohmann::json includedEvidence = nlohmann::json::array();
        SynthesisExperienceAudit experienceAudit;
        ComputationProvenance computationProv;
        IntermediateConclusionProvenance intermediateProv;
        nlohmann::json lineageProv;
        const std::string prompt = buildLLMSynthesisPrompt(
            step,
            context,
            config_,
            memory_.get(),
            ragPipeline_.get(),
            &contextTruncated,
            &includedContentSha256,
            &experienceAudit,
            &includedEvidence,
            &computationProv,
            &intermediateProv,
            &lineageProv);
        if (prompt.empty()) {
            result.success = false;
            result.error_message = "Empty LLM synthesis prompt";
            result.data = {{"status", "error"}, {"error_message", result.error_message}};
            return result;
        }

        if (mockLLMEnabled()) {
            int delayMs = 0;
            if (mockLLMDelayEnabled(delayMs)) {
                std::this_thread::sleep_for(std::chrono::milliseconds(delayMs));
            }

            if (mockEpisodicEnabled() && step.payload.is_object() &&
                step.payload.contains("required_token") &&
                step.payload["required_token"].is_string()) {
                const std::string required_token = step.payload["required_token"].get<std::string>();
                if (!required_token.empty() &&
                    !priorRetrievalContainsToken(context.prior_steps, required_token)) {
                    result.success = false;
                    result.error_message =
                        "E2 mock: required token not found in prior RETRIEVAL context";
                    result.data = {{"status", "error"}, {"error_message", result.error_message}};
                    return result;
                }
            }

            result.success = true;
            result.data = {
                {"status", "success"},
                {"synthesis_prompt_chars", static_cast<int>(prompt.size())},
                {"synthesis_context_truncated", contextTruncated},
                {"finish_reason", "stop"},
                {"synthesis_output_incomplete", false},
                {"cm1_included_content_sha256", includedContentSha256},
                {"cm1_included_in_synthesis_available", true},
                {"included_evidence", includedEvidence},
                {"included_computations", computationProv.included},
                {"computations_delivery", computationProv.delivery},
                {"included_intermediate_conclusions", intermediateProv.included},
                {"intermediate_conclusions_delivery", intermediateProv.delivery},
                {"intermediate_conclusions_truncated", intermediateProv.truncated},
                {"predecessor_lineage_provenance", lineageProv},
                {"conclusion_kind", "model_generated"},
                {"synthesis_trajectory_injection", experienceAudit.toJson()},
                {"data", {{"response", "Mock LLM synthesis for tests"},
                          {"prompt_chars", prompt.size()},
                          {"synthesis_prompt", prompt}}}};
            return result;
        }

        if (!llm_) {
            result.success = false;
            result.error_message = "LLMInterface not available for LLM step";
            result.data = {{"status", "error"}, {"error_message", result.error_message}};
            return result;
        }

        int numPredict = Thoth::RuntimeLatency::kDefaultSynthesisNumPredict;
        if (config_ && config_->synthesis_num_predict > 0) {
            numPredict = config_->synthesis_num_predict;
        }
        if (Thoth::GenerationBudget::hasCeiling()) {
            numPredict = Thoth::GenerationBudget::ceiling();
        }
        Thoth::GenerationCallContext call;
        call.task_id = context.task_id;
        call.session_id = context.session_id;
        call.plan_id = planId;
        call.call_type = "synthesis";
        const std::vector<std::string> synthesis_stops = synthesisStopSequencesFromEnv();
        const Thoth::GenerationOutcome generated =
            llm_->generateCall(prompt, numPredict, synthesis_stops, call);
        Thoth::GenerationRecordFields fields;
        fields.associated_generation_id = generated.generation_id;
        fields.context_overflow = Thoth::reportedContextOverflow(generated);
        fields.synthesis_observed_empty =
            generated.ok && generated.provider_usage_reported && generated.text.empty();
        Thoth::GenerationCallLog::append(generated, fields);
        const bool synthesisOutputIncomplete = (generated.finish_reason == "length");
        const std::string response = generated.ok ? generated.text
                                                   : std::string("Assistant: [Error] ") + generated.error;
        if (response.empty() || llmResponseIsError(response)) {
            result.success = false;
            result.error_message = response.empty() ? "LLM returned an empty response" : response;
            result.data = {{"status", "error"},
                           {"error_message", result.error_message},
                           {"generation_id", generated.generation_id},
                           {"synthesis_prompt_chars", static_cast<int>(prompt.size())},
                           {"synthesis_context_truncated", contextTruncated},
                           {"finish_reason", generated.finish_reason},
                           {"synthesis_output_incomplete", synthesisOutputIncomplete}};
            return result;
        }

        if (Thoth::synthesisOutputLooksUnusableRepetition(response)) {
            result.success = false;
            result.error_message = "LLM synthesis rejected: unusable repetitive output";
            result.data = {{"status", "error"},
                           {"error_message", result.error_message},
                           {"generation_id", generated.generation_id},
                           {"synthesis_prompt_chars", static_cast<int>(prompt.size())},
                           {"synthesis_context_truncated", contextTruncated},
                           {"finish_reason", generated.finish_reason},
                           {"synthesis_output_incomplete", synthesisOutputIncomplete}};
            return result;
        }

        result.success = true;
        result.data = {
            {"status", "success"},
            {"synthesis_prompt_chars", static_cast<int>(prompt.size())},
            {"synthesis_context_truncated", contextTruncated},
            {"finish_reason", generated.finish_reason},
            {"synthesis_output_incomplete", synthesisOutputIncomplete},
            {"generation_id", generated.generation_id},
            {"cm1_included_content_sha256", includedContentSha256},
            {"cm1_included_in_synthesis_available", true},
            {"included_evidence", includedEvidence},
            {"included_computations", computationProv.included},
            {"computations_delivery", computationProv.delivery},
            {"included_intermediate_conclusions", intermediateProv.included},
            {"intermediate_conclusions_delivery", intermediateProv.delivery},
            {"intermediate_conclusions_truncated", intermediateProv.truncated},
            {"predecessor_lineage_provenance", lineageProv},
            {"conclusion_kind", "model_generated"},
            {"synthesis_trajectory_injection", experienceAudit.toJson()},
            {"data", {{"response", response}, {"prompt_chars", prompt.size()}}}};
    } catch (const std::exception& e) {
        result.success = false;
        result.error_message = std::string("LLM step exception: ") + e.what();
        result.data = {{"status", "error"}, {"error_message", result.error_message}};
    } catch (...) {
        result.success = false;
        result.error_message = "LLM step unknown exception";
        result.data = {{"status", "error"}, {"error_message", result.error_message}};
    }

    return result;
}

StepResult WorkflowEngine::executeNode(const PlanStep& step) {
    (void)step;
    StepResult result;
    result.success = false;
    result.error_message = "NODE execution not yet implemented";
    return result;
}

bool WorkflowEngine::validateInput(const nlohmann::json& input, const nlohmann::json& schema, std::string& error) {
    try {
        if (schema.contains("required") && schema["required"].is_array()) {
            for (const auto& field : schema["required"]) {
                if (!input.contains(field.get<std::string>())) {
                    error = "Missing required field: " + field.get<std::string>();
                    return false;
                }
            }
        }
        
        if (schema.contains("properties") && schema["properties"].is_object()) {
            for (auto it = input.begin(); it != input.end(); ++it) {
                if (schema["properties"].contains(it.key())) {
                    const auto& propSchema = schema["properties"][it.key()];
                    if (propSchema.contains("type")) {
                        std::string expectedType = propSchema["type"];
                        if (expectedType == "string" && !it.value().is_string()) {
                            error = "Field " + it.key() + " must be a string";
                            return false;
                        }
                        if (expectedType == "integer" && !it.value().is_number_integer()) {
                            error = "Field " + it.key() + " must be an integer";
                            return false;
                        }
                        if (expectedType == "object" && !it.value().is_object()) {
                            error = "Field " + it.key() + " must be an object";
                            return false;
                        }
                    }
                }
            }
        }
    } catch (const std::exception& e) {
        error = std::string("Validation exception: ") + e.what();
        return false;
    }
    return true;
}

} // namespace Thoth
