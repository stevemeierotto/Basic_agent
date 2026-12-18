#include "../include/prompt_factory.h"
#include "../include/tools.h"
#include "../include/planner_injection_config.h"
#include "../include/predecessor_lineage.h"
#include "../include/goal_text_utils.h"
#include "../include/chat_prompt_config.h"
#include "../include/utf8_text.h"
#include "../include/logger.h"
#include "file_handler.h"
#include <algorithm>
#include <sstream>
#include <iostream>
#include <fstream>
#include <unordered_map>
#include <filesystem>
#include <vector>

namespace {

const char* kDefaultPlanGenerationTemplate =
    "Rules:\n"
    "- Respond with one valid JSON object and no markdown fences.\n"
    "- The object must contain a root plan array.\n"
    "- Every step needs a nonempty string step_id, a string step_type, and a nonempty string description.\n"
    "- The first step must be step_type RETRIEVAL with empty depends_on. Its payload needs a nonempty string query. Optional top_k defaults to 5 when omitted; the example uses 5.\n"
    "- Additional RETRIEVAL and LLM steps are allowed. Every RETRIEVAL needs a nonempty query. Every LLM step needs depends_on listing the step_ids it must wait for.\n"
    "- LLM steps are reasoning-capable (they may analyze, compare, or synthesize prior results). Do not prescribe a fixed reasoning method.\n"
    "- Optional RETRIEVAL payload.retrieval_mode: dense_query (default; query-cosine only), goal_directed (explicit GRAG), or requirement_directed (query-focused hybrid). Use goal_directed only when directional GRAG ranking is required; use requirement_directed only for a stated information need with query-focused hybrid ranking; do not mark every follow-up this way.\n"
    "- Optional RETRIEVAL payload.query_from_depends_on:true resolves the runtime query from the response text of an explicitly listed successful LLM dependency (fallback remains payload.query). When used, depends_on must include that LLM step. An LLM step may be planned solely to formulate a concise information requirement for such a RETRIEVAL.\n"
    "- depends_on is the wait set for scheduling; LLM prompts include successful steps that have already finished.\n"
    "- Do not emit TOOL steps.\n"
    "- Do not emit NODE steps.\n"
    "Schema:\n"
    "{\"plan\":[{\"step_id\":\"retrieve-context\",\"step_type\":\"RETRIEVAL\","
    "\"description\":\"Retrieve relevant corpus context\",\"payload\":{\"query\":\"...\",\"top_k\":5}},"
    "{\"step_id\":\"synthesize\",\"step_type\":\"LLM\",\"description\":\"Reason over retrieved context\","
    "\"depends_on\":[\"retrieve-context\"],\"payload\":{}}]}\n"
    "Goal: {{goal}}\n"
    "{{strategy_context}}\n"
    "{{past_experience}}\n";

const char* kDefaultPlanRevisionTemplate =
    "Rules:\n"
    "- Revise the plan using ONLY RETRIEVAL and LLM steps.\n"
    "- Respond with JSON only (no markdown fences).\n"
    "- Minimum 2 steps. First step RETRIEVAL with empty depends_on; further RETRIEVAL and LLM steps allowed with depends_on on each LLM step.\n"
    "- Every RETRIEVAL needs a nonempty query. Optional top_k defaults to 5 when omitted; the example uses 5.\n"
    "- LLM steps are reasoning-capable (they may analyze, compare, or synthesize prior results). Do not prescribe a fixed reasoning method.\n"
    "- Optional RETRIEVAL payload.retrieval_mode: dense_query (default; query-cosine only), goal_directed (explicit GRAG), or requirement_directed (query-focused hybrid). Use goal_directed only when directional GRAG ranking is required; use requirement_directed only for a stated information need with query-focused hybrid ranking; do not mark every follow-up this way.\n"
    "- Optional RETRIEVAL payload.query_from_depends_on:true resolves the runtime query from the response text of an explicitly listed successful LLM dependency (fallback remains payload.query). When used, depends_on must include that LLM step. An LLM step may be planned solely to formulate a concise information requirement for such a RETRIEVAL.\n"
    "- depends_on is the wait set for scheduling; LLM prompts include successful steps that have already finished.\n"
    "- Do not emit TOOL steps.\n"
    "- Do not emit NODE steps.\n"
    "Schema:\n"
    "{\"plan\":[{\"step_id\":\"retrieve-context\",\"step_type\":\"RETRIEVAL\","
    "\"description\":\"Retrieve relevant corpus context\",\"payload\":{\"query\":\"...\",\"top_k\":5}},"
    "{\"step_id\":\"synthesize\",\"step_type\":\"LLM\",\"description\":\"Reason over retrieved context\","
    "\"depends_on\":[\"retrieve-context\"],\"payload\":{}}]}\n"
    "Goal: {{goal}}\n"
    "Existing Plan: {{existing_plan}}\n"
    "Failed Step Result: {{failed_step_result}}\n";

/** Stage 4a — EvaluateOnly planner advertising (goal-literal evaluate operands only). */
const char* kEvaluateOnlyPlanGenerationTemplate =
    "Rules:\n"
    "- Respond with one valid JSON object and no markdown fences.\n"
    "- The object must contain a root plan array.\n"
    "- Every step needs a nonempty string step_id, a string step_type, and a nonempty string description.\n"
    "- The first step must be step_type RETRIEVAL with empty depends_on. Its payload needs a nonempty string query. Optional top_k defaults to 5 when omitted; the example uses 5.\n"
    "- Additional RETRIEVAL, LLM, and evaluate TOOL steps are allowed. Every RETRIEVAL needs a nonempty query. Every LLM step needs depends_on listing the step_ids it must wait for.\n"
    "- LLM steps are reasoning-capable (they may analyze, compare, or synthesize prior results). Do not prescribe a fixed reasoning method.\n"
    "- Optional RETRIEVAL payload.retrieval_mode: dense_query (default; query-cosine only), goal_directed (explicit GRAG), or requirement_directed (query-focused hybrid). Use goal_directed only when directional GRAG ranking is required; use requirement_directed only for a stated information need with query-focused hybrid ranking; do not mark every follow-up this way.\n"
    "- Optional RETRIEVAL payload.query_from_depends_on:true resolves the runtime query from the response text of an explicitly listed successful LLM dependency (fallback remains payload.query). When used, depends_on must include that LLM step. An LLM step may be planned solely to formulate a concise information requirement for such a RETRIEVAL.\n"
    "- depends_on is the wait set for scheduling; LLM prompts include successful steps that have already finished.\n"
    "- The only allowed TOOL is evaluate (tool name exactly \"evaluate\"). Do not emit any other TOOL. Do not emit NODE steps.\n"
    "- Emit evaluate only when every operand is already an explicit number or boolean in the Goal text. Put those values as JSON numbers/booleans in payload.operations[].args — never placeholders, never references to other steps, never values expected from retrieval.\n"
    "- evaluate must appear after the first RETRIEVAL. The consuming LLM step must list the evaluate step_id in depends_on so verified computations are delivered.\n"
    "- Do not use evaluate for quantities that appear only in retrieved documents (those remain out of scope for this planner mode).\n"
    "Schema:\n"
    "{\"plan\":[{\"step_id\":\"retrieve-context\",\"step_type\":\"RETRIEVAL\","
    "\"description\":\"Retrieve relevant corpus context\",\"payload\":{\"query\":\"...\",\"top_k\":5}},"
    "{\"step_id\":\"compute\",\"step_type\":\"TOOL\",\"description\":\"Deterministic arithmetic on goal literals\","
    "\"depends_on\":[\"retrieve-context\"],"
    "\"payload\":{\"tool\":\"evaluate\",\"operations\":[{\"op\":\"mul\",\"args\":[12,7]}]}},"
    "{\"step_id\":\"synthesize\",\"step_type\":\"LLM\",\"description\":\"Reason over retrieved context and verified computations\","
    "\"depends_on\":[\"retrieve-context\",\"compute\"],\"payload\":{}}]}\n"
    "Goal: {{goal}}\n"
    "{{strategy_context}}\n"
    "{{past_experience}}\n";

const char* kEvaluateOnlyPlanRevisionTemplate =
    "Rules:\n"
    "- Revise using RETRIEVAL, LLM, and optional evaluate TOOL steps only.\n"
    "- Respond with JSON only (no markdown fences).\n"
    "- Minimum 2 steps. First step RETRIEVAL with empty depends_on; further RETRIEVAL, LLM, and evaluate TOOL steps allowed with depends_on on each LLM step.\n"
    "- Every RETRIEVAL needs a nonempty query. Optional top_k defaults to 5 when omitted; the example uses 5.\n"
    "- LLM steps are reasoning-capable (they may analyze, compare, or synthesize prior results). Do not prescribe a fixed reasoning method.\n"
    "- Optional RETRIEVAL payload.retrieval_mode: dense_query (default; query-cosine only), goal_directed (explicit GRAG), or requirement_directed (query-focused hybrid). Use goal_directed only when directional GRAG ranking is required; use requirement_directed only for a stated information need with query-focused hybrid ranking; do not mark every follow-up this way.\n"
    "- Optional RETRIEVAL payload.query_from_depends_on:true resolves the runtime query from the response text of an explicitly listed successful LLM dependency (fallback remains payload.query). When used, depends_on must include that LLM step. An LLM step may be planned solely to formulate a concise information requirement for such a RETRIEVAL.\n"
    "- depends_on is the wait set for scheduling; LLM prompts include successful steps that have already finished.\n"
    "- The only allowed TOOL is evaluate (tool name exactly \"evaluate\"). Do not emit any other TOOL. Do not emit NODE steps.\n"
    "- Emit evaluate only when every operand is already an explicit number or boolean in the Goal text. Put those values as JSON numbers/booleans in payload.operations[].args — never placeholders, never references to other steps, never values expected from retrieval.\n"
    "- evaluate must appear after the first RETRIEVAL. The consuming LLM step must list the evaluate step_id in depends_on so verified computations are delivered.\n"
    "- Do not use evaluate for quantities that appear only in retrieved documents (those remain out of scope for this planner mode).\n"
    "Schema:\n"
    "{\"plan\":[{\"step_id\":\"retrieve-context\",\"step_type\":\"RETRIEVAL\","
    "\"description\":\"Retrieve relevant corpus context\",\"payload\":{\"query\":\"...\",\"top_k\":5}},"
    "{\"step_id\":\"compute\",\"step_type\":\"TOOL\",\"description\":\"Deterministic arithmetic on goal literals\","
    "\"depends_on\":[\"retrieve-context\"],"
    "\"payload\":{\"tool\":\"evaluate\",\"operations\":[{\"op\":\"mul\",\"args\":[12,7]}]}},"
    "{\"step_id\":\"synthesize\",\"step_type\":\"LLM\",\"description\":\"Reason over retrieved context and verified computations\","
    "\"depends_on\":[\"retrieve-context\",\"compute\"],\"payload\":{}}]}\n"
    "Goal: {{goal}}\n"
    "Existing Plan: {{existing_plan}}\n"
    "Failed Step Result: {{failed_step_result}}\n";

/** Stage 4b.1 — EvaluateOnly + operand binding (literals or framework_op refs). */
const char* kEvaluateBindingPlanGenerationTemplate =
    "Rules:\n"
    "- Respond with one valid JSON object and no markdown fences.\n"
    "- The object must contain a root plan array.\n"
    "- Every step needs a nonempty string step_id, a string step_type, and a nonempty string description.\n"
    "- The first step must be step_type RETRIEVAL with empty depends_on. Its payload needs a nonempty string query. Optional top_k defaults to 5 when omitted; the example uses 5.\n"
    "- Additional RETRIEVAL, LLM, and evaluate TOOL steps are allowed. Every RETRIEVAL needs a nonempty query. Every LLM step needs depends_on listing the step_ids it must wait for.\n"
    "- LLM steps are reasoning-capable (they may analyze, compare, or synthesize prior results). Do not prescribe a fixed reasoning method.\n"
    "- Optional RETRIEVAL payload.retrieval_mode: dense_query (default; query-cosine only), goal_directed (explicit GRAG), or requirement_directed (query-focused hybrid). Use goal_directed only when directional GRAG ranking is required; use requirement_directed only for a stated information need with query-focused hybrid ranking; do not mark every follow-up this way.\n"
    "- Optional RETRIEVAL payload.query_from_depends_on:true resolves the runtime query from the response text of an explicitly listed successful LLM dependency (fallback remains payload.query). When used, depends_on must include that LLM step. An LLM step may be planned solely to formulate a concise information requirement for such a RETRIEVAL.\n"
    "- depends_on is the wait set for scheduling; LLM prompts include successful steps that have already finished.\n"
    "- The only allowed TOOL is evaluate (tool name exactly \"evaluate\"). Do not emit any other TOOL. Do not emit NODE steps.\n"
    "- evaluate operands may be Goal literal JSON numbers/booleans, framework_op refs "
      "{\"from_step\":\"<prior evaluate step_id>\",\"kind\":\"framework_op\",\"op_id\":\"<id>\",\"field\":\"result\"}, "
      "or named intra-batch refs {\"kind\":\"batch_op\",\"op_id\":\"<earlier id>\",\"field\":\"result\"}. "
      "Every operation must have a nonempty unique string id. framework_op from_step must appear in that evaluate step's depends_on. "
      "batch_op may only reference an earlier operation in the same operations array. "
      "Do not use llm_extract refs. Do not bind values expected only from retrieval.\n"
    "- Prefer one evaluate batch with batch_op when chaining Goal-literal arithmetic. "
      "Use a framework_op ref when a later evaluate needs a prior evaluate result that is not itself written as a Goal literal "
      "(for example, compare a computed product to an independent Goal threshold). "
      "Do not add a second evaluate that only re-checks a derived product against that same derived value.\n"
    "- evaluate must appear after the first RETRIEVAL. The consuming LLM step must list the evaluate step_id in depends_on so verified computations are delivered.\n"
    "- Do not use evaluate for quantities that appear only in retrieved documents (those remain out of scope for this planner mode).\n"
    "Schema:\n"
    "{\"plan\":[{\"step_id\":\"retrieve-context\",\"step_type\":\"RETRIEVAL\","
    "\"description\":\"Retrieve relevant corpus context\",\"payload\":{\"query\":\"...\",\"top_k\":5}},"
    "{\"step_id\":\"compute\",\"step_type\":\"TOOL\",\"description\":\"Product then compare to independent goal floor 90\","
    "\"depends_on\":[\"retrieve-context\"],"
    "\"payload\":{\"tool\":\"evaluate\",\"operations\":["
    "{\"op\":\"mul\",\"args\":[12,7],\"id\":\"product\"},"
    "{\"op\":\"ge\",\"args\":[{\"kind\":\"batch_op\",\"op_id\":\"product\",\"field\":\"result\"},90],\"id\":\"meets_floor\"}]}},"
    "{\"step_id\":\"synthesize\",\"step_type\":\"LLM\",\"description\":\"Reason over retrieved context and verified computations\","
    "\"depends_on\":[\"retrieve-context\",\"compute\"],\"payload\":{}}]}\n"
    "Example Goal (all independent literals appear here; product 84 does not): "
    "A batch of 12 by 7 units must meet a floor of 90. Does the product meet the floor? Answer yes or no only.\n"
    "Goal: {{goal}}\n"
    "{{strategy_context}}\n"
    "{{past_experience}}\n";

const char* kEvaluateBindingPlanRevisionTemplate =
    "Rules:\n"
    "- Revise using RETRIEVAL, LLM, and optional evaluate TOOL steps only.\n"
    "- Respond with JSON only (no markdown fences).\n"
    "- Minimum 2 steps. First step RETRIEVAL with empty depends_on; further RETRIEVAL, LLM, and evaluate TOOL steps allowed with depends_on on each LLM step.\n"
    "- Every RETRIEVAL needs a nonempty query. Optional top_k defaults to 5 when omitted; the example uses 5.\n"
    "- LLM steps are reasoning-capable (they may analyze, compare, or synthesize prior results). Do not prescribe a fixed reasoning method.\n"
    "- Optional RETRIEVAL payload.retrieval_mode: dense_query (default; query-cosine only), goal_directed (explicit GRAG), or requirement_directed (query-focused hybrid). Use goal_directed only when directional GRAG ranking is required; use requirement_directed only for a stated information need with query-focused hybrid ranking; do not mark every follow-up this way.\n"
    "- Optional RETRIEVAL payload.query_from_depends_on:true resolves the runtime query from the response text of an explicitly listed successful LLM dependency (fallback remains payload.query). When used, depends_on must include that LLM step. An LLM step may be planned solely to formulate a concise information requirement for such a RETRIEVAL.\n"
    "- depends_on is the wait set for scheduling; LLM prompts include successful steps that have already finished.\n"
    "- The only allowed TOOL is evaluate (tool name exactly \"evaluate\"). Do not emit any other TOOL. Do not emit NODE steps.\n"
    "- evaluate operands may be Goal literal JSON numbers/booleans, framework_op refs "
      "{\"from_step\":\"<prior evaluate step_id>\",\"kind\":\"framework_op\",\"op_id\":\"<id>\",\"field\":\"result\"}, "
      "or named intra-batch refs {\"kind\":\"batch_op\",\"op_id\":\"<earlier id>\",\"field\":\"result\"}. "
      "Every operation must have a nonempty unique string id. framework_op from_step must appear in that evaluate step's depends_on. "
      "batch_op may only reference an earlier operation in the same operations array. "
      "Do not use llm_extract refs. Do not bind values expected only from retrieval.\n"
    "- Prefer one evaluate batch with batch_op when chaining Goal-literal arithmetic. "
      "Use a framework_op ref when a later evaluate needs a prior evaluate result that is not itself written as a Goal literal "
      "(for example, compare a computed product to an independent Goal threshold). "
      "Do not add a second evaluate that only re-checks a derived product against that same derived value.\n"
    "- evaluate must appear after the first RETRIEVAL. The consuming LLM step must list the evaluate step_id in depends_on so verified computations are delivered.\n"
    "- Do not use evaluate for quantities that appear only in retrieved documents (those remain out of scope for this planner mode).\n"
    "Schema:\n"
    "{\"plan\":[{\"step_id\":\"retrieve-context\",\"step_type\":\"RETRIEVAL\","
    "\"description\":\"Retrieve relevant corpus context\",\"payload\":{\"query\":\"...\",\"top_k\":5}},"
    "{\"step_id\":\"compute\",\"step_type\":\"TOOL\",\"description\":\"Product then compare to independent goal floor 90\","
    "\"depends_on\":[\"retrieve-context\"],"
    "\"payload\":{\"tool\":\"evaluate\",\"operations\":["
    "{\"op\":\"mul\",\"args\":[12,7],\"id\":\"product\"},"
    "{\"op\":\"ge\",\"args\":[{\"kind\":\"batch_op\",\"op_id\":\"product\",\"field\":\"result\"},90],\"id\":\"meets_floor\"}]}},"
    "{\"step_id\":\"synthesize\",\"step_type\":\"LLM\",\"description\":\"Reason over retrieved context and verified computations\","
    "\"depends_on\":[\"retrieve-context\",\"compute\"],\"payload\":{}}]}\n"
    "Example Goal (all independent literals appear here; product 84 does not): "
    "A batch of 12 by 7 units must meet a floor of 90. Does the product meet the floor? Answer yes or no only.\n"
    "Goal: {{goal}}\n"
    "Existing Plan: {{existing_plan}}\n"
    "Failed Step Result: {{failed_step_result}}\n";

/** Stage 2 — computational intent envelope (literals only; no plan topology). */
const char* kEvaluateIntentScaffoldGenerationTemplate =
    "Rules:\n"
    "- Respond with one valid JSON object and no markdown fences.\n"
    "- Do not emit a plan array, step_id, RETRIEVAL, LLM, TOOL, or depends_on. The framework builds plan structure.\n"
    "- Emit either {\"abstain\":true} when the Goal has no complete Goal-literal arithmetic, comparison, "
      "or Boolean computation to evaluate, or {\"abstain\":false,\"operations\":[...]} when every operand is "
      "an explicit number or boolean in the Goal text.\n"
    "- operations[] may use evaluate arithmetic (add|sub|mul|div), comparison (eq|ne|lt|le|gt|ge), "
      "and Boolean (and|or|not) ops. Args must be bare JSON numbers or booleans "
      "(for example 11 or true) — never strings, and never wrapped objects such as {\"kind\":\"literal\",...}. "
      "Do not invent operands. Do not use framework_op, batch_op, llm_extract, or retrieval-only values.\n"
    "- Do not silently repair missing values. Prefer abstain:true over inventing numbers or booleans.\n"
    "Schema:\n"
    "{\"abstain\":false,\"operations\":[{\"op\":\"mul\",\"args\":[12,7],\"id\":\"product\"}]}\n"
    "{\"abstain\":false,\"operations\":[{\"op\":\"and\",\"args\":[true,false],\"id\":\"both\"}]}\n"
    "Goal: {{goal}}\n"
    "{{strategy_context}}\n"
    "{{past_experience}}\n";

/** Stage 2 — intent envelope with binding (literals + named batch_op). */
const char* kEvaluateIntentScaffoldBindingGenerationTemplate =
    "Rules:\n"
    "- Respond with one valid JSON object and no markdown fences.\n"
    "- Do not emit a plan array, step_id, RETRIEVAL, LLM, TOOL, or depends_on. The framework builds plan structure.\n"
    "- Emit either {\"abstain\":true} when the Goal has no complete Goal-literal arithmetic, comparison, "
      "or Boolean computation to evaluate, or {\"abstain\":false,\"operations\":[...]} when operands are "
      "Goal literals or named intra-batch refs.\n"
    "- operations[] may use evaluate arithmetic (add|sub|mul|div), comparison (eq|ne|lt|le|gt|ge), "
      "and Boolean (and|or|not) ops. Every operation must have a nonempty unique string id. "
      "Args may be bare Goal-literal JSON numbers/booleans (for example 11 or true — never strings, and "
      "never wrapped objects such as {\"kind\":\"literal\",...}) "
      "or named intra-batch refs {\"kind\":\"batch_op\",\"op_id\":\"<earlier id>\",\"field\":\"result\"}. "
      "batch_op may only reference an earlier operation in the same operations array. "
      "Do not use framework_op or llm_extract. Do not invent operands or bind retrieval-only values.\n"
    "- Prefer one batch with batch_op for chained Goal-literal arithmetic, comparison, or Boolean "
      "computation. Prefer abstain:true over inventing numbers or booleans.\n"
    "Schema:\n"
    "{\"abstain\":false,\"operations\":["
    "{\"op\":\"mul\",\"args\":[12,7],\"id\":\"product\"},"
    "{\"op\":\"ge\",\"args\":[{\"kind\":\"batch_op\",\"op_id\":\"product\",\"field\":\"result\"},90],\"id\":\"meets_floor\"}]}\n"
    "{\"abstain\":false,\"operations\":[{\"op\":\"and\",\"args\":[true,false],\"id\":\"both\"}]}\n"
    "Sample goal text (all independent literals appear here; product 84 does not): "
    "A batch of 12 by 7 units must meet a floor of 90. Does the product meet the floor? Answer yes or no only.\n"
    "Goal: {{goal}}\n"
    "{{strategy_context}}\n"
    "{{past_experience}}\n";

} // namespace

namespace {

std::string extractSection(const std::string& text, const std::string& startMarker, const std::string& endMarker) {
    const std::size_t start = text.find(startMarker);
    if (start == std::string::npos) {
        return "";
    }
    const std::size_t contentStart = start + startMarker.size();
    const std::size_t end = endMarker.empty() ? std::string::npos : text.find(endMarker, contentStart);
    if (end == std::string::npos) {
        return text.substr(contentStart);
    }
    return text.substr(contentStart, end - contentStart);
}

std::string assemblePlannerPrompt(const std::string& rules,
                                   const std::string& schema,
                                   const std::string& goalBlock,
                                   const std::string& strategy_context,
                                   const std::string& past_experience,
                                   std::size_t totalBudget,
                                   Thoth::PlannerPromptMetrics* metrics,
                                   const std::string& continuation_core_context = "",
                                   const std::string& predecessor_lineage_context = "") {
    const std::string rulesBlock = "Rules:\n" + rules;
    const std::string schemaBlock = "Schema:\n" + schema;
    std::string continuationBlock;
    if (!continuation_core_context.empty()) {
        continuationBlock = "Continuation Context:\n" + continuation_core_context;
    }

    std::ostringstream experience;
    if (!strategy_context.empty()) {
        experience << strategy_context;
        if (!past_experience.empty()) {
            experience << "\n";
        }
    }
    if (!past_experience.empty()) {
        experience << past_experience;
    }

    // Rules/Schema/Goal/Continuation are protected core — never experience-dropped.
    // Predecessor lineage is truncatable (not core; never fails continuation).
    const std::size_t coreBytes =
        rulesBlock.size() + 2 + schemaBlock.size() + 2 + goalBlock.size() + 2
        + (continuationBlock.empty() ? 0 : (continuationBlock.size() + 2));
    const bool coreExceedsBudget = coreBytes > totalBudget;
    const bool continuationUndeliverable =
        !continuation_core_context.empty() && coreExceedsBudget;
    std::size_t remaining =
        (coreExceedsBudget || coreBytes >= totalBudget) ? 0 : (totalBudget - coreBytes);

    std::string lineageBlock;
    bool lineageTruncated = false;
    std::size_t lineageBytesRaw = predecessor_lineage_context.size();
    if (!predecessor_lineage_context.empty() && remaining > 0) {
        const std::string header = "Predecessor Lineage Context:\n";
        const std::size_t lineageCap = std::min(remaining, Thoth::PredecessorLineage::kMaxLineageChars);
        if (header.size() >= lineageCap) {
            lineageTruncated = true;
        } else {
            const std::size_t bodyCap = lineageCap - header.size();
            std::string body = predecessor_lineage_context;
            if (body.size() > bodyCap) {
                body = Thoth::capInjectionText(body, bodyCap);
                lineageTruncated = true;
            }
            lineageBlock = header + body;
            if (lineageBlock.size() > remaining) {
                lineageBlock = Thoth::capInjectionText(lineageBlock, remaining);
                lineageTruncated = true;
            }
            remaining = (remaining > lineageBlock.size() + 2)
                ? (remaining - lineageBlock.size() - 2)
                : 0;
        }
    } else if (!predecessor_lineage_context.empty() && remaining == 0) {
        lineageTruncated = true;
    }

    std::string experienceBlock = experience.str();
    bool experienceDropped = false;
    if (remaining == 0 && !experienceBlock.empty()) {
        experienceBlock.clear();
        experienceDropped = true;
    } else if (experienceBlock.size() > remaining) {
        experienceBlock = Thoth::capInjectionText(experienceBlock, remaining);
    }

    std::ostringstream prompt;
    prompt << rulesBlock << "\n\n" << schemaBlock << "\n\n" << goalBlock;
    if (!continuationBlock.empty() && !continuationUndeliverable) {
        prompt << "\n\n" << continuationBlock;
    }
    if (!lineageBlock.empty()) {
        prompt << "\n\n" << lineageBlock;
    }
    if (!experienceBlock.empty()) {
        prompt << "\n\n" << experienceBlock;
    }

    if (metrics) {
        metrics->rules_bytes = rulesBlock.size();
        metrics->schema_bytes = schemaBlock.size();
        metrics->goal_bytes = goalBlock.size();
        metrics->continuation_bytes = continuation_core_context.size();
        metrics->lineage_bytes = lineageBytesRaw;
        metrics->lineage_truncated = lineageTruncated;
        metrics->strategy_bytes = strategy_context.size();
        metrics->trajectory_bytes = past_experience.size();
        metrics->plan_reuse_bytes = 0;
        metrics->total_bytes = prompt.str().size();
        metrics->experience_dropped = experienceDropped;
        metrics->core_exceeds_budget = coreExceedsBudget;
        metrics->continuation_context_undeliverable = continuationUndeliverable;
    }

    return prompt.str();
}

void applyRulesSchemaSoftThresholds(const std::string& rules,
                                    const std::string& schema,
                                    Thoth::PlannerPromptMetrics* metrics) {
    const bool rulesOver = rules.size() > Thoth::PlannerInjection::kMaxRulesChars;
    const bool schemaOver = schema.size() > Thoth::PlannerInjection::kMaxSchemaChars;
    if (metrics) {
        metrics->rules_soft_threshold_exceeded = rulesOver;
        metrics->schema_soft_threshold_exceeded = schemaOver;
    }
    if (rulesOver) {
        StructuredLogger::instance().log(
            LogLevel::Warn,
            "planner",
            "PLANNER_RULES_SOFT_THRESHOLD",
            "Planner Rules exceed soft authoring threshold; keeping full section",
            {{"rules_chars", rules.size()},
             {"soft_threshold", Thoth::PlannerInjection::kMaxRulesChars}});
    }
    if (schemaOver) {
        StructuredLogger::instance().log(
            LogLevel::Warn,
            "planner",
            "PLANNER_SCHEMA_SOFT_THRESHOLD",
            "Planner Schema exceed soft authoring threshold; keeping full section",
            {{"schema_chars", schema.size()},
             {"soft_threshold", Thoth::PlannerInjection::kMaxSchemaChars}});
    }
}

} // namespace

// Default constructor uses default PromptConfig()
PromptFactory::PromptFactory(Memory& mem, RAGPipeline& r)
    : PromptFactory(mem, r, PromptConfig()) {}

// Constructor with explicit config
PromptFactory::PromptFactory(Memory& mem, RAGPipeline& r, const PromptConfig& cfg)
    : memory(mem), rag(r), config(cfg) {}

std::string PromptFactory::buildConversationPrompt(const std::string& user_input,
                                                   bool useExtendedSummary,
                                                   Thoth::ConversationPromptMetrics* metrics) {
    ConversationBuildOptions options;
    options.includeTools = config.enableTools;
    options.grounded = false;
    return buildChatPrompt(user_input, "", useExtendedSummary, options, metrics);
}

std::string PromptFactory::assembleConversationSections(const std::string& user_input,
                                                        bool useExtendedSummary,
                                                        const ConversationBuildOptions& options,
                                                        std::size_t budget,
                                                        Thoth::ConversationPromptMetrics* metrics) {
    std::string systemPrompt = config.systemPrompt;
    if (systemPrompt.size() > Thoth::ChatPrompt::kMaxSystemPromptChars) {
        systemPrompt = systemPrompt.substr(0, Thoth::ChatPrompt::kMaxSystemPromptChars);
    }

    const std::string antiTranscript = std::string(Thoth::ChatPrompt::kAntiTranscriptRules);
    const std::string antiRegurgitation = std::string(Thoth::ChatPrompt::kAntiRegurgitationRules);
    const std::string groundingRules =
        options.grounded ? std::string(Thoth::ChatPrompt::kGroundingRules) : "";
    const std::string toolList =
        (options.includeTools && config.enableTools) ? getToolList() : "";
    std::string memoryContext = getMemoryContext(useExtendedSummary);
    std::string conversationHistory = getConversationHistory();

    // Completion boundary: ungrounded keeps [User]+query+[Agent]; grounded uses [Agent] only.
    const std::string userBlock =
        options.includeCompletionCue
            ? (options.queryInUserQueryHeader
                   ? Thoth::ChatPrompt::formatAgentCompletionCue()
                   : Thoth::ChatPrompt::formatUserBlock(user_input))
            : std::string();

    const std::size_t coreBytes =
        antiTranscript.size() + antiRegurgitation.size() + groundingRules.size() + systemPrompt.size()
        + userBlock.size() + 8;

    auto trimFromStart = [](std::string& text, std::size_t targetSize) {
        if (text.size() <= targetSize) {
            return;
        }
        text = text.substr(text.size() - targetSize);
    };

    std::string droppedSection;
    bool toolsIncluded = false;
    if (coreBytes >= budget) {
        memoryContext.clear();
        conversationHistory.clear();
        droppedSection = "optional_sections";
    } else {
        std::size_t remaining = budget - coreBytes;

        if (!toolList.empty() && toolList.size() + 2 <= remaining) {
            toolsIncluded = true;
            remaining -= toolList.size() + 2;
        } else if (!toolList.empty()) {
            droppedSection = "tool_list";
        }

        if (!memoryContext.empty()) {
            const std::size_t memoryOverhead = std::string("[Memory Context]\n").size() + 2;
            const std::size_t memoryBudget =
                remaining > memoryOverhead ? remaining - memoryOverhead : 0;
            if (memoryContext.size() > memoryBudget) {
                if (droppedSection.empty()) {
                    droppedSection = "memory_context";
                }
                trimFromStart(memoryContext, memoryBudget);
            }
            if (memoryBudget > 0) {
                remaining = remaining > memoryOverhead + memoryContext.size()
                                ? remaining - memoryOverhead - memoryContext.size()
                                : 0;
            } else {
                memoryContext.clear();
            }
        }

        if (!conversationHistory.empty() && conversationHistory.size() > remaining) {
            if (droppedSection.empty()) {
                droppedSection = "conversation_history";
            }
            trimFromStart(conversationHistory, remaining);
        }
    }

    if (!options.includeConversationHistory) {
        conversationHistory.clear();
    }

    std::ostringstream assembled;
    assembled << antiTranscript << "\n";
    assembled << antiRegurgitation << "\n";
    if (!groundingRules.empty()) {
        assembled << groundingRules << "\n";
    }
    if (!systemPrompt.empty()) {
        assembled << systemPrompt << "\n\n";
    }
    if (toolsIncluded) {
        assembled << toolList << "\n";
    }
    if (!memoryContext.empty()) {
        assembled << "[Memory Context]\n" << memoryContext << "\n\n";
    }
    if (!conversationHistory.empty()) {
        assembled << conversationHistory;
    }
    assembled << userBlock;

    if (metrics) {
        metrics->system_prompt_chars = systemPrompt.size();
        metrics->grounding_rules_chars =
            groundingRules.size() + antiTranscript.size() + antiRegurgitation.size();
        metrics->tool_schema_chars = toolList.size();
        metrics->tools_included = toolsIncluded;
        metrics->tool_schema_chars_in_final = toolsIncluded ? toolList.size() : 0;
        metrics->memory_context_chars = memoryContext.size();
        metrics->conversation_history_chars = conversationHistory.size();
        metrics->user_input_chars = user_input.size();
        metrics->assembled_prompt_chars = assembled.str().size();
        metrics->truncated = !droppedSection.empty();
        metrics->truncated_section = droppedSection;
    }

    return assembled.str();
}

std::string PromptFactory::fitRagContextToBudget(const std::string& ragContext, std::size_t maxChars) {
    if (ragContext.size() <= maxChars) {
        return ragContext;
    }
    if (maxChars <= 32) {
        return Thoth::Utf8::truncatePrefix(ragContext, maxChars);
    }
    return Thoth::Utf8::truncatePrefix(ragContext, maxChars - 24) + "\n...(RAG truncated)...";
}

std::string PromptFactory::buildChatPrompt(const std::string& user_input,
                                           const std::string& ragContext,
                                           bool useExtendedSummary,
                                           const ConversationBuildOptions& options,
                                           Thoth::ConversationPromptMetrics* metrics) {
    ConversationBuildOptions effectiveOptions = options;
    if (effectiveOptions.grounded && ragContext.empty()) {
        effectiveOptions.grounded = false;
    }

    const std::size_t totalBudget = config.maxContextLength;
    const bool queryInUserQueryHeader = !ragContext.empty();
    effectiveOptions.queryInUserQueryHeader = queryInUserQueryHeader;

    const std::size_t ragHeaderChars =
        ragContext.empty()
            ? 0
            : std::char_traits<char>::length(Thoth::ChatPrompt::kRagContextHeader) +
                  std::char_traits<char>::length(Thoth::ChatPrompt::kUserQueryHeader) +
                  user_input.size() + 1;

    std::string systemPrompt = config.systemPrompt;
    if (systemPrompt.size() > Thoth::ChatPrompt::kMaxSystemPromptChars) {
        systemPrompt = systemPrompt.substr(0, Thoth::ChatPrompt::kMaxSystemPromptChars);
    }
    const std::string antiTranscript = std::string(Thoth::ChatPrompt::kAntiTranscriptRules);
    const std::string antiRegurgitation = std::string(Thoth::ChatPrompt::kAntiRegurgitationRules);
    const std::string groundingRules =
        effectiveOptions.grounded ? std::string(Thoth::ChatPrompt::kGroundingRules) : "";
    const std::string userBlock =
        queryInUserQueryHeader ? Thoth::ChatPrompt::formatAgentCompletionCue()
                               : Thoth::ChatPrompt::formatUserBlock(user_input);
    const std::size_t minCore =
        antiTranscript.size() + antiRegurgitation.size() + groundingRules.size() + systemPrompt.size()
        + userBlock.size() + 8;

    std::size_t ragBudget = 0;
    if (!ragContext.empty() && totalBudget > minCore + ragHeaderChars) {
        const std::size_t available = totalBudget - minCore - ragHeaderChars;
        ragBudget = std::min(ragContext.size(), available * 3 / 5);
    }

    const std::size_t convBudget =
        totalBudget > ragBudget + ragHeaderChars ? totalBudget - ragBudget - ragHeaderChars : minCore;

    const std::string conversationPart = assembleConversationSections(
        user_input, useExtendedSummary, effectiveOptions, convBudget, metrics);

    std::ostringstream finalPrompt;
    std::size_t ragChars = 0;
    if (!ragContext.empty()) {
        const std::string fittedRag = fitRagContextToBudget(ragContext, ragBudget);
        ragChars = fittedRag.size();
        finalPrompt << Thoth::ChatPrompt::kRagContextHeader << fittedRag << '\n'
                    << Thoth::ChatPrompt::kUserQueryHeader << user_input << '\n';
    }

    finalPrompt << conversationPart;
    const std::string result = finalPrompt.str();

    if (metrics) {
        metrics->rag_context_chars = ragChars;
        metrics->final_prompt_chars = result.size();
        if (ragContext.size() > ragChars) {
            metrics->truncated = true;
            metrics->truncated_section =
                metrics->truncated_section.empty() ? "rag_context" : metrics->truncated_section;
        }
    }

    return result;
}

PromptFactory::ChatRolePrompt PromptFactory::buildChatRolePrompt(const std::string& user_input,
                                               const std::string& ragContext,
                                               bool useExtendedSummary,
                                               const ConversationBuildOptions& options,
                                               Thoth::ConversationPromptMetrics* metrics) {
    ConversationBuildOptions effectiveOptions = options;
    if (effectiveOptions.grounded && ragContext.empty()) {
        effectiveOptions.grounded = false;
    }

    const bool queryInUserQueryHeader = !ragContext.empty();
    effectiveOptions.queryInUserQueryHeader = queryInUserQueryHeader;
    effectiveOptions.includeCompletionCue = false;
    effectiveOptions.includeConversationHistory = false;

    const std::size_t totalBudget = config.maxContextLength;
    const std::size_t ragHeaderChars =
        ragContext.empty()
            ? 0
            : std::char_traits<char>::length(Thoth::ChatPrompt::kRagContextHeader) +
                  std::char_traits<char>::length(Thoth::ChatPrompt::kUserQueryHeader) +
                  user_input.size() + 1;

    std::string systemPrompt = config.systemPrompt;
    if (systemPrompt.size() > Thoth::ChatPrompt::kMaxSystemPromptChars) {
        systemPrompt = systemPrompt.substr(0, Thoth::ChatPrompt::kMaxSystemPromptChars);
    }
    const std::string antiTranscript = std::string(Thoth::ChatPrompt::kAntiTranscriptRules);
    const std::string antiRegurgitation = std::string(Thoth::ChatPrompt::kAntiRegurgitationRules);
    const std::string groundingRules =
        effectiveOptions.grounded ? std::string(Thoth::ChatPrompt::kGroundingRules) : "";
    const std::size_t minCore =
        antiTranscript.size() + antiRegurgitation.size() + groundingRules.size() + systemPrompt.size() + 8;

    std::size_t ragBudget = 0;
    if (!ragContext.empty() && totalBudget > minCore + ragHeaderChars) {
        const std::size_t available = totalBudget - minCore - ragHeaderChars;
        ragBudget = std::min(ragContext.size(), available * 3 / 5);
    }

    const std::size_t convBudget =
        totalBudget > ragBudget + ragHeaderChars ? totalBudget - ragBudget - ragHeaderChars : minCore;

    ChatRolePrompt rolePrompt;
    rolePrompt.system_content = assembleConversationSections(
        user_input, useExtendedSummary, effectiveOptions, convBudget, metrics);

    std::size_t ragChars = 0;
    if (!ragContext.empty()) {
        const std::string fittedRag = fitRagContextToBudget(ragContext, ragBudget);
        ragChars = fittedRag.size();
        rolePrompt.user_content.append(Thoth::ChatPrompt::kRagContextHeader);
        rolePrompt.user_content.append(fittedRag);
        rolePrompt.user_content.push_back('\n');
        rolePrompt.user_content.append(Thoth::ChatPrompt::kUserQueryHeader);
        rolePrompt.user_content.append(user_input);
        rolePrompt.user_content.push_back('\n');
    } else {
        rolePrompt.user_content = user_input;
        if (!rolePrompt.user_content.empty() && rolePrompt.user_content.back() != '\n') {
            rolePrompt.user_content.push_back('\n');
        }
    }

    if (effectiveOptions.includeConversationHistory) {
        const std::string history = getConversationHistory();
        if (!history.empty()) {
            rolePrompt.user_content.append(history);
        }
    }

    if (metrics) {
        metrics->rag_context_chars = ragChars;
        metrics->final_prompt_chars =
            rolePrompt.system_content.size() + rolePrompt.user_content.size();
        if (ragContext.size() > ragChars) {
            metrics->truncated = true;
            metrics->truncated_section =
                metrics->truncated_section.empty() ? "rag_context" : metrics->truncated_section;
        }
    }

    return rolePrompt;
}

std::vector<std::pair<std::string, std::string>> PromptFactory::getPriorChatTurnMessages() const {
    const auto convo = memory.getConversation();
    const size_t start = convo.size() > config.maxRecentMessages
                             ? convo.size() - config.maxRecentMessages
                             : 0;

    std::vector<std::pair<std::string, std::string>> messages;
    messages.reserve(convo.size() - start);
    for (size_t i = start; i < convo.size(); ++i) {
        if (!convo[i].contains("role") || !convo[i]["role"].is_string() ||
            !convo[i].contains("content") || !convo[i]["content"].is_string()) {
            continue;
        }
        const std::string role = convo[i]["role"].get<std::string>();
        if (role != "user" && role != "assistant") {
            continue;
        }
        const std::string content = convo[i]["content"].get<std::string>();
        if (content.empty()) {
            continue;
        }
        messages.emplace_back(role, content);
    }
    return messages;
}

std::string PromptFactory::buildRagQueryPrompt(const std::string& query) {
    std::string defaultTemplate = 
        "You are a context retriever. Find relevant context for the following query:\n"
        "{{query}}\n";

    std::string templateStr = loadTemplate("rag_query_prompt.txt", defaultTemplate);

    std::unordered_map<std::string, std::string> subs;
    subs["{{query}}"] = query;

    std::string result = applySubstitutions(templateStr, subs);
    return truncateToLimit(result, config.maxContextLength);
}

std::string PromptFactory::buildPlanPrompt(const std::string& goal,
                                            const std::string& strategy_context,
                                            const std::string& past_experience,
                                            Thoth::PlannerPromptMetrics* metrics,
                                            const std::string& continuation_core_context,
                                            const std::string& predecessor_lineage_context,
                                            Thoth::ToolPlanPolicy tool_policy,
                                            bool allow_operand_binding,
                                            bool allow_intent_scaffold) {
    // EvaluateOnly uses built-in Stage 4a/4b.1/Stage-2 templates so workspace
    // RETRIEVAL/LLM-only plan_generation.tmpl files cannot suppress evaluate advertising.
    const bool evaluateOnly = (tool_policy == Thoth::ToolPlanPolicy::EvaluateOnly);
    const bool intentMode = evaluateOnly && allow_intent_scaffold;
    const char* evaluateTemplate = kEvaluateOnlyPlanGenerationTemplate;
    if (intentMode) {
        evaluateTemplate = allow_operand_binding
                               ? kEvaluateIntentScaffoldBindingGenerationTemplate
                               : kEvaluateIntentScaffoldGenerationTemplate;
    } else if (evaluateOnly && allow_operand_binding) {
        evaluateTemplate = kEvaluateBindingPlanGenerationTemplate;
    }
    const std::string templateStr =
        evaluateOnly ? std::string(evaluateTemplate)
                     : loadTemplate("plan_generation.tmpl", kDefaultPlanGenerationTemplate);
    const char* builtinFallback =
        evaluateOnly ? evaluateTemplate : kDefaultPlanGenerationTemplate;

    std::string rules = extractSection(templateStr, "Rules:\n", "Schema:\n");
    std::string schema = extractSection(templateStr, "Schema:\n", "Goal:");
    if (rules.empty()) {
        rules = extractSection(builtinFallback, "Rules:\n", "Schema:\n");
    }
    if (schema.empty()) {
        schema = extractSection(builtinFallback, "Schema:\n", "Goal:");
    }

    applyRulesSchemaSoftThresholds(rules, schema, metrics);

    // Goal text is capped independently; continuation is separate protected core.
    const std::string cappedGoal = Thoth::capInjectionText(goal, Thoth::PlannerInjection::kMaxGoalChars);
    const std::string goalBlock = "Goal: " + cappedGoal;
    // Cap continuation briefly but keep it mandatory — undeliverable if still over core budget.
    const std::string cappedContinuation = Thoth::capInjectionText(
        continuation_core_context, Thoth::PlannerInjection::kMaxGoalChars);
    // Lineage is truncatable (separate from protected continuation).
    const std::string cappedLineage = Thoth::capInjectionText(
        predecessor_lineage_context, Thoth::PredecessorLineage::kMaxLineageChars);

    const std::string cappedStrategy =
        Thoth::capInjectionText(strategy_context, Thoth::PlannerInjection::kMaxStrategyContextChars);
    const std::string cappedPast =
        Thoth::capInjectionText(past_experience, Thoth::PlannerInjection::kMaxTrajectoryChars);

    const size_t budget = std::max(config.maxContextLength, Thoth::PlannerInjection::kMinPlanPromptBudget);
    return assemblePlannerPrompt(
        rules, schema, goalBlock, cappedStrategy, cappedPast, budget, metrics,
        cappedContinuation, cappedLineage);
}

std::string PromptFactory::buildRevisionPrompt(const std::string& goal,
                                                const std::string& existing_plan_json,
                                                const std::string& failed_step_result_json,
                                                Thoth::PlannerPromptMetrics* metrics,
                                                Thoth::ToolPlanPolicy tool_policy,
                                                bool allow_operand_binding) {
    const bool evaluateOnly = (tool_policy == Thoth::ToolPlanPolicy::EvaluateOnly);
    const char* evaluateTemplate = (evaluateOnly && allow_operand_binding)
                                       ? kEvaluateBindingPlanRevisionTemplate
                                       : kEvaluateOnlyPlanRevisionTemplate;
    const std::string templateStr =
        evaluateOnly ? std::string(evaluateTemplate)
                     : loadTemplate("plan_revision.tmpl", kDefaultPlanRevisionTemplate);
    const char* builtinFallback =
        evaluateOnly ? evaluateTemplate : kDefaultPlanRevisionTemplate;

    std::string rules = extractSection(templateStr, "Rules:\n", "Schema:\n");
    std::string schema = extractSection(templateStr, "Schema:\n", "Goal:");
    if (rules.empty()) {
        rules = extractSection(builtinFallback, "Rules:\n", "Schema:\n");
    }
    if (schema.empty()) {
        schema = extractSection(builtinFallback, "Schema:\n", "Goal:");
    }

    applyRulesSchemaSoftThresholds(rules, schema, metrics);

    const std::string cappedGoal = Thoth::capInjectionText(goal, Thoth::PlannerInjection::kMaxGoalChars);
    std::ostringstream goalBlock;
    goalBlock << "Goal: " << cappedGoal << "\n";
    goalBlock << "Existing Plan: " << existing_plan_json << "\n";
    goalBlock << "Failed Step Result: " << failed_step_result_json;

    const size_t budget = std::max(config.maxContextLength, Thoth::PlannerInjection::kMinPlanPromptBudget);
    return assemblePlannerPrompt(rules, schema, goalBlock.str(), "", "", budget, metrics);
}

void PromptFactory::ensureDefaultTemplatesExist() {
    FileHandler fh;
    const std::filesystem::path dir(fh.getAgentWorkspacePath("prompt_templates"));
    std::filesystem::create_directories(dir);

    auto writeIfMissing = [&](const char* filename, const char* content) {
        const std::filesystem::path path = dir / filename;
        if (std::filesystem::exists(path)) {
            return;
        }
        std::ofstream out(path);
        if (out.is_open()) {
            out << content;
        }
    };

    writeIfMissing("plan_generation.tmpl", kDefaultPlanGenerationTemplate);
    writeIfMissing("plan_revision.tmpl", kDefaultPlanRevisionTemplate);
}

std::string PromptFactory::truncateToLimit(const std::string& input, size_t maxLen) const {
    if (input.size() <= maxLen) return input;
    return input.substr(input.size() - maxLen); // Keep last maxLen chars
}

std::string PromptFactory::loadTemplate(const std::string& filename, const std::string& defaultValue) {
    FileHandler fh;
    std::string path = fh.getAgentWorkspacePath("prompt_templates/" + filename);
    
    std::ifstream in(path);
    if (!in.is_open()) {
        return defaultValue;
    }

    std::stringstream buffer;
    buffer << in.rdbuf();
    return buffer.str();
}

std::string PromptFactory::applySubstitutions(std::string templateStr, const std::unordered_map<std::string, std::string>& subs) {
    for (const auto& [placeholder, value] : subs) {
        size_t pos = 0;
        while ((pos = templateStr.find(placeholder, pos)) != std::string::npos) {
            templateStr.replace(pos, placeholder.length(), value);
            pos += value.length();
        }
    }
    return templateStr;
}

std::string PromptFactory::getToolList() {
    if (!config.enableTools) return "";

    // Advertise only prompt-safe tools (excludes Stage-1 evaluate).
    auto tools = ToolRegistry::instance().getPromptAdvertisedTools();
    if (tools.empty()) return "";

    std::ostringstream oss;
    oss << "[Available Tools]\n";
    oss << "If you need to call a tool, respond with: {\"tool_call\": {\"name\": \"tool_name\", \"input\": {...}}}\n";
    oss << "IMPORTANT: Some tools REQUIRE confirmation. For these tools, you MUST include \"confirmed\": true in the tool call 'input' if you are sure you want to proceed. If you omit it, the tool will fail with a request for confirmation.\n\n";
    
    for (const auto* tool : tools) {
        oss << "Tool: " << tool->name() << "\n";
        oss << "Requires Confirmation: " << (tool->requires_confirmation() ? "YES" : "NO") << "\n";
        oss << "Description: " << tool->description() << "\n";
        oss << "Input Schema: " << tool->input_schema().dump() << "\n\n";
    }
    return oss.str();
}

std::string PromptFactory::getMemoryContext(bool useExtendedSummary) {
    std::ostringstream memSummary;
    const auto warmRows = memory.getRecentWarmMemory(3);
    for (auto it = warmRows.rbegin(); it != warmRows.rend(); ++it) {
        if (!it->rendered_summary.empty()) {
            memSummary << "[Episodic Memory]\n" << it->rendered_summary << "\n\n";
        }
    }

    memSummary << memory.getSummary(useExtendedSummary);
    std::string combined = memSummary.str();
    const size_t maxMemLen = config.maxContextLength / 2;
    if (combined.length() > maxMemLen) {
        combined = combined.substr(combined.length() - maxMemLen);
    }
    return combined;
}

std::string PromptFactory::getConversationHistory() {
    auto convo = memory.getConversation();
    size_t start = convo.size() > config.maxRecentMessages
                     ? convo.size() - config.maxRecentMessages
                     : 0;

    const size_t maxConvoLen = config.maxContextLength / 2;
    std::ostringstream oss;
    size_t currentLen = 0;

    for (size_t i = start; i < convo.size(); i++) {
        std::ostringstream turn;
        if (config.includeRoleLabels) {
            turn << "[" << convo[i]["role"].get<std::string>() << "] ";
        }
        turn << convo[i]["content"].get<std::string>();
        if (config.includeTimestamps && convo[i].contains("timestamp")) {
            turn << " (" << convo[i]["timestamp"] << ")";
        }
        turn << config.conversationSeparator;

        if (currentLen + turn.str().length() > maxConvoLen) break;
        oss << turn.str();
        currentLen += turn.str().length();
    }
    return oss.str();
}
