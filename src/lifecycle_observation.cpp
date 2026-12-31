/*
 * Copyright (c) 2026 Steve Meierotto
 *
 * Thoth — F.1 read-only lifecycle observation projection
 *
 * Licensed under the MIT License (see LICENSE in project root)
 */
#include "../include/lifecycle_observation.h"

#include "../include/alp_sha256.h"
#include "../include/assessment_continuation.h"
#include "../include/experience_capture.h"
#include "../include/information_requirement.h"
#include "../include/plan.h"

#include <algorithm>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace Thoth {
namespace LifecycleObservation {
namespace {

std::string stringField(const nlohmann::json& obj, const char* key) {
    if (!obj.is_object() || !obj.contains(key) || !obj[key].is_string()) {
        return {};
    }
    return obj[key].get<std::string>();
}

bool boolField(const nlohmann::json& obj, const char* key, bool fallback = false) {
    if (!obj.is_object() || !obj.contains(key) || !obj[key].is_boolean()) {
        return fallback;
    }
    return obj[key].get<bool>();
}

nlohmann::json observation(const char* state) {
    return nlohmann::json{{"state", state}};
}

nlohmann::json measuredBool(bool value) {
    return nlohmann::json{{"state", kMeasured}, {"value", value}};
}

nlohmann::json measuredNumber(double value) {
    return nlohmann::json{{"state", kMeasured}, {"value", value}};
}

nlohmann::json measuredInt(int value) {
    return nlohmann::json{{"state", kMeasured}, {"value", value}};
}

constexpr const char* kRetrievalCountMissing = "retrieval_step_count_missing";

bool validChunkCount(const nlohmann::json& result) {
    if (!result.contains("retrieved_chunk_count")) return false;
    const auto& count = result["retrieved_chunk_count"];
    if (!count.is_number_integer()) return false;
    if (count.is_number_unsigned()) {
        return count.get<std::uint64_t>()
            <= static_cast<std::uint64_t>(std::numeric_limits<int>::max());
    }
    const auto value = count.get<std::int64_t>();
    return value >= 0 && value <= std::numeric_limits<int>::max();
}

nlohmann::json observedPartialCount(bool any, int value) {
    nlohmann::json out = any ? measuredInt(value) : observation(kUnmeasured);
    out["complete_total"] = false;
    out["source"] = "plan_attempt_records";
    return out;
}

bool stepIdsContainPrefix(const nlohmann::json& call, const std::string& prefix) {
    if (!call.is_object() || !call.contains("step_ids") || !call["step_ids"].is_array()) {
        return false;
    }
    for (const auto& id : call["step_ids"]) {
        if (id.is_string() && id.get<std::string>().rfind(prefix, 0) == 0) {
            return true;
        }
    }
    return false;
}

nlohmann::json projectGenerationCallOutcome(const nlohmann::json& call) {
    nlohmann::json out = nlohmann::json::object();
    out["generation_id"] = stringField(call, "generation_id");
    if (call.contains("provider_ok") && call["provider_ok"].is_boolean()) {
        out["provider_ok"] = measuredBool(call["provider_ok"].get<bool>());
    } else {
        out["provider_ok"] = observation(kUnmeasured);
    }
    if (call.contains("parse_ok") && call["parse_ok"].is_boolean()) {
        out["parse_ok"] = measuredBool(call["parse_ok"].get<bool>());
    } else {
        out["parse_ok"] = observation(kUnmeasured);
    }
    if (call.contains("validation_ok") && call["validation_ok"].is_boolean()) {
        out["validation_ok"] = measuredBool(call["validation_ok"].get<bool>());
    } else {
        out["validation_ok"] = observation(kUnmeasured);
    }
    const std::string finish = stringField(call, "finish_reason");
    if (!finish.empty()) {
        out["finish_reason"] = measuredBool(true);
        out["finish_reason"]["value"] = finish;
    } else if (call.contains("finish_reason")) {
        out["finish_reason"] = observation(kUnmeasured);
        out["finish_reason"]["reason"] = "finish_reason_empty";
    } else {
        out["finish_reason"] = observation(kUnmeasured);
    }
    const std::string failure = stringField(call, "failure_class");
    if (!failure.empty()) {
        out["failure_class"] = measuredBool(true);
        out["failure_class"]["value"] = failure;
    } else {
        out["failure_class"] = observation(kUnmeasured);
    }
    return out;
}

std::string stripTrajPrefix(const std::string& trajectory_id) {
    static const std::string kPrefix = "traj-";
    if (trajectory_id.rfind(kPrefix, 0) == 0) {
        return trajectory_id.substr(kPrefix.size());
    }
    return trajectory_id;
}

const nlohmann::json* objectField(const nlohmann::json& obj, const char* key) {
    if (!obj.is_object() || !obj.contains(key) || !obj[key].is_object()) {
        return nullptr;
    }
    return &obj[key];
}

nlohmann::json stepResultObject(const nlohmann::json& step) {
    if (!step.is_object() || !step.contains("result")) {
        return nlohmann::json::object();
    }
    const auto& result = step["result"];
    if (result.is_object() && result.contains("data") && result["data"].is_object()
        && !result.contains("included_evidence") && !result.contains("retrieved_chunk_count")) {
        return result["data"];
    }
    return result.is_object() ? result : nlohmann::json::object();
}

int stepType(const nlohmann::json& step) {
    if (step.is_object() && step.contains("type") && step["type"].is_number_integer()) {
        return step["type"].get<int>();
    }
    return -1;
}

bool sourceIntegrityFailed(const JsonlSourceLoad& load) {
    return load.path_provided && (!load.file_available || load.skipped_malformed > 0);
}

const char* sourceIntegrityReason(const JsonlSourceLoad& load) {
    if (load.path_provided && !load.file_available) {
        return "source_unavailable";
    }
    if (load.skipped_malformed > 0) {
        return "source_malformed";
    }
    return "";
}

nlohmann::json sourceLoadJson(const JsonlSourceLoad& load, bool loads_recorded) {
    nlohmann::json out = nlohmann::json::object();
    out["path"] = load.path;
    out["path_provided"] = load.path_provided;
    out["file_available"] = load.file_available;
    out["skipped_malformed"] = load.skipped_malformed;
    out["loaded_object_rows"] = load.loaded_object_rows;
    out["complete_telemetry_established"] = false;
    if (!loads_recorded) {
        out["availability"] = "caller_supplied";
    } else if (!load.path_provided) {
        out["availability"] = "not_provided";
    } else if (!load.file_available) {
        out["availability"] = "unavailable";
    } else {
        out["availability"] = "available";
    }
    return out;
}

bool extractionDisabledEvidence(const nlohmann::json* capture, const char* mechanism) {
    if (!capture) {
        return false;
    }
    const std::string enabled_key = std::string(mechanism) + "_extraction_enabled";
    if (capture->contains(enabled_key) && (*capture)[enabled_key].is_boolean()
        && !(*capture)[enabled_key].get<bool>()) {
        return true;
    }
    const std::string object_key = std::string(mechanism) + "_extraction";
    if (const auto* obj = objectField(*capture, object_key.c_str())) {
        if (obj->contains("enabled") && (*obj)["enabled"].is_boolean()
            && !(*obj)["enabled"].get<bool>()) {
            return true;
        }
        const std::string status = stringField(*obj, "status");
        if (status == "disabled" || status == "skipped_disabled") {
            return true;
        }
    }
    const std::string record_key =
        std::string(mechanism) == "skeleton" ? "reasoning_skeletons" : "methodologies";
    if (const auto* record = objectField(*capture, record_key.c_str())) {
        const std::string status = stringField(*record, "status");
        if (status == "disabled" || status == "skipped_disabled") {
            return true;
        }
    }
    return false;
}

nlohmann::json projectExtraction(const nlohmann::json* capture,
                                 bool has_trajectory,
                                 const char* mechanism,
                                 const char* record_key) {
    if (!has_trajectory || !capture) {
        nlohmann::json out = observation(kUnmeasured);
        out["reason"] = "extraction_record_absent";
        return out;
    }
    if (capture->contains(record_key)) {
        nlohmann::json out = observation(kMeasured);
        const auto& record = (*capture)[record_key];
        if (record.is_object()) {
            out["status"] = stringField(record, "status");
        }
        return out;
    }
    if (extractionDisabledEvidence(capture, mechanism)) {
        nlohmann::json out = observation(kInapplicable);
        out["reason"] = "extraction_disabled_evidence";
        return out;
    }
    nlohmann::json out = observation(kUnmeasured);
    out["reason"] = "extraction_record_absent";
    return out;
}

bool historyHasPrefix(const nlohmann::json& evaluation, const std::string& prefix) {
    if (!evaluation.is_object() || !evaluation.contains("history")
        || !evaluation["history"].is_array()) {
        return false;
    }
    for (const auto& entry : evaluation["history"]) {
        if (!entry.is_object()) {
            continue;
        }
        const std::string key = stringField(entry, "evidence_key");
        if (key.rfind(prefix, 0) == 0) {
            return true;
        }
    }
    return false;
}

nlohmann::json projectAxis(const nlohmann::json* evaluation, const char* axis_name) {
    nlohmann::json out = observation(kUnmeasured);
    out["axis"] = axis_name;
    if (!evaluation) {
        return out;
    }
    const nlohmann::json* axis = objectField(*evaluation, axis_name);
    if (!axis) {
        return out;
    }
    const std::string status = stringField(*axis, "status");
    const std::string polarity = stringField(*axis, "polarity");
    out["status"] = status;
    out["polarity"] = polarity.empty() ? "unknown" : polarity;
    if (axis->contains("verified") && (*axis)["verified"].is_boolean()) {
        out["verified"] = (*axis)["verified"];
    }
    if (axis->contains("verified_conflict") && (*axis)["verified_conflict"].is_boolean()) {
        out["verified_conflict"] = (*axis)["verified_conflict"];
    }
    if (status.empty() || status == "unevaluated" || polarity.empty() || polarity == "unknown") {
        out["state"] = kUnknown;
        return out;
    }
    if (polarity == "positive" || polarity == "negative" || polarity == "mixed") {
        out["state"] = kMeasured;
        return out;
    }
    out["state"] = kUnknown;
    return out;
}

constexpr int kDiagnosticMaxReflections = 1000000;

void copyStringIfPresent(nlohmann::json& out, const nlohmann::json& src, const char* key) {
    if (src.contains(key) && src[key].is_string()) {
        out[key] = src[key];
    }
}

nlohmann::json projectVerificationStatus(const nlohmann::json* evaluation) {
    nlohmann::json out = observation(kUnmeasured);
    out["axis"] = "goal_satisfaction";
    if (!evaluation) {
        return out;
    }
    const nlohmann::json* axis = objectField(*evaluation, "goal_satisfaction");
    if (!axis) {
        return out;
    }
    const bool verified = boolField(*axis, "verified", false);
    const bool conflict = boolField(*axis, "verified_conflict", false);
    out["state"] = kMeasured;
    out["verified"] = verified;
    out["verified_conflict"] = conflict;
    if (conflict) {
        out["status"] = "conflict";
    } else if (verified) {
        out["status"] = "verified";
    } else {
        out["status"] = "unverified";
    }
    return out;
}

nlohmann::json projectVerifiedSatisfaction(const nlohmann::json* evaluation) {
    nlohmann::json out = observation(kUnmeasured);
    out["axis"] = "goal_satisfaction";
    if (!evaluation) {
        return out;
    }
    const nlohmann::json* axis = objectField(*evaluation, "goal_satisfaction");
    if (!axis) {
        return out;
    }
    if (boolField(*axis, "verified_conflict", false)) {
        out["reason"] = "verified_conflict";
        return out;
    }
    if (!boolField(*axis, "verified", false)) {
        out["reason"] = "unverified";
        return out;
    }
    const std::string status = stringField(*axis, "status");
    const std::string polarity = stringField(*axis, "polarity");
    out["status"] = status;
    out["polarity"] = polarity.empty() ? "unknown" : polarity;
    if (status.empty() || status == "unevaluated" || polarity.empty() || polarity == "unknown") {
        out["state"] = kUnknown;
        return out;
    }
    if (polarity == "positive" || polarity == "negative" || polarity == "mixed") {
        out["state"] = kMeasured;
        return out;
    }
    out["state"] = kUnknown;
    return out;
}

nlohmann::json projectGoalProgress(const nlohmann::json* evaluation) {
    nlohmann::json out = observation(kUnmeasured);
    if (!evaluation) {
        return out;
    }
    const nlohmann::json* progress = objectField(*evaluation, "goal_progress");
    if (!progress) {
        return out;
    }
    copyStringIfPresent(out, *progress, "status");
    copyStringIfPresent(out, *progress, "unresolved_reason");
    copyStringIfPresent(out, *progress, "next_action_or_blocker");
    copyStringIfPresent(out, *progress, "next_capability");
    copyStringIfPresent(out, *progress, "next_tool");
    copyStringIfPresent(out, *progress, "further_reasoning_productive");
    const std::string status = stringField(*progress, "status");
    if (status.empty() || status == "unevaluated") {
        out["state"] = kUnknown;
        return out;
    }
    out["state"] = kMeasured;
    return out;
}

nlohmann::json projectInformationRequirements(const nlohmann::json* capture) {
    nlohmann::json out = observation(kUnmeasured);
    out["scope"] = InformationRequirement::kScopePostAttemptStage2;
    if (!capture) {
        return out;
    }
    if (!capture->contains("information_requirements")) {
        return out;
    }
    const auto& envelope = (*capture)["information_requirements"];
    if (!envelope.is_object()) {
        out["reason"] = "information_requirements_malformed";
        return out;
    }
    if (!envelope.contains("scope") || !envelope["scope"].is_string()
        || envelope["scope"].get<std::string>() != InformationRequirement::kScopePostAttemptStage2) {
        out["reason"] = "information_requirements_scope_unsupported";
        return out;
    }
    if (!envelope.contains("items") || !envelope["items"].is_array()) {
        out["reason"] = "information_requirements_malformed";
        return out;
    }
    nlohmann::json items = nlohmann::json::array();
    for (const auto& item : envelope["items"]) {
        if (!item.is_object()) {
            out["reason"] = "information_requirements_malformed";
            return out;
        }
        nlohmann::json copied = nlohmann::json::object();
        copyStringIfPresent(copied, item, "requirement_id");
        copyStringIfPresent(copied, item, "statement");
        copyStringIfPresent(copied, item, "status");
        copyStringIfPresent(copied, item, "next_action_or_blocker");
        copyStringIfPresent(copied, item, "next_capability");
        copyStringIfPresent(copied, item, "further_reasoning_productive");
        if (item.contains("source") && item["source"].is_object()) {
            copied["source"] = item["source"];
        }
        items.push_back(std::move(copied));
    }
    out["state"] = kMeasured;
    out["scope"] = envelope["scope"];
    out["item_count"] = static_cast<int>(items.size());
    out["items"] = std::move(items);
    return out;
}

nlohmann::json classificationEnvelope(const char* state) {
    nlohmann::json out = observation(state);
    out["observation_only"] = true;
    out["authorizes_continuation"] = false;
    out["unavailable_satisfaction_is_not_evidence_of_blocked_objective"] = true;
    out["assumed_context"] = {
        {"reflection_count", 0},
        {"max_reflections", kDiagnosticMaxReflections},
        {"prior_next_actions", nlohmann::json::array()},
        {"fixed_plan_restricted", false},
        {"capability_context_source", "diagnostic_defaults_not_runtime_config"},
    };
    out["unavailable_runtime_constraints"] = nlohmann::json::array({
        "tool_registry",
        "config_permissions",
        "live_reflection_counters",
        "repeated_approach_history",
    });
    return out;
}

const char* objectiveClassName(AssessmentContinuation::ObjectiveClass clas) {
    switch (clas) {
        case AssessmentContinuation::ObjectiveClass::Satisfied:
            return "satisfied";
        case AssessmentContinuation::ObjectiveClass::Actionable:
            return "actionable";
        case AssessmentContinuation::ObjectiveClass::Blocked:
            return "blocked";
    }
    return "blocked";
}

nlohmann::json projectAssessmentClassification(const nlohmann::json* evaluation) {
    if (!evaluation || !evaluation->is_object()) {
        nlohmann::json out = classificationEnvelope(kUnmeasured);
        out["skip_reason"] = "evaluation_missing";
        out["reason"] = "evaluation_missing";
        return out;
    }

    const nlohmann::json* gs = objectField(*evaluation, "goal_satisfaction");
    const std::string gs_status = gs ? stringField(*gs, "status") : "unevaluated";
    const std::string gs_polarity = gs ? stringField(*gs, "polarity") : "unknown";
    if (!gs || gs_status == "unevaluated" || gs_status.empty() || gs_polarity.empty()
        || gs_polarity == "unknown") {
        nlohmann::json out = classificationEnvelope(kUnknown);
        out["skip_reason"] = "goal_satisfaction_unavailable";
        out["reason"] = "goal_satisfaction_unavailable";
        return out;
    }

    const nlohmann::json* progress = objectField(*evaluation, "goal_progress");
    const std::string next_capability =
        progress ? stringField(*progress, "next_capability") : std::string();
    const std::string next_action =
        progress ? stringField(*progress, "next_action_or_blocker") : std::string();
    const std::string next_tool = progress ? stringField(*progress, "next_tool") : std::string();
    if ((gs_polarity == "negative" || gs_polarity == "mixed") && !next_action.empty()
        && next_capability == AssessmentContinuation::kCapabilityTool) {
        nlohmann::json out = classificationEnvelope(kUnmeasured);
        out["reason"] = "tool_permission_not_recorded";
        out["next_capability"] = next_capability;
        out["next_tool"] = next_tool;
        out["next_action"] = next_action;
        return out;
    }

    AssessmentContinuation::CapabilityContext caps;
    caps.fixed_plan_restricted = false;
    const auto classified = AssessmentContinuation::classify(
        *evaluation, caps, 0, kDiagnosticMaxReflections, {});
    nlohmann::json out = classificationEnvelope(kMeasured);
    out["class"] = objectiveClassName(classified.clas);
    out["skip_reason"] = classified.skip_reason;
    out["next_action"] = classified.next_action;
    out["next_capability"] = classified.next_capability;
    out["next_tool"] = classified.next_tool;
    out["unresolved_reason"] = classified.unresolved_reason;
    out["gs_polarity"] = classified.gs_polarity;
    out["gs_confidence"] = classified.gs_confidence;
    out["further_reasoning_productive"] = classified.productive;
    return out;
}

nlohmann::json withheldF51(const nlohmann::json& source, const std::string& reason) {
    nlohmann::json out = observation(kUnmeasured);
    if (source.contains("axis")) {
        out["axis"] = source["axis"];
    }
    if (source.contains("observation_only")) {
        out["observation_only"] = true;
        out["authorizes_continuation"] = false;
        out["unavailable_satisfaction_is_not_evidence_of_blocked_objective"] = true;
        out["assumed_context"] = source["assumed_context"];
        out["unavailable_runtime_constraints"] = source["unavailable_runtime_constraints"];
    }
    out["reason"] = reason;
    return out;
}

nlohmann::json storedStepResult(const nlohmann::json& step) {
    if (!step.is_object() || !step.contains("result") || !step["result"].is_object()) {
        return nlohmann::json::object();
    }
    return step["result"];
}

const nlohmann::json* retrievalChunksArray(const nlohmann::json& result) {
    if (result.contains("data") && result["data"].is_object()
        && result["data"].contains("chunks") && result["data"]["chunks"].is_array()) {
        return &result["data"]["chunks"];
    }
    if (result.contains("chunks") && result["chunks"].is_array()) {
        return &result["chunks"];
    }
    return nullptr;
}

std::string occurrenceKey(const std::string& source_step_id, int chunk_index,
                          const std::string& content_sha256) {
    return source_step_id + "\n" + std::to_string(chunk_index) + "\n" + content_sha256;
}

nlohmann::json occurrenceJson(const std::string& source_step_id, int chunk_index,
                              const std::string& content_sha256, const std::string& file,
                              bool eligible) {
    nlohmann::json out = {
        {"source_step_id", source_step_id},
        {"chunk_index", chunk_index},
        {"eligible_for_delivery", eligible},
    };
    if (!content_sha256.empty()) {
        out["content_sha256"] = content_sha256;
    }
    if (!file.empty()) {
        out["file"] = file;
    }
    return out;
}

std::string toolNameFromStep(const nlohmann::json& step, const nlohmann::json& result) {
    const std::string from_result = stringField(result, "tool");
    if (!from_result.empty()) {
        return from_result;
    }
    if (step.contains("tool")) {
        if (step["tool"].is_string()) {
            return step["tool"].get<std::string>();
        }
        if (step["tool"].is_object()) {
            const std::string named = stringField(step["tool"], "name");
            if (!named.empty()) {
                return named;
            }
        }
    }
    if (step.contains("payload") && step["payload"].is_object()) {
        return stringField(step["payload"], "tool");
    }
    return {};
}

void collectDeclaredDependsOn(const nlohmann::json& trajectory, const std::string& step_id,
                              nlohmann::json& out) {
    std::vector<nlohmann::json> matches;
    auto consider_plan = [&](const nlohmann::json& plan) {
        if (!plan.is_object() || !plan.contains("steps") || !plan["steps"].is_array()) {
            return;
        }
        for (const auto& step : plan["steps"]) {
            if (step.is_object() && stringField(step, "step_id") == step_id) {
                matches.push_back(step);
            }
        }
    };
    if (trajectory.contains("plan_initial")) {
        consider_plan(trajectory["plan_initial"]);
    }
    if (trajectory.contains("revisions") && trajectory["revisions"].is_array()) {
        for (const auto& revision : trajectory["revisions"]) {
            consider_plan(revision);
        }
    }
    if (matches.empty()) {
        out = observation(kUnmeasured);
        out["reason"] = "declared_dependency_not_recorded";
        return;
    }
    nlohmann::json first = matches.front().contains("depends_on")
        ? matches.front()["depends_on"] : nlohmann::json::array();
    if (!first.is_array()) {
        out = observation(kUnmeasured);
        out["reason"] = "declared_dependency_malformed";
        return;
    }
    for (std::size_t i = 1; i < matches.size(); ++i) {
        nlohmann::json next = matches[i].contains("depends_on")
            ? matches[i]["depends_on"] : nlohmann::json::array();
        if (next != first) {
            out = observation(kUnmeasured);
            out["reason"] = "declared_dependency_ambiguous";
            return;
        }
    }
    out = first;
}

nlohmann::json unmeasuredContribution(const char* reason) {
    nlohmann::json out = observation(kUnmeasured);
    out["reason"] = reason;
    return out;
}

nlohmann::json projectF52(bool has_trajectory, const nlohmann::json& trajectory) {
    nlohmann::json out = nlohmann::json::object();
    out["semantic_reliance"] = unmeasuredContribution("delivery_is_not_reliance");
    out["actual_contribution"] = unmeasuredContribution("delivery_is_not_contribution");

    nlohmann::json acquisition = observation(kUnmeasured);
    nlohmann::json delivery = observation(kUnmeasured);
    nlohmann::json omission = observation(kUnmeasured);
    nlohmann::json operations = observation(kUnmeasured);
    if (!has_trajectory || !trajectory.contains("steps")
        || !trajectory["steps"].is_array()) {
        acquisition["reason"] = "trajectory_steps_absent";
        delivery["reason"] = "trajectory_steps_absent";
        omission["reason"] = "trajectory_steps_absent";
        operations["reason"] = "trajectory_steps_absent";
        out["information_acquisition"] = acquisition;
        out["information_delivery"] = delivery;
        out["information_omission"] = omission;
        out["operation_records"] = operations;
        return out;
    }

    const auto& steps = trajectory["steps"];
    nlohmann::json acquired_steps = nlohmann::json::array();
    std::vector<nlohmann::json> occurrences;
    std::unordered_map<std::string, nlohmann::json> occurrence_by_key;
    bool saw_retrieval = false;
    bool acquisition_complete = true;
    nlohmann::json acquisition_reasons = nlohmann::json::array();

    auto note_acquisition_gap = [&](const char* reason) {
        acquisition_complete = false;
        for (const auto& existing : acquisition_reasons) {
            if (existing == reason) return;
        }
        acquisition_reasons.push_back(reason);
    };

    for (const auto& step : steps) {
        if (!step.is_object()) {
            continue;
        }
        const auto result = storedStepResult(step);
        const int type = stepType(step);
        if (type != static_cast<int>(StepType::RETRIEVAL)
            && !result.contains("retrieved_chunk_count")) {
            continue;
        }
        saw_retrieval = true;
        const std::string step_id = stringField(step, "step_id");
        nlohmann::json acquired = nlohmann::json::object();
        acquired["step_id"] = step_id;
        if (validChunkCount(result)) {
            acquired["retrieved_chunk_count"] =
                measuredInt(result["retrieved_chunk_count"].get<int>());
        } else {
            acquired["retrieved_chunk_count"] = observation(kUnmeasured);
            acquired["retrieved_chunk_count"]["reason"] = kRetrievalCountMissing;
            note_acquisition_gap("retrieval_step_count_missing");
        }
        const nlohmann::json* chunks = retrievalChunksArray(result);
        nlohmann::json chunk_rows = nlohmann::json::array();
        if (!chunks) {
            acquired["chunks"] = observation(kUnmeasured);
            acquired["chunks"]["reason"] = "acquisition_chunks_absent";
            note_acquisition_gap("acquisition_chunks_absent");
        } else {
            if (validChunkCount(result)
                && result["retrieved_chunk_count"].get<int>()
                    != static_cast<int>(chunks->size())) {
                acquired["count_content_mismatch"] = true;
                note_acquisition_gap("count_content_mismatch");
            }
            for (std::size_t i = 0; i < chunks->size(); ++i) {
                const auto& chunk = (*chunks)[i];
                nlohmann::json row = {
                    {"source_step_id", step_id},
                    {"chunk_index", static_cast<int>(i)},
                };
                if (!chunk.is_object()) {
                    row["state"] = kUnmeasured;
                    row["reason"] = "malformed_chunk";
                    note_acquisition_gap("malformed_chunk");
                    chunk_rows.push_back(std::move(row));
                    continue;
                }
                const std::string file = stringField(chunk, "file");
                if (!file.empty()) row["file"] = file;
                if (!chunk.contains("content") || !chunk["content"].is_string()) {
                    row["state"] = kUnmeasured;
                    row["reason"] = "chunk_content_absent";
                    row["eligible_for_delivery"] = false;
                    note_acquisition_gap("chunk_content_absent");
                    chunk_rows.push_back(std::move(row));
                    continue;
                }
                const std::string content = chunk["content"].get<std::string>();
                const bool eligible = !content.empty();
                row["eligible_for_delivery"] = eligible;
                if (!eligible) {
                    row["state"] = kMeasured;
                    row["content_sha256"] = "";
                    chunk_rows.push_back(row);
                    occurrences.push_back(row);
                    continue;
                }
                const std::string hash = sha256Hex(content);
                row["state"] = kMeasured;
                row["content_sha256"] = hash;
                occurrence_by_key[occurrenceKey(step_id, static_cast<int>(i), hash)] = row;
                occurrences.push_back(row);
                chunk_rows.push_back(std::move(row));
            }
            acquired["chunks"] = chunk_rows;
            acquired["observed_chunk_count"] = static_cast<int>(chunks->size());
        }
        acquired_steps.push_back(std::move(acquired));
    }

    if (!saw_retrieval) {
        acquisition = observation(kInapplicable);
        acquisition["reason"] = "no_retrieval_step_recorded";
    } else {
        acquisition["state"] = acquisition_complete ? kMeasured : kUnmeasured;
        if (!acquisition_complete) {
            acquisition["reason"] = "acquisition_incomplete";
            acquisition["incomplete_reasons"] = acquisition_reasons;
        }
        acquisition["complete_total"] = acquisition_complete;
        acquisition["steps"] = acquired_steps;
        acquisition["observed_occurrences"] = occurrences;
    }

    nlohmann::json delivery_steps = nlohmann::json::array();
    nlohmann::json omission_steps = nlohmann::json::array();
    bool saw_llm = false;
    bool delivery_complete = true;
    bool omission_complete = acquisition_complete;
    nlohmann::json delivery_reasons = nlohmann::json::array();
    auto note_delivery_gap = [&](const char* reason) {
        delivery_complete = false;
        omission_complete = false;
        for (const auto& existing : delivery_reasons) {
            if (existing == reason) return;
        }
        delivery_reasons.push_back(reason);
    };

    std::unordered_set<std::string> prior_occurrence_keys;
    std::vector<nlohmann::json> prior_occurrences;
    for (const auto& step : steps) {
        if (!step.is_object()) {
            continue;
        }
        const auto result = storedStepResult(step);
        const int type = stepType(step);
        if (type == static_cast<int>(StepType::RETRIEVAL)
            || result.contains("retrieved_chunk_count")) {
            const std::string step_id = stringField(step, "step_id");
            const nlohmann::json* chunks = retrievalChunksArray(result);
            if (chunks) {
                for (std::size_t i = 0; i < chunks->size(); ++i) {
                    const auto& chunk = (*chunks)[i];
                    if (!chunk.is_object() || !chunk.contains("content")
                        || !chunk["content"].is_string()) {
                        continue;
                    }
                    const std::string content = chunk["content"].get<std::string>();
                    nlohmann::json row = occurrenceJson(
                        step_id, static_cast<int>(i),
                        content.empty() ? std::string() : sha256Hex(content),
                        stringField(chunk, "file"), !content.empty());
                    prior_occurrences.push_back(row);
                    if (!content.empty()) {
                        prior_occurrence_keys.insert(
                            occurrenceKey(step_id, static_cast<int>(i), sha256Hex(content)));
                    }
                }
            }
        }
        if (type != static_cast<int>(StepType::LLM) && !result.contains("included_evidence")
            && !result.contains("synthesis_context_truncated")) {
            continue;
        }
        saw_llm = true;
        nlohmann::json delivered = nlohmann::json::object();
        delivered["step_id"] = stringField(step, "step_id");
        if (result.contains("synthesis_context_truncated")
            && result["synthesis_context_truncated"].is_boolean()) {
            delivered["synthesis_context_truncated"] =
                measuredBool(result["synthesis_context_truncated"].get<bool>());
        } else {
            delivered["synthesis_context_truncated"] = observation(kUnmeasured);
        }
        if (result.contains("synthesis_prompt_chars")
            && result["synthesis_prompt_chars"].is_number_integer()) {
            delivered["synthesis_prompt_chars"] =
                measuredInt(result["synthesis_prompt_chars"].get<int>());
        } else {
            delivered["synthesis_prompt_chars"] = observation(kUnmeasured);
        }
        if (result.contains("synthesis_output_incomplete")
            && result["synthesis_output_incomplete"].is_boolean()) {
            delivered["synthesis_output_incomplete"] =
                measuredBool(result["synthesis_output_incomplete"].get<bool>());
        } else {
            delivered["synthesis_output_incomplete"] = observation(kUnmeasured);
        }

        nlohmann::json omitted = nlohmann::json::object();
        omitted["step_id"] = delivered["step_id"];
        std::unordered_set<std::string> delivered_keys;
        bool step_delivery_complete = true;
        if (!result.contains("included_evidence")) {
            delivered["included_evidence"] = observation(kUnmeasured);
            delivered["included_evidence"]["reason"] = "included_evidence_absent";
            delivered["state"] = kUnmeasured;
            delivered["reason"] = "included_evidence_absent";
            note_delivery_gap("included_evidence_absent");
            step_delivery_complete = false;
        } else if (!result["included_evidence"].is_array()) {
            delivered["included_evidence"] = observation(kUnmeasured);
            delivered["included_evidence"]["reason"] = "included_evidence_malformed";
            delivered["state"] = kUnmeasured;
            delivered["reason"] = "included_evidence_malformed";
            note_delivery_gap("included_evidence_malformed");
            step_delivery_complete = false;
        } else {
            nlohmann::json refs = nlohmann::json::array();
            nlohmann::json delivered_hashes = nlohmann::json::array();
            for (const auto& ref : result["included_evidence"]) {
                nlohmann::json row = nlohmann::json::object();
                if (!ref.is_object()) {
                    row["state"] = kUnmeasured;
                    row["reason"] = "malformed_delivery_reference";
                    refs.push_back(std::move(row));
                    note_delivery_gap("malformed_delivery_reference");
                    step_delivery_complete = false;
                    continue;
                }
                const std::string source_step_id = stringField(ref, "source_step_id");
                const std::string hash = stringField(ref, "content_sha256");
                const bool has_index = ref.contains("chunk_index")
                    && ref["chunk_index"].is_number_integer();
                row["source_step_id"] = source_step_id;
                row["content_sha256"] = hash;
                if (has_index) {
                    row["chunk_index"] = ref["chunk_index"];
                }
                if (ref.contains("file") && ref["file"].is_string()) {
                    row["file"] = ref["file"];
                }
                if (source_step_id.empty() || hash.empty() || !has_index) {
                    row["state"] = kUnmeasured;
                    row["reason"] = "malformed_delivery_reference";
                    refs.push_back(std::move(row));
                    note_delivery_gap("malformed_delivery_reference");
                    step_delivery_complete = false;
                    continue;
                }
                const int chunk_index = ref["chunk_index"].get<int>();
                const std::string key = occurrenceKey(source_step_id, chunk_index, hash);
                const auto resolved = ExperienceCapture::resolveIncludedEvidenceContent(
                    trajectory, ref);
                if (!occurrence_by_key.count(key) || !resolved) {
                    row["state"] = kUnmeasured;
                    row["reason"] = "unresolved_delivery_reference";
                    refs.push_back(std::move(row));
                    note_delivery_gap("unresolved_delivery_reference");
                    step_delivery_complete = false;
                    continue;
                }
                row["state"] = kMeasured;
                row["resolved"] = true;
                delivered_keys.insert(key);
                delivered_hashes.push_back(hash);
                refs.push_back(std::move(row));
            }
            delivered["included_evidence"] = refs;
            delivered["state"] = step_delivery_complete ? kMeasured : kUnmeasured;
            if (!step_delivery_complete) {
                delivered["reason"] = "delivery_incomplete";
            }
            if (result.contains("cm1_included_content_sha256")) {
                if (!result["cm1_included_content_sha256"].is_array()) {
                    delivered["hash_list_agreement"] = observation(kUnmeasured);
                    delivered["hash_list_agreement"]["reason"] = "hash_list_malformed";
                    note_delivery_gap("hash_list_malformed");
                    step_delivery_complete = false;
                } else {
                    std::vector<std::string> recorded;
                    bool hashes_ok = true;
                    for (const auto& item : result["cm1_included_content_sha256"]) {
                        if (!item.is_string()) {
                            hashes_ok = false;
                            break;
                        }
                        recorded.push_back(item.get<std::string>());
                    }
                    std::vector<std::string> observed;
                    for (const auto& item : delivered_hashes) {
                        observed.push_back(item.get<std::string>());
                    }
                    if (!hashes_ok) {
                        delivered["hash_list_agreement"] = observation(kUnmeasured);
                        delivered["hash_list_agreement"]["reason"] = "hash_list_malformed";
                        note_delivery_gap("hash_list_malformed");
                    } else if (recorded != observed) {
                        delivered["hash_list_agreement"] = measuredBool(false);
                        delivered["hash_list_agreement"]["reason"] = "hash_list_conflict";
                        delivered["authoritative_delivered_hashes"] = false;
                        note_delivery_gap("hash_list_conflict");
                        step_delivery_complete = false;
                    } else {
                        delivered["hash_list_agreement"] = measuredBool(true);
                    }
                }
            }
        }

        nlohmann::json omitted_rows = nlohmann::json::array();
        nlohmann::json delivered_rows = nlohmann::json::array();
        for (const auto& occ : prior_occurrences) {
            if (!occ.value("eligible_for_delivery", false)
                || !occ.contains("content_sha256")
                || occ["content_sha256"].get<std::string>().empty()) {
                nlohmann::json row = occ;
                row["relationship"] = "ineligible";
                omitted_rows.push_back(std::move(row));
                continue;
            }
            const std::string key = occurrenceKey(
                occ["source_step_id"].get<std::string>(),
                occ["chunk_index"].get<int>(),
                occ["content_sha256"].get<std::string>());
            if (delivered_keys.count(key)) {
                nlohmann::json row = occ;
                row["relationship"] = "delivered";
                delivered_rows.push_back(std::move(row));
            } else if (step_delivery_complete && acquisition_complete) {
                nlohmann::json row = occ;
                row["relationship"] = "omitted";
                omitted_rows.push_back(std::move(row));
            } else {
                nlohmann::json row = occ;
                row["relationship"] = "unestablished";
                omitted_rows.push_back(std::move(row));
            }
        }
        omitted["delivered_occurrences"] = delivered_rows;
        omitted["observed_omitted_or_unestablished"] = omitted_rows;
        omitted["observed_omitted_count"] = 0;
        int observed_omitted = 0;
        for (const auto& row : omitted_rows) {
            if (row.value("relationship", "") == "omitted") ++observed_omitted;
        }
        omitted["observed_omitted_count"] = observed_omitted;
        if (step_delivery_complete && acquisition_complete) {
            omitted["state"] = kMeasured;
            omitted["complete_total"] = true;
            omitted["omitted_count"] = measuredInt(observed_omitted);
        } else {
            omitted["state"] = kUnmeasured;
            omitted["complete_total"] = false;
            omitted["omitted_count"] = observation(kUnmeasured);
            omitted["reason"] = "omission_total_incomplete";
        }
        delivery_steps.push_back(std::move(delivered));
        omission_steps.push_back(std::move(omitted));
    }

    if (!saw_llm) {
        delivery = observation(kInapplicable);
        delivery["reason"] = "no_llm_step_recorded";
        omission = observation(kInapplicable);
        omission["reason"] = "no_llm_step_recorded";
    } else {
        delivery["state"] = delivery_complete ? kMeasured : kUnmeasured;
        delivery["complete_total"] = delivery_complete;
        delivery["steps"] = delivery_steps;
        if (!delivery_complete) {
            delivery["reason"] = "delivery_incomplete";
            delivery["incomplete_reasons"] = delivery_reasons;
        }
        omission["steps"] = omission_steps;
        omission["complete_total"] = omission_complete && delivery_complete
            && omission_steps.size() == 1;
        if (omission["complete_total"] == true) {
            omission["state"] = kMeasured;
            omission["omitted_count"] =
                measuredInt(omission_steps.front().value("observed_omitted_count", 0));
        } else {
            omission["state"] = kUnmeasured;
            omission["omitted_count"] = observation(kUnmeasured);
            omission["reason"] = omission_steps.size() > 1
                ? "omission_totals_are_per_consumer_step"
                : "omission_total_incomplete";
        }
    }

    nlohmann::json tool_steps = nlohmann::json::array();
    bool saw_tool = false;
    for (const auto& step : steps) {
        if (!step.is_object()) continue;
        const int type = stepType(step);
        const auto result = storedStepResult(step);
        if (type != static_cast<int>(StepType::TOOL) && !result.contains("tool")) {
            continue;
        }
        saw_tool = true;
        nlohmann::json tool = nlohmann::json::object();
        tool["step_id"] = stringField(step, "step_id");
        tool["tool"] = toolNameFromStep(step, result);
        tool["error"] = stringField(step, "error");
        if (result.contains("status") && result["status"].is_string()) {
            tool["status"] = measuredBool(result["status"].get<std::string>() == "success");
            tool["status"]["recorded_status"] = result["status"];
        } else {
            tool["status"] = observation(kUnmeasured);
        }
        tool["result_stored"] = result.is_object() && !result.empty();
        nlohmann::json depends = nlohmann::json::object();
        collectDeclaredDependsOn(trajectory, tool["step_id"].get<std::string>(), depends);
        tool["declared_depends_on"] = depends;
        const bool computation =
            result.contains("data") && result["data"].is_object()
            && result["data"].value("kind", "") == "framework_computation";
        tool["framework_computation"] = computation;
        if (computation && result["data"].contains("verification_scope")
            && result["data"]["verification_scope"].is_string()) {
            tool["verification_scope"] = result["data"]["verification_scope"];
        }
        tool_steps.push_back(std::move(tool));
    }

    // Second pass: computation delivery against later LLM steps, preserving order.
    nlohmann::json computation_records = nlohmann::json::array();
    for (std::size_t i = 0; i < steps.size(); ++i) {
        if (!steps[i].is_object()) continue;
        const auto result = storedStepResult(steps[i]);
        if (!(result.contains("data") && result["data"].is_object()
              && result["data"].value("kind", "") == "framework_computation")) {
            continue;
        }
        nlohmann::json record = nlohmann::json::object();
        record["step_id"] = stringField(steps[i], "step_id");
        record["tool"] = toolNameFromStep(steps[i], result);
        if (result.contains("status") && result["status"].is_string()) {
            record["status"] = result["status"];
        }
        if (result["data"].contains("verification_scope")) {
            record["verification_scope"] = result["data"]["verification_scope"];
        }
        nlohmann::json later_delivery = nlohmann::json::array();
        bool saw_later_llm = false;
        for (std::size_t j = i + 1; j < steps.size(); ++j) {
            if (!steps[j].is_object()) continue;
            const auto later = storedStepResult(steps[j]);
            const int later_type = stepType(steps[j]);
            if (later_type != static_cast<int>(StepType::LLM)
                && !later.contains("included_computations")
                && !later.contains("computations_delivery")) {
                continue;
            }
            saw_later_llm = true;
            nlohmann::json item = {{"consumer_step_id", stringField(steps[j], "step_id")}};
            if (!later.contains("included_computations")) {
                item["state"] = kUnmeasured;
                item["reason"] = "computation_delivery_absent";
                item["explicit_omission"] = false;
            } else if (!later["included_computations"].is_array()) {
                item["state"] = kUnmeasured;
                item["reason"] = "computation_delivery_malformed";
                item["explicit_omission"] = false;
            } else {
                const nlohmann::json* match = nullptr;
                for (const auto& entry : later["included_computations"]) {
                    if (entry.is_object()
                        && stringField(entry, "source_step_id")
                            == record["step_id"].get<std::string>()) {
                        match = &entry;
                        break;
                    }
                }
                if (!match) {
                    item["state"] = kUnmeasured;
                    item["reason"] = "computation_not_listed";
                    item["explicit_omission"] = false;
                } else {
                    const std::string delivery_name = stringField(*match, "delivery");
                    item["delivery"] = delivery_name;
                    if (match->contains("content_sha256")) {
                        item["content_sha256"] = (*match)["content_sha256"];
                    }
                    if (delivery_name == "omitted") {
                        item["state"] = kMeasured;
                        item["explicit_omission"] = true;
                    } else if (delivery_name == "full") {
                        item["state"] = kMeasured;
                        item["explicit_omission"] = false;
                    } else {
                        item["state"] = kUnmeasured;
                        item["reason"] = "computation_delivery_unrecognized";
                        item["explicit_omission"] = false;
                    }
                }
            }
            later_delivery.push_back(std::move(item));
        }
        if (!saw_later_llm) {
            record["later_delivery"] = observation(kInapplicable);
            record["later_delivery"]["reason"] = "no_later_llm_step_recorded";
        } else {
            record["later_delivery"] = later_delivery;
        }
        computation_records.push_back(std::move(record));
    }

    if (!saw_tool && computation_records.empty()) {
        operations = observation(kInapplicable);
        operations["reason"] = "no_tool_step_recorded";
    } else {
        operations["state"] = kMeasured;
        operations["tool_steps"] = tool_steps;
        operations["computations"] = computation_records;
    }

    out["information_acquisition"] = acquisition;
    out["information_delivery"] = delivery;
    out["information_omission"] = omission;
    out["operation_records"] = operations;
    return out;
}

nlohmann::json layerEnvelope(const char* state) {
    nlohmann::json out = observation(state);
    out["records"] = nlohmann::json::array();
    return out;
}

std::vector<std::string> planStepIds(const nlohmann::json& plan) {
    std::vector<std::string> ids;
    if (!plan.is_object() || !plan.contains("steps") || !plan["steps"].is_array()) {
        return ids;
    }
    for (const auto& step : plan["steps"]) {
        const std::string id = stringField(step, "step_id");
        if (!id.empty()) ids.push_back(id);
    }
    return ids;
}

bool stepListsDiffer(const std::vector<std::string>& left, const std::vector<std::string>& right) {
    return left != right;
}

bool retrievalStepSucceeded(const nlohmann::json& result) {
    const std::string status = stringField(result, "status");
    if (status == "success") return true;
    if (status == "error" || status == "failed") return false;
    return false;
}

bool retrievalStepFailed(const nlohmann::json& result, const nlohmann::json& step) {
    const std::string status = stringField(result, "status");
    if (status == "error" || status == "failed") return true;
    return !stringField(step, "error").empty();
}

std::string planStatusName(int status) {
    switch (static_cast<PlanStatus>(status)) {
        case PlanStatus::ACTIVE:
            return "active";
        case PlanStatus::COMPLETED:
            return "completed";
        case PlanStatus::FAILED:
            return "failed";
        case PlanStatus::ABORTED:
            return "aborted";
    }
    return "unknown";
}

struct AttemptBuild {
    std::string plan_id;
    std::string trajectory_id;
    nlohmann::json trajectory = nlohmann::json::object();
    bool has_trajectory = false;
    nlohmann::json metrics = nlohmann::json::object();
    bool has_metrics = false;
    std::vector<nlohmann::json> generation_calls;
    std::vector<nlohmann::json> retrieval_diagnostics;
    std::vector<nlohmann::json> embedding_calls;
    bool duplicate_trajectory = false;
    bool duplicate_metrics = false;
    bool unrecorded_successor = false;
    std::string linked_predecessor_plan_id;
    std::string linked_predecessor_trajectory_id;
    std::vector<PredecessorLink> links;
    std::vector<std::string> conflicting_predecessors;
    nlohmann::json plan_snapshot = nlohmann::json::object();
    bool has_plan_snapshot = false;
    nlohmann::json checkpoint_snapshot = nlohmann::json::object();
    bool has_checkpoint_snapshot = false;
};

const nlohmann::json* latestPlanSnapshot(const AttemptBuild& attempt) {
    if (attempt.has_checkpoint_snapshot) return &attempt.checkpoint_snapshot;
    if (attempt.has_plan_snapshot) return &attempt.plan_snapshot;
    return nullptr;
}

nlohmann::json projectF53(const AttemptBuild& attempt) {
    nlohmann::json out = nlohmann::json::object();
    out["verified_problem_resolution"] =
        unmeasuredContribution("correction_does_not_establish_verified_resolution");
    out["correction_causality"] = unmeasuredContribution("later_outcome_is_not_causal");
    out["correction_effectiveness"] =
        unmeasuredContribution("mechanical_completion_is_not_effectiveness");

    nlohmann::json assessment = layerEnvelope(kUnmeasured);
    nlohmann::json initiation = layerEnvelope(kUnmeasured);
    nlohmann::json completion = layerEnvelope(kUnmeasured);
    nlohmann::json change = layerEnvelope(kUnmeasured);
    nlohmann::json outcome_changes = layerEnvelope(kUnmeasured);
    nlohmann::json subsequent = layerEnvelope(kUnmeasured);
    outcome_changes["reason"] = "no_comparable_before_after_on_attempt";
    outcome_changes["comparable"] = false;

    if (!attempt.has_trajectory || !attempt.trajectory.contains("steps")
        || !attempt.trajectory["steps"].is_array()) {
        assessment["reason"] = "trajectory_steps_absent";
        initiation["reason"] = "trajectory_steps_absent";
        completion["reason"] = "trajectory_steps_absent";
        change["reason"] = "trajectory_steps_absent";
        subsequent["reason"] = "trajectory_steps_absent";
        out["correction_assessment"] = assessment;
        out["correction_initiation"] = initiation;
        out["correction_action_completion"] = completion;
        out["substantive_change"] = change;
        out["outcome_changes"] = outcome_changes;
        out["subsequent_outcomes"] = subsequent;
        return out;
    }

    const auto& steps = attempt.trajectory["steps"];
    const nlohmann::json* capture = objectField(attempt.trajectory, "capture");
    bool saw_assessment = false;
    bool saw_initiation = false;
    bool saw_completion = false;
    bool saw_change_evidence = false;
    bool change_complete = true;
    bool saw_mechanism = false;

    if (attempt.trajectory.contains("revisions")) {
        out["revisions_array_usable"] = false;
        if (attempt.trajectory["revisions"].is_array()
            && !attempt.trajectory["revisions"].empty()) {
            out["revisions_array_usable"] = true;
        }
    } else {
        out["revisions_array_usable"] = false;
    }

    nlohmann::json revision_calls = nlohmann::json::array();
    nlohmann::json gap_calls = nlohmann::json::array();
    nlohmann::json self_correct_calls = nlohmann::json::array();
    bool successor_plan_call = false;
    for (const auto& call : attempt.generation_calls) {
        const std::string type = stringField(call, "call_type");
        if (type == "revision" || type == "revision_retry") {
            revision_calls.push_back(call);
        } else if (type == "information_gap_assess") {
            gap_calls.push_back(call);
        } else if (type == "self_correct") {
            self_correct_calls.push_back(call);
        } else if (type == "plan" && call.contains("reflection") && call["reflection"].is_boolean()
                   && call["reflection"].get<bool>()) {
            successor_plan_call = true;
        }
    }

    for (const auto& call : revision_calls) {
        saw_mechanism = true;
        saw_initiation = true;
        nlohmann::json rec = {
            {"kind", "plan_revision"},
            {"generation_id", stringField(call, "generation_id")},
            {"call_type", stringField(call, "call_type")},
        };
        const std::string disposition = stringField(call, "attempt_disposition");
        if (!disposition.empty()) rec["attempt_disposition"] = disposition;
        if (call.contains("kept_existing_plan") && call["kept_existing_plan"].is_boolean()) {
            rec["kept_existing_plan"] = call["kept_existing_plan"];
        }
        initiation["records"].push_back(rec);
        if (disposition == "accepted" || disposition == "kept_existing"
            || (call.contains("kept_existing_plan") && call["kept_existing_plan"].is_boolean()
                && call["kept_existing_plan"].get<bool>())) {
            saw_completion = true;
            nlohmann::json done = rec;
            done["action_completed"] = true;
            done["substantive_change_established"] = false;
            completion["records"].push_back(std::move(done));
        }
    }

    if (attempt.has_metrics && attempt.metrics.contains("revisions_count")
        && attempt.metrics["revisions_count"].is_number_integer()
        && attempt.metrics["revisions_count"].get<int>() > 0) {
        saw_mechanism = true;
        saw_initiation = true;
        initiation["records"].push_back(
            {{"kind", "plan_revision"},
             {"source", "cognitive_metrics.revisions_count"},
             {"revisions_count", attempt.metrics["revisions_count"]}});
    }

    const nlohmann::json* initial_plan = objectField(attempt.trajectory, "plan_initial");
    const std::vector<std::string> initial_ids =
        initial_plan ? planStepIds(*initial_plan) : std::vector<std::string>{};
    const nlohmann::json* snapshot = latestPlanSnapshot(attempt);
    const std::vector<std::string> snapshot_ids =
        snapshot ? planStepIds(*snapshot) : std::vector<std::string>{};
    std::vector<std::string> executed_ids;
    for (const auto& step : steps) {
        const std::string id = stringField(step, "step_id");
        if (!id.empty()) executed_ids.push_back(id);
    }

    bool extra_executed = false;
    if (!initial_ids.empty()) {
        std::unordered_set<std::string> initial_set(initial_ids.begin(), initial_ids.end());
        for (const auto& id : executed_ids) {
            if (!initial_set.count(id)) extra_executed = true;
        }
    }

    if (!revision_calls.empty() || extra_executed
        || (attempt.has_metrics && attempt.metrics.contains("revisions_count"))) {
        if (snapshot && initial_plan && !initial_ids.empty() && !snapshot_ids.empty()) {
            saw_change_evidence = true;
            const bool changed = stepListsDiffer(initial_ids, snapshot_ids);
            nlohmann::json rec = {
                {"kind", "plan_revision"},
                {"source", "plan_initial_vs_plan_snapshot"},
                {"changed", changed},
            };
            if (!changed) rec["reason"] = "accepted_revision_is_not_substantive_change";
            change["records"].push_back(std::move(rec));
        } else if (extra_executed) {
            saw_change_evidence = true;
            change["records"].push_back(
                {{"kind", "plan_revision"},
                 {"source", "executed_step_ids_absent_from_plan_initial"},
                 {"changed", true}});
        } else if (!revision_calls.empty()) {
            change_complete = false;
            change["records"].push_back(
                {{"kind", "plan_revision"},
                 {"changed", nullptr},
                 {"state", kUnmeasured},
                 {"reason", "accepted_revision_is_not_substantive_change"}});
        }
    }

    if (capture) {
        if (const auto* gap = objectField(*capture, "information_gap_assessment")) {
            saw_mechanism = true;
            saw_assessment = true;
            nlohmann::json rec = {{"kind", "information_gap_assessment"}};
            if (gap->contains("attempts")) rec["attempts"] = (*gap)["attempts"];
            if (gap->contains("considered_step_ids")) {
                rec["considered_step_ids"] = (*gap)["considered_step_ids"];
            }
            if (gap->contains("records") && (*gap)["records"].is_array()) {
                rec["record_count"] = static_cast<int>((*gap)["records"].size());
                nlohmann::json accepted = nlohmann::json::array();
                for (const auto& item : (*gap)["records"]) {
                    if (!item.is_object()) continue;
                    nlohmann::json row = {
                        {"after_step_id", stringField(item, "after_step_id")},
                        {"status", stringField(item, "status")},
                        {"goal_accomplished", stringField(item, "goal_accomplished")},
                        {"unresolved", stringField(item, "unresolved")},
                    };
                    if (item.contains("provenance") && item["provenance"].is_object()
                        && stringField(item["provenance"], "kind")
                            == "in_plan_information_gap_recovery") {
                        row["provenance_kind"] = "in_plan_information_gap_recovery";
                    }
                    accepted.push_back(std::move(row));
                }
                rec["records"] = accepted;
            }
            if (gap->contains("recovery_added_new_content")
                && (*gap)["recovery_added_new_content"].is_boolean()) {
                rec["recovery_added_new_content"] = (*gap)["recovery_added_new_content"];
            }
            assessment["records"].push_back(std::move(rec));
            if (gap->contains("recovery_added_new_content")
                && (*gap)["recovery_added_new_content"].is_boolean()) {
                saw_change_evidence = true;
                change["records"].push_back(
                    {{"kind", "information_gap_recovery"},
                     {"source", "recovery_added_new_content"},
                     {"changed", (*gap)["recovery_added_new_content"]}});
            }
        }
        if (capture->contains("reflection_observed")
            && (*capture)["reflection_observed"].is_object()) {
            saw_mechanism = true;
            saw_assessment = true;
            saw_initiation = true;
            const auto& observed = (*capture)["reflection_observed"];
            assessment["records"].push_back(
                {{"kind", "mechanical_reflection"},
                 {"triggered", observed.value("triggered", false)},
                 {"trigger_score", observed.contains("trigger_score")
                                       ? observed["trigger_score"]
                                       : nlohmann::json(nullptr)},
                 {"threshold", observed.contains("threshold") ? observed["threshold"]
                                                              : nlohmann::json(nullptr)}});
            initiation["records"].push_back(
                {{"kind", "mechanical_reflection"},
                 {"triggered", observed.value("triggered", false)},
                 {"cycle", observed.contains("cycle") ? observed["cycle"] : nlohmann::json(nullptr)}});
        }
    }

    for (const auto& call : gap_calls) {
        saw_mechanism = true;
        saw_initiation = true;
        initiation["records"].push_back(
            {{"kind", "information_gap_assessment"},
             {"generation_id", stringField(call, "generation_id")},
             {"call_type", "information_gap_assess"}});
    }

    bool saw_recovery_step = false;
    for (const auto& step : steps) {
        if (!step.is_object()) continue;
        const std::string step_id = stringField(step, "step_id");
        const auto result = storedStepResult(step);
        const int type = stepType(step);
        const bool recovery_retrieval = step_id.rfind("igap-ret-", 0) == 0;
        const bool recovery_llm = step_id.rfind("igap-llm-", 0) == 0;
        if (recovery_retrieval || recovery_llm) {
            saw_mechanism = true;
            saw_recovery_step = true;
            saw_completion = true;
            nlohmann::json rec = {
                {"kind", recovery_retrieval ? "information_gap_recovery_retrieval"
                                            : "information_gap_recovery_llm"},
                {"step_id", step_id},
                {"step_recorded", true},
            };
            if (recovery_retrieval) {
                if (retrievalStepSucceeded(result)) {
                    rec["retrieval_success"] = measuredBool(true);
                } else if (retrievalStepFailed(result, step)) {
                    rec["retrieval_success"] = measuredBool(false);
                } else {
                    rec["retrieval_success"] = observation(kUnmeasured);
                    rec["retrieval_success"]["reason"] =
                        "recovery_step_presence_is_not_retrieval_success";
                }
            }
            completion["records"].push_back(std::move(rec));
        }

        const std::string tool = toolNameFromStep(step, result);
        if (type == static_cast<int>(StepType::TOOL) && tool == "self_correct") {
            saw_mechanism = true;
            saw_initiation = true;
            initiation["records"].push_back(
                {{"kind", "self_correct"}, {"step_id", step_id}});
            nlohmann::json rec = {{"kind", "self_correct"}, {"step_id", step_id}};
            const nlohmann::json* data = objectField(result, "data");
            const nlohmann::json& body = data ? *data : result;
            if (body.contains("valid") && body["valid"].is_boolean()) {
                saw_assessment = true;
                saw_completion = true;
                rec["action_completed"] = true;
                rec["valid"] = body["valid"];
                rec["reason"] = stringField(body, "reason");
                assessment["records"].push_back(
                    {{"kind", "self_correct"},
                     {"step_id", step_id},
                     {"valid", body["valid"]},
                     {"reason", stringField(body, "reason")}});
                completion["records"].push_back(std::move(rec));
            } else {
                rec["action_completed"] = false;
                rec["state"] = kUnmeasured;
                rec["reason"] = "self_correct_result_absent";
                completion["records"].push_back(std::move(rec));
            }
        }

        if (!stringField(step, "error").empty()) {
            subsequent["records"].push_back(
                {{"kind", "failed_step"},
                 {"step_id", step_id},
                 {"error", stringField(step, "error")}});
        }
    }

    if (saw_recovery_step && capture
        && !(objectField(*capture, "information_gap_assessment")
             && objectField(*capture, "information_gap_assessment")
                    ->contains("recovery_added_new_content"))) {
        change_complete = false;
        change["records"].push_back(
            {{"kind", "information_gap_recovery"},
             {"changed", nullptr},
             {"state", kUnmeasured},
             {"reason", "recovery_step_presence_is_not_substantive_change"}});
    }

    for (const auto& call : self_correct_calls) {
        saw_mechanism = true;
        saw_initiation = true;
        initiation["records"].push_back(
            {{"kind", "self_correct"},
             {"generation_id", stringField(call, "generation_id")},
             {"call_type", "self_correct"}});
    }

    if (attempt.has_checkpoint_snapshot) {
        const std::string reason = stringField(attempt.checkpoint_snapshot, "continuation_reason");
        if (!reason.empty()) {
            saw_mechanism = true;
            saw_initiation = true;
            initiation["records"].push_back(
                {{"kind", "successor_continuation"},
                 {"continuation_reason", reason},
                 {"source", "checkpoint"}});
            if (reason == "assessment_guided"
                && attempt.checkpoint_snapshot.contains("continuation_brief")) {
                saw_assessment = true;
                assessment["records"].push_back(
                    {{"kind", "assessment_guided_continuation"},
                     {"source", "checkpoint.continuation_brief"},
                     {"brief_present", true}});
            }
        }
    }

    const std::string predecessor = capture ? stringField(*capture, "predecessor_plan_id")
                                            : attempt.linked_predecessor_plan_id;
    if (!predecessor.empty() || attempt.unrecorded_successor) {
        saw_mechanism = true;
        saw_initiation = true;
        nlohmann::json rec = {{"kind", "successor_continuation"},
                              {"predecessor_plan_id", predecessor}};
        const std::string goal = stringField(attempt.trajectory, "goal");
        if (goal.find("(Reflection: previous attempt had low success score") != std::string::npos) {
            rec["continuation_kind"] = "mechanical_reflection";
        } else if (successor_plan_call) {
            rec["continuation_kind"] = kUnknown;
            rec["reason"] = "continuation_reason_not_durable_after_handoff";
        } else {
            rec["continuation_kind"] = kUnknown;
        }
        initiation["records"].push_back(rec);
        if (attempt.has_trajectory) {
            saw_completion = true;
            nlohmann::json done = rec;
            done["action_completed"] = true;
            done["successor_plan_id"] = attempt.plan_id;
            completion["records"].push_back(std::move(done));
        }
    }

    if (attempt.has_trajectory && attempt.trajectory.contains("final_status")
        && attempt.trajectory["final_status"].is_number_integer()) {
        subsequent["records"].push_back(
            {{"kind", "mechanical_completion"},
             {"final_status", planStatusName(attempt.trajectory["final_status"].get<int>())},
             {"success_score", attempt.trajectory.contains("success_score")
                                   ? attempt.trajectory["success_score"]
                                   : nlohmann::json(nullptr)}});
    }
    if (capture && capture->contains("evaluation") && (*capture)["evaluation"].is_object()) {
        const auto* axis = objectField((*capture)["evaluation"], "goal_satisfaction");
        if (axis) {
            subsequent["records"].push_back(
                {{"kind", "goal_satisfaction"},
                 {"status", stringField(*axis, "status")},
                 {"polarity", stringField(*axis, "polarity")}});
        }
    }

    auto finish = [&](nlohmann::json& layer, bool saw, const char* absent_reason) {
        if (saw) {
            layer["state"] = kMeasured;
        } else if (saw_mechanism) {
            layer["state"] = kUnmeasured;
            layer["reason"] = absent_reason;
        } else {
            layer["state"] = kInapplicable;
            layer["reason"] = "no_correction_recorded";
        }
    };
    finish(assessment, saw_assessment, "assessment_record_absent");
    finish(initiation, saw_initiation, "correction_initiation_absent");
    finish(completion, saw_completion, "correction_action_incomplete");
    if (saw_change_evidence && change_complete) {
        change["state"] = kMeasured;
    } else if (saw_mechanism || !revision_calls.empty()) {
        change["state"] = kUnmeasured;
        if (!change.contains("reason")) {
            change["reason"] = "substantive_change_unestablished";
        }
    } else {
        change["state"] = kInapplicable;
        change["reason"] = "no_correction_recorded";
    }
    if (!subsequent["records"].empty()) {
        subsequent["state"] = kMeasured;
    } else {
        subsequent["state"] = kUnmeasured;
        subsequent["reason"] = "subsequent_outcome_absent";
    }

    out["correction_assessment"] = assessment;
    out["correction_initiation"] = initiation;
    out["correction_action_completion"] = completion;
    out["substantive_change"] = change;
    out["outcome_changes"] = outcome_changes;
    out["subsequent_outcomes"] = subsequent;
    return out;
}

const nlohmann::json* llmResponseData(const nlohmann::json& result) {
    if (result.contains("data") && result["data"].is_object()) {
        return &result["data"];
    }
    return nullptr;
}

std::string llmResponseText(const nlohmann::json& result) {
    const auto* data = llmResponseData(result);
    if (!data || !data->contains("response") || !(*data)["response"].is_string()) {
        return {};
    }
    return (*data)["response"].get<std::string>();
}

bool jsonInt(const nlohmann::json& obj, const char* key, int& out) {
    if (!obj.is_object() || !obj.contains(key) || !obj[key].is_number_integer()) {
        return false;
    }
    out = obj[key].get<int>();
    return true;
}

nlohmann::json projectExtractionStatus(const nlohmann::json* capture,
                                       bool has_trajectory,
                                       const char* mechanism,
                                       const char* record_key) {
    nlohmann::json out = projectExtraction(capture, has_trajectory, mechanism, record_key);
    out["verified_correctness"] =
        unmeasuredContribution("model_generated_or_provisional_is_not_verified");
    if (has_trajectory && capture && capture->contains(record_key)
        && (*capture)[record_key].is_object()
        && (*capture)[record_key].contains("verified")
        && (*capture)[record_key]["verified"].is_boolean()) {
        out["verified"] = (*capture)[record_key]["verified"];
    }
    return out;
}

nlohmann::json projectF54(const AttemptBuild& attempt) {
    nlohmann::json out = nlohmann::json::object();
    out["verified_reasoning_correctness"] =
        unmeasuredContribution("model_generated_or_provisional_is_not_verified");

    nlohmann::json generated = layerEnvelope(kUnmeasured);
    generated["recorded_model_generated_conclusions"] = true;
    generated["meaningful_or_correct_reasoning"] = false;
    generated["verified_correctness"] =
        unmeasuredContribution("model_generated_or_provisional_is_not_verified");
    nlohmann::json delivery = layerEnvelope(kUnmeasured);
    delivery["authoritative_delivery"] = false;
    nlohmann::json omission = layerEnvelope(kUnmeasured);
    omission["complete_total"] = false;
    nlohmann::json checkpoint = layerEnvelope(kUnmeasured);
    nlohmann::json checkpoint_delivery = observation(kUnmeasured);
    checkpoint_delivery["reason"] = "checkpoint_delivery_not_recorded";
    nlohmann::json progress = observation(kUnmeasured);
    const nlohmann::json* capture =
        attempt.has_trajectory ? objectField(attempt.trajectory, "capture") : nullptr;
    out["extraction_status"] = {
        {"skeleton",
         projectExtractionStatus(capture, attempt.has_trajectory, "skeleton",
                                 "reasoning_skeletons")},
        {"methodology",
         projectExtractionStatus(capture, attempt.has_trajectory, "methodology",
                                 "methodologies")},
    };

    if (!attempt.has_trajectory || !attempt.trajectory.contains("steps")
        || !attempt.trajectory["steps"].is_array()) {
        generated["reason"] = "trajectory_steps_absent";
        delivery["reason"] = "trajectory_steps_absent";
        omission["reason"] = "trajectory_steps_absent";
        checkpoint["reason"] = "trajectory_absent";
        checkpoint_delivery["reason"] = "trajectory_absent";
        progress["reason"] = "trajectory_absent";
        out["generated_reasoning"] = generated;
        out["intermediate_conclusion_delivery"] = delivery;
        out["intermediate_conclusion_omission"] = omission;
        out["checkpoint_assessment"] = checkpoint;
        out["checkpoint_delivery"] = checkpoint_delivery;
        out["model_assessed_progress"] = progress;
        return out;
    }

    const auto& steps = attempt.trajectory["steps"];
    struct GeneratedConclusion {
        std::string step_id;
        std::string response;
        std::string hash;
        int source_chars = 0;
        bool response_recorded = false;
        std::size_t index = 0;
    };
    std::vector<GeneratedConclusion> conclusions;
    bool saw_llm = false;
    bool generated_complete = true;

    for (std::size_t i = 0; i < steps.size(); ++i) {
        if (!steps[i].is_object()) continue;
        const auto result = storedStepResult(steps[i]);
        const int type = stepType(steps[i]);
        if (type != static_cast<int>(StepType::LLM) && !result.contains("included_evidence")
            && !result.contains("included_intermediate_conclusions")
            && !result.contains("conclusion_kind")) {
            continue;
        }
        saw_llm = true;
        nlohmann::json rec = nlohmann::json::object();
        rec["step_id"] = stringField(steps[i], "step_id");
        rec["recorded_model_generated_conclusion"] = true;
        rec["meaningful_or_correct_reasoning"] = false;
        const std::string kind = stringField(result, "conclusion_kind");
        if (!kind.empty()) rec["conclusion_kind"] = kind;
        const std::string status = stringField(result, "status");
        if (!status.empty()) rec["status"] = status;
        const std::string generation_id = stringField(result, "generation_id");
        if (!generation_id.empty()) rec["generation_id"] = generation_id;
        const std::string finish = stringField(result, "finish_reason");
        if (!finish.empty()) rec["finish_reason"] = finish;
        const bool incomplete_flag_present = result.contains("synthesis_output_incomplete");
        const bool incomplete_flag_boolean =
            incomplete_flag_present && result["synthesis_output_incomplete"].is_boolean();
        const bool incomplete_flag_null =
            incomplete_flag_present && result["synthesis_output_incomplete"].is_null();
        bool incomplete_known = false;
        bool incomplete_value = false;
        if (incomplete_flag_boolean) {
            incomplete_value = result["synthesis_output_incomplete"].get<bool>();
            incomplete_known = true;
            rec["synthesis_output_incomplete"] = measuredBool(incomplete_value);
            rec["incomplete_output"] = incomplete_value;
        } else {
            rec["synthesis_output_incomplete"] = observation(kUnmeasured);
            rec["incomplete_output"] = observation(kUnmeasured);
            const char* incomplete_reason = !incomplete_flag_present
                ? "synthesis_output_incomplete_absent"
                : (incomplete_flag_null ? "synthesis_output_incomplete_null"
                                        : "synthesis_output_incomplete_malformed");
            rec["synthesis_output_incomplete"]["reason"] = incomplete_reason;
            rec["incomplete_output"]["reason"] = incomplete_reason;
        }
        if (finish == "length") {
            incomplete_known = true;
            incomplete_value = true;
            rec["incomplete_output"] = true;
            rec["incomplete_output_reason"] = "finish_reason_length";
        }
        const std::string response = llmResponseText(result);
        GeneratedConclusion conclusion;
        conclusion.step_id = rec["step_id"].get<std::string>();
        conclusion.index = i;
        if (!response.empty()) {
            conclusion.response = response;
            conclusion.hash = sha256Hex(response);
            conclusion.source_chars = static_cast<int>(response.size());
            conclusion.response_recorded = true;
            rec["response_recorded"] = true;
            rec["content_sha256"] = conclusion.hash;
            rec["source_chars"] = conclusion.source_chars;
            rec["state"] = kMeasured;
        } else {
            rec["response_recorded"] = false;
            rec["state"] = kUnmeasured;
            rec["reason"] = "llm_response_absent";
            generated_complete = false;
        }
        if (incomplete_known) {
            rec["complete_conclusion"] = !incomplete_value;
        } else {
            rec["complete_conclusion"] = observation(kUnmeasured);
            rec["complete_conclusion"]["reason"] = "incomplete_output_unmeasured";
        }
        generated["records"].push_back(std::move(rec));
        conclusions.push_back(std::move(conclusion));
    }

    if (!saw_llm) {
        generated["state"] = kInapplicable;
        generated["reason"] = "no_llm_step_recorded";
        delivery["state"] = kInapplicable;
        delivery["reason"] = "no_llm_step_recorded";
        omission["state"] = kInapplicable;
        omission["reason"] = "no_llm_step_recorded";
    } else {
        generated["state"] = generated_complete ? kMeasured : kUnmeasured;
        if (!generated_complete) generated["reason"] = "llm_response_absent";
    }

    auto findConclusion = [&](const std::string& step_id,
                              std::size_t before) -> const GeneratedConclusion* {
        for (const auto& conclusion : conclusions) {
            if (conclusion.step_id == step_id && conclusion.index < before) {
                return &conclusion;
            }
        }
        return nullptr;
    };

    bool saw_consumer = false;
    bool delivery_complete = true;
    bool omission_complete = true;
    int observed_omitted = 0;
    if (saw_llm) {
        for (std::size_t i = 0; i < steps.size(); ++i) {
            if (!steps[i].is_object()) continue;
            const auto result = storedStepResult(steps[i]);
            const int type = stepType(steps[i]);
            if (type != static_cast<int>(StepType::LLM)
                && !result.contains("included_intermediate_conclusions")
                && !result.contains("intermediate_conclusions_delivery")) {
                continue;
            }
            bool has_prior = false;
            for (const auto& conclusion : conclusions) {
                if (conclusion.index < i) has_prior = true;
            }
            nlohmann::json consumer = nlohmann::json::object();
            consumer["step_id"] = stringField(steps[i], "step_id");
            consumer["authoritative_delivery"] = false;
            const std::string recorded_overall =
                stringField(result, "intermediate_conclusions_delivery");
            if (!recorded_overall.empty()) {
                consumer["recorded_delivery"] = recorded_overall;
            }
            if (result.contains("intermediate_conclusions_truncated")
                && result["intermediate_conclusions_truncated"].is_boolean()) {
                consumer["recorded_truncated"] =
                    result["intermediate_conclusions_truncated"];
            }
            if (!result.contains("included_intermediate_conclusions")) {
                consumer["state"] = kUnmeasured;
                consumer["reason"] = "intermediate_conclusion_delivery_absent";
                consumer["included_intermediate_conclusions"] = observation(kUnmeasured);
                consumer["included_intermediate_conclusions"]["reason"] =
                    "intermediate_conclusion_delivery_absent";
                delivery["records"].push_back(std::move(consumer));
                delivery_complete = false;
                omission_complete = false;
                saw_consumer = true;
                continue;
            }
            if (!result["included_intermediate_conclusions"].is_array()) {
                consumer["state"] = kUnmeasured;
                consumer["reason"] = "intermediate_conclusion_delivery_malformed";
                delivery["records"].push_back(std::move(consumer));
                delivery_complete = false;
                omission_complete = false;
                saw_consumer = true;
                continue;
            }
            saw_consumer = true;
            nlohmann::json refs = nlohmann::json::array();
            bool consumer_ok = true;
            bool any_full = false;
            bool any_partial = false;
            bool any_omitted = false;
            int omitted_here = 0;
            for (const auto& ref : result["included_intermediate_conclusions"]) {
                nlohmann::json row = nlohmann::json::object();
                row["authoritative_delivery"] = false;
                if (!ref.is_object()) {
                    row["state"] = kUnmeasured;
                    row["reason"] = "malformed_delivery_reference";
                    refs.push_back(std::move(row));
                    consumer_ok = false;
                    continue;
                }
                const std::string source_id = stringField(ref, "step_id");
                const std::string hash = stringField(ref, "content_sha256");
                const std::string recorded_delivery = stringField(ref, "delivery");
                row["step_id"] = source_id;
                row["content_sha256"] = hash;
                if (!recorded_delivery.empty()) row["recorded_delivery"] = recorded_delivery;
                int source_chars = 0;
                int delivered_chars = 0;
                const bool has_source_chars = jsonInt(ref, "source_chars", source_chars);
                const bool has_delivered_chars = jsonInt(ref, "delivered_chars", delivered_chars);
                if (has_source_chars) row["source_chars"] = source_chars;
                if (has_delivered_chars) row["delivered_chars"] = delivered_chars;
                if (ref.contains("type")) row["type"] = ref["type"];

                const GeneratedConclusion* source = findConclusion(source_id, i);
                bool conflict = false;
                std::string reason;
                if (source_id.empty() || hash.empty() || recorded_delivery.empty()) {
                    conflict = true;
                    reason = "malformed_delivery_reference";
                } else if (!source) {
                    conflict = true;
                    reason = "unresolved_source_identity";
                } else if (!source->response_recorded) {
                    conflict = true;
                    reason = "source_response_absent";
                } else if (hash != source->hash) {
                    conflict = true;
                    reason = "source_hash_mismatch";
                } else if (!has_source_chars || !has_delivered_chars) {
                    conflict = true;
                    reason = "character_counts_absent";
                } else if (source_chars != source->source_chars) {
                    conflict = true;
                    reason = "source_chars_mismatch";
                } else if (recorded_delivery == "full"
                           && (delivered_chars != source_chars || delivered_chars <= 0)) {
                    conflict = true;
                    reason = "delivery_character_count_conflict";
                } else if (recorded_delivery == "partial"
                           && !(delivered_chars > 0 && delivered_chars < source_chars)) {
                    conflict = true;
                    reason = "delivery_character_count_conflict";
                } else if (recorded_delivery == "omitted" && delivered_chars != 0) {
                    conflict = true;
                    reason = "delivery_character_count_conflict";
                } else if (recorded_delivery != "full" && recorded_delivery != "partial"
                           && recorded_delivery != "omitted") {
                    conflict = true;
                    reason = "delivery_classification_unrecognized";
                }
                if (conflict) {
                    row["state"] = kUnmeasured;
                    row["reason"] = reason;
                    row["conflict"] = true;
                    consumer_ok = false;
                    refs.push_back(std::move(row));
                    continue;
                }
                row["state"] = kMeasured;
                row["resolved"] = true;
                row["authoritative_delivery"] = true;
                if (recorded_delivery == "full") any_full = true;
                if (recorded_delivery == "partial") any_partial = true;
                if (recorded_delivery == "omitted") {
                    any_omitted = true;
                    ++omitted_here;
                }
                refs.push_back(std::move(row));
            }
            consumer["included_intermediate_conclusions"] = refs;
            std::string expected_overall = "none";
            if (!refs.empty()) {
                if (any_partial || (any_full && any_omitted)) expected_overall = "partial";
                else if (any_full && !any_omitted && !any_partial) expected_overall = "full";
                else if (any_omitted && !any_full && !any_partial) expected_overall = "omitted";
                else expected_overall = "partial";
            } else if (!has_prior) {
                expected_overall = "none";
            }
            bool overall_conflict = false;
            if (!recorded_overall.empty() && consumer_ok
                && recorded_overall != expected_overall) {
                overall_conflict = true;
            }
            if (result.contains("intermediate_conclusions_truncated")
                && result["intermediate_conclusions_truncated"].is_boolean() && consumer_ok
                && result["intermediate_conclusions_truncated"].get<bool>() != any_partial) {
                overall_conflict = true;
            }
            if (!consumer_ok || overall_conflict) {
                consumer["state"] = kUnmeasured;
                consumer["reason"] = overall_conflict
                    ? "delivery_classification_conflict"
                    : "delivery_incomplete";
                consumer["conflict"] = true;
                consumer["authoritative_delivery"] = false;
                delivery_complete = false;
                omission_complete = false;
            } else {
                consumer["state"] = kMeasured;
                consumer["authoritative_delivery"] = true;
                observed_omitted += omitted_here;
            }
            delivery["records"].push_back(consumer);
            nlohmann::json omitted_step = {
                {"step_id", consumer["step_id"]},
                {"observed_omitted_count", omitted_here},
                {"complete_total", consumer.value("authoritative_delivery", false)},
            };
            if (!consumer.value("authoritative_delivery", false)) {
                omitted_step["state"] = kUnmeasured;
                omitted_step["reason"] = consumer.value("reason", "delivery_incomplete");
            } else {
                omitted_step["state"] = kMeasured;
            }
            omission["records"].push_back(std::move(omitted_step));
        }
        if (!saw_consumer) {
            delivery["state"] = kInapplicable;
            delivery["reason"] = "no_llm_step_recorded";
            omission["state"] = kInapplicable;
            omission["reason"] = "no_llm_step_recorded";
        } else {
            delivery["state"] = delivery_complete ? kMeasured : kUnmeasured;
            if (!delivery_complete) {
                delivery["reason"] = "delivery_incomplete";
                delivery["authoritative_delivery"] = false;
            } else {
                delivery["authoritative_delivery"] = true;
            }
            if (omission_complete && delivery_complete) {
                omission["state"] = kMeasured;
                omission["complete_total"] = true;
                omission["omitted_count"] = measuredInt(observed_omitted);
            } else {
                omission["state"] = kUnmeasured;
                omission["complete_total"] = false;
                omission["reason"] = "omission_total_incomplete";
                omission["observed_omitted_count"] = observedPartialCount(true, observed_omitted);
            }
        }
    }

    const nlohmann::json* envelope =
        capture ? objectField(*capture, "mid_episode_assessment") : nullptr;
    nlohmann::json latest_generation = observation(kUnmeasured);
    const nlohmann::json* latest_call = nullptr;
    for (const auto& call : attempt.generation_calls) {
        if (stringField(call, "call_type") == "mid_episode_assess") latest_call = &call;
    }
    if (latest_call) latest_generation = projectGenerationCallOutcome(*latest_call);
    checkpoint["latest_generation"] = latest_generation;
    checkpoint["durable_acceptance"] = observation(kUnmeasured);

    bool later_llm_after_checkpoint = false;
    if (!envelope) {
        checkpoint["reason"] = "mid_episode_assessment_absent";
        progress["reason"] = "mid_episode_assessment_absent";
    } else if (!envelope->contains("records") || !(*envelope)["records"].is_array()) {
        checkpoint["state"] = kUnmeasured;
        checkpoint["reason"] = "mid_episode_assessment_malformed";
        progress["reason"] = "mid_episode_assessment_malformed";
    } else {
        if (envelope->contains("attempts") && (*envelope)["attempts"].is_number_integer()) {
            checkpoint["attempts"] = (*envelope)["attempts"];
        }
        int accepted = 0;
        nlohmann::json assessed = nlohmann::json::array();
        for (const auto& rec : (*envelope)["records"]) {
            if (!rec.is_object()) continue;
            nlohmann::json row = {
                {"status", stringField(rec, "status")},
                {"after_step_id", stringField(rec, "after_step_id")},
                {"evidence_key", stringField(rec, "evidence_key")},
                {"discovered", stringField(rec, "discovered")},
                {"goal_accomplished", stringField(rec, "goal_accomplished")},
                {"unresolved", stringField(rec, "unresolved")},
                {"next_if_any", stringField(rec, "next_if_any")},
                {"next_capability", stringField(rec, "next_capability")},
                {"next_tool", stringField(rec, "next_tool")},
            };
            if (rec.contains("brief_text") && rec["brief_text"].is_string()) {
                row["brief_present"] = true;
                row["brief_chars"] = static_cast<int>(rec["brief_text"].get<std::string>().size());
            }
            checkpoint["records"].push_back(row);
            if (stringField(rec, "status") == "accepted") {
                ++accepted;
                assessed.push_back(row);
                const std::string after = stringField(rec, "after_step_id");
                bool seen_after = after.empty();
                for (const auto& step : steps) {
                    if (!step.is_object()) continue;
                    if (!seen_after) {
                        if (stringField(step, "step_id") == after) seen_after = true;
                        continue;
                    }
                    const auto later = storedStepResult(step);
                    if (stepType(step) == static_cast<int>(StepType::LLM)
                        || later.contains("included_evidence")
                        || later.contains("conclusion_kind")) {
                        later_llm_after_checkpoint = true;
                    }
                }
            }
        }
        checkpoint["state"] = kMeasured;
        checkpoint["accepted_count"] = accepted;
        const int retained = static_cast<int>((*envelope)["records"].size());
        checkpoint["retained_record_count"] = retained;
        if (envelope->contains("attempts") && (*envelope)["attempts"].is_number_integer()
            && (*envelope)["attempts"].get<int>() > retained) {
            checkpoint["complete_history"] = false;
            checkpoint["history_reason"] = "retained_records_may_be_truncated";
        } else {
            checkpoint["complete_history"] = true;
        }
        if (accepted > 0) {
            checkpoint["durable_acceptance"] = measuredBool(true);
            progress = observation(kMeasured);
            progress["scope"] = "in_episode_reasoning_checkpoint_only";
            progress["records"] = assessed;
            progress["stage2_satisfaction"] = false;
        } else {
            checkpoint["durable_acceptance"] = measuredBool(false);
            progress["reason"] = "accepted_checkpoint_absent";
        }
        if (latest_call && accepted == 0) {
            checkpoint["durable_acceptance"]["reason"] = "generation_is_not_durable_acceptance";
        }
    }

    if (later_llm_after_checkpoint) {
        checkpoint_delivery = observation(kUnmeasured);
        checkpoint_delivery["reason"] = "checkpoint_delivery_not_recorded";
    } else if (checkpoint.value("state", "") == kMeasured
               && checkpoint.value("accepted_count", 0) > 0) {
        checkpoint_delivery = observation(kInapplicable);
        checkpoint_delivery["reason"] = "no_later_llm_step_recorded";
    } else if (!saw_llm) {
        checkpoint_delivery = observation(kInapplicable);
        checkpoint_delivery["reason"] = "no_llm_step_recorded";
    } else {
        checkpoint_delivery = observation(kUnmeasured);
        checkpoint_delivery["reason"] = "checkpoint_delivery_not_recorded";
        if (!envelope) {
            checkpoint_delivery["reason"] = "mid_episode_assessment_absent";
        }
    }

    out["generated_reasoning"] = generated;
    out["intermediate_conclusion_delivery"] = delivery;
    out["intermediate_conclusion_omission"] = omission;
    out["checkpoint_assessment"] = checkpoint;
    out["checkpoint_delivery"] = checkpoint_delivery;
    out["model_assessed_progress"] = progress;
    return out;
}

nlohmann::json projectAttempt(const AttemptBuild& attempt) {
    nlohmann::json out = nlohmann::json::object();
    out["plan_id"] = attempt.plan_id;
    out["trajectory_id"] = attempt.trajectory_id.empty() ? trajectoryIdForPlan(attempt.plan_id)
                                                        : attempt.trajectory_id;
    out["unit"] = "plan_attempt";
    out["duplicate_trajectory"] = attempt.duplicate_trajectory;
    out["duplicate_metrics"] = attempt.duplicate_metrics;

    nlohmann::json joins = {
        {"trajectory", attempt.has_trajectory},
        {"cognitive_metrics", attempt.has_metrics},
        {"generation_calls", !attempt.generation_calls.empty()},
        {"retrieval_diagnostics", !attempt.retrieval_diagnostics.empty()},
        {"embedding_calls", !attempt.embedding_calls.empty()},
    };
    nlohmann::json missing = nlohmann::json::array();
    if (!attempt.has_trajectory) missing.push_back("trajectory");
    if (!attempt.has_metrics) missing.push_back("cognitive_metrics");
    if (attempt.generation_calls.empty()) missing.push_back("generation_calls");
    if (attempt.embedding_calls.empty()) missing.push_back("embedding_calls");
    joins["missing"] = missing;
    out["joins"] = joins;

    const nlohmann::json* capture = nullptr;
    if (attempt.has_trajectory) {
        capture = objectField(attempt.trajectory, "capture");
    }
    std::string predecessor_plan_id;
    std::string predecessor_trajectory_id;
    if (capture) {
        predecessor_plan_id = stringField(*capture, "predecessor_plan_id");
        predecessor_trajectory_id = stringField(*capture, "predecessor_trajectory_id");
    } else if (attempt.unrecorded_successor) {
        predecessor_plan_id = attempt.linked_predecessor_plan_id;
        predecessor_trajectory_id = attempt.linked_predecessor_trajectory_id;
    }
    // Conflicting links still show that this plan is a successor.
    const bool is_successor = !predecessor_plan_id.empty() || attempt.unrecorded_successor;
    out["predecessor_plan_id"] = predecessor_plan_id;
    out["predecessor_trajectory_id"] = predecessor_trajectory_id;
    out["revision_is_same_attempt"] = true;
    out["resume_is_same_attempt"] = true;

    nlohmann::json execution = observation(kUnmeasured);
    execution["kind"] = "execution_success";
    if (attempt.has_trajectory && attempt.trajectory.contains("final_status")
        && attempt.trajectory["final_status"].is_number_integer()) {
        const int status = attempt.trajectory["final_status"].get<int>();
        execution["final_status"] = planStatusName(status);
        if (status == static_cast<int>(PlanStatus::ACTIVE)) {
            execution["state"] = kUnmeasured;
            execution["record_complete"] = false;
        } else {
            execution["state"] = kMeasured;
            execution["value"] = (status == static_cast<int>(PlanStatus::COMPLETED));
            execution["record_complete"] = true;
        }
    } else if (attempt.has_metrics) {
        const std::string outcome = stringField(attempt.metrics, "outcome");
        execution["metrics_outcome"] = outcome;
        if (outcome == "completed" || outcome == "failed" || outcome == "aborted") {
            execution["state"] = kMeasured;
            execution["value"] = (outcome == "completed");
            execution["record_complete"] = true;
        }
    }
    if (attempt.has_trajectory && attempt.trajectory.contains("success_score")
        && attempt.trajectory["success_score"].is_number()) {
        execution["mechanical_success_score"] =
            measuredNumber(attempt.trajectory["success_score"].get<double>());
    } else if (attempt.has_metrics && attempt.metrics.contains("final_success_score")
               && attempt.metrics["final_success_score"].is_number()) {
        execution["mechanical_success_score"] =
            measuredNumber(attempt.metrics["final_success_score"].get<double>());
    } else {
        execution["mechanical_success_score"] = observation(kUnmeasured);
    }
    int error_steps = 0;
    int step_count = 0;
    if (attempt.has_trajectory && attempt.trajectory.contains("steps")
        && attempt.trajectory["steps"].is_array()) {
        for (const auto& step : attempt.trajectory["steps"]) {
            ++step_count;
            if (step.is_object() && !stringField(step, "error").empty()) {
                ++error_steps;
            }
        }
        execution["step_count"] = measuredInt(step_count);
        execution["steps_with_error"] = measuredInt(error_steps);
    } else {
        execution["step_count"] = observation(kUnmeasured);
        execution["steps_with_error"] = observation(kUnmeasured);
    }
    out["execution_success"] = execution;

    nlohmann::json delivery = nlohmann::json::object();
    bool saw_retrieval = false;
    int retrieved = 0;
    int counted_retrieval_steps = 0;
    int uncounted_retrieval_steps = 0;
    bool saw_llm = false;
    bool saw_included = false;
    int included = 0;
    bool truncated_known = false;
    bool truncated = false;
    if (attempt.has_trajectory && attempt.trajectory.contains("steps")
        && attempt.trajectory["steps"].is_array()) {
        for (const auto& step : attempt.trajectory["steps"]) {
            const auto result = stepResultObject(step);
            const int type = stepType(step);
            if (type == static_cast<int>(StepType::RETRIEVAL)
                || result.contains("retrieved_chunk_count")) {
                saw_retrieval = true;
                if (validChunkCount(result)) {
                    retrieved += result["retrieved_chunk_count"].get<int>();
                    ++counted_retrieval_steps;
                } else {
                    ++uncounted_retrieval_steps;
                }
            }
            if (type == static_cast<int>(StepType::LLM) || result.contains("included_evidence")
                || result.contains("synthesis_context_truncated")) {
                saw_llm = true;
            }
            if (result.contains("included_evidence") && result["included_evidence"].is_array()) {
                saw_included = true;
                included += static_cast<int>(result["included_evidence"].size());
            }
            if (result.contains("synthesis_context_truncated")
                && result["synthesis_context_truncated"].is_boolean()) {
                truncated_known = true;
                truncated = truncated || result["synthesis_context_truncated"].get<bool>();
            }
        }
    }
    // Retrieval diagnostics are joined only. chunks_retrieved counts candidates
    // before the top-k cut, so it never supplies a delivered count.
    const bool metrics_partial =
        attempt.has_metrics && boolField(attempt.metrics, "metrics_partial");
    const bool trajectory_steps_known =
        attempt.has_trajectory && attempt.trajectory.contains("steps")
        && attempt.trajectory["steps"].is_array();
    if (!saw_retrieval && attempt.has_metrics && !metrics_partial
        && attempt.metrics.contains("retrieved_chunk_count")
        && attempt.metrics["retrieved_chunk_count"].is_number_integer()
        && !is_successor) {
        // Metrics retrieved_chunk_count is attempt-local only when this plan has no predecessor.
        // Successor metrics may already include predecessor retrievals.
        // Partial metrics never become a complete computational count.
        delivery["retrieved_chunk_count"] =
            measuredInt(attempt.metrics["retrieved_chunk_count"].get<int>());
        delivery["retrieved_chunk_count_source"] = "cognitive_metrics";
    } else if (uncounted_retrieval_steps > 0) {
        // Cognitive metrics skip uncounted steps too, so they cannot fill this gap.
        delivery["retrieved_chunk_count"] = observation(kUnmeasured);
        delivery["retrieved_chunk_count"]["reason"] = kRetrievalCountMissing;
        delivery["observed_retrieved_chunk_count"] =
            observedPartialCount(counted_retrieval_steps > 0, retrieved);
        delivery["observed_retrieved_chunk_count"]["counted_steps"] = counted_retrieval_steps;
        delivery["observed_retrieved_chunk_count"]["uncounted_steps"] = uncounted_retrieval_steps;
    } else if (saw_retrieval) {
        delivery["retrieved_chunk_count"] = measuredInt(retrieved);
        delivery["retrieved_chunk_count_source"] = "plan_attempt_records";
    } else {
        delivery["retrieved_chunk_count"] = observation(kUnmeasured);
        if (metrics_partial) {
            delivery["retrieved_chunk_count"]["reason"] = "metrics_partial";
        }
    }
    if (!trajectory_steps_known) {
        delivery["included_evidence_count"] = observation(kUnmeasured);
        delivery["synthesis_context_truncated"] = observation(kUnmeasured);
        delivery["synthesis_output_incomplete"] = observation(kUnmeasured);
        delivery["synthesis_fields_reason"] = "trajectory_steps_absent";
    } else if (!saw_llm) {
        delivery["included_evidence_count"] = observation(kInapplicable);
        delivery["synthesis_context_truncated"] = observation(kInapplicable);
        delivery["synthesis_output_incomplete"] = observation(kInapplicable);
        delivery["synthesis_fields_reason"] = "no_llm_step_recorded";
    } else {
        delivery["included_evidence_count"] =
            saw_included ? measuredInt(included) : observation(kUnmeasured);
        delivery["synthesis_context_truncated"] =
            truncated_known ? measuredBool(truncated) : observation(kUnmeasured);
        if (attempt.has_metrics && !metrics_partial
            && attempt.metrics.contains("synthesis_output_incomplete")
            && attempt.metrics["synthesis_output_incomplete"].is_boolean()) {
            delivery["synthesis_output_incomplete"] =
                measuredBool(attempt.metrics["synthesis_output_incomplete"].get<bool>());
        } else {
            delivery["synthesis_output_incomplete"] = observation(kUnmeasured);
            if (metrics_partial) {
                delivery["synthesis_output_incomplete"]["reason"] = "metrics_partial";
            }
        }
    }
    out["retrieval_delivery"] = delivery;

    const nlohmann::json* evaluation = capture ? objectField(*capture, "evaluation") : nullptr;
    nlohmann::json stage2 = nlohmann::json::object();
    stage2["outcome_quality"] = projectAxis(evaluation, "outcome_quality");
    stage2["learning_value"] = projectAxis(evaluation, "learning_value");
    stage2["goal_satisfaction"] = projectAxis(evaluation, "goal_satisfaction");
    if (!attempt.has_trajectory || !capture) {
        stage2["infer"] = observation(kUnmeasured);
    } else if (!evaluation) {
        stage2["infer"] = observation(kUnmeasured);
    } else {
        const std::string traj_id = out["trajectory_id"].get<std::string>();
        const bool infer_ok = historyHasPrefix(*evaluation, "autonomous_infer:" + traj_id);
        const bool infer_failed =
            historyHasPrefix(*evaluation, "autonomous_infer_failed:" + traj_id);
        if (infer_ok) {
            stage2["infer"] = measuredBool(true);
            stage2["infer"]["outcome"] = "merged";
            stage2["durable_evaluation"] = measuredBool(true);
            stage2["durable_evaluation"]["outcome"] = "merged";
        } else if (infer_failed) {
            stage2["infer"] = observation(kUnknown);
            stage2["infer"]["outcome"] = "autonomous_infer_failed";
            stage2["durable_evaluation"] = observation(kUnknown);
            stage2["durable_evaluation"]["outcome"] = "autonomous_infer_failed";
        } else {
            stage2["infer"] = observation(kUnmeasured);
            stage2["infer"]["outcome"] = "unevaluated";
            stage2["durable_evaluation"] = observation(kUnmeasured);
            stage2["durable_evaluation"]["outcome"] = "unevaluated";
        }
    }
    if (!stage2.contains("durable_evaluation")) {
        stage2["durable_evaluation"] = observation(kUnmeasured);
    }

    const nlohmann::json* latest_stage2_call = nullptr;
    for (const auto& call : attempt.generation_calls) {
        if (stringField(call, "call_type") != "experience_eval") {
            continue;
        }
        if (stepIdsContainPrefix(call, "autonomous_infer:")) {
            latest_stage2_call = &call;
        }
    }
    if (latest_stage2_call) {
        stage2["latest_generation"] = projectGenerationCallOutcome(*latest_stage2_call);
        const bool merged_in_memory =
            latest_stage2_call->contains("validation_ok")
            && (*latest_stage2_call)["validation_ok"].is_boolean()
            && (*latest_stage2_call)["validation_ok"].get<bool>();
        stage2["latest_generation"]["in_memory_merge"] = merged_in_memory;
        const bool durable =
            stage2["durable_evaluation"].value("outcome", "") == "merged"
            || stage2["durable_evaluation"].value("outcome", "") == "autonomous_infer_failed";
        stage2["latest_generation"]["durable_evaluation"] = durable;
        if (merged_in_memory && !durable) {
            stage2["durable_evaluation"]["reason"] = "generation_merge_not_durable";
        }
    } else {
        stage2["latest_generation"] = observation(kUnmeasured);
    }
    out["objective_satisfaction"] = stage2["goal_satisfaction"];
    out["learning_value"] = stage2["learning_value"];
    out["stage2"] = stage2;
    out["verification_status"] = projectVerificationStatus(evaluation);
    out["verified_satisfaction"] = projectVerifiedSatisfaction(evaluation);
    out["goal_progress"] = projectGoalProgress(evaluation);
    out["information_requirements"] = projectInformationRequirements(capture);
    out["assessment_classification"] = projectAssessmentClassification(evaluation);
    const nlohmann::json f52 = projectF52(attempt.has_trajectory, attempt.trajectory);
    out["information_acquisition"] = f52["information_acquisition"];
    out["information_delivery"] = f52["information_delivery"];
    out["information_omission"] = f52["information_omission"];
    out["operation_records"] = f52["operation_records"];
    out["semantic_reliance"] = f52["semantic_reliance"];
    out["actual_contribution"] = f52["actual_contribution"];
    const nlohmann::json f53 = projectF53(attempt);
    out["correction_assessment"] = f53["correction_assessment"];
    out["correction_initiation"] = f53["correction_initiation"];
    out["correction_action_completion"] = f53["correction_action_completion"];
    out["substantive_change"] = f53["substantive_change"];
    out["verified_problem_resolution"] = f53["verified_problem_resolution"];
    out["outcome_changes"] = f53["outcome_changes"];
    out["subsequent_outcomes"] = f53["subsequent_outcomes"];
    out["correction_causality"] = f53["correction_causality"];
    out["correction_effectiveness"] = f53["correction_effectiveness"];
    out["revisions_array_usable"] = f53.value("revisions_array_usable", false);
    const nlohmann::json f54 = projectF54(attempt);
    out["generated_reasoning"] = f54["generated_reasoning"];
    out["intermediate_conclusion_delivery"] = f54["intermediate_conclusion_delivery"];
    out["intermediate_conclusion_omission"] = f54["intermediate_conclusion_omission"];
    out["checkpoint_assessment"] = f54["checkpoint_assessment"];
    out["checkpoint_delivery"] = f54["checkpoint_delivery"];
    out["model_assessed_progress"] = f54["model_assessed_progress"];
    out["verified_reasoning_correctness"] = f54["verified_reasoning_correctness"];
    out["extraction_status"] = f54["extraction_status"];

    nlohmann::json generation = nlohmann::json::object();
    if (attempt.generation_calls.empty()) {
        generation["call_count"] = observation(kUnmeasured);
        generation["tokens"] = observation(kUnmeasured);
        generation["experience_eval_calls"] = observation(kUnmeasured);
        generation["stage2_eval_calls"] = observation(kUnmeasured);
        generation["learning_reeval_calls"] = observation(kUnmeasured);
        generation["latest_stage2_call"] = observation(kUnmeasured);
    } else {
        std::unordered_set<std::string> seen;
        int unique_calls = 0;
        int eval_calls = 0;
        int stage2_calls = 0;
        int reeval_calls = 0;
        int revision_calls = 0;
        int reported = 0;
        int unavailable = 0;
        std::int64_t tokens = 0;
        bool tokens_complete = true;
        const nlohmann::json* latest_stage2 = nullptr;
        for (const auto& call : attempt.generation_calls) {
            std::string id = stringField(call, "generation_id");
            if (id.empty()) {
                id = call.dump();
            }
            if (!seen.insert(id).second) {
                continue;
            }
            ++unique_calls;
            const std::string type = stringField(call, "call_type");
            if (type == "experience_eval") {
                ++eval_calls;
                if (stepIdsContainPrefix(call, "autonomous_infer:")) {
                    ++stage2_calls;
                    latest_stage2 = &call;
                } else if (stepIdsContainPrefix(call, "feedback:")
                           || stepIdsContainPrefix(call, "label:")) {
                    ++reeval_calls;
                }
            }
            if (type == "revision" || type == "revision_retry") ++revision_calls;
            const std::string usage = stringField(call, "provider_usage");
            if (usage == "reported") {
                ++reported;
                if (call.contains("total_tokens") && call["total_tokens"].is_number_integer()) {
                    tokens += call["total_tokens"].get<std::int64_t>();
                } else if (call.contains("prompt_tokens") && call.contains("completion_tokens")
                           && call["prompt_tokens"].is_number_integer()
                           && call["completion_tokens"].is_number_integer()) {
                    tokens += call["prompt_tokens"].get<std::int64_t>()
                              + call["completion_tokens"].get<std::int64_t>();
                } else {
                    tokens_complete = false;
                }
            } else {
                ++unavailable;
                tokens_complete = false;
            }
        }
        generation["call_count"] = measuredInt(unique_calls);
        generation["revision_call_count"] = measuredInt(revision_calls);
        generation["provider_usage_reported"] = measuredInt(reported);
        generation["provider_usage_unavailable"] = measuredInt(unavailable);
        generation["tokens"] = tokens_complete ? measuredNumber(static_cast<double>(tokens))
                                               : observation(kUnmeasured);
        generation["experience_eval_calls"] =
            eval_calls > 0 ? measuredInt(eval_calls) : observation(kUnmeasured);
        generation["stage2_eval_calls"] =
            stage2_calls > 0 ? measuredInt(stage2_calls) : observation(kUnmeasured);
        generation["learning_reeval_calls"] =
            reeval_calls > 0 ? measuredInt(reeval_calls) : observation(kUnmeasured);
        generation["latest_stage2_call"] = latest_stage2
            ? projectGenerationCallOutcome(*latest_stage2)
            : observation(kUnmeasured);
    }
    out["generation"] = generation;

    nlohmann::json embedding = nlohmann::json::object();
    embedding["complete_request_count"] = observation(kUnmeasured);
    embedding["complete_request_count"]["reason"] = attempt.embedding_calls.empty()
        ? "missing_embedding_telemetry"
        : "completeness_not_established";
    embedding["wall_clock_ms"] = observation(kUnmeasured);
    embedding["wall_clock_ms"]["reason"] = "summed_request_duration_is_not_wall_clock";
    if (attempt.embedding_calls.empty()) {
        embedding["observed_request_count"] = observation(kUnmeasured);
        embedding["observed_usable_output_count"] = observation(kUnmeasured);
        embedding["observed_provider_failure_count"] = observation(kUnmeasured);
        embedding["observed_unusable_output_count"] = observation(kUnmeasured);
        embedding["observed_fallback_count"] = observation(kUnmeasured);
        embedding["observed_sum_elapsed_ms"] = observation(kUnmeasured);
        embedding["observed_input_count"] = observation(kUnmeasured);
    } else {
        std::unordered_set<std::string> seen;
        int unique_requests = 0;
        int usable = 0;
        int provider_failures = 0;
        int unusable = 0;
        int fallbacks = 0;
        int inputs = 0;
        std::int64_t elapsed = 0;
        bool elapsed_complete = true;
        for (const auto& call : attempt.embedding_calls) {
            std::string id = stringField(call, "request_id");
            if (id.empty()) {
                id = call.dump();
            }
            if (!seen.insert(id).second) {
                continue;
            }
            ++unique_requests;
            if (call.contains("input_count") && call["input_count"].is_number_integer()) {
                inputs += call["input_count"].get<int>();
            }
            if (call.contains("provider_ok") && call["provider_ok"].is_boolean()
                && !call["provider_ok"].get<bool>()) {
                ++provider_failures;
            }
            if (call.contains("output_usable") && call["output_usable"].is_boolean()) {
                if (call["output_usable"].get<bool>()) {
                    ++usable;
                } else {
                    ++unusable;
                }
            }
            if (call.contains("fallback_used") && call["fallback_used"].is_boolean()
                && call["fallback_used"].get<bool>()) {
                ++fallbacks;
            }
            if (call.contains("elapsed_ms") && call["elapsed_ms"].is_number_integer()) {
                elapsed += call["elapsed_ms"].get<std::int64_t>();
            } else {
                elapsed_complete = false;
            }
        }
        embedding["observed_request_count"] = measuredInt(unique_requests);
        embedding["observed_usable_output_count"] = measuredInt(usable);
        embedding["observed_provider_failure_count"] = measuredInt(provider_failures);
        embedding["observed_unusable_output_count"] = measuredInt(unusable);
        embedding["observed_fallback_count"] = measuredInt(fallbacks);
        embedding["observed_input_count"] = measuredInt(inputs);
        embedding["observed_sum_elapsed_ms"] =
            elapsed_complete ? measuredNumber(static_cast<double>(elapsed))
                             : observation(kUnmeasured);
        embedding["observed_counts_are_complete_totals"] = false;
    }
    out["embedding"] = embedding;

    nlohmann::json cost = observation(kUnmeasured);
    if (attempt.has_metrics) {
        const bool partial = boolField(attempt.metrics, "metrics_partial");
        cost["metrics_partial"] = partial;
        if (partial) {
            cost["state"] = kUnmeasured;
            cost["reason"] = stringField(attempt.metrics, "metrics_partial_reason");
            if (cost["reason"].get<std::string>().empty()) {
                cost["reason"] = "metrics_partial";
            }
        } else if (attempt.metrics.contains("total_tokens")
                   && attempt.metrics["total_tokens"].is_number()
                   && attempt.metrics["total_tokens"].get<double>() > 0) {
            cost = measuredNumber(attempt.metrics["total_tokens"].get<double>());
            cost["source"] = "cognitive_metrics";
            cost["metrics_partial"] = false;
        } else {
            cost["reason"] = "token_total_absent_or_zero";
        }
        if (is_successor) {
            cost["counters_may_span_predecessors"] = true;
        }
    }
    out["metrics_tokens"] = cost;

    out["skeleton_extraction"] =
        projectExtraction(capture, attempt.has_trajectory, "skeleton", "reasoning_skeletons");
    out["methodology_extraction"] =
        projectExtraction(capture, attempt.has_trajectory, "methodology", "methodologies");

    return out;
}

} // namespace

std::string trajectoryIdForPlan(const std::string& plan_id) {
    if (plan_id.empty()) return {};
    if (plan_id.rfind("traj-", 0) == 0) return plan_id;
    return "traj-" + plan_id;
}

std::string planIdFromTrajectory(const nlohmann::json& trajectory) {
    if (!trajectory.is_object()) return {};
    if (const auto* plan = objectField(trajectory, "plan_initial")) {
        const std::string id = stringField(*plan, "plan_id");
        if (!id.empty()) return id;
    }
    return stripTrajPrefix(stringField(trajectory, "trajectory_id"));
}

std::vector<nlohmann::json> loadJsonlReadOnly(const std::string& path, int* skipped_malformed) {
    std::vector<nlohmann::json> rows;
    if (skipped_malformed) *skipped_malformed = 0;
    if (path.empty()) return rows;
    std::ifstream in(path);
    if (!in) return rows;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        try {
            auto parsed = nlohmann::json::parse(line);
            if (parsed.is_object()) {
                rows.push_back(std::move(parsed));
            } else if (skipped_malformed) {
                ++(*skipped_malformed);
            }
        } catch (...) {
            if (skipped_malformed) ++(*skipped_malformed);
        }
    }
    return rows;
}

static JsonlSourceLoad loadJsonlSource(const std::string& path, std::vector<nlohmann::json>& rows) {
    JsonlSourceLoad load;
    load.path = path;
    if (path.empty()) {
        return load;
    }
    load.path_provided = true;
    std::ifstream in(path);
    if (!in) {
        return load;
    }
    load.file_available = true;
    int skipped = 0;
    rows = loadJsonlReadOnly(path, &skipped);
    load.skipped_malformed = skipped;
    load.loaded_object_rows = static_cast<int>(rows.size());
    return load;
}

Sources loadSourcesReadOnly(const std::string& metrics_jsonl,
                            const std::string& generation_calls_jsonl,
                            const std::string& retrieval_diagnostics_jsonl,
                            const std::vector<nlohmann::json>& trajectories,
                            const std::string& embedding_calls_jsonl) {
    Sources sources;
    sources.trajectories = trajectories;
    sources.trajectories_supplied = true;
    sources.loads_recorded = true;
    sources.cognitive_metrics_load = loadJsonlSource(metrics_jsonl, sources.cognitive_metrics);
    sources.generation_calls_load =
        loadJsonlSource(generation_calls_jsonl, sources.generation_calls);
    sources.retrieval_diagnostics_load =
        loadJsonlSource(retrieval_diagnostics_jsonl, sources.retrieval_diagnostics);
    sources.embedding_calls_load = loadJsonlSource(embedding_calls_jsonl, sources.embedding_calls);
    return sources;
}

nlohmann::json project(const Sources& sources) {
    const bool metrics_integrity_failed = sourceIntegrityFailed(sources.cognitive_metrics_load);
    const bool generation_integrity_failed = sourceIntegrityFailed(sources.generation_calls_load);
    const bool retrieval_integrity_failed = sourceIntegrityFailed(sources.retrieval_diagnostics_load);
    const bool embedding_integrity_failed = sourceIntegrityFailed(sources.embedding_calls_load);
    const char* metrics_integrity_reason = sourceIntegrityReason(sources.cognitive_metrics_load);
    const char* generation_integrity_reason = sourceIntegrityReason(sources.generation_calls_load);
    const char* embedding_integrity_reason = sourceIntegrityReason(sources.embedding_calls_load);

    std::unordered_map<std::string, AttemptBuild> attempts;

    auto ensure = [&](const std::string& plan_id) -> AttemptBuild& {
        auto& attempt = attempts[plan_id];
        if (attempt.plan_id.empty()) {
            attempt.plan_id = plan_id;
            attempt.trajectory_id = trajectoryIdForPlan(plan_id);
        }
        return attempt;
    };

    for (const auto& trajectory : sources.trajectories) {
        if (!trajectory.is_object()) continue;
        const std::string plan_id = planIdFromTrajectory(trajectory);
        if (plan_id.empty()) continue;
        auto& attempt = ensure(plan_id);
        if (attempt.has_trajectory) {
            attempt.duplicate_trajectory = true;
            const bool incoming_capture =
                trajectory.contains("capture") && trajectory["capture"].is_object();
            const bool existing_capture =
                attempt.trajectory.contains("capture") && attempt.trajectory["capture"].is_object();
            if (existing_capture && !incoming_capture) {
                continue;
            }
        }
        attempt.has_trajectory = true;
        attempt.trajectory = trajectory;
        const std::string traj_id = stringField(trajectory, "trajectory_id");
        if (!traj_id.empty()) attempt.trajectory_id = traj_id;
    }

    std::unordered_set<std::string> seen_metrics;
    for (const auto& metrics : sources.cognitive_metrics) {
        if (!metrics.is_object()) continue;
        const std::string plan_id = stringField(metrics, "plan_id");
        if (plan_id.empty()) continue;
        std::string metrics_id = stringField(metrics, "metrics_id");
        if (metrics_id.empty()) metrics_id = plan_id;
        auto& attempt = ensure(plan_id);
        if (!seen_metrics.insert(metrics_id).second) {
            attempt.duplicate_metrics = true;
            continue;
        }
        if (attempt.has_metrics) {
            attempt.duplicate_metrics = true;
            continue;
        }
        attempt.has_metrics = true;
        attempt.metrics = metrics;
    }

    std::unordered_set<std::string> seen_generation;
    std::vector<nlohmann::json> unowned_generation_calls;
    for (const auto& call : sources.generation_calls) {
        if (!call.is_object()) continue;
        const std::string event = stringField(call, "event");
        if (!event.empty() && event != "GENERATION_CALL") continue;
        std::string generation_id = stringField(call, "generation_id");
        if (generation_id.empty()) generation_id = call.dump();
        if (!seen_generation.insert(generation_id).second) continue;
        const std::string plan_id = stringField(call, "plan_id");
        if (plan_id.empty()) {
            unowned_generation_calls.push_back(call);
            continue;
        }
        ensure(plan_id).generation_calls.push_back(call);
    }

    std::unordered_set<std::string> seen_embedding;
    std::vector<nlohmann::json> unowned_embedding_calls;
    for (const auto& call : sources.embedding_calls) {
        if (!call.is_object()) continue;
        const std::string event = stringField(call, "event");
        if (!event.empty() && event != "EMBEDDING_REQUEST") continue;
        std::string request_id = stringField(call, "request_id");
        if (request_id.empty()) request_id = call.dump();
        if (!seen_embedding.insert(request_id).second) continue;
        const std::string plan_id = stringField(call, "plan_id");
        if (plan_id.empty()) {
            unowned_embedding_calls.push_back(call);
            continue;
        }
        ensure(plan_id).embedding_calls.push_back(call);
    }

    if (!retrieval_integrity_failed) {
        for (const auto& row : sources.retrieval_diagnostics) {
            if (!row.is_object()) continue;
            const nlohmann::json* diag = objectField(row, "diagnostics");
            const nlohmann::json& src = diag ? *diag : row;
            const std::string plan_id = stringField(src, "plan_id");
            if (plan_id.empty()) continue;
            ensure(plan_id).retrieval_diagnostics.push_back(row);
        }
    }

    const bool assembly = sources.assembly_fields || sources.trajectories_load.recorded
        || !sources.unrecorded_successors.empty();
    std::string trajectory_issue;
    if (sources.trajectories_load.recorded && !sources.trajectories_load.complete()) {
        trajectory_issue = sources.trajectories_load.available
            ? "trajectory_source_incomplete"
            : "trajectory_source_unavailable";
    }

    std::map<std::string, std::vector<PredecessorLink>> links_by_successor;
    for (const auto& successor : sources.unrecorded_successors) {
        if (successor.plan_id.empty()) continue;
        const auto existing = attempts.find(successor.plan_id);
        if (existing != attempts.end() && existing->second.has_trajectory) continue;
        for (auto link : successor.links) {
            if (link.predecessor_plan_id.empty()) {
                link.predecessor_plan_id = stripTrajPrefix(link.predecessor_trajectory_id);
            }
            if (link.predecessor_plan_id.empty()) continue;
            links_by_successor[successor.plan_id].push_back(link);
        }
    }
    for (auto& [plan_id, links] : links_by_successor) {
        std::sort(links.begin(), links.end(), [](const auto& a, const auto& b) {
            if (a.source != b.source) return a.source < b.source;
            if (a.predecessor_plan_id != b.predecessor_plan_id) {
                return a.predecessor_plan_id < b.predecessor_plan_id;
            }
            return a.predecessor_trajectory_id < b.predecessor_trajectory_id;
        });
        std::set<std::string> plan_ids;
        std::set<std::string> trajectory_ids;
        for (const auto& link : links) {
            plan_ids.insert(link.predecessor_plan_id);
            if (!link.predecessor_trajectory_id.empty()) {
                trajectory_ids.insert(link.predecessor_trajectory_id);
            }
        }
        auto& attempt = ensure(plan_id);
        attempt.unrecorded_successor = true;
        attempt.links = links;
        if (plan_ids.size() > 1 || trajectory_ids.size() > 1) {
            // Attach to no candidate. Every candidate lifecycle is marked incomplete.
            attempt.conflicting_predecessors.assign(plan_ids.begin(), plan_ids.end());
        } else {
            attempt.linked_predecessor_plan_id = *plan_ids.begin();
            if (!trajectory_ids.empty()) {
                attempt.linked_predecessor_trajectory_id = *trajectory_ids.begin();
            }
        }
    }

    // Snapshots join existing attempts only. An unlinked plan or checkpoint is not an attempt.
    for (const auto& snapshot : sources.plan_snapshots) {
        if (!snapshot.is_object()) continue;
        const std::string plan_id = stringField(snapshot, "plan_id");
        if (plan_id.empty() || !attempts.count(plan_id)) continue;
        auto& attempt = attempts[plan_id];
        if (attempt.has_plan_snapshot) continue;
        attempt.has_plan_snapshot = true;
        attempt.plan_snapshot = snapshot;
    }
    for (const auto& snapshot : sources.checkpoint_snapshots) {
        if (!snapshot.is_object()) continue;
        const std::string plan_id = stringField(snapshot, "plan_id");
        if (plan_id.empty() || !attempts.count(plan_id)) continue;
        auto& attempt = attempts[plan_id];
        if (attempt.has_checkpoint_snapshot) continue;
        attempt.has_checkpoint_snapshot = true;
        attempt.checkpoint_snapshot = snapshot;
    }

    nlohmann::json attempt_json = nlohmann::json::array();
    std::unordered_map<std::string, nlohmann::json> projected;
    std::unordered_map<std::string, std::string> predecessor_of;
    std::unordered_map<std::string, std::vector<std::string>> children_of;
    for (auto& entry : attempts) {
        nlohmann::json item = projectAttempt(entry.second);
        if (assembly) {
            const AttemptBuild& build = entry.second;
            item["record_origin"] = build.has_trajectory ? "trajectory"
                : build.unrecorded_successor ? "unrecorded_successor" : "log_only";
            if (build.unrecorded_successor) {
                nlohmann::json links = nlohmann::json::array();
                for (const auto& link : build.links) {
                    links.push_back({{"source", link.source},
                                     {"predecessor_plan_id", link.predecessor_plan_id},
                                     {"predecessor_trajectory_id",
                                      link.predecessor_trajectory_id}});
                }
                item["predecessor_links"] = links;
                item["predecessor_links_conflict"] = !build.conflicting_predecessors.empty();
            }
        }
        predecessor_of[entry.first] = item.value("predecessor_plan_id", "");
        projected[entry.first] = item;
    }
    for (const auto& entry : predecessor_of) {
        if (!entry.second.empty() && projected.count(entry.second)) {
            children_of[entry.second].push_back(entry.first);
        }
    }

    auto findRoot = [&](const std::string& start) {
        std::string current = start;
        std::unordered_set<std::string> seen;
        while (true) {
            if (!seen.insert(current).second) {
                if (assembly) {
                    // Every start node that reaches this cycle reports the same root.
                    std::string lowest = current;
                    for (std::string node = predecessor_of[current]; node != current;
                         node = predecessor_of[node]) {
                        lowest = std::min(lowest, node);
                    }
                    return std::pair<std::string, std::string>{lowest, "cycle"};
                }
                return std::pair<std::string, std::string>{current, "cycle"};
            }
            const std::string pred = predecessor_of[current];
            if (pred.empty()) {
                return std::pair<std::string, std::string>{current, "root"};
            }
            if (!projected.count(pred)) {
                return std::pair<std::string, std::string>{current, "missing_predecessor"};
            }
            current = pred;
        }
    };

    std::unordered_map<std::string, std::vector<std::string>> members_of_root;
    std::unordered_map<std::string, std::string> lineage_issue;
    for (const auto& entry : projected) {
        const auto root = findRoot(entry.first);
        members_of_root[root.first].push_back(entry.first);
        if (root.second != "root") {
            lineage_issue[root.first] = root.second;
        }
        if (children_of[entry.first].size() > 1) {
            lineage_issue[root.first] = "ambiguous_successors";
        }
    }

    std::unordered_map<std::string, std::set<std::string>> assembly_issues;
    std::unordered_map<std::string, std::set<std::string>> conflicts_of_root;
    if (assembly) {
        for (auto& [pred, kids] : children_of) std::sort(kids.begin(), kids.end());
        for (const auto& entry : links_by_successor) {
            const std::string& plan_id = entry.first;
            const std::string root = findRoot(plan_id).first;
            assembly_issues[root].insert("successor_trajectory_missing");
            const auto& candidates = attempts[plan_id].conflicting_predecessors;
            if (candidates.empty()) continue;
            assembly_issues[root].insert("conflicting_predecessor_links");
            conflicts_of_root[root].insert(plan_id);
            for (const auto& candidate : candidates) {
                if (!projected.count(candidate)) continue;
                const std::string candidate_root = findRoot(candidate).first;
                assembly_issues[candidate_root].insert("conflicting_predecessor_links");
                conflicts_of_root[candidate_root].insert(plan_id);
            }
        }
    }

    auto chainFromRoot = [&](const std::string& root) {
        std::vector<std::string> chain;
        std::string current = root;
        std::unordered_set<std::string> seen;
        while (!current.empty() && projected.count(current) && seen.insert(current).second) {
            chain.push_back(current);
            const auto& kids = children_of[current];
            if (kids.size() != 1) break;
            current = kids.front();
        }
        return chain;
    };

    nlohmann::json lifecycles = nlohmann::json::array();
    std::unordered_set<std::string> emitted_roots;
    for (const auto& entry : members_of_root) {
        const std::string& root = entry.first;
        if (!emitted_roots.insert(root).second) continue;
        const auto chain = chainFromRoot(root);
        nlohmann::json life = nlohmann::json::object();
        life["unit"] = "goal_lifecycle";
        life["root_plan_id"] = root;
        life["attempt_count"] = static_cast<int>(chain.size());
        nlohmann::json ids = nlohmann::json::array();
        for (const auto& id : chain) ids.push_back(id);
        life["plan_ids"] = ids;
        std::string issue = lineage_issue.count(root) ? lineage_issue[root] : "";
        std::vector<std::string> members;
        bool terminal_unknown = false;
        if (assembly) {
            std::vector<std::string> issues;
            if (!issue.empty()) issues.push_back(issue);
            const auto& extra = assembly_issues[root];
            for (const char* name : {"conflicting_predecessor_links",
                                     "successor_trajectory_missing"}) {
                if (extra.count(name)) {
                    issues.push_back(name);
                    terminal_unknown = true;
                }
            }
            if (!trajectory_issue.empty()) issues.push_back(trajectory_issue);
            if (!issues.empty()) issue = issues.front();
            life["lineage_issues"] = issues;

            // Depth-first from the root, children in sorted order.
            std::unordered_set<std::string> visited;
            std::vector<std::string> stack{root};
            while (!stack.empty()) {
                const std::string node = stack.back();
                stack.pop_back();
                if (!visited.insert(node).second) continue;
                members.push_back(node);
                const auto& kids = children_of[node];
                stack.insert(stack.end(), kids.rbegin(), kids.rend());
            }
            life["member_plan_ids"] = members;
            if (conflicts_of_root.count(root)) {
                nlohmann::json conflicts = nlohmann::json::array();
                for (const auto& plan_id : conflicts_of_root[root]) {
                    conflicts.push_back(
                        {{"successor_plan_id", plan_id},
                         {"predecessor_links", projected[plan_id]["predecessor_links"]}});
                }
                life["predecessor_link_conflicts"] = conflicts;
            }
        }
        life["lineage_complete"] = issue.empty();
        life["lineage_issue"] = issue;
        const std::string terminal = chain.empty() ? root : chain.back();
        life["terminal_plan_id"] = terminal;
        const auto& terminal_attempt = projected[terminal];
        life["execution_success"] = terminal_attempt["execution_success"];
        life["objective_satisfaction"] = terminal_attempt["objective_satisfaction"];
        life["learning_value"] = terminal_attempt["learning_value"];
        life["verification_status"] = terminal_attempt["verification_status"];
        life["verified_satisfaction"] = terminal_attempt["verified_satisfaction"];
        life["goal_progress"] = terminal_attempt["goal_progress"];
        life["information_requirements"] = terminal_attempt["information_requirements"];
        life["assessment_classification"] = terminal_attempt["assessment_classification"];
        life["information_acquisition"] = terminal_attempt["information_acquisition"];
        life["information_delivery"] = terminal_attempt["information_delivery"];
        life["information_omission"] = terminal_attempt["information_omission"];
        life["operation_records"] = terminal_attempt["operation_records"];
        life["semantic_reliance"] = terminal_attempt["semantic_reliance"];
        life["actual_contribution"] = terminal_attempt["actual_contribution"];
        nlohmann::json correction = nlohmann::json::object();
        correction["aggregate_correction_counts"] = false;
        correction["terminal_attempt_only"] = false;
        nlohmann::json member_observations = nlohmann::json::array();
        nlohmann::json pair_changes = nlohmann::json::array();
        nlohmann::json subsequent_across = nlohmann::json::array();
        const auto& correction_ids = assembly ? members : chain;
        for (const auto& id : correction_ids) {
            if (!projected.count(id)) continue;
            const auto& att = projected[id];
            member_observations.push_back({
                {"plan_id", id},
                {"correction_assessment", att["correction_assessment"]},
                {"correction_initiation", att["correction_initiation"]},
                {"correction_action_completion", att["correction_action_completion"]},
                {"substantive_change", att["substantive_change"]},
                {"verified_problem_resolution", att["verified_problem_resolution"]},
                {"subsequent_outcomes", att["subsequent_outcomes"]},
            });
            for (const auto& row : att["subsequent_outcomes"]["records"]) {
                nlohmann::json copy = row;
                copy["plan_id"] = id;
                subsequent_across.push_back(std::move(copy));
            }
        }
        std::unordered_set<std::string> correction_id_set(correction_ids.begin(),
                                                         correction_ids.end());
        for (const auto& pred_id : correction_ids) {
            if (!children_of.count(pred_id)) continue;
            for (const auto& succ_id : children_of[pred_id]) {
                if (!correction_id_set.count(succ_id) || !projected.count(pred_id)
                    || !projected.count(succ_id)) {
                    continue;
                }
                const auto& pred = projected[pred_id];
                const auto& succ = projected[succ_id];
                nlohmann::json rel = {
                    {"predecessor_plan_id", pred_id},
                    {"successor_plan_id", succ_id},
                };
                const auto& pred_exec = pred["execution_success"];
                const auto& succ_exec = succ["execution_success"];
                if (pred_exec.value("state", "") == kMeasured
                    && succ_exec.value("state", "") == kMeasured
                    && pred_exec.contains("value") && succ_exec.contains("value")) {
                    nlohmann::json change = {
                        {"axis", "execution_success"},
                        {"predecessor_plan_id", pred_id},
                        {"successor_plan_id", succ_id},
                        {"before", pred_exec["value"]},
                        {"after", succ_exec["value"]},
                        {"changed", pred_exec["value"] != succ_exec["value"]},
                    };
                    pair_changes.push_back(std::move(change));
                    rel["mechanical_comparable"] = true;
                } else {
                    rel["mechanical_comparable"] = false;
                    rel["mechanical_reason"] = "no_comparable_before_after";
                }
                const auto& pred_sat = pred["objective_satisfaction"];
                const auto& succ_sat = succ["objective_satisfaction"];
                if (pred_sat.value("state", "") == kMeasured
                    && succ_sat.value("state", "") == kMeasured
                    && pred_sat.contains("polarity") && succ_sat.contains("polarity")) {
                    nlohmann::json change = {
                        {"axis", "goal_satisfaction"},
                        {"predecessor_plan_id", pred_id},
                        {"successor_plan_id", succ_id},
                        {"before", pred_sat["polarity"]},
                        {"after", succ_sat["polarity"]},
                        {"changed", pred_sat["polarity"] != succ_sat["polarity"]},
                    };
                    pair_changes.push_back(std::move(change));
                    rel["satisfaction_comparable"] = true;
                } else {
                    rel["satisfaction_comparable"] = false;
                    rel["satisfaction_reason"] = "no_comparable_before_after";
                }
                correction["relationships"].push_back(std::move(rel));
            }
        }
        if (!correction.contains("relationships")) {
            correction["relationships"] = nlohmann::json::array();
        }
        correction["attempts"] = member_observations;
        correction["outcome_changes"] = pair_changes;
        correction["subsequent_outcomes"] = subsequent_across;
        correction["verified_problem_resolution"] =
            unmeasuredContribution("correction_does_not_establish_verified_resolution");
        correction["correction_causality"] = unmeasuredContribution("later_outcome_is_not_causal");
        correction["correction_effectiveness"] =
            unmeasuredContribution("mechanical_completion_is_not_effectiveness");
        if (issue.empty()) {
            correction["state"] = kMeasured;
        } else {
            correction["state"] = kUnmeasured;
            correction["reason"] = issue;
            correction["predecessor_observations_preserved"] = true;
        }
        life["correction_relationships"] = correction;
        nlohmann::json reasoning = nlohmann::json::object();
        reasoning["aggregate_counts"] = false;
        reasoning["terminal_attempt_only"] = false;
        nlohmann::json reasoning_attempts = nlohmann::json::array();
        for (const auto& id : correction_ids) {
            if (!projected.count(id)) continue;
            const auto& att = projected[id];
            reasoning_attempts.push_back({
                {"plan_id", id},
                {"generated_reasoning", att["generated_reasoning"]},
                {"intermediate_conclusion_delivery", att["intermediate_conclusion_delivery"]},
                {"intermediate_conclusion_omission", att["intermediate_conclusion_omission"]},
                {"checkpoint_assessment", att["checkpoint_assessment"]},
                {"checkpoint_delivery", att["checkpoint_delivery"]},
                {"model_assessed_progress", att["model_assessed_progress"]},
                {"verified_reasoning_correctness", att["verified_reasoning_correctness"]},
                {"extraction_status", att["extraction_status"]},
            });
        }
        reasoning["attempts"] = reasoning_attempts;
        reasoning["verified_reasoning_correctness"] =
            unmeasuredContribution("model_generated_or_provisional_is_not_verified");
        if (issue.empty()) {
            reasoning["state"] = kMeasured;
        } else {
            reasoning["state"] = kUnmeasured;
            reasoning["reason"] = issue;
            reasoning["predecessor_observations_preserved"] = true;
        }
        life["intermediate_reasoning_observations"] = reasoning;
        if (terminal_unknown) {
            const std::string reason = assembly_issues[root].count("conflicting_predecessor_links")
                ? "conflicting_predecessor_links" : "successor_trajectory_missing";
            life["execution_success"] = observation(kUnmeasured);
            life["execution_success"]["kind"] = "execution_success";
            life["execution_success"]["mechanical_success_score"] = observation(kUnmeasured);
            life["execution_success"]["reason"] = reason;
            for (const auto& [key, axis] :
                 {std::pair<const char*, const char*>{"objective_satisfaction", "goal_satisfaction"},
                  std::pair<const char*, const char*>{"learning_value", "learning_value"}}) {
                life[key] = projectAxis(nullptr, axis);
                life[key]["reason"] = reason;
            }
            for (const char* key : {"verification_status", "verified_satisfaction", "goal_progress",
                                    "information_requirements", "assessment_classification",
                                    "information_acquisition", "information_delivery",
                                    "information_omission", "operation_records",
                                    "semantic_reliance", "actual_contribution"}) {
                life[key] = withheldF51(terminal_attempt[key], reason);
            }
        }

        nlohmann::json retrieval = observation(kUnmeasured);
        const AttemptBuild& terminal_build = attempts[terminal];
        const bool terminal_metrics_partial =
            terminal_build.has_metrics && boolField(terminal_build.metrics, "metrics_partial");
        life["metrics_partial"] = terminal_metrics_partial;
        life["lineage_complete_implies_complete_computational_measurements"] = false;
        bool retrieval_gap = false;
        bool retrieval_observed = false;
        int observed_retrieved = 0;
        for (const auto& id : (assembly ? members : chain)) {
            const auto& del = projected[id]["retrieval_delivery"];
            const auto& total = del["retrieved_chunk_count"];
            if (del.contains("observed_retrieved_chunk_count")) {
                retrieval_gap = true;
                const auto& observed = del["observed_retrieved_chunk_count"];
                if (observed.value("state", "") == kMeasured) {
                    retrieval_observed = true;
                    observed_retrieved += observed.value("value", 0);
                }
            } else if (total.value("state", "") == kMeasured
                       && del.value("retrieved_chunk_count_source", "")
                              == "plan_attempt_records") {
                retrieval_observed = true;
                observed_retrieved += total.value("value", 0);
            }
        }
        if (retrieval_gap) {
            life["observed_retrieved_chunk_count"] =
                observedPartialCount(retrieval_observed, observed_retrieved);
        }
        if (terminal_metrics_partial) {
            retrieval["reason"] = "metrics_partial";
        } else if (retrieval_gap && issue.empty()) {
            retrieval["reason"] = kRetrievalCountMissing;
        } else if (!metrics_integrity_failed && issue.empty() && terminal_build.has_metrics
            && terminal_build.metrics.contains("retrieved_chunk_count")
            && terminal_build.metrics["retrieved_chunk_count"].is_number_integer()) {
            retrieval = measuredInt(terminal_build.metrics["retrieved_chunk_count"].get<int>());
            retrieval["source"] = "terminal_cognitive_metrics";
            retrieval["note"] = "successor metrics may already include predecessor retrievals";
        } else if (issue.empty()) {
            int sum = 0;
            bool any = false;
            bool complete = true;
            for (const auto& id : chain) {
                const auto& del = projected[id]["retrieval_delivery"]["retrieved_chunk_count"];
                const std::string source =
                    projected[id]["retrieval_delivery"].value("retrieved_chunk_count_source", "");
                const bool metrics_dependent = source == "cognitive_metrics";
                if (del.value("state", "") == kMeasured
                    && !(metrics_integrity_failed && metrics_dependent)) {
                    any = true;
                    sum += del.value("value", 0);
                } else {
                    complete = false;
                }
            }
            if (any && complete) {
                retrieval = measuredInt(sum);
                retrieval["source"] = "sum_plan_attempt_retrievals";
            } else if (metrics_integrity_failed) {
                retrieval["reason"] = metrics_integrity_reason;
            }
        } else {
            retrieval["reason"] = "lineage_incomplete_or_ambiguous";
        }
        life["retrieved_chunk_count"] = retrieval;

        int generation_calls = 0;
        bool generation_complete = true;
        bool any_generation = false;
        for (const auto& id : chain) {
            const auto& gen = projected[id]["generation"]["call_count"];
            if (gen.value("state", "") == kMeasured) {
                any_generation = true;
                generation_calls += gen.value("value", 0);
            } else {
                generation_complete = false;
            }
        }
        if (generation_integrity_failed) {
            life["generation_call_count"] = observation(kUnmeasured);
            life["generation_call_count"]["reason"] = generation_integrity_reason;
        } else if (any_generation && generation_complete && issue.empty()) {
            life["generation_call_count"] = measuredInt(generation_calls);
            life["generation_call_count"]["complete_total"] = false;
        } else {
            life["generation_call_count"] = observation(kUnmeasured);
        }

        int embedding_requests = 0;
        bool embedding_observed_complete = true;
        bool any_embedding = false;
        std::unordered_set<std::string> lifecycle_request_ids;
        for (const auto& id : chain) {
            const auto& observed = projected[id]["embedding"]["observed_request_count"];
            if (observed.value("state", "") == kMeasured) {
                any_embedding = true;
                for (const auto& call : attempts[id].embedding_calls) {
                    std::string request_id = stringField(call, "request_id");
                    if (request_id.empty()) request_id = call.dump();
                    if (lifecycle_request_ids.insert(request_id).second) {
                        ++embedding_requests;
                    }
                }
            } else {
                embedding_observed_complete = false;
            }
        }
        life["complete_embedding_request_count"] = observation(kUnmeasured);
        life["complete_embedding_request_count"]["reason"] = "completeness_not_established";
        life["embedding_wall_clock_ms"] = observation(kUnmeasured);
        life["embedding_wall_clock_ms"]["reason"] = "summed_request_duration_is_not_wall_clock";
        if (embedding_integrity_failed) {
            life["observed_embedding_request_count"] = observation(kUnmeasured);
            life["observed_embedding_request_count"]["reason"] = embedding_integrity_reason;
        } else if (any_embedding && embedding_observed_complete && issue.empty()) {
            life["observed_embedding_request_count"] = measuredInt(embedding_requests);
            life["observed_embedding_request_count"]["complete_total"] = false;
        } else {
            life["observed_embedding_request_count"] = observation(kUnmeasured);
        }

        nlohmann::json tokens = observation(kUnmeasured);
        nlohmann::json computational = observation(kUnmeasured);
        life["telemetry_completeness_established"] = false;
        if (metrics_integrity_failed) {
            tokens["reason"] = metrics_integrity_reason;
            computational["reason"] = metrics_integrity_reason;
        } else if (terminal_metrics_partial) {
            tokens["reason"] = "metrics_partial";
            computational["reason"] = "metrics_partial";
        } else if (issue.empty() && terminal_build.has_metrics) {
            tokens = terminal_attempt["metrics_tokens"];
            tokens["source"] = "terminal_cognitive_metrics";
            tokens["counted_once"] = true;
            if (tokens.value("state", "") == kMeasured
                && retrieval.value("state", "") == kMeasured) {
                computational = observation(kMeasured);
                computational["reason"] = "terminal_metrics_complete";
                computational["telemetry_completeness_established"] = false;
            } else {
                computational["reason"] = "computational_fields_incomplete";
            }
        } else if (!issue.empty()) {
            computational["reason"] = "lineage_incomplete_or_ambiguous";
        } else {
            computational["reason"] = "terminal_metrics_absent";
        }
        life["metrics_tokens"] = tokens;
        life["computational_measurements"] = computational;
        life["double_count_guard"] = {
            {"revisions_share_plan_id", true},
            {"resume_shares_plan_id", true},
            {"successor_is_new_plan_attempt", true},
            {"metrics_tokens_counted_once_from_terminal", true},
            {"do_not_sum_mechanical_scores", true},
        };
        lifecycles.push_back(std::move(life));
    }

    for (auto& entry : projected) {
        attempt_json.push_back(entry.second);
    }

    nlohmann::json unowned = nlohmann::json::object();
    if (unowned_embedding_calls.empty()) {
        unowned["observed_request_count"] = observation(kUnmeasured);
    } else {
        unowned["observed_request_count"] = measuredInt(static_cast<int>(unowned_embedding_calls.size()));
    }
    unowned["reason"] = "missing_plan_id";
    unowned["attached_to_active_plan"] = false;

    nlohmann::json unowned_generation = nlohmann::json::object();
    if (unowned_generation_calls.empty()) {
        unowned_generation["observed_call_count"] = observation(kUnmeasured);
    } else {
        unowned_generation["observed_call_count"] =
            measuredInt(static_cast<int>(unowned_generation_calls.size()));
    }
    unowned_generation["reason"] = "missing_plan_id";
    unowned_generation["attached_to_active_plan"] = false;

    nlohmann::json source_status = {
        {"loads_recorded", sources.loads_recorded},
        {"trajectories_supplied", sources.trajectories_supplied || !sources.loads_recorded},
        {"cognitive_metrics",
         sourceLoadJson(sources.cognitive_metrics_load, sources.loads_recorded)},
        {"generation_calls",
         sourceLoadJson(sources.generation_calls_load, sources.loads_recorded)},
        {"retrieval_diagnostics",
         sourceLoadJson(sources.retrieval_diagnostics_load, sources.loads_recorded)},
        {"embedding_calls",
         sourceLoadJson(sources.embedding_calls_load, sources.loads_recorded)},
        {"clean_source_establishes_telemetry_completeness", false},
    };

    if (sources.trajectories_load.recorded) {
        const auto& load = sources.trajectories_load;
        source_status["trajectories_supplied"] = load.available;
        source_status["trajectories"] = {
            {"path", load.path},
            {"availability", !load.available ? "unavailable"
                             : load.complete() ? "available" : "incomplete"},
            {"complete", load.complete()},
            {"expected_rows", load.available ? nlohmann::json(load.expected_rows)
                                             : nlohmann::json(nullptr)},
            {"loaded_rows", load.loaded_rows},
            {"skipped_malformed", load.skipped_malformed},
            {"skipped_missing_id", load.skipped_missing_id},
            {"error", load.error},
        };
    }

    return nlohmann::json{
        {"schema", "thoth.lifecycle_observation.f1"},
        {"runtime_cognition_depends_on_projection", false},
        {"sources", source_status},
        {"attempts", attempt_json},
        {"lifecycles", lifecycles},
        {"unowned_embedding_requests", unowned},
        {"unowned_generation_calls", unowned_generation},
        {"measurement_limitations",
         nlohmann::json::array({"pre_plan_goal_embedding_unowned",
                                "observed_embedding_counts_are_not_complete_totals",
                                "summed_embedding_request_duration_is_not_wall_clock",
                                "clean_jsonl_source_does_not_establish_telemetry_completeness",
                                "assessment_continuation_classification_is_diagnostic_only",
                                "unavailable_runtime_constraints_are_not_reconstructed",
                                "delivery_is_not_semantic_reliance_or_contribution",
                                "omission_totals_require_complete_acquisition_and_resolved_refs",
                                "accepted_revision_is_not_substantive_change",
                                "recovery_step_presence_is_not_retrieval_success",
                                "outcome_changes_require_comparable_before_and_after",
                                "correction_relationships_are_not_aggregate_counts",
                                "generated_reasoning_is_not_meaningful_or_correct_reasoning",
                                "incomplete_output_qualifications_are_preserved",
                                "conflicting_conclusion_delivery_is_not_authoritative",
                                "checkpoint_delivery_is_not_recorded_on_llm_results"})},
    };
}

} // namespace LifecycleObservation
} // namespace Thoth
