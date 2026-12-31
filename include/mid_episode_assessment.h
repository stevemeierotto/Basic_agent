/*
 * Copyright (c) 2026 Steve Meierotto
 *
 * Thoth — Trajectory-native mid-episode reasoning checkpoint (Option A)
 *
 * Provisional in-episode assessment stored on the active trajectory capture.
 * Observational context only: does not authorize continuation, revise plans,
 * write Stage 2 evaluation, or project information_requirements.
 *
 * Licensed under the MIT License (see LICENSE in the project root)
 */
#pragma once

#include "alp_sha256.h"
#include "experience_evaluation.h"
#include "json.hpp"
#include "utf8_text.h"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace Thoth {
namespace MidEpisodeAssessment {

inline constexpr const char* kScopeInEpisode = "in_episode_reasoning_checkpoint_only";
inline constexpr const char* kEnvelopeKey = "mid_episode_assessment";
inline constexpr const char* kProvenanceKind = "mid_episode_reasoning_checkpoint";
inline constexpr int kSchemaVersion = 1;
/** Soft cap on retained accepted records (tip always kept). */
inline constexpr std::size_t kMaxRetainedRecords = 8;
/** Truncation applies only to StepExecutionContext / synthesis delivery. */
inline constexpr std::size_t kDefaultDeliveryBriefChars = 768;
/** Compact traj body budget for the single assessor prompt. */
inline constexpr std::size_t kDefaultPromptBodyChars = 4096;

inline std::string trimCopy(std::string s) {
    while (!s.empty()
           && (s.back() == ' ' || s.back() == '\n' || s.back() == '\r' || s.back() == '\t')) {
        s.pop_back();
    }
    std::size_t i = 0;
    while (i < s.size()
           && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) {
        ++i;
    }
    return s.substr(i);
}

inline std::string toLowerCopy(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

inline void ensureEnvelope(nlohmann::json& capture) {
    if (!capture.is_object()) {
        capture = nlohmann::json::object();
    }
    if (!capture.contains(kEnvelopeKey) || !capture[kEnvelopeKey].is_object()) {
        capture[kEnvelopeKey] = {
            {"schema_version", kSchemaVersion},
            {"scope", kScopeInEpisode},
            {"note",
             "Provisional in-episode reasoning checkpoint only; not Stage 2; "
             "not continuation authority; not IRREC."},
            {"attempts", 0},
            {"records", nlohmann::json::array()},
        };
        return;
    }
    auto& env = capture[kEnvelopeKey];
    if (!env.contains("schema_version")) env["schema_version"] = kSchemaVersion;
    if (!env.contains("scope")) env["scope"] = kScopeInEpisode;
    if (!env.contains("note")) {
        env["note"] =
            "Provisional in-episode reasoning checkpoint only; not Stage 2; "
            "not continuation authority; not IRREC.";
    }
    if (!env.contains("attempts") || !env["attempts"].is_number_integer()) {
        env["attempts"] = 0;
    }
    if (!env.contains("records") || !env["records"].is_array()) {
        env["records"] = nlohmann::json::array();
    }
}

inline nlohmann::json& envelope(nlohmann::json& capture) {
    ensureEnvelope(capture);
    return capture[kEnvelopeKey];
}

inline const nlohmann::json* envelopeIfPresent(const nlohmann::json& capture) {
    if (!capture.is_object()) return nullptr;
    if (!capture.contains(kEnvelopeKey) || !capture[kEnvelopeKey].is_object()) return nullptr;
    return &capture[kEnvelopeKey];
}

inline int attemptCount(const nlohmann::json& capture) {
    const auto* env = envelopeIfPresent(capture);
    if (!env) return 0;
    return env->value("attempts", 0);
}

inline bool recordsContainEvidenceKey(const nlohmann::json& capture, const std::string& key) {
    if (key.empty()) return false;
    const auto* env = envelopeIfPresent(capture);
    if (!env || !env->contains("records") || !(*env)["records"].is_array()) return false;
    for (const auto& rec : (*env)["records"]) {
        if (rec.is_object() && rec.value("evidence_key", "") == key) return true;
    }
    return false;
}

inline bool hasAcceptedForStep(const nlohmann::json& capture, const std::string& after_step_id) {
    if (after_step_id.empty()) return false;
    const auto* env = envelopeIfPresent(capture);
    if (!env || !env->contains("records") || !(*env)["records"].is_array()) return false;
    for (const auto& rec : (*env)["records"]) {
        if (!rec.is_object()) continue;
        if (rec.value("status", "") != "accepted") continue;
        if (rec.value("after_step_id", "") == after_step_id) return true;
    }
    return false;
}

/** Last accepted record, or nullptr. */
inline const nlohmann::json* latestAccepted(const nlohmann::json& capture) {
    const auto* env = envelopeIfPresent(capture);
    if (!env || !env->contains("records") || !(*env)["records"].is_array()) return nullptr;
    const auto& records = (*env)["records"];
    for (auto it = records.rbegin(); it != records.rend(); ++it) {
        if (it->is_object() && it->value("status", "") == "accepted") {
            return &(*it);
        }
    }
    return nullptr;
}

inline std::string latestAcceptedBriefText(const nlohmann::json& capture) {
    const auto* rec = latestAccepted(capture);
    if (!rec) return {};
    return rec->value("brief_text", "");
}

inline std::string truncateForDelivery(const std::string& full_brief,
                                       std::size_t max_chars = kDefaultDeliveryBriefChars) {
    if (max_chars == 0 || full_brief.size() <= max_chars) return full_brief;
    if (max_chars <= 3) return full_brief.substr(0, max_chars);
    return full_brief.substr(0, max_chars - 3) + "...";
}

inline std::string makeEvidenceKey(const std::string& traj_id,
                                   const std::string& after_step_id,
                                   int attempt_index) {
    return "mid_episode_assess:" + traj_id + ":" + after_step_id + ":"
           + std::to_string(attempt_index);
}

/**
 * Reserve an attempt slot (counts failures and recoveries). Returns false when
 * the configured max attempts is exhausted. Increments envelope.attempts.
 */
inline bool beginAttempt(nlohmann::json& capture, int max_attempts, int* attempt_index_out) {
    if (max_attempts <= 0) return false;
    auto& env = envelope(capture);
    const int prior = env.value("attempts", 0);
    if (prior >= max_attempts) return false;
    const int next = prior + 1;
    env["attempts"] = next;
    if (attempt_index_out) *attempt_index_out = next;
    return true;
}

inline std::string normalizeGoalAccomplished(const std::string& raw) {
    const std::string v = toLowerCopy(trimCopy(raw));
    if (v == "yes" || v == "no" || v == "unclear") return v;
    return {};
}

struct ParsedCheckpoint {
    bool ok = false;
    std::string error;
    std::string discovered;
    std::string goal_accomplished;  // yes|no|unclear
    std::string unresolved;
    std::string next_if_any;
    std::string next_capability;  // closed set or empty
    std::string next_tool;
};

inline ParsedCheckpoint parseModelResponse(const std::string& raw_text) {
    ParsedCheckpoint out;
    std::string text = trimCopy(raw_text);
    if (text.empty()) {
        out.error = "empty_response";
        return out;
    }
    // Strip optional markdown fences without requiring them.
    if (text.size() >= 3 && text.substr(0, 3) == "```") {
        auto first_nl = text.find('\n');
        if (first_nl != std::string::npos) {
            text = text.substr(first_nl + 1);
        }
        auto fence = text.rfind("```");
        if (fence != std::string::npos) {
            text = text.substr(0, fence);
        }
        text = trimCopy(text);
    }
    nlohmann::json parsed;
    try {
        parsed = nlohmann::json::parse(text);
    } catch (...) {
        out.error = "json_parse_failed";
        return out;
    }
    if (!parsed.is_object()) {
        out.error = "not_object";
        return out;
    }
    auto requireString = [&](const char* key, std::string& dest, bool allow_empty) -> bool {
        if (!parsed.contains(key) || !parsed[key].is_string()) {
            out.error = std::string("missing_or_non_string:") + key;
            return false;
        }
        dest = parsed[key].get<std::string>();
        if (!allow_empty && trimCopy(dest).empty()) {
            out.error = std::string("empty:") + key;
            return false;
        }
        return true;
    };
    if (!requireString("discovered", out.discovered, true)) return out;
    if (!requireString("goal_accomplished", out.goal_accomplished, false)) return out;
    out.goal_accomplished = normalizeGoalAccomplished(out.goal_accomplished);
    if (out.goal_accomplished.empty()) {
        out.error = "invalid_goal_accomplished";
        return out;
    }
    if (!requireString("unresolved", out.unresolved, true)) return out;
    if (!requireString("next_if_any", out.next_if_any, true)) return out;
    if (parsed.contains("next_capability")) {
        if (!parsed["next_capability"].is_string()) {
            out.error = "next_capability_not_string";
            return out;
        }
        const std::string raw_cap = trimCopy(parsed["next_capability"].get<std::string>());
        if (!raw_cap.empty()) {
            std::string normalized;
            if (!ExperienceEvaluation::normalizeNextCapability(raw_cap, normalized)) {
                out.error = "invalid_next_capability";
                return out;
            }
            out.next_capability = normalized;
        }
    }
    if (parsed.contains("next_tool")) {
        if (!parsed["next_tool"].is_string()) {
            out.error = "next_tool_not_string";
            return out;
        }
        out.next_tool = trimCopy(parsed["next_tool"].get<std::string>());
    }
    if (out.next_capability != "tool") {
        out.next_tool.clear();
    }
    out.discovered = trimCopy(out.discovered);
    out.unresolved = trimCopy(out.unresolved);
    out.next_if_any = trimCopy(out.next_if_any);
    out.ok = true;
    return out;
}

/** Full brief retained on the trajectory (not delivery-truncated). */
inline std::string formatBriefText(const std::string& goal_from_state,
                                   const ParsedCheckpoint& parsed) {
    std::ostringstream oss;
    oss << "[In-episode reasoning checkpoint — provisional]\n";
    oss << "Goal: " << goal_from_state << "\n";
    oss << "Discovered: " << parsed.discovered << "\n";
    oss << "Goal accomplished: " << parsed.goal_accomplished << "\n";
    oss << "Unresolved: " << parsed.unresolved << "\n";
    oss << "Next: " << parsed.next_if_any << "\n";
    if (!parsed.next_capability.empty()) {
        oss << "Next capability: " << parsed.next_capability;
        if (!parsed.next_tool.empty()) {
            oss << " (" << parsed.next_tool << ")";
        }
        oss << "\n";
    }
    return oss.str();
}

inline nlohmann::json makeAcceptedRecord(const std::string& evidence_key,
                                         std::int64_t at_ms,
                                         const std::string& after_step_id,
                                         const std::string& plan_id,
                                         const std::string& trajectory_id,
                                         int tip_step_count,
                                         const std::string& goal_from_state,
                                         const ParsedCheckpoint& parsed) {
    return {
        {"status", "accepted"},
        {"evidence_key", evidence_key},
        {"at_ms", at_ms},
        {"after_step_id", after_step_id},
        {"plan_id", plan_id},
        {"trajectory_id", trajectory_id},
        {"tip_step_count", tip_step_count},
        {"goal", goal_from_state},
        {"discovered", parsed.discovered},
        {"goal_accomplished", parsed.goal_accomplished},
        {"unresolved", parsed.unresolved},
        {"next_if_any", parsed.next_if_any},
        {"next_capability", parsed.next_capability},
        {"next_tool", parsed.next_tool},
        {"brief_text", formatBriefText(goal_from_state, parsed)},
        {"provenance", {{"kind", kProvenanceKind}, {"refs", nlohmann::json::array()}}},
    };
}

inline void appendAcceptedRecord(nlohmann::json& capture, nlohmann::json record) {
    auto& env = envelope(capture);
    auto& records = env["records"];
    const std::string key = record.value("evidence_key", "");
    if (!key.empty()) {
        for (const auto& existing : records) {
            if (existing.is_object() && existing.value("evidence_key", "") == key) {
                return;
            }
        }
    }
    records.push_back(std::move(record));
    while (records.size() > kMaxRetainedRecords) {
        records.erase(records.begin());
    }
}

namespace packing_detail {

inline constexpr const char* kRetrievedHeader = "[Retrieved Context]\n";
inline constexpr const char* kDeliveredHeader = "[Delivered Evidence]\n";
inline constexpr const char* kConclusionHeader =
    "[Prior Intermediate Conclusions]\n"
    "The following are earlier model conclusions from this episode. "
    "They are provisional, model-generated information — not retrieved evidence.\n";
inline constexpr const char* kOtherHeader = "[Other Episode Steps]\n";

inline std::string fileBasename(const std::string& path) {
    const auto slash = path.find_last_of("/\\");
    if (slash == std::string::npos)
        return path;
    return path.substr(slash + 1);
}

inline std::string omittedMarker(const char* section) {
    return std::string("[omitted section=") + section + "]\n";
}

inline std::string truncatedMarker(const char* section, std::size_t omitted_chars) {
    return std::string("\n[truncated section=") + section +
           " omitted_chars=" + std::to_string(omitted_chars) + "]\n";
}

inline std::string overflowMarker(std::size_t budget_chars) {
    // Compact enough to fit the 24-character overflow regression budget in full.
    return std::string("[overflow budget=") + std::to_string(budget_chars) + "]\n";
}

inline const nlohmann::json* stepResultObject(const nlohmann::json& step) {
    if (!step.contains("result") || !step["result"].is_object())
        return nullptr;
    return &step["result"];
}

inline const nlohmann::json* retrievalChunks(const nlohmann::json& step) {
    const auto* result = stepResultObject(step);
    if (!result)
        return nullptr;
    if (result->contains("data") && (*result)["data"].is_object() &&
        (*result)["data"].contains("chunks") && (*result)["data"]["chunks"].is_array()) {
        return &(*result)["data"]["chunks"];
    }
    if (result->contains("chunks") && (*result)["chunks"].is_array()) {
        return &(*result)["chunks"];
    }
    return nullptr;
}

inline std::string llmResponseText(const nlohmann::json& step) {
    const auto* result = stepResultObject(step);
    if (!result)
        return {};
    if (result->contains("data") && (*result)["data"].is_object() &&
        (*result)["data"].contains("response") && (*result)["data"]["response"].is_string()) {
        return (*result)["data"]["response"].get<std::string>();
    }
    if (result->contains("response") && (*result)["response"].is_string()) {
        return result->at("response").get<std::string>();
    }
    return {};
}

inline const nlohmann::json* includedEvidenceArray(const nlohmann::json& step) {
    const auto* result = stepResultObject(step);
    if (!result)
        return nullptr;
    if (result->contains("included_evidence") && (*result)["included_evidence"].is_array()) {
        return &(*result)["included_evidence"];
    }
    return nullptr;
}

inline bool stepTypeIs(const nlohmann::json& step, int expected) {
    return step.contains("type") && step["type"].is_number_integer() &&
           step["type"].get<int>() == expected;
}

inline bool isRetrievalStep(const nlohmann::json& step) {
    if (stepTypeIs(step, 1))
        return true;
    return retrievalChunks(step) != nullptr;
}

inline bool isLlmStep(const nlohmann::json& step) {
    if (stepTypeIs(step, 2))
        return true;
    if (includedEvidenceArray(step) != nullptr)
        return true;
    return !llmResponseText(step).empty();
}

inline std::string fitSection(const std::string& full, std::size_t alloc, const char* section) {
    if (alloc == 0)
        return {};
    if (full.size() <= alloc)
        return full;
    const std::string omitted = omittedMarker(section);
    if (full.empty()) {
        return Utf8::truncatePrefix(omitted, alloc);
    }
    const std::string marker = truncatedMarker(section, full.size());
    if (alloc <= marker.size()) {
        return Utf8::truncatePrefix(omitted, alloc);
    }
    const std::size_t prefix_budget = alloc - marker.size();
    std::string prefix = Utf8::truncatePrefix(full, prefix_budget);
    const std::size_t omitted_chars = full.size() - prefix.size();
    std::string out = prefix + truncatedMarker(section, omitted_chars);
    if (out.size() > alloc) {
        out = Utf8::truncatePrefix(out, alloc);
    }
    return out;
}

inline std::vector<std::size_t> waterfillAllocations(const std::vector<std::size_t>& demand,
                                                     const std::vector<const char*>& names,
                                                     std::size_t budget) {
    const std::size_t n = demand.size();
    std::vector<std::size_t> alloc(n, 0);
    if (n == 0 || budget == 0)
        return alloc;

    std::vector<std::size_t> floor(n, 0);
    std::size_t floor_sum = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const std::string mark = omittedMarker(names[i]);
        floor[i] = std::min(demand[i], std::max<std::size_t>(mark.size(), 1));
        if (demand[i] == 0)
            floor[i] = 0;
        floor_sum += floor[i];
    }
    if (floor_sum > budget) {
        return alloc;
    }
    for (std::size_t i = 0; i < n; ++i) {
        alloc[i] = floor[i];
    }
    std::size_t remaining = budget - floor_sum;
    bool progressed = true;
    while (remaining > 0 && progressed) {
        progressed = false;
        std::size_t needy = 0;
        for (std::size_t i = 0; i < n; ++i) {
            if (alloc[i] < demand[i])
                ++needy;
        }
        if (needy == 0)
            break;
        const std::size_t share = std::max<std::size_t>(1, remaining / needy);
        for (std::size_t i = 0; i < n && remaining > 0; ++i) {
            if (alloc[i] >= demand[i])
                continue;
            const std::size_t need = demand[i] - alloc[i];
            const std::size_t give = std::min({need, share, remaining});
            if (give == 0)
                continue;
            alloc[i] += give;
            remaining -= give;
            progressed = true;
        }
    }
    return alloc;
}

inline std::string buildRetrievedSection(const nlohmann::json& trajectory_json) {
    std::ostringstream oss;
    oss << kRetrievedHeader;
    int chunk_count = 0;
    if (trajectory_json.contains("steps") && trajectory_json["steps"].is_array()) {
        for (const auto& step : trajectory_json["steps"]) {
            if (!step.is_object() || !isRetrievalStep(step))
                continue;
            const auto* chunks = retrievalChunks(step);
            if (!chunks)
                continue;
            const std::string step_id = step.value("step_id", "");
            for (std::size_t i = 0; i < chunks->size(); ++i) {
                const auto& chunk = (*chunks)[i];
                if (!chunk.is_object())
                    continue;
                const std::string file = chunk.value("file", "");
                const std::string content = chunk.value("content", "");
                oss << "--- " << fileBasename(file) << " ---\n";
                oss << "source_step_id=" << step_id << " chunk_index=" << i
                    << " content_sha256=" << sha256Hex(content) << "\n";
                oss << content;
                if (!content.empty() && content.back() != '\n')
                    oss << "\n";
                oss << "\n";
                ++chunk_count;
            }
        }
    }
    if (chunk_count == 0) {
        oss << "No retrieved evidence recorded.\n";
    }
    return oss.str();
}

inline std::string buildDeliveredSection(const nlohmann::json& trajectory_json) {
    std::ostringstream oss;
    oss << kDeliveredHeader;
    int ref_count = 0;
    int llm_count = 0;
    if (trajectory_json.contains("steps") && trajectory_json["steps"].is_array()) {
        for (const auto& step : trajectory_json["steps"]) {
            if (!step.is_object() || !isLlmStep(step))
                continue;
            ++llm_count;
            const std::string consumer = step.value("step_id", "");
            const auto* refs = includedEvidenceArray(step);
            if (!refs || refs->empty()) {
                oss << "- consumer_step=" << consumer << " delivered evidence unavailable\n";
                continue;
            }
            for (const auto& ref : *refs) {
                if (!ref.is_object())
                    continue;
                oss << "- consumer_step=" << consumer
                    << " source_step_id=" << ref.value("source_step_id", "")
                    << " file=" << fileBasename(ref.value("file", ""))
                    << " content_sha256=" << ref.value("content_sha256", "");
                if (ref.contains("chunk_index") && ref["chunk_index"].is_number_integer()) {
                    oss << " chunk_index=" << ref["chunk_index"].get<int>();
                }
                oss << "\n";
                ++ref_count;
            }
        }
    }
    if (llm_count == 0) {
        oss << "No delivered evidence recorded.\n";
    } else if (ref_count == 0) {
        // Per-step unavailable lines already emitted.
    }
    return oss.str();
}

inline std::string buildConclusionSection(const nlohmann::json& trajectory_json) {
    std::ostringstream oss;
    oss << kConclusionHeader;
    int llm_count = 0;
    if (trajectory_json.contains("steps") && trajectory_json["steps"].is_array()) {
        for (const auto& step : trajectory_json["steps"]) {
            if (!step.is_object() || !isLlmStep(step))
                continue;
            ++llm_count;
            oss << "--- prior_step:" << step.value("step_id", "");
            const auto* result = stepResultObject(step);
            if (result && result->contains("finish_reason") &&
                (*result)["finish_reason"].is_string()) {
                oss << " finish_reason=" << (*result)["finish_reason"].get<std::string>();
            }
            oss << " ---\n";
            oss << "desc=" << step.value("description", "") << "\n";
            const std::string response = llmResponseText(step);
            oss << response;
            if (!response.empty() && response.back() != '\n')
                oss << "\n";
            if (step.contains("error") && step["error"].is_string() &&
                !step["error"].get<std::string>().empty()) {
                oss << "error=" << step["error"].get<std::string>() << "\n";
            }
            oss << "\n";
        }
    }
    if (llm_count == 0) {
        oss << "No provisional model conclusions recorded.\n";
    }
    return oss.str();
}

struct RetrievedChunk {
    std::string step_id;
    std::string basename;
    std::string content;
    std::string sha;
    std::size_t index = 0;
};

inline std::vector<RetrievedChunk> collectRetrievedChunks(const nlohmann::json& trajectory_json) {
    std::vector<RetrievedChunk> out;
    if (!trajectory_json.contains("steps") || !trajectory_json["steps"].is_array()) {
        return out;
    }
    for (const auto& step : trajectory_json["steps"]) {
        if (!step.is_object() || !isRetrievalStep(step))
            continue;
        const auto* chunks = retrievalChunks(step);
        if (!chunks)
            continue;
        const std::string step_id = step.value("step_id", "");
        for (std::size_t i = 0; i < chunks->size(); ++i) {
            const auto& chunk = (*chunks)[i];
            if (!chunk.is_object())
                continue;
            RetrievedChunk rec;
            rec.step_id = step_id;
            rec.basename = fileBasename(chunk.value("file", ""));
            rec.content = chunk.value("content", "");
            rec.sha = sha256Hex(rec.content);
            rec.index = i;
            out.push_back(std::move(rec));
        }
    }
    return out;
}

inline std::string retrievedChunkMeta(const RetrievedChunk& chunk) {
    std::ostringstream oss;
    oss << "--- " << chunk.basename << " ---\n";
    oss << "source_step_id=" << chunk.step_id << " chunk_index=" << chunk.index
        << " content_sha256=" << chunk.sha << "\n";
    return oss.str();
}

inline std::string fitRetrievedSection(const std::string& full,
                                       const nlohmann::json& trajectory_json, std::size_t alloc) {
    if (alloc == 0)
        return {};
    if (full.size() <= alloc)
        return full;

    const auto chunks = collectRetrievedChunks(trajectory_json);
    const std::string omitted = omittedMarker("retrieved_context");
    const std::string marker_reserve = truncatedMarker("retrieved_context", full.size());
    if (alloc <= marker_reserve.size()) {
        return Utf8::truncatePrefix(omitted, alloc);
    }

    std::string out = kRetrievedHeader;
    if (out.size() + marker_reserve.size() > alloc) {
        return Utf8::truncatePrefix(omitted, alloc);
    }

    std::vector<std::size_t> included;
    for (std::size_t i = 0; i < chunks.size(); ++i) {
        const std::string meta = retrievedChunkMeta(chunks[i]);
        if (out.size() + meta.size() + marker_reserve.size() > alloc) {
            break;
        }
        out += meta;
        included.push_back(i);
    }

    for (std::size_t idx : included) {
        const std::string& content = chunks[idx].content;
        std::string piece = content;
        if (!piece.empty() && piece.back() != '\n')
            piece.push_back('\n');
        piece.push_back('\n');
        if (out.size() + piece.size() + marker_reserve.size() <= alloc) {
            out += piece;
            continue;
        }
        const std::size_t room = alloc - marker_reserve.size() - out.size();
        if (room > 0) {
            out += Utf8::truncatePrefix(piece, room);
        }
        break;
    }

    if (chunks.empty()) {
        const std::string none = "No retrieved evidence recorded.\n";
        if (out.size() + none.size() + marker_reserve.size() <= alloc) {
            out += none;
        }
    }

    const std::size_t omitted_chars = full.size() > out.size() ? full.size() - out.size() : 0;
    if (omitted_chars > 0) {
        out += truncatedMarker("retrieved_context", omitted_chars);
    }
    if (out.size() > alloc) {
        out = Utf8::truncatePrefix(out, alloc);
    }
    if (!Utf8::isWellFormed(out)) {
        out = Utf8::replaceMalformedBytesPreservingLength(out);
        if (out.size() > alloc) {
            out = Utf8::truncatePrefix(out, alloc);
        }
    }
    return out;
}

inline std::string buildOtherSection(const nlohmann::json& trajectory_json) {
    std::ostringstream oss;
    int other_count = 0;
    if (trajectory_json.contains("steps") && trajectory_json["steps"].is_array()) {
        for (const auto& step : trajectory_json["steps"]) {
            if (!step.is_object()) continue;
            if (isRetrievalStep(step) || isLlmStep(step)) {
                if (isRetrievalStep(step) && step.contains("error") && step["error"].is_string() &&
                    !step["error"].get<std::string>().empty()) {
                    if (other_count == 0)
                        oss << kOtherHeader;
                    oss << "- step_id=" << step.value("step_id", "")
                        << " retrieval_error=" << step["error"].get<std::string>() << "\n";
                    ++other_count;
                }
                continue;
            }
            if (other_count == 0)
                oss << kOtherHeader;
            oss << "- step_id=" << step.value("step_id", "")
                << " desc=" << step.value("description", "");
            if (step.contains("result")) {
                const auto& result = step["result"];
                if (result.is_string()) {
                    oss << " result=" << result.get<std::string>();
                } else {
                    oss << " result=" << result.dump();
                }
            }
            if (step.contains("error") && step["error"].is_string()
                && !step["error"].get<std::string>().empty()) {
                oss << " error=" << step["error"].get<std::string>();
            }
            oss << "\n";
            ++other_count;
        }
    }
    if (other_count == 0)
        return {};
    return oss.str();
}

inline std::string joinProtectedBody(const std::string& retrieved, const std::string& delivered,
                                     const std::string& conclusions, const std::string& other) {
    std::string body = retrieved + delivered + conclusions;
    if (!other.empty())
        body += other;
    return body;
}

} // namespace packing_detail

/**
 * Compact in-episode body for the assessor.
 * Protects retrieved evidence, delivered-evidence refs, and provisional
 * conclusions inside the existing character budget. Unused allocation is
 * redistributed. Truncation and omission are explicit and UTF-8 safe.
 */
inline std::string buildCompactTrajectoryBody(const nlohmann::json& trajectory_json,
                                              std::size_t budget_chars = kDefaultPromptBodyChars) {
    using namespace packing_detail;
    const std::string retrieved = buildRetrievedSection(trajectory_json);
    const std::string delivered = buildDeliveredSection(trajectory_json);
    const std::string conclusions = buildConclusionSection(trajectory_json);
    const std::string other = buildOtherSection(trajectory_json);
    const std::string full = joinProtectedBody(retrieved, delivered, conclusions, other);

    if (budget_chars == 0 || full.size() <= budget_chars) {
        return full;
    }

    const std::vector<std::size_t> demand = {retrieved.size(), delivered.size(),
                                             conclusions.size()};
    const std::vector<const char*> names = {"retrieved_context", "delivered_evidence",
                                            "prior_conclusions"};

    std::size_t floor_sum = 0;
    for (std::size_t i = 0; i < demand.size(); ++i) {
        floor_sum += std::min(demand[i], omittedMarker(names[i]).size());
    }
    if (floor_sum > budget_chars) {
        return Utf8::truncatePrefix(overflowMarker(budget_chars), budget_chars);
    }

    const auto alloc = waterfillAllocations(demand, names, budget_chars);
    std::size_t alloc_sum = 0;
    for (auto a : alloc)
        alloc_sum += a;
    if (alloc_sum == 0) {
        return Utf8::truncatePrefix(overflowMarker(budget_chars), budget_chars);
    }

    std::string body;
    body += fitRetrievedSection(retrieved, trajectory_json, alloc[0]);
    body += fitSection(delivered, alloc[1], names[1]);
    body += fitSection(conclusions, alloc[2], names[2]);

    if (!other.empty() && body.size() < budget_chars) {
        const std::size_t leftover = budget_chars - body.size();
        if (other.size() <= leftover) {
            body += other;
        } else {
            const std::string mark = omittedMarker("other_episode_steps");
            if (mark.size() <= leftover) {
                body += mark;
            }
        }
    }

    if (body.size() > budget_chars) {
        body = Utf8::truncatePrefix(body, budget_chars);
    }
    return body;
}

inline constexpr const char* kCheckpointAssessmentRules =
    "- discovered: what has been learned or retrieved so far (may be empty).\n"
    "- goal_accomplished: whether the supplied goal is already satisfied.\n"
    "- unresolved: remaining information gap (empty if accomplished).\n"
    "- next_if_any: what should happen next, if anything (empty if none).\n"
    "- next_capability: closed identifier; empty string allowed if none.\n"
    "- next_tool: registered tool name only when next_capability is tool; else empty.\n";

inline constexpr const char* kInformationGapAssessmentRules =
    "- discovered: what has been learned or retrieved so far (may be empty).\n"
    "- goal_accomplished: satisfaction of the supplied objective. yes when satisfied, "
    "no when not yet satisfied, and unclear when satisfaction itself cannot be assessed.\n"
    "- unresolved: remaining information gap (empty if accomplished).\n"
    "- next_if_any: what should happen next, if anything (empty if none).\n"
    "- next_capability: closed identifier; empty string allowed if none. "
    "Recommend retrieval when required information is missing from retrieved evidence "
    "and additional corpus retrieval could reasonably resolve it. "
    "Do not recommend further retrieval when existing evidence establishes that the "
    "requested fact cannot be determined.\n"
    "- next_tool: registered tool name only when next_capability is tool; else empty. "
    "Do not invent tools.\n";

inline std::string buildAssessmentPrompt(const std::string& goal_from_state,
                                         const std::string& trajectory_body, const char* rules) {
    std::ostringstream core;
    core << "You are recording a provisional mid-episode reasoning checkpoint for Thoth.\n"
            "The original goal is supplied below — do NOT restate or rewrite it.\n"
            "Answer from the episode evidence only. Be concise.\n"
            "This checkpoint does not authorize another attempt or change the plan.\n"
            "Respond with JSON ONLY:\n"
            "{\"discovered\":\"string\","
            "\"goal_accomplished\":\"yes|no|unclear\","
            "\"unresolved\":\"string\","
            "\"next_if_any\":\"string\","
            "\"next_capability\":\"retrieval|llm|tool|external|none\","
            "\"next_tool\":\"string\"}\n"
            "Rules:\n"
         << rules
         << "Do not invent verification. Do not emit rationale/confidence/metadata fields.\n\n";
    core << "[Goal — supplied; do not restate]\n" << goal_from_state << "\n\n";
    core << "[Episode so far]\n" << trajectory_body << "\n";
    return core.str();
}

inline std::string buildCheckpointPrompt(const std::string& goal_from_state,
                                         const std::string& trajectory_body) {
    return buildAssessmentPrompt(goal_from_state, trajectory_body, kCheckpointAssessmentRules);
}

inline std::string buildInformationGapAssessPrompt(const std::string& goal_from_state,
                                                   const std::string& trajectory_body) {
    return buildAssessmentPrompt(goal_from_state, trajectory_body, kInformationGapAssessmentRules);
}

/** Tip identity snapshot for post-unlock stale checks. */
struct TipIdentity {
    std::string plan_id;
    std::string trajectory_id;
    std::string after_step_id;
    int tip_step_count = 0;
    int controller_state = 0;
};

inline bool tipIdentityMatches(const TipIdentity& expected,
                               const TipIdentity& actual,
                               std::string* reason) {
    if (expected.plan_id != actual.plan_id) {
        if (reason) *reason = "plan_id_mismatch";
        return false;
    }
    if (expected.trajectory_id != actual.trajectory_id) {
        if (reason) *reason = "trajectory_id_mismatch";
        return false;
    }
    if (expected.after_step_id != actual.after_step_id) {
        if (reason) *reason = "after_step_id_mismatch";
        return false;
    }
    if (expected.tip_step_count != actual.tip_step_count) {
        if (reason) *reason = "tip_step_count_mismatch";
        return false;
    }
    if (expected.controller_state != actual.controller_state) {
        if (reason) *reason = "controller_state_mismatch";
        return false;
    }
    return true;
}

/**
 * Classify a checkpoint generateCall. When runtime_parsed is false, the caller
 * discarded the result and parse/validation stay unmeasured. Does not change
 * acceptance, persistence, or retry.
 */
inline void fillCheckpointGenerationFields(GenerationRecordFields& fields,
                                           const GenerationOutcome& generated,
                                           const std::string& evidence_id,
                                           bool runtime_parsed,
                                           const ParsedCheckpoint* parsed) {
    fields.associated_generation_id = generated.generation_id;
    fields.completion_sha256 = sha256Hex(generated.text);
    if (!evidence_id.empty()) {
        fields.step_ids.push_back(evidence_id);
    }
    if (!generated.ok) {
        fields.failure_class = "provider";
        return;
    }
    if (!runtime_parsed || parsed == nullptr) {
        return;
    }
    fields.has_parse_ok = true;
    fields.parse_ok = parsed->ok
                      || (parsed->error != "empty_response"
                          && parsed->error != "json_parse_failed"
                          && parsed->error != "not_object");
    fields.has_validation_ok = true;
    fields.validation_ok = parsed->ok;
    if (parsed->ok) {
        fields.failure_class = "none";
        fields.attempt_disposition = "accepted";
        return;
    }
    if (generated.finish_reason == "length") {
        fields.failure_class = "length";
        return;
    }
    fields.failure_class = fields.parse_ok ? "schema" : "parse";
}

}  // namespace MidEpisodeAssessment
}  // namespace Thoth
