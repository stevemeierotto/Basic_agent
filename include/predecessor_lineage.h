/*
 * Copyright (c) 2026 Steve Meierotto
 *
 * Thoth — Bounded predecessor lineage digest for successive reasoning plans.
 *
 * Loads durable Trajectory rows via existing predecessor_trajectory_id links.
 * No parallel store. Truncatable delivery (never fail-closes continuation).
 * Packing priority: resolved evidence > approaches > unresolved > conclusions.
 *
 * Licensed under the MIT License (see LICENSE in project root)
 */

#pragma once

#include "alp_sha256.h"
#include "experience_capture.h"
#include "goal_text_utils.h"
#include "json.hpp"
#include "plan.h"
#include "planner_injection_config.h"

#include <cstddef>
#include <functional>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace Thoth {
namespace PredecessorLineage {

/** Soft cap for assembled lineage text (planner + synthesis share this bound). */
inline constexpr std::size_t kMaxLineageChars = 3072;
/** Max predecessor hops walked via capture.predecessor_trajectory_id. */
inline constexpr std::size_t kMaxLineageHops = 4;
inline constexpr std::size_t kMaxEvidenceItems = 6;
inline constexpr std::size_t kMaxEvidenceExcerptChars = 400;
inline constexpr std::size_t kMaxApproachLines = 8;
inline constexpr std::size_t kMaxConclusionCharsPerHop = 600;
inline constexpr std::size_t kMaxUnresolvedChars = 400;

inline constexpr const char* kDigestHeader =
    "[Predecessor Lineage — bounded; evidence preferred over provisional conclusions]\n";
inline constexpr const char* kSectionAcquiredEvidence =
    "[Predecessor — acquired evidence]\n";
inline constexpr const char* kSectionApproaches =
    "[Predecessor — attempted approaches]\n";
inline constexpr const char* kSectionUnresolved =
    "[Predecessor — unresolved requirements]\n";
inline constexpr const char* kSectionConclusions =
    "[Predecessor — provisional conclusions]\n";

using TrajectoryJsonLoader =
    std::function<std::optional<std::string>(const std::string& trajectory_id)>;

struct DigestResult {
    std::string text;
    nlohmann::json provenance = nlohmann::json::object();
    bool truncated = false;
};

inline std::string trimCopy(std::string s) {
    while (!s.empty() && (s.back() == ' ' || s.back() == '\n' || s.back() == '\r' || s.back() == '\t')) {
        s.pop_back();
    }
    std::size_t i = 0;
    while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) {
        ++i;
    }
    return s.substr(i);
}

inline std::string shortSha(const std::string& sha) {
    if (sha.size() <= 12) return sha;
    return sha.substr(0, 12);
}

inline bool appendBounded(std::string& out,
                          std::size_t budget,
                          const std::string& chunk,
                          bool& truncated) {
    if (chunk.empty()) return true;
    if (out.size() >= budget) {
        truncated = true;
        return false;
    }
    const std::size_t room = budget - out.size();
    if (chunk.size() <= room) {
        out += chunk;
        return true;
    }
    out.append(chunk, 0, room);
    truncated = true;
    return false;
}

inline bool isRetrievalStep(const nlohmann::json& step_j) {
    if (!step_j.contains("type") || !step_j["type"].is_number_integer()) {
        return false;
    }
    return static_cast<StepType>(step_j["type"].get<int>()) == StepType::RETRIEVAL;
}

inline bool isLlmStep(const nlohmann::json& step_j) {
    if (!step_j.contains("type") || !step_j["type"].is_number_integer()) {
        return false;
    }
    return static_cast<StepType>(step_j["type"].get<int>()) == StepType::LLM;
}

inline bool stepSucceeded(const nlohmann::json& step_j) {
    if (!step_j.contains("result") || !step_j["result"].is_object()) {
        return step_j.value("error", "").empty();
    }
    const auto& result = step_j["result"];
    if (result.contains("status") && result["status"].is_string()) {
        return result["status"].get<std::string>() == "success";
    }
    return step_j.value("error", "").empty();
}

struct EvidenceEntry {
    std::string hop_traj_id;
    std::string classification; // newly_acquired | repeated_evidence | retrieval_failure
    std::string file;
    std::string content_sha256;
    std::string excerpt; // may be empty
    std::string note;
};

struct ApproachEntry {
    std::string hop_traj_id;
    std::string line;
};

struct ConclusionEntry {
    std::string hop_traj_id;
    std::string text;
};

struct HopBundle {
    std::string traj_id;
    std::string plan_id;
    std::string unresolved;
    std::string next_action;
    std::string next_capability;
    std::string gs_polarity;
    std::string mechanical_score;
    std::vector<EvidenceEntry> evidence;
    std::vector<ApproachEntry> approaches;
    std::vector<ConclusionEntry> conclusions;
    std::string next_predecessor_traj_id;
};

inline HopBundle extractHop(const std::string& traj_id,
                            const nlohmann::json& traj_json,
                            std::unordered_set<std::string>& seen_evidence_shas_older) {
    HopBundle hop;
    hop.traj_id = traj_id;
    hop.plan_id = traj_json.value("trajectory_id", traj_id);
    if (traj_json.contains("plan_initial") && traj_json["plan_initial"].is_object()) {
        hop.plan_id = traj_json["plan_initial"].value("plan_id", hop.plan_id);
    }

    if (traj_json.contains("capture") && traj_json["capture"].is_object()) {
        const auto& cap = traj_json["capture"];
        hop.next_predecessor_traj_id = cap.value("predecessor_trajectory_id", "");
        if (cap.contains("mechanical_completion") && cap["mechanical_completion"].is_object()) {
            const auto& mc = cap["mechanical_completion"];
            if (mc.contains("success_score")) {
                hop.mechanical_score = std::to_string(mc.value("success_score", 0.0));
            }
        }
        if (cap.contains("evaluation") && cap["evaluation"].is_object()) {
            const auto& ev = cap["evaluation"];
            if (ev.contains("goal_satisfaction") && ev["goal_satisfaction"].is_object()) {
                hop.gs_polarity = ev["goal_satisfaction"].value("polarity", "");
            }
            if (ev.contains("goal_progress") && ev["goal_progress"].is_object()) {
                const auto& gp = ev["goal_progress"];
                hop.unresolved = gp.value("unresolved_reason", "");
                hop.next_action = gp.value("next_action_or_blocker", "");
                hop.next_capability = gp.value("next_capability", "");
            }
        }
        // Legacy misplaced goal_progress under capture root.
        if (hop.unresolved.empty() && cap.contains("goal_progress")
            && cap["goal_progress"].is_object()) {
            const auto& gp = cap["goal_progress"];
            hop.unresolved = gp.value("unresolved_reason", "");
            hop.next_action = gp.value("next_action_or_blocker", "");
            hop.next_capability = gp.value("next_capability", "");
        }
    }

    std::unordered_set<std::string> hop_new_shas;
    if (traj_json.contains("steps") && traj_json["steps"].is_array()) {
        for (const auto& step_j : traj_json["steps"]) {
            if (!step_j.is_object()) continue;
            const std::string step_id = step_j.value("step_id", "");
            const std::string desc = step_j.value("description", "");
            const std::string err = step_j.value("error", "");

            if (isRetrievalStep(step_j)) {
                const bool ok = stepSucceeded(step_j) && err.empty();
                nlohmann::json chunks = nlohmann::json::array();
                if (step_j.contains("result") && step_j["result"].is_object()) {
                    const auto& data = step_j["result"].contains("data")
                        && step_j["result"]["data"].is_object()
                        ? step_j["result"]["data"]
                        : nlohmann::json::object();
                    if (data.contains("chunks") && data["chunks"].is_array()) {
                        chunks = data["chunks"];
                    }
                }
                if (!ok || chunks.empty()) {
                    EvidenceEntry fail;
                    fail.hop_traj_id = traj_id;
                    fail.classification = "retrieval_failure";
                    fail.note = err.empty()
                        ? ("step " + step_id + " returned no chunks")
                        : ("step " + step_id + ": " + err);
                    hop.evidence.push_back(std::move(fail));
                }

                // Attempt history for this RETRIEVAL step (query/description).
                // Acquired-evidence content comes only from later LLM included_evidence refs.
                ApproachEntry ap;
                ap.hop_traj_id = traj_id;
                std::string query;
                if (step_j.contains("tool") && step_j["tool"].is_object()) {
                    query = step_j["tool"].value("query", "");
                }
                if (query.empty() && step_j.contains("result") && step_j["result"].is_object()
                    && step_j["result"].contains("data")
                    && step_j["result"]["data"].is_object()) {
                    query = step_j["result"]["data"].value("query", "");
                }
                ap.line = "RETRIEVAL " + step_id
                    + (desc.empty() ? "" : (" — " + desc))
                    + (query.empty() ? "" : (" query=\"" + trimCopy(query).substr(0, 120) + "\""))
                    + (ok ? "" : " [failed]");
                hop.approaches.push_back(std::move(ap));
            } else if (isLlmStep(step_j)) {
                ApproachEntry ap;
                ap.hop_traj_id = traj_id;
                ap.line = "LLM " + step_id
                    + (desc.empty() ? "" : (" — " + desc))
                    + (stepSucceeded(step_j) ? "" : " [failed]");
                hop.approaches.push_back(std::move(ap));

                if (step_j.contains("result") && step_j["result"].is_object()) {
                    const auto& result = step_j["result"];
                    // included_evidence on LLM step
                    if (result.contains("included_evidence")
                        && result["included_evidence"].is_array()) {
                        for (const auto& ref : result["included_evidence"]) {
                            if (!ref.is_object()) continue;
                            EvidenceEntry e;
                            e.hop_traj_id = traj_id;
                            e.content_sha256 = ref.value("content_sha256", "");
                            e.file = ref.value("file", "");
                            if (e.content_sha256.empty()) continue;
                            if (seen_evidence_shas_older.count(e.content_sha256)
                                || hop_new_shas.count(e.content_sha256)) {
                                e.classification = "repeated_evidence";
                            } else {
                                e.classification = "newly_acquired";
                                hop_new_shas.insert(e.content_sha256);
                            }
                            auto resolved =
                                ExperienceCapture::resolveIncludedEvidenceContent(traj_json, ref);
                            if (resolved && !resolved->empty()) {
                                e.excerpt = Thoth::capInjectionText(
                                    *resolved, kMaxEvidenceExcerptChars);
                            } else {
                                e.note = "content unresolved from trajectory";
                            }
                            hop.evidence.push_back(std::move(e));
                        }
                    }
                    if (result.contains("data") && result["data"].is_object()) {
                        const auto& data = result["data"];
                        if (data.contains("response") && data["response"].is_string()) {
                            const std::string resp = data["response"].get<std::string>();
                            if (!resp.empty()) {
                                ConclusionEntry c;
                                c.hop_traj_id = traj_id;
                                c.text = Thoth::capInjectionText(resp, kMaxConclusionCharsPerHop);
                                hop.conclusions.push_back(std::move(c));
                            }
                        }
                    }
                }
                if (!err.empty() && !stepSucceeded(step_j)) {
                    ApproachEntry fail;
                    fail.hop_traj_id = traj_id;
                    fail.line = "LLM " + step_id + " error: " + trimCopy(err).substr(0, 160);
                    hop.approaches.push_back(std::move(fail));
                }
            } else {
                ApproachEntry ap;
                ap.hop_traj_id = traj_id;
                ap.line = "STEP " + step_id
                    + (desc.empty() ? "" : (" — " + desc))
                    + (err.empty() ? "" : (" error=" + trimCopy(err).substr(0, 80)));
                hop.approaches.push_back(std::move(ap));
            }
        }
    }

    for (const auto& sha : hop_new_shas) {
        seen_evidence_shas_older.insert(sha);
    }
    return hop;
}

/**
 * Build a bounded lineage digest walking predecessor_trajectory_id links.
 * @param immediate_predecessor_traj_id first hop (most recent predecessor)
 * @param load returns durable trajectory_json for an id
 * @param budget hard character budget for DigestResult::text
 */
inline DigestResult buildDigest(const std::string& immediate_predecessor_traj_id,
                                const TrajectoryJsonLoader& load,
                                std::size_t budget = kMaxLineageChars) {
    DigestResult out;
    out.provenance = {
        {"hops", nlohmann::json::array()},
        {"evidence", nlohmann::json::array()},
        {"approaches_count", 0},
        {"conclusions_count", 0},
        {"delivery", "none"},
    };
    if (immediate_predecessor_traj_id.empty() || !load || budget == 0) {
        return out;
    }

    std::vector<HopBundle> hops_newest_first;
    std::vector<nlohmann::json> hop_jsons;
    std::unordered_set<std::string> visited;
    std::string cursor = immediate_predecessor_traj_id;
    while (!cursor.empty() && hops_newest_first.size() < kMaxLineageHops) {
        if (!visited.insert(cursor).second) break;
        auto raw = load(cursor);
        if (!raw || raw->empty()) {
            out.provenance["hops"].push_back({{"trajectory_id", cursor}, {"load", "missing"}});
            break;
        }
        nlohmann::json traj_json;
        try {
            traj_json = nlohmann::json::parse(*raw);
        } catch (...) {
            out.provenance["hops"].push_back({{"trajectory_id", cursor}, {"load", "parse_error"}});
            break;
        }
        HopBundle stub;
        stub.traj_id = cursor;
        stub.next_predecessor_traj_id =
            (traj_json.contains("capture") && traj_json["capture"].is_object())
                ? traj_json["capture"].value("predecessor_trajectory_id", "")
                : "";
        hops_newest_first.push_back(stub);
        hop_jsons.push_back(std::move(traj_json));
        out.provenance["hops"].push_back({
            {"trajectory_id", cursor},
            {"load", "ok"},
            {"plan_id", hop_jsons.back().contains("plan_initial")
                            && hop_jsons.back()["plan_initial"].is_object()
                            ? hop_jsons.back()["plan_initial"].value("plan_id", "")
                            : ""},
        });
        cursor = stub.next_predecessor_traj_id;
    }

    // Classify evidence oldest→newest so "repeated" means seen in an earlier attempt.
    std::unordered_set<std::string> seen_shas;
    std::vector<HopBundle> hops_oldest_first;
    for (std::size_t i = hop_jsons.size(); i > 0; --i) {
        const std::size_t idx = i - 1;
        hops_oldest_first.push_back(
            extractHop(hops_newest_first[idx].traj_id, hop_jsons[idx], seen_shas));
    }
    // Restore newest-first order for packing (recent evidence preferred).
    hops_newest_first.clear();
    for (std::size_t i = hops_oldest_first.size(); i > 0; --i) {
        hops_newest_first.push_back(std::move(hops_oldest_first[i - 1]));
    }

    const std::size_t effective_budget =
        budget == 0 ? 0 : std::min(budget, kMaxLineageChars);

    // Pack piece-by-piece so provenance delivery matches what actually entered the text
    // (same none|full|partial|omitted vocabulary as intermediate-conclusion tracking).
    std::string text;
    text.reserve(effective_budget);
    bool truncated = false;
    bool any_full_piece = false;
    bool any_partial_piece = false;
    bool any_omitted_piece = false;
    bool stop_packing = false;

    auto appendPiece = [&](const std::string& piece, bool count_as_content) -> std::string {
        // Returns delivery for this piece: full | partial | omitted
        if (piece.empty()) return "full";
        if (stop_packing || text.size() >= effective_budget) {
            if (count_as_content) any_omitted_piece = true;
            return "omitted";
        }
        const std::size_t before = text.size();
        if (!appendBounded(text, effective_budget, piece, truncated)) {
            const std::size_t delivered = text.size() - before;
            if (delivered == 0) {
                if (count_as_content) any_omitted_piece = true;
                stop_packing = true;
                return "omitted";
            }
            any_partial_piece = true;
            truncated = true;
            stop_packing = true;
            return "partial";
        }
        if (count_as_content) any_full_piece = true;
        return "full";
    };

    if (appendPiece(kDigestHeader, false) != "full") {
        out.text.clear();
        out.truncated = false;
        out.provenance["delivery"] = "omitted";
        out.provenance["source_chars"] = 0;
        out.provenance["delivered_chars"] = 0;
        return out;
    }

    // --- 1) Acquired evidence (priority) ---
    {
        std::string sec_header = std::string(kSectionAcquiredEvidence)
            + "Labels: newly_acquired | repeated_evidence | retrieval_failure. "
              "Resolved excerpts are acquired evidence, not model conclusions.\n";
        if (appendPiece(sec_header, false) != "full") {
            out.text = text;
            out.truncated = true;
            out.provenance["delivery"] = "partial";
            out.provenance["delivered_chars"] = text.size();
            out.provenance["budget"] = effective_budget;
            return out;
        }
        std::size_t emitted = 0;
        bool wrote_any = false;
        for (const auto& hop : hops_newest_first) {
            for (const auto& e : hop.evidence) {
                if (emitted >= kMaxEvidenceItems) break;
                std::ostringstream line;
                line << "- [" << e.classification << "] hop=" << hop.traj_id;
                if (!e.file.empty()) line << " file=" << e.file;
                if (!e.content_sha256.empty()) {
                    line << " sha=" << shortSha(e.content_sha256);
                }
                line << "\n";
                if (!e.excerpt.empty()) {
                    line << "  " << e.excerpt << "\n";
                } else if (!e.note.empty()) {
                    line << "  (" << e.note << ")\n";
                }
                const std::string piece = line.str();
                const std::size_t before = text.size();
                const std::string deliv = appendPiece(piece, true);
                const int delivered_chars = static_cast<int>(text.size() - before);
                out.provenance["evidence"].push_back({
                    {"hop", hop.traj_id},
                    {"classification", e.classification},
                    {"content_sha256", e.content_sha256},
                    {"file", e.file},
                    {"has_excerpt", !e.excerpt.empty()},
                    {"delivery", deliv},
                    {"source_chars", static_cast<int>(piece.size())},
                    {"delivered_chars", delivered_chars},
                });
                if (deliv != "omitted") {
                    wrote_any = true;
                    ++emitted;
                }
                if (deliv != "full") break;
            }
            if (stop_packing || emitted >= kMaxEvidenceItems) break;
        }
        if (!wrote_any && !stop_packing) {
            (void)appendPiece("- (none recorded)\n", false);
        }
        if (stop_packing) {
            out.text = text;
            out.truncated = true;
            out.provenance["delivery"] = "partial";
            out.provenance["delivered_chars"] = text.size();
            out.provenance["budget"] = effective_budget;
            return out;
        }
    }

    // --- 2) Attempted approaches ---
    {
        if (appendPiece(kSectionApproaches, false) != "full") {
            out.text = text;
            out.truncated = true;
            out.provenance["delivery"] = "partial";
            out.provenance["delivered_chars"] = text.size();
            out.provenance["budget"] = effective_budget;
            return out;
        }
        std::size_t emitted = 0;
        bool wrote_any = false;
        for (const auto& hop : hops_newest_first) {
            for (const auto& a : hop.approaches) {
                if (emitted >= kMaxApproachLines) break;
                const std::string piece =
                    "- hop=" + hop.traj_id + " " + a.line + "\n";
                const std::string deliv = appendPiece(piece, true);
                if (deliv != "omitted") {
                    ++emitted;
                    wrote_any = true;
                }
                if (deliv != "full") break;
            }
            if (stop_packing || emitted >= kMaxApproachLines) break;
        }
        out.provenance["approaches_count"] = emitted;
        if (!wrote_any && !stop_packing) {
            (void)appendPiece("- (none recorded)\n", false);
        }
        if (stop_packing) {
            out.text = text;
            out.truncated = true;
            out.provenance["delivery"] = "partial";
            out.provenance["delivered_chars"] = text.size();
            out.provenance["budget"] = effective_budget;
            return out;
        }
    }

    // --- 3) Unresolved requirements (+ mechanical note) ---
    {
        std::string sec_header = std::string(kSectionUnresolved)
            + "Cognitive fields below are provisional Stage 2 assessments. "
              "Mechanical success_score is execution-only, not goal progress.\n";
        if (appendPiece(sec_header, false) != "full") {
            out.text = text;
            out.truncated = true;
            out.provenance["delivery"] = "partial";
            out.provenance["delivered_chars"] = text.size();
            out.provenance["budget"] = effective_budget;
            return out;
        }
        bool any = false;
        for (const auto& hop : hops_newest_first) {
            if (hop.unresolved.empty() && hop.next_action.empty()
                && hop.gs_polarity.empty() && hop.mechanical_score.empty()) {
                continue;
            }
            std::ostringstream block;
            block << "- hop=" << hop.traj_id;
            if (!hop.gs_polarity.empty()) {
                block << " goal_satisfaction.polarity=" << hop.gs_polarity;
            }
            if (!hop.mechanical_score.empty()) {
                block << " mechanical_success_score=" << hop.mechanical_score;
            }
            block << "\n";
            if (!hop.unresolved.empty()) {
                block << "  unresolved_reason: "
                      << Thoth::capInjectionText(hop.unresolved, kMaxUnresolvedChars)
                      << "\n";
            }
            if (!hop.next_capability.empty()) {
                block << "  next_capability: " << hop.next_capability << "\n";
            }
            if (!hop.next_action.empty()) {
                block << "  next_action_or_blocker: "
                      << Thoth::capInjectionText(hop.next_action, kMaxUnresolvedChars)
                      << "\n";
            }
            const std::string deliv = appendPiece(block.str(), true);
            if (deliv != "omitted") any = true;
            if (deliv != "full") break;
        }
        if (!any && !stop_packing) {
            (void)appendPiece("- (none recorded)\n", false);
        }
        if (stop_packing) {
            out.text = text;
            out.truncated = true;
            out.provenance["delivery"] = "partial";
            out.provenance["delivered_chars"] = text.size();
            out.provenance["budget"] = effective_budget;
            return out;
        }
    }

    // --- 4) Provisional conclusions (lowest priority; truncated first) ---
    {
        std::string sec_header = std::string(kSectionConclusions)
            + "Model-generated; not retrieved evidence. "
              "Do not automatically accept when they conflict with evidence.\n";
        if (appendPiece(sec_header, false) != "full") {
            out.text = text;
            out.truncated = true;
            out.provenance["delivery"] = "partial";
            out.provenance["delivered_chars"] = text.size();
            out.provenance["budget"] = effective_budget;
            return out;
        }
        std::size_t emitted = 0;
        bool wrote_any = false;
        for (const auto& hop : hops_newest_first) {
            for (const auto& c : hop.conclusions) {
                const std::string piece =
                    "- hop=" + hop.traj_id + " (provisional / model-generated):\n  "
                    + c.text + "\n";
                const std::string deliv = appendPiece(piece, true);
                if (deliv != "omitted") {
                    ++emitted;
                    wrote_any = true;
                }
                if (deliv != "full") break;
            }
            if (stop_packing) break;
        }
        out.provenance["conclusions_count"] = emitted;
        if (!wrote_any && !stop_packing) {
            (void)appendPiece("- (none recorded)\n", false);
        }
    }

    out.text = text;
    out.truncated = truncated || any_partial_piece;
    if (any_partial_piece || (any_full_piece && any_omitted_piece) || truncated) {
        out.provenance["delivery"] = "partial";
    } else if (any_full_piece && !any_omitted_piece && !any_partial_piece) {
        out.provenance["delivery"] = "full";
    } else if (!any_full_piece && !any_partial_piece) {
        out.provenance["delivery"] = "omitted";
    } else {
        out.provenance["delivery"] = "partial";
    }
    out.provenance["delivered_chars"] = text.size();
    out.provenance["budget"] = effective_budget;
    out.provenance["bytes"] = text.size();
    return out;
}

/** Loader adapter for Memory::loadTrajectory. */
template <typename MemoryT>
inline TrajectoryJsonLoader loaderFromMemory(MemoryT* memory) {
    return [memory](const std::string& traj_id) -> std::optional<std::string> {
        if (!memory || traj_id.empty()) return std::nullopt;
        auto row = memory->loadTrajectory(traj_id);
        if (!row) return std::nullopt;
        return row->trajectory_json;
    };
}

} // namespace PredecessorLineage
} // namespace Thoth
