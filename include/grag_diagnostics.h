/*
 * Copyright (c) 2025 Steve Meierotto
 * 
 * Thoth — GRAG Phase 1 Implementation
 *
 * Licensed under the MIT License (see LICENSE in project root)
 */

#pragma once

#include "json.hpp"
#include <limits>
#include <string>
#include <vector>

/**
 * @struct ScoreBreakdown
 * @brief Detailed signals used to compute a single chunk's final score.
 */
struct ScoreBreakdown {
    std::string file_name;
    std::string symbol;
    std::string code_text;
    std::string source_node_id; // For graph activation trace
    float query_sim = 0.0f;
    float goal_sim = 0.0f;
    float trajectory_sim = 0.0f;
    float keyword_score = 0.0f;
    float graph_score = 0.0f;
    float final_score = 0.0f;

    nlohmann::json to_json() const {
        return {
            {"file_name", file_name},
            {"symbol", symbol},
            {"code_text", code_text},
            {"source_node_id", source_node_id},
            {"query_sim", query_sim},
            {"goal_sim", goal_sim},
            {"trajectory_sim", trajectory_sim},
            {"keyword_score", keyword_score},
            {"graph_score", graph_score},
            {"final_score", final_score}
        };
    }
};

struct GragDiagnostics {
    std::string scoring_type;      // "rag", "grag", or "grag_blended"
    std::string routing_mode;      // "PLAN_AWARE", "GOAL_ONLY", "CONVERSATIONAL"
    std::vector<std::string> indexes_used;
    float alpha = 0.0f;            // Blend weight actually used (0 = pure RAG)
    float direction_magnitude = 0.0f; // ||G - C||, useful for detecting collapse
    int chunks_retrieved = 0;
    int chunks_reranked = 0;       
    std::vector<float> final_scores; // One per returned chunk, in order
    
    // Phase 6.1: Detailed breakdowns
    std::vector<ScoreBreakdown> breakdowns;

    std::string plan_id;
    std::string step_id;
    bool goal_present = false;
    /** CSG-A: "executive" | "session" | "none" */
    std::string goal_source = "none";
    
    // Adaptive Graph Memory Metrics (Step 4.6)
    int graph_total_nodes = 0;
    int graph_total_edges = 0;
    float graph_avg_weight = 0.0f;
    int graph_activations = 0;  // Number of chunks that received graph_score > 0
    float graph_max_contribution = 0.0f;  // Highest graph_score contribution in this retrieval

    // P4b — effective per-retrieval diagnostics (additive; no vector dumps)
    /**
     * True when this record was produced by a live P4b-aware scorer/RAG call.
     * Historical pre-P4b JSON lacks this (and effective_weights): treat mechanism
     * activity fields as unavailable, not as confirmed inactive.
     */
    bool effective_retrieval_diag_present = false;
    /** Config weight slots as applied after runtime suppression (e.g. empty-T → wt=0). */
    float effective_wq = 0.0f;
    float effective_wd = 0.0f;
    float effective_wt = 0.0f;
    float effective_keyword_weight = 0.0f;
    float effective_graph_weight = 0.0f;
    /**
     * Actual query-semantic coefficient in the blend:
     * (1-alpha)*wq, or 1.0 when alpha≈0 (pure RAG path).
     */
    float query_semantic_weight_applied = 0.0f;
    /** Non-degenerate trajectory embedding present for this call. */
    bool trajectory_available = false;
    /** trajectory_available && |effective_wt| > epsilon — distinct from traj_sim==0. */
    bool trajectory_scoring_active = false;
    /**
     * Authoritative trajectory activity: unavailable | inactive | active.
     * Prefer this over bools when reading historical or partial records.
     */
    std::string trajectory_status = "unavailable";
    /** Caller suppressed G/C/T for this retrieval (e.g. requirement_directed). */
    bool suppress_directional = false;
    /**
     * True iff the scored blend uses alpha > 0 with usable D (matches
     * alpha*wd*goal_sim). Not tied to the scoring_type 0.01 label threshold.
     */
    bool directional_scoring_active = false;
    /** Authoritative directional activity: unavailable | inactive | active. */
    std::string directional_status = "unavailable";
    int top_k = 0;
    int recall_k = 0;
    /**
     * Cognitive-state (C) class for this call: empty | placeholder | populated | unknown.
     * At score time only empty vs unknown are reliably identifiable from embeddings;
     * placeholder/populated require text provenance not available here.
     */
    std::string cognitive_state_class = "unknown";
    /**
     * Keyword channel: unavailable | inactive | tfidf_active | stored_chunk_fallback.
     * unavailable = not recorded / unknown; inactive = confirmed channel off
     * (keyword_score zeros are not lexical misses).
     */
    std::string keyword_channel_status = "unavailable";
    bool keyword_channel_available = false;

    // For benchmark logging
    nlohmann::json retrieval_trace = nlohmann::json::object();

    nlohmann::json to_json() const {
        nlohmann::json j_breakdowns = nlohmann::json::array();
        for (const auto& b : breakdowns) j_breakdowns.push_back(b.to_json());

        nlohmann::json j = {
            {"scoring_type", scoring_type},
            {"routing_mode", routing_mode},
            {"indexes_used", indexes_used},
            {"alpha", alpha},
            {"direction_magnitude", direction_magnitude},
            {"chunks_retrieved", chunks_retrieved},
            {"chunks_reranked", chunks_reranked},
            {"final_scores", final_scores},
            {"breakdowns", j_breakdowns},
            {"plan_id", plan_id},
            {"step_id", step_id},
            {"goal_present", goal_present},
            {"goal_source", goal_source},
            {"graph_total_nodes", graph_total_nodes},
            {"graph_total_edges", graph_total_edges},
            {"graph_avg_weight", graph_avg_weight},
            {"graph_activations", graph_activations},
            {"graph_max_contribution", graph_max_contribution},
            {"effective_retrieval_diag_present", effective_retrieval_diag_present},
            {"effective_weights",
             {{"query", effective_wq},
              {"direction", effective_wd},
              {"trajectory", effective_wt},
              {"keyword", effective_keyword_weight},
              {"graph", effective_graph_weight}}},
            {"effective_wt", effective_wt},
            {"query_semantic_weight_applied", query_semantic_weight_applied},
            {"trajectory_available", trajectory_available},
            {"trajectory_scoring_active", trajectory_scoring_active},
            {"t_active", trajectory_scoring_active},
            {"trajectory_status", trajectory_status},
            {"suppress_directional", suppress_directional},
            {"directional_scoring_active", directional_scoring_active},
            {"directional_status", directional_status},
            {"top_k", top_k},
            {"recall_k", recall_k},
            {"cognitive_state_class", cognitive_state_class},
            {"keyword_channel_status", keyword_channel_status},
            {"keyword_channel_available", keyword_channel_available}
        };
        if (!retrieval_trace.is_null() && !retrieval_trace.empty()) {
            j["retrieval_trace"] = retrieval_trace;
        }
        return j;
    }

    /**
     * Parse diagnostics JSON. Pre-P4b records (no effective_* / status keys) mark
     * mechanism activity as unavailable rather than confirmed inactive.
     */
    static GragDiagnostics from_json(const nlohmann::json& d) {
        GragDiagnostics out;
        if (!d.is_object()) {
            return out;
        }
        out.scoring_type = d.value("scoring_type", "");
        out.routing_mode = d.value("routing_mode", "");
        out.alpha = d.value("alpha", 0.0f);
        out.direction_magnitude = d.value("direction_magnitude", 0.0f);
        out.chunks_retrieved = d.value("chunks_retrieved", 0);
        out.chunks_reranked = d.value("chunks_reranked", 0);
        out.plan_id = d.value("plan_id", "");
        out.step_id = d.value("step_id", "");
        out.goal_present = d.value("goal_present", false);
        out.goal_source = d.value("goal_source", "none");
        out.graph_total_nodes = d.value("graph_total_nodes", 0);
        out.graph_total_edges = d.value("graph_total_edges", 0);
        out.graph_avg_weight = d.value("graph_avg_weight", 0.0f);
        out.graph_activations = d.value("graph_activations", 0);
        out.graph_max_contribution = d.value("graph_max_contribution", 0.0f);

        const bool p4b_present =
            d.value("effective_retrieval_diag_present", false)
            || d.contains("effective_weights")
            || d.contains("trajectory_status")
            || d.contains("directional_status")
            || d.contains("keyword_channel_status");
        out.effective_retrieval_diag_present = p4b_present;
        if (!p4b_present) {
            out.trajectory_status = "unavailable";
            out.directional_status = "unavailable";
            out.keyword_channel_status = "unavailable";
            out.cognitive_state_class = d.value("cognitive_state_class", "unknown");
            out.suppress_directional = d.value("suppress_directional", false);
            out.top_k = d.value("top_k", 0);
            out.recall_k = d.value("recall_k", 0);
        } else {
            if (d.contains("effective_weights") && d["effective_weights"].is_object()) {
                const auto& w = d["effective_weights"];
                out.effective_wq = w.value("query", 0.0f);
                out.effective_wd = w.value("direction", 0.0f);
                out.effective_wt = w.value("trajectory", d.value("effective_wt", 0.0f));
                out.effective_keyword_weight = w.value("keyword", 0.0f);
                out.effective_graph_weight = w.value("graph", 0.0f);
            } else {
                out.effective_wt = d.value("effective_wt", 0.0f);
            }
            out.query_semantic_weight_applied =
                d.value("query_semantic_weight_applied", 0.0f);
            out.trajectory_available = d.value("trajectory_available", false);
            out.trajectory_scoring_active =
                d.value("trajectory_scoring_active", d.value("t_active", false));
            out.trajectory_status = d.value(
                "trajectory_status",
                out.trajectory_scoring_active ? "active" : "inactive");
            out.suppress_directional = d.value("suppress_directional", false);
            out.directional_scoring_active = d.value("directional_scoring_active", false);
            out.directional_status = d.value(
                "directional_status",
                out.directional_scoring_active ? "active" : "inactive");
            out.top_k = d.value("top_k", 0);
            out.recall_k = d.value("recall_k", 0);
            out.cognitive_state_class = d.value("cognitive_state_class", "unknown");
            out.keyword_channel_status = d.value("keyword_channel_status", "unavailable");
            out.keyword_channel_available = d.value("keyword_channel_available", false);
        }

        if (d.contains("final_scores") && d["final_scores"].is_array()) {
            for (const auto& s : d["final_scores"]) {
                if (s.is_number()) {
                    out.final_scores.push_back(s.get<float>());
                }
            }
        }
        if (d.contains("breakdowns") && d["breakdowns"].is_array()) {
            for (const auto& b : d["breakdowns"]) {
                if (!b.is_object()) {
                    continue;
                }
                ScoreBreakdown sb;
                sb.file_name = b.value("file_name", "");
                sb.symbol = b.value("symbol", "");
                sb.code_text = b.value("code_text", "");
                sb.source_node_id = b.value("source_node_id", "");
                if (b.contains("query_sim") && b["query_sim"].is_number()) {
                    sb.query_sim = b["query_sim"].get<float>();
                } else {
                    sb.query_sim = std::numeric_limits<float>::quiet_NaN();
                }
                sb.goal_sim = b.value("goal_sim", 0.0f);
                sb.trajectory_sim = b.value("trajectory_sim", 0.0f);
                sb.keyword_score = b.value("keyword_score", 0.0f);
                sb.graph_score = b.value("graph_score", 0.0f);
                sb.final_score = b.value("final_score", 0.0f);
                out.breakdowns.push_back(std::move(sb));
            }
        }
        if (d.contains("retrieval_trace") && d["retrieval_trace"].is_object()) {
            out.retrieval_trace = d["retrieval_trace"];
        }
        return out;
    }
};
