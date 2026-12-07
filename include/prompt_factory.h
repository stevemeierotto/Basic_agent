/*
 * Copyright (c) 2025 Steve Meierotto
 * 
 * basic_agent - AI Agent with Memory and RAG Capabilities
 * uses either Ollama lacal models or OpenAI API
 *
 * Licensed under the MIT License
 * See LICENSE file in the project root for full license text
 */
#pragma once
#include <string>
#include <utility>
#include <vector>
#include "memory.h"
#include "rag.h"
#include "planner_injection_config.h"
#include "chat_rag_observability.h"
#include "plan_validator.h"

class PromptFactory {
public:
    struct PromptConfig {
        size_t maxRecentMessages = 5;
        /** Chat application budget; default matches ChatPrompt::kDefaultChatMaxContextChars. */
        size_t maxContextLength = 16384;
        bool includeTimestamps = false;
        bool includeRoleLabels = true;
        std::string systemPrompt =
            "You are Thoth, a helpful assistant. Respond in clear natural language. "
            "Only emit JSON tool calls when the user explicitly asks you to run a tool.";
        std::string conversationSeparator = "\n";
        bool enableTools = true;
    };

    struct ConversationBuildOptions {
        bool includeTools = false;
        bool grounded = false;
        /** When true, user_input is emitted under [User Query]; conversation ends with [Agent] only. */
        bool queryInUserQueryHeader = false;
        /** Phase A chat path — omit [User]/[Agent] completion cue from instruction assembly. */
        bool includeCompletionCue = true;
        /**
         * When true, append flattened getConversationHistory() to chat-role user_content.
         * Chat inference sets false — prior turns are separate /v1/chat/completions messages.
         */
        bool includeConversationHistory = true;
    };

    /** Phase A — two-message chat/completions layout (system instructions + user turn). */
    struct ChatRolePrompt {
        std::string system_content;
        std::string user_content;
    };

private:
    Memory& memory;
    RAGPipeline& rag;
    PromptConfig config;

public:
    // Overloaded constructors
    PromptFactory(Memory& mem, RAGPipeline& r);  
    PromptFactory(Memory& mem, RAGPipeline& r, const PromptConfig& cfg);

    void setConfig(const PromptConfig& cfg) { config = cfg; }
    PromptConfig getConfig() const { return config; }

    std::string buildConversationPrompt(const std::string& user_input,
                                        bool useExtendedSummary = false,
                                        Thoth::ConversationPromptMetrics* metrics = nullptr);

    /** Unified chat prompt: RAG context + section-protected conversation assembly. */
    std::string buildChatPrompt(const std::string& user_input,
                                const std::string& ragContext,
                                bool useExtendedSummary,
                                const ConversationBuildOptions& options,
                                Thoth::ConversationPromptMetrics* metrics = nullptr);

    /**
     * Phase A — same retrieval/budget inputs as buildChatPrompt; emits system + user messages only.
     * System: rules + system prompt (+ tools/memory when included by assembly).
     * User: RAG block + query (+ flattened history when enabled).
     */
    ChatRolePrompt buildChatRolePrompt(const std::string& user_input,
                                       const std::string& ragContext,
                                       bool useExtendedSummary,
                                       const ConversationBuildOptions& options,
                                       Thoth::ConversationPromptMetrics* metrics = nullptr);

    /**
     * Prior session turns for chat/completions (content only; user/assistant roles).
     * Excludes the current turn — memory is read before the active user message is stored.
     */
    std::vector<std::pair<std::string, std::string>> getPriorChatTurnMessages() const;

    std::string buildRagQueryPrompt(const std::string& query);

    /**
     * @param continuation_core_context Slice C mandatory brief. Empty = none.
     *        Delivered as protected core (not optional experience). If non-empty
     *        and core cannot hold it, metrics.continuation_context_undeliverable
     *        is set and the returned prompt must not be used for silent planning.
     */
    /**
     * @param tool_policy Stage 4a: EvaluateOnly swaps in evaluate-capable plan rules/schema.
     *        None preserves production RETRIEVAL/LLM-only templates (default).
     * @param allow_operand_binding Stage 4b.1: when EvaluateOnly, advertise framework_op refs.
     * @param allow_intent_scaffold Stage 2: when EvaluateOnly, ask for Bid envelope only
     *        (no plan topology). Revision prompts ignore this flag.
     */
    std::string buildPlanPrompt(const std::string& goal,
                                const std::string& strategy_context,
                                const std::string& past_experience,
                                Thoth::PlannerPromptMetrics* metrics = nullptr,
                                const std::string& continuation_core_context = "",
                                const std::string& predecessor_lineage_context = "",
                                Thoth::ToolPlanPolicy tool_policy = Thoth::ToolPlanPolicy::None,
                                bool allow_operand_binding = false,
                                bool allow_intent_scaffold = false);

    std::string buildRevisionPrompt(const std::string& goal,
                                    const std::string& existing_plan_json,
                                    const std::string& failed_step_result_json,
                                    Thoth::PlannerPromptMetrics* metrics = nullptr,
                                    Thoth::ToolPlanPolicy tool_policy = Thoth::ToolPlanPolicy::None,
                                    bool allow_operand_binding = false);

    /** Writes bundled plan templates into agent_workspace when missing. */
    static void ensureDefaultTemplatesExist();

private:
    std::string assembleConversationSections(const std::string& user_input,
                                             bool useExtendedSummary,
                                             const ConversationBuildOptions& options,
                                             std::size_t budget,
                                             Thoth::ConversationPromptMetrics* metrics);
    std::string fitRagContextToBudget(const std::string& ragContext, std::size_t maxChars);
    std::string truncateToLimit(const std::string& input, size_t maxLen) const;
    std::string loadTemplate(const std::string& filename, const std::string& defaultValue);
    std::string applySubstitutions(std::string templateStr, const std::unordered_map<std::string, std::string>& subs);
    
    std::string getToolList();
    std::string getMemoryContext(bool useExtendedSummary);
    std::string getConversationHistory();
};

