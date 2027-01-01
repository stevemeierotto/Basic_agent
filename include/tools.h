/*
 * Copyright (c) 2025 Steve Meierotto
 * 
 * basic_agent - AI Agent with Memory and RAG Capabilities
 * 
 * Licensed under the MIT License
 * See LICENSE file in the project root for full license text
 */

#pragma once

#include "fact_store.h"
#include "itool.h"

class Config;
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

/**
 * Runtime grant for confirmation-required tools.
 * Model/plan JSON `confirmed` is never a grant.
 */
enum class ToolExecutionGrant {
    None = 0,
    Operator = 1
};

/**
 * @brief Global registry for all tools in the Thoth agent system.
 * Implemented according to TOOLS.md v1.0
 */
class ToolRegistry {
public:
    ToolRegistry();

    /**
     * @brief Registers a tool in the global registry.
     * Throws an error if a tool with the same name already exists.
     */
    void registerTool(std::unique_ptr<ITool> tool);

    /**
     * @brief Initializes tools that require external dependencies (like FactStore and LLM).
     */
    void initialize(std::shared_ptr<Thoth::FactStore> factStore, class LLMInterface* llm);

    /**
     * @brief Binds runtime config to tools that enforce security flags (e.g. allow_shell_exec).
     */
    void setConfig(Config* cfg);

    /**
     * @brief Updates the registry-level config pointer used for enable_tools.
     * Does not re-register tools. Used by chat and executive dispatch so
     * enable_tools is enforced without overwriting test probes.
     */
    void bindRuntimeConfig(Config* cfg);

    /**
     * @brief Executes a tool by name with the given JSON input.
     * Confirmation-required tools run only with ToolExecutionGrant::Operator.
     * JSON `confirmed` is ignored.
     */
    nlohmann::json executeTool(const std::string& name,
                               const nlohmann::json& input,
                               ToolExecutionGrant grant = ToolExecutionGrant::None) const;

    /**
     * @brief True when the named tool exists and requires operator confirmation.
     */
    bool toolRequiresConfirmation(const std::string& name) const;

    /**
     * @brief Returns a list of all registered tools.
     */
    std::vector<const ITool*> getAvailableTools() const;

    /**
     * @brief Tools safe to advertise in chat prompts and capability lists.
     * Excludes Stage-1 `evaluate` (registered for execution; not planner/chat-selected).
     */
    std::vector<const ITool*> getPromptAdvertisedTools() const;

    /**
     * @brief Whether a tool name may appear in prompts / capability advertising.
     */
    static bool isPromptAdvertised(const std::string& name);

    /**
     * @brief Singleton instance of the ToolRegistry.
     */
    static ToolRegistry& instance();

private:
    std::unordered_map<std::string, std::unique_ptr<ITool>> tools_;
    mutable std::mutex mutex_;
    Config* config_ = nullptr;
    std::shared_ptr<Thoth::FactStore> fact_store_;
};
