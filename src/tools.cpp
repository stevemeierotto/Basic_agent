#include "tools.h"
#include "config.h"
#include "../include/fixed_evidence_containment.h"
#include "evaluate_tool.h"
#include "gmail_read_labels_tool.h"
#include "summarize_text_tool.h"
#include "project_analyze_tool.h"
#include "run_tests_tool.h"
#include "code_modify_tool.h"
#include "web_scrape_tool.h"
#include "self_correct_tool.h"
#include "gmail_read_messages_tool.h"
#include "store_fact_tool.h"
#include "fact_store.h"
#include "llm_interface.h"
#include <iostream>

ToolRegistry::ToolRegistry() {
    registerTool(std::make_unique<SummarizeTextTool>());
    registerTool(std::make_unique<GmailReadLabelsTool>());
    registerTool(std::make_unique<ProjectAnalyzeTool>());
    registerTool(std::make_unique<RunTestsTool>());
    registerTool(std::make_unique<CodeModifyTool>());
    registerTool(std::make_unique<WebScrapeTool>());
    registerTool(std::make_unique<GmailReadMessagesTool>());
    // Stage 1: registered for ToolRegistry execution; not prompt-advertised (see isPromptAdvertised).
    registerTool(std::make_unique<EvaluateTool>());
}

void ToolRegistry::initialize(std::shared_ptr<Thoth::FactStore> factStore, class LLMInterface* llm) {
    if (factStore) {
        fact_store_ = factStore;
        registerTool(std::make_unique<StoreFactTool>(*factStore, config_));
    }
    if (llm) {
        registerTool(std::make_unique<SelfCorrectTool>(*llm));
    }
}

void ToolRegistry::bindRuntimeConfig(Config* cfg) {
    std::lock_guard<std::mutex> lock(mutex_);
    config_ = cfg;
}

void ToolRegistry::setConfig(Config* cfg) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        config_ = cfg;
    }
    registerTool(std::make_unique<RunTestsTool>(cfg));
    registerTool(std::make_unique<CodeModifyTool>(cfg));
    registerTool(std::make_unique<WebScrapeTool>(cfg));
    registerTool(std::make_unique<ProjectAnalyzeTool>(cfg));
    registerTool(std::make_unique<GmailReadLabelsTool>(cfg));
    registerTool(std::make_unique<GmailReadMessagesTool>(cfg));
    if (fact_store_) {
        registerTool(std::make_unique<StoreFactTool>(*fact_store_, cfg));
    }
}

void ToolRegistry::registerTool(std::unique_ptr<ITool> tool) {
    if (!tool) return;
    
    std::string toolName = tool->name();
    std::lock_guard<std::mutex> lock(mutex_);
    
    // In v1.0, we allow overwriting to support test re-initialization
    tools_[toolName] = std::move(tool);
}

nlohmann::json ToolRegistry::executeTool(const std::string& name,
                                        const nlohmann::json& input,
                                        ToolExecutionGrant grant) const {
    if (Thoth::FixedEvidenceContainment::enabled()) {
        return {
            {"status", "error"},
            {"error_message", "fixed_evidence_containment"},
            {"tool", name}
        };
    }

    std::lock_guard<std::mutex> lock(mutex_);
    if (!config_ || !config_->enable_tools) {
        return {
            {"status", "error"},
            {"error_message", "Tools are disabled. Set enable_tools to true in config.json to enable tool execution."},
            {"tool", name}
        };
    }

    auto it = tools_.find(name);
    if (it == tools_.end()) {
        return {
            {"status", "error"},
            {"error_message", "Tool not found: " + name}
        };
    }

    const ITool* tool = it->second.get();
    if (tool->requires_confirmation() && grant != ToolExecutionGrant::Operator) {
        return {
            {"status", "error"},
            {"data", {{"requires_confirmation", true}}},
            {"error_message", "Tool requires operator confirmation."},
            {"tool", name}
        };
    }

    return tool->execute(input);
}

bool ToolRegistry::toolRequiresConfirmation(const std::string& name) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = tools_.find(name);
    if (it == tools_.end()) {
        return false;
    }
    return it->second->requires_confirmation();
}

std::vector<const ITool*> ToolRegistry::getAvailableTools() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<const ITool*> available;
    available.reserve(tools_.size());

    for (const auto& [_, tool] : tools_) {
        available.push_back(tool.get());
    }

    return available;
}

bool ToolRegistry::isPromptAdvertised(const std::string& name) {
    // evaluate: registered for execution; excluded from chat / Slice C capability lists.
    // Stage 4a planner advertising is gated via EvaluateOnly plan templates, not this list.
    return name != EvaluateTool::kName;
}

std::vector<const ITool*> ToolRegistry::getPromptAdvertisedTools() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<const ITool*> advertised;
    advertised.reserve(tools_.size());

    for (const auto& [name, tool] : tools_) {
        if (isPromptAdvertised(name)) {
            advertised.push_back(tool.get());
        }
    }

    return advertised;
}

ToolRegistry& ToolRegistry::instance() {
    static ToolRegistry registry;
    return registry;
}
