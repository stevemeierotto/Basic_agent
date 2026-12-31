/*
 * Copyright (c) 2025 Steve Meierotto
 *
 * Thoth — web_scrape tool implementation
 *
 * Licensed under the MIT License (see LICENSE in project root)
 */

#include "../include/web_scrape_tool.h"
#include "../include/config.h"
#include "../include/web_scrape_policy.h"

#include <algorithm>
#include <cstdlib>
#include <regex>

namespace {

nlohmann::json scrapeError(const std::string& message) {
    return {
        {"status", "error"},
        {"data", nlohmann::json::object()},
        {"error_message", message}
    };
}

bool mockScrapeEnabled() {
    const char* mock_env = std::getenv("THOTH_MOCK_SCRAPE");
    return mock_env && std::string(mock_env) == "true";
}

int remainingMs(const std::chrono::steady_clock::time_point& start,
                const Thoth::WebScrape::ClockFn& clock) {
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        clock() - start);
    const int remaining = Thoth::WebScrape::kOperationDeadlineMs -
                          static_cast<int>(elapsed.count());
    return remaining;
}

bool isRedirectStatus(long status) {
    return status == 301 || status == 302 || status == 303 || status == 307 ||
           status == 308;
}

}  // namespace

WebScrapeTool::WebScrapeTool(Config* config) : config_(config) {}

nlohmann::json WebScrapeTool::input_schema() const {
    return {
        {"type", "object"},
        {"properties", {
            {"url", {{"type", "string"}, {"description", "The URL of the web page to scrape."}}}
        }},
        {"required", {"url"}},
        {"additionalProperties", false}
    };
}

bool WebScrapeTool::requires_confirmation() const {
    return false;
}

std::string WebScrapeTool::cleanHtml(const std::string& html) const {
    std::string text = std::regex_replace(html, std::regex(R"(<(script|style)[^>]*>[\s\S]*?</\1>)"), " ");
    text = std::regex_replace(text, std::regex(R"(<[^>]*>)"), " ");
    text = std::regex_replace(text, std::regex(R"(&nbsp;)"), " ");
    text = std::regex_replace(text, std::regex(R"(&amp;)"), "&");
    text = std::regex_replace(text, std::regex(R"(&lt;)"), "<");
    text = std::regex_replace(text, std::regex(R"(&gt;)"), ">");
    text = std::regex_replace(text, std::regex(R"(\s+)"), " ");

    const auto first = text.find_first_not_of(' ');
    if (std::string::npos == first) return "";
    const auto last = text.find_last_not_of(' ');
    return text.substr(first, (last - first + 1));
}

nlohmann::json WebScrapeTool::execute(const nlohmann::json& input) const {
    if (!config_ || !config_->allow_web || !config_->allow_network) {
        return scrapeError(
            "Web access is disabled. Set allow_web and allow_network to true in config.json to enable this operation.");
    }
    if (!input.contains("url") || !input["url"].is_string()) {
        return scrapeError("Missing or invalid url.");
    }

    const auto clock = Thoth::WebScrape::activeClock();
    const auto dns = Thoth::WebScrape::activeDns();
    const auto http = Thoth::WebScrape::activeHttp();
    const auto started = clock();

    std::string current_url = input["url"].get<std::string>();
    std::string original_url = current_url;
    int redirects = 0;

    while (true) {
        const int remaining = remainingMs(started, clock);
        if (remaining <= 0) {
            return scrapeError("web_scrape deadline exceeded");
        }

        Thoth::WebScrape::ParsedUrl parsed;
        std::string error;
        if (!Thoth::WebScrape::parseHttpUrl(current_url, parsed, error)) {
            return scrapeError(error);
        }

        const auto resolved = dns(parsed.host, parsed.port, remaining);
        if (!resolved.ok) {
            return scrapeError(resolved.error.empty() ? "DNS resolution failed" : resolved.error);
        }
        if (remainingMs(started, clock) <= 0) {
            return scrapeError("web_scrape deadline exceeded");
        }
        if (!Thoth::WebScrape::addressesArePublic(resolved.addresses, error)) {
            return scrapeError(error);
        }

        if (mockScrapeEnabled()) {
            const std::string content =
                "Thoth is an experimental AI agent architecture designed for experience-guided reasoning. It uses a parallel execution engine and a hybrid memory model.";
            return {
                {"status", "success"},
                {"data", {
                    {"url", original_url},
                    {"content", content},
                    {"length", content.length()}
                }},
                {"error_message", nullptr}
            };
        }

        const int fetch_remaining = remainingMs(started, clock);
        if (fetch_remaining <= 0) {
            return scrapeError("web_scrape deadline exceeded");
        }

        Thoth::WebScrape::HttpRequest request;
        request.url = current_url;
        request.host = parsed.host;
        request.port = parsed.port;
        request.pinned_addresses = resolved.addresses;
        request.timeout_ms = fetch_remaining;
        request.connect_timeout_ms = std::min(Thoth::WebScrape::kConnectTimeoutMs, fetch_remaining);
        request.disable_proxy = true;
        request.max_body_bytes = Thoth::WebScrape::kMaxBodyBytes;

        const auto response = http(request);
        if (response.body_too_large) {
            return scrapeError("Response body exceeds size limit");
        }
        if (response.timed_out || remainingMs(started, clock) <= 0) {
            return scrapeError("web_scrape deadline exceeded");
        }
        if (!response.ok) {
            return scrapeError(response.error.empty() ? "HTTP fetch failed" : response.error);
        }

        if (isRedirectStatus(response.status)) {
            if (redirects >= Thoth::WebScrape::kMaxRedirects) {
                return scrapeError("Too many redirects");
            }
            std::string next_url;
            if (!Thoth::WebScrape::resolveRedirectUrl(
                    current_url, response.location, next_url, error)) {
                return scrapeError(error);
            }
            current_url = next_url;
            ++redirects;
            continue;
        }

        if (response.status != 200) {
            return scrapeError("HTTP error: " + std::to_string(response.status));
        }

        const std::string cleaned = cleanHtml(response.body);
        return {
            {"status", "success"},
            {"data", {
                {"url", original_url},
                {"content", cleaned},
                {"length", cleaned.length()}
            }},
            {"error_message", nullptr}
        };
    }
}
