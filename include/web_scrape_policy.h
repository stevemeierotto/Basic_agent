/*
 * Copyright (c) 2026 Steve Meierotto
 *
 * Thoth — web_scrape destination policy
 *
 * Licensed under the MIT License (see LICENSE in project root)
 */
#ifndef THOTH_WEB_SCRAPE_POLICY_H
#define THOTH_WEB_SCRAPE_POLICY_H

#include <chrono>
#include <cstddef>
#include <functional>
#include <string>
#include <vector>

namespace Thoth {
namespace WebScrape {

inline constexpr int kOperationDeadlineMs = 10000;
inline constexpr int kConnectTimeoutMs = 5000;
inline constexpr int kMaxRedirects = 3;
inline constexpr std::size_t kMaxBodyBytes = 1024 * 1024;

struct ParsedUrl {
    std::string url;
    std::string scheme;
    std::string host;
    int port = 0;
};

struct DnsResult {
    bool ok = false;
    std::string error;
    std::vector<std::string> addresses;
};

struct HttpRequest {
    std::string url;
    std::string host;
    int port = 0;
    std::vector<std::string> pinned_addresses;
    int timeout_ms = 0;
    int connect_timeout_ms = 0;
    bool disable_proxy = true;
    std::size_t max_body_bytes = kMaxBodyBytes;
};

struct HttpResponse {
    bool ok = false;
    bool timed_out = false;
    bool body_too_large = false;
    long status = 0;
    std::string body;
    std::string location;
    std::string error;
};

using ClockFn = std::function<std::chrono::steady_clock::time_point()>;
using DnsFn = std::function<DnsResult(const std::string& host, int port, int timeout_ms)>;
using HttpFn = std::function<HttpResponse(const HttpRequest&)>;

bool isPublicIpAddress(const std::string& address);
bool hostLooksInternal(const std::string& host);
bool parseHttpUrl(const std::string& url, ParsedUrl& out, std::string& error);
bool resolveRedirectUrl(const std::string& current_url,
                        const std::string& location,
                        std::string& next_url,
                        std::string& error);
bool addressesArePublic(const std::vector<std::string>& addresses, std::string& error);
std::string curlResolveEntry(const ParsedUrl& url, const std::vector<std::string>& addresses);
bool appendCappedBody(std::string& buffer,
                      const char* data,
                      std::size_t length,
                      std::size_t max_bytes);

DnsResult defaultResolve(const std::string& host, int port, int timeout_ms);
HttpResponse defaultFetch(const HttpRequest& request);

void setTestHooks(DnsFn dns, HttpFn http, ClockFn clock);
void clearTestHooks();
DnsFn activeDns();
HttpFn activeHttp();
ClockFn activeClock();

}  // namespace WebScrape
}  // namespace Thoth

#endif
