/*
 * Copyright (c) 2026 Steve Meierotto
 *
 * Thoth — web_scrape destination policy
 *
 * Licensed under the MIT License (see LICENSE in project root)
 */

#include "web_scrape_policy.h"

#include <curl/curl.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstring>
#include <future>
#include <mutex>
#include <sstream>
#include <thread>

#include <arpa/inet.h>
#include <netdb.h>
#include <sys/socket.h>

namespace Thoth {
namespace WebScrape {
namespace {

std::mutex g_hooks_mutex;
DnsFn g_dns;
HttpFn g_http;
ClockFn g_clock;

std::string toLower(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char ch) {
        return static_cast<char>(std::tolower(ch));
    });
    return value;
}

std::string stripBrackets(std::string host) {
    if (host.size() >= 2 && host.front() == '[' && host.back() == ']') {
        return host.substr(1, host.size() - 2);
    }
    return host;
}

bool parseIpv4(const std::string& address, unsigned char out[4]) {
    return inet_pton(AF_INET, address.c_str(), out) == 1;
}

bool parseIpv6(const std::string& address, unsigned char out[16]) {
    return inet_pton(AF_INET6, address.c_str(), out) == 1;
}

bool ipv4IsPublic(const unsigned char b[4]) {
    if (b[0] == 0) return false;                          // 0.0.0.0/8
    if (b[0] == 10) return false;                         // 10.0.0.0/8
    if (b[0] == 127) return false;                        // 127.0.0.0/8
    if (b[0] == 169 && b[1] == 254) return false;         // 169.254.0.0/16
    if (b[0] == 172 && b[1] >= 16 && b[1] <= 31) return false;
    if (b[0] == 192 && b[1] == 168) return false;
    if (b[0] == 100 && b[1] >= 64 && b[1] <= 127) return false;  // CGNAT
    if (b[0] == 192 && b[1] == 0 && b[2] == 0) return false;
    if (b[0] >= 224) return false;                        // multicast + reserved
    if (b[0] == 255 && b[1] == 255 && b[2] == 255 && b[3] == 255) return false;
    return true;
}

bool ipv6IsPublic(const unsigned char b[16]) {
    bool first_ten_zero = true;
    for (int i = 0; i < 10; ++i) {
        if (b[i] != 0) {
            first_ten_zero = false;
            break;
        }
    }
    const bool mapped = first_ten_zero && b[10] == 0xff && b[11] == 0xff;
    const bool compatible = first_ten_zero && b[10] == 0 && b[11] == 0;
    if (mapped || compatible) {
        return ipv4IsPublic(b + 12);
    }

    bool all_zero = true;
    for (int i = 0; i < 16; ++i) {
        if (b[i] != 0) {
            all_zero = false;
            break;
        }
    }
    if (all_zero) return false;  // ::
    bool loopback = true;
    for (int i = 0; i < 15; ++i) {
        if (b[i] != 0) {
            loopback = false;
            break;
        }
    }
    if (loopback && b[15] == 1) return false;  // ::1
    if ((b[0] & 0xfe) == 0xfc) return false;   // fc00::/7 unique local
    if (b[0] == 0xfe && (b[1] & 0xc0) == 0x80) return false;  // fe80::/10
    if (b[0] == 0xfe && (b[1] & 0xc0) == 0xc0) return false;  // fec0::/10
    if (b[0] == 0xff) return false;            // multicast
    return true;
}

std::string curlPart(CURLU* handle, CURLUPart part) {
    char* value = nullptr;
    const CURLUcode rc = curl_url_get(handle, part, &value, 0);
    if (rc != CURLUE_OK || value == nullptr) {
        return {};
    }
    std::string out(value);
    curl_free(value);
    return out;
}

struct CurlBuffer {
    std::string body;
    std::string location;
    std::size_t max_bytes = kMaxBodyBytes;
    bool too_large = false;
};

size_t writeBody(char* ptr, size_t size, size_t nmemb, void* userdata) {
    auto* buffer = static_cast<CurlBuffer*>(userdata);
    const std::size_t length = size * nmemb;
    if (!appendCappedBody(buffer->body, ptr, length, buffer->max_bytes)) {
        buffer->too_large = true;
        return 0;
    }
    return length;
}

size_t writeHeader(char* ptr, size_t size, size_t nmemb, void* userdata) {
    auto* buffer = static_cast<CurlBuffer*>(userdata);
    const std::size_t length = size * nmemb;
    std::string line(ptr, length);
    const auto colon = line.find(':');
    if (colon != std::string::npos) {
        const std::string name = toLower(line.substr(0, colon));
        if (name == "location") {
            std::string value = line.substr(colon + 1);
            while (!value.empty() && (value.front() == ' ' || value.front() == '\t')) {
                value.erase(value.begin());
            }
            while (!value.empty() &&
                   (value.back() == '\r' || value.back() == '\n' || value.back() == ' ')) {
                value.pop_back();
            }
            buffer->location = value;
        }
    }
    return length;
}

DnsResult resolveOnce(const std::string& host, int port) {
    DnsResult result;
    addrinfo hints{};
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_family = AF_UNSPEC;
    addrinfo* info = nullptr;
    const std::string service = std::to_string(port);
    const int rc = getaddrinfo(host.c_str(), service.c_str(), &hints, &info);
    if (rc != 0 || info == nullptr) {
        result.error = "DNS resolution failed";
        return result;
    }
    for (addrinfo* current = info; current != nullptr; current = current->ai_next) {
        char text[INET6_ADDRSTRLEN] = {};
        void* addr = nullptr;
        if (current->ai_family == AF_INET) {
            addr = &reinterpret_cast<sockaddr_in*>(current->ai_addr)->sin_addr;
        } else if (current->ai_family == AF_INET6) {
            addr = &reinterpret_cast<sockaddr_in6*>(current->ai_addr)->sin6_addr;
        }
        if (addr != nullptr &&
            inet_ntop(current->ai_family, addr, text, sizeof(text)) != nullptr) {
            const std::string address(text);
            if (std::find(result.addresses.begin(), result.addresses.end(), address) ==
                result.addresses.end()) {
                result.addresses.push_back(address);
            }
        }
    }
    freeaddrinfo(info);
    if (result.addresses.empty()) {
        result.error = "DNS resolution returned no addresses";
        return result;
    }
    result.ok = true;
    return result;
}

}  // namespace

bool isPublicIpAddress(const std::string& address) {
    unsigned char v4[4] = {};
    if (parseIpv4(address, v4)) {
        return ipv4IsPublic(v4);
    }
    unsigned char v6[16] = {};
    if (parseIpv6(stripBrackets(address), v6)) {
        return ipv6IsPublic(v6);
    }
    return false;
}

bool hostLooksInternal(const std::string& host) {
    const std::string lowered = toLower(stripBrackets(host));
    if (lowered.empty()) return true;
    if (lowered == "localhost" || lowered == "localhost.") return true;
    if (lowered.size() > 10 && lowered.compare(lowered.size() - 10, 10, ".localhost") == 0) {
        return true;
    }
    unsigned char v4[4] = {};
    unsigned char v6[16] = {};
    if (parseIpv4(lowered, v4) || parseIpv6(lowered, v6)) {
        return !isPublicIpAddress(lowered);
    }
    return false;
}

bool parseHttpUrl(const std::string& url, ParsedUrl& out, std::string& error) {
    out = ParsedUrl{};
    if (url.empty()) {
        error = "URL is empty";
        return false;
    }
    CURLU* handle = curl_url();
    if (handle == nullptr) {
        error = "URL parser unavailable";
        return false;
    }
    if (curl_url_set(handle, CURLUPART_URL, url.c_str(), 0) != CURLUE_OK) {
        curl_url_cleanup(handle);
        error = "URL is invalid";
        return false;
    }
    out.scheme = toLower(curlPart(handle, CURLUPART_SCHEME));
    out.host = stripBrackets(curlPart(handle, CURLUPART_HOST));
    const std::string user = curlPart(handle, CURLUPART_USER);
    const std::string password = curlPart(handle, CURLUPART_PASSWORD);
    const std::string port_text = curlPart(handle, CURLUPART_PORT);
    curl_url_cleanup(handle);

    if (out.scheme != "http" && out.scheme != "https") {
        error = "URL scheme is not allowed";
        return false;
    }
    if (!user.empty() || !password.empty()) {
        error = "URL userinfo is not allowed";
        return false;
    }
    if (out.host.empty()) {
        error = "URL host is missing";
        return false;
    }
    if (hostLooksInternal(out.host)) {
        error = "URL host is not a public destination";
        return false;
    }
    if (port_text.empty()) {
        out.port = (out.scheme == "https") ? 443 : 80;
    } else {
        try {
            out.port = std::stoi(port_text);
        } catch (...) {
            error = "URL port is invalid";
            return false;
        }
        if (out.port <= 0 || out.port > 65535) {
            error = "URL port is invalid";
            return false;
        }
    }
    out.url = url;
    return true;
}

bool resolveRedirectUrl(const std::string& current_url,
                        const std::string& location,
                        std::string& next_url,
                        std::string& error) {
    if (location.empty()) {
        error = "Redirect location is missing";
        return false;
    }
    CURLU* handle = curl_url();
    if (handle == nullptr) {
        error = "URL parser unavailable";
        return false;
    }
    if (curl_url_set(handle, CURLUPART_URL, current_url.c_str(), 0) != CURLUE_OK) {
        curl_url_cleanup(handle);
        error = "Current URL is invalid";
        return false;
    }
    if (curl_url_set(handle, CURLUPART_URL, location.c_str(), 0) != CURLUE_OK) {
        curl_url_cleanup(handle);
        error = "Redirect location is invalid";
        return false;
    }
    char* combined = nullptr;
    if (curl_url_get(handle, CURLUPART_URL, &combined, 0) != CURLUE_OK || combined == nullptr) {
        curl_url_cleanup(handle);
        error = "Redirect location is invalid";
        return false;
    }
    next_url = combined;
    curl_free(combined);
    curl_url_cleanup(handle);
    ParsedUrl parsed;
    return parseHttpUrl(next_url, parsed, error);
}

bool addressesArePublic(const std::vector<std::string>& addresses, std::string& error) {
    if (addresses.empty()) {
        error = "DNS resolution returned no addresses";
        return false;
    }
    for (const auto& address : addresses) {
        if (!isPublicIpAddress(address)) {
            error = "Resolved address is not a public destination";
            return false;
        }
    }
    return true;
}

std::string curlResolveEntry(const ParsedUrl& url, const std::vector<std::string>& addresses) {
    std::ostringstream out;
    out << url.host << ':' << url.port << ':';
    for (std::size_t i = 0; i < addresses.size(); ++i) {
        if (i != 0) out << ',';
        unsigned char v6[16] = {};
        if (parseIpv6(addresses[i], v6)) {
            out << '[' << addresses[i] << ']';
        } else {
            out << addresses[i];
        }
    }
    return out.str();
}

bool appendCappedBody(std::string& buffer,
                      const char* data,
                      std::size_t length,
                      std::size_t max_bytes) {
    if (buffer.size() > max_bytes || length > max_bytes - buffer.size()) {
        return false;
    }
    buffer.append(data, length);
    return true;
}

DnsResult defaultResolve(const std::string& host, int port, int timeout_ms) {
    DnsResult result;
    if (timeout_ms <= 0) {
        result.error = "web_scrape deadline exceeded";
        return result;
    }
    unsigned char v4[4] = {};
    unsigned char v6[16] = {};
    if (parseIpv4(host, v4) || parseIpv6(host, v6)) {
        result.ok = true;
        result.addresses.push_back(host);
        return result;
    }

    auto promise = std::make_shared<std::promise<DnsResult>>();
    auto future = promise->get_future();
    std::thread([host, port, promise]() {
        promise->set_value(resolveOnce(host, port));
    }).detach();
    if (future.wait_for(std::chrono::milliseconds(timeout_ms)) != std::future_status::ready) {
        result.error = "DNS resolution timed out";
        return result;
    }
    return future.get();
}

HttpResponse defaultFetch(const HttpRequest& request) {
    HttpResponse response;
    if (request.timeout_ms <= 0) {
        response.timed_out = true;
        response.error = "web_scrape deadline exceeded";
        return response;
    }
    CURL* curl = curl_easy_init();
    if (curl == nullptr) {
        response.error = "Failed to initialize CURL.";
        return response;
    }

    CurlBuffer buffer;
    buffer.max_bytes = request.max_body_bytes;
    curl_slist* resolve = nullptr;
    const ParsedUrl parsed{request.url, {}, request.host, request.port};
    const std::string resolve_entry = curlResolveEntry(parsed, request.pinned_addresses);
    resolve = curl_slist_append(resolve, resolve_entry.c_str());

    curl_easy_setopt(curl, CURLOPT_URL, request.url.c_str());
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, writeBody);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &buffer);
    curl_easy_setopt(curl, CURLOPT_HEADERFUNCTION, writeHeader);
    curl_easy_setopt(curl, CURLOPT_HEADERDATA, &buffer);
    curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 0L);
    curl_easy_setopt(curl, CURLOPT_USERAGENT, "ThothAgent/1.0");
    curl_easy_setopt(curl, CURLOPT_TIMEOUT_MS, static_cast<long>(request.timeout_ms));
    curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT_MS,
                     static_cast<long>(request.connect_timeout_ms));
    curl_easy_setopt(curl, CURLOPT_PROTOCOLS_STR, "http,https");
    curl_easy_setopt(curl, CURLOPT_REDIR_PROTOCOLS_STR, "http,https");
    curl_easy_setopt(curl, CURLOPT_RESOLVE, resolve);
    curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);
    if (request.disable_proxy) {
        curl_easy_setopt(curl, CURLOPT_PROXY, "");
        curl_easy_setopt(curl, CURLOPT_NOPROXY, "*");
    }

    const CURLcode rc = curl_easy_perform(curl);
    long status = 0;
    if (rc == CURLE_OK || rc == CURLE_WRITE_ERROR) {
        curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &status);
    }
    curl_slist_free_all(resolve);
    curl_easy_cleanup(curl);

    response.status = status;
    response.body = std::move(buffer.body);
    response.location = std::move(buffer.location);
    if (buffer.too_large) {
        response.body_too_large = true;
        response.error = "Response body exceeds size limit";
        return response;
    }
    if (rc == CURLE_OPERATION_TIMEDOUT) {
        response.timed_out = true;
        response.error = "web_scrape deadline exceeded";
        return response;
    }
    if (rc != CURLE_OK) {
        response.error = std::string("CURL error: ") + curl_easy_strerror(rc);
        return response;
    }
    response.ok = true;
    return response;
}

void setTestHooks(DnsFn dns, HttpFn http, ClockFn clock) {
    std::lock_guard<std::mutex> lock(g_hooks_mutex);
    g_dns = std::move(dns);
    g_http = std::move(http);
    g_clock = std::move(clock);
}

void clearTestHooks() {
    std::lock_guard<std::mutex> lock(g_hooks_mutex);
    g_dns = nullptr;
    g_http = nullptr;
    g_clock = nullptr;
}

DnsFn activeDns() {
    std::lock_guard<std::mutex> lock(g_hooks_mutex);
    return g_dns ? g_dns : DnsFn(defaultResolve);
}

HttpFn activeHttp() {
    std::lock_guard<std::mutex> lock(g_hooks_mutex);
    return g_http ? g_http : HttpFn(defaultFetch);
}

ClockFn activeClock() {
    std::lock_guard<std::mutex> lock(g_hooks_mutex);
    if (g_clock) return g_clock;
    return []() { return std::chrono::steady_clock::now(); };
}

}  // namespace WebScrape
}  // namespace Thoth
