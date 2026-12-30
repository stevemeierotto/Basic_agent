#include "../include/embedding_engine.h"
#include "../include/config.h"
#include "../include/embedding_call.h"
#include "../include/embedding_call_log.h"
#include "../include/inference_client.h"
#include "../include/inference_endpoint.h"
#include "../include/utf8_text.h"
#include <iostream>
#include <cmath>
#include <numeric>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <stdexcept>

namespace {

bool embedStrictModeEnabled() {
    const char* strict = std::getenv("THOTH_EMBED_STRICT");
    return strict && (std::string(strict) == "1" || std::string(strict) == "true");
}

void logEmbedFailure(const Thoth::InferenceClient* client,
                     const std::string& context,
                     const std::string& error) {
    std::cerr << "[EmbeddingEngine] ";
    if (client) {
        std::cerr << client->backendName() << ' ';
    }
    std::cerr << "embed failed (" << context << ')';
    if (!error.empty()) {
        std::cerr << ": " << error;
    }
    std::cerr << '\n';
}

bool batchOutputUsable(const Thoth::InferenceEmbedResult& embedded,
                       std::size_t input_count,
                       int expected_dim) {
    if (!embedded.ok || embedded.embeddings.size() != input_count) {
        return false;
    }
    for (const auto& vec : embedded.embeddings) {
        if (static_cast<int>(vec.size()) != expected_dim) {
            return false;
        }
    }
    return true;
}

bool singleOutputUsable(const Thoth::InferenceEmbedResult& embedded, int expected_dim) {
    return embedded.ok && !embedded.embeddings.empty()
           && static_cast<int>(embedded.embeddings.front().size()) == expected_dim;
}

void recordProviderEmbedRequest(int input_count,
                                const Thoth::InferenceEmbedResult& embedded,
                                std::int64_t elapsed_ms,
                                bool output_usable,
                                bool fallback_used) {
    try {
        Thoth::EmbeddingRequestRecord record;
        record.request_id = Thoth::makeEmbeddingRequestId();
        record.input_count = input_count;
        record.provider_ok = embedded.ok;
        record.provider_error = embedded.error;
        record.elapsed_ms = elapsed_ms;
        record.output_usable = output_usable;
        record.fallback_used = fallback_used;
        record.method = "External";
        record.owner = Thoth::currentEmbeddingOwner();
        (void)Thoth::EmbeddingCallLog::append(record);
    } catch (...) {
        // Telemetry must not change embedding results or fallback.
    }
}

} // namespace

void EmbeddingEngine::ensureInferenceClientUnlocked() {
    if (inference_client_) {
        return;
    }
    const auto endpoints = config ? Thoth::resolveInferenceEndpoints(*config)
                                  : Thoth::resolveInferenceEndpoints();
    inference_client_ = Thoth::createInferenceClient(endpoints, config);
}

void EmbeddingEngine::ensureInferenceClient() {
    std::lock_guard<std::mutex> lock(engineMutex);
    ensureInferenceClientUnlocked();
}

EmbeddingEngine::EmbeddingEngine(Method method, Config* config) 
    : method(method), config(config) {}

EmbeddingEngine::~EmbeddingEngine() = default;

void EmbeddingEngine::setMethod(Method m) {
    std::lock_guard<std::mutex> lock(engineMutex);
    method = m;
    if (m != Method::External) {
        inference_client_.reset();
    }
}

std::vector<float> EmbeddingEngine::embed(const std::string& text) {
    if (text.empty()) return {};

    Method selected;
    {
        std::lock_guard<std::mutex> lock(engineMutex);
        selected = method;
    }

    std::vector<float> vec;
    switch (selected) {
        case Method::Simple:
            vec = embedSimple(text);
            break;
        case Method::TfIdf:
            vec = embedTfIdf(text);
            break;
        case Method::WordHash:
            vec = embedWordHash(text);
            break;
        case Method::External:
            vec = embedExternal(text);
            break;
        default:
            return {};
    }

    if (vec.empty()) return {};
    return normalizeVector(std::move(vec));
}

std::vector<std::vector<float>> EmbeddingEngine::embedBatch(const std::vector<std::string>& texts) {
    if (texts.empty()) return {};

    Method selected;
    {
        std::lock_guard<std::mutex> lock(engineMutex);
        selected = method;
    }

    if (selected != Method::External) {
        std::vector<std::vector<float>> results;
        results.reserve(texts.size());
        for (const auto& t : texts) {
            results.push_back(embed(t));
        }
        return results;
    }

    Thoth::InferenceClient* client = nullptr;
    std::string model;
    try {
        std::lock_guard<std::mutex> lock(engineMutex);
        ensureInferenceClientUnlocked();
        client = inference_client_.get();
        model = getModelName();
    } catch (const std::exception& e) {
        std::cerr << "[EmbeddingEngine] Inference client unavailable: " << e.what() << '\n';
        if (embedStrictModeEnabled()) {
            throw std::runtime_error(
                std::string("External embedding client unavailable (THOTH_EMBED_STRICT=1): ")
                + e.what());
        }
        std::cerr << "[EmbeddingEngine] Falling back to local TfIdf.\n";
        std::vector<std::vector<float>> finalResults;
        for (const auto& t : texts) {
            finalResults.push_back(normalizeVector(embedTfIdf(t)));
        }
        return finalResults;
    }

    if (!client) {
        std::cerr << "[EmbeddingEngine] Inference service unreachable.\n";
        if (embedStrictModeEnabled()) {
            throw std::runtime_error(
                "External embedding client unreachable (THOTH_EMBED_STRICT=1)");
        }
        std::cerr << "[EmbeddingEngine] Falling back to local TfIdf.\n";
        std::vector<std::vector<float>> finalResults;
        for (const auto& t : texts) {
            finalResults.push_back(normalizeVector(embedTfIdf(t)));
        }
        return finalResults;
    }
    std::vector<std::vector<float>> finalResults;
    finalResults.reserve(texts.size());

    const size_t MAX_BATCH_SIZE = 10;
    const size_t MAX_CHAR_LIMIT = 8000;
    const int expected_dim = getDimension();

    for (size_t i = 0; i < texts.size(); i += MAX_BATCH_SIZE) {
        if (selected != Method::External) break;

        size_t end = std::min(i + MAX_BATCH_SIZE, texts.size());
        std::vector<std::string> microBatch;
        for (size_t j = i; j < end; ++j) {
            if (texts[j].size() > MAX_CHAR_LIMIT) {
                microBatch.push_back(Thoth::Utf8::truncatePrefix(texts[j], MAX_CHAR_LIMIT));
            } else {
                microBatch.push_back(texts[j]);
            }
        }

        Thoth::InferenceEmbedRequest request;
        request.model = model;
        request.inputs = microBatch;

        const auto started = std::chrono::steady_clock::now();
        const auto embedded = client->embed(request);
        const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                    std::chrono::steady_clock::now() - started)
                                    .count();
        const bool size_ok = embedded.ok && embedded.embeddings.size() == microBatch.size();
        const bool output_usable = batchOutputUsable(embedded, microBatch.size(), expected_dim);
        const bool fallback_used = !size_ok && !embedStrictModeEnabled();
        recordProviderEmbedRequest(static_cast<int>(microBatch.size()),
                                   embedded,
                                   elapsed_ms,
                                   output_usable,
                                   fallback_used);
        if (embedded.ok && embedded.embeddings.size() == microBatch.size()) {
            for (const auto& vec : embedded.embeddings) {
                if (static_cast<int>(vec.size()) != expected_dim) {
                    logEmbedFailure(client,
                                    "dimension_mismatch",
                                    "got " + std::to_string(vec.size()) + " expected "
                                        + std::to_string(expected_dim));
                    if (embedStrictModeEnabled()) {
                        throw std::runtime_error(
                            "External embedding dimension mismatch (THOTH_EMBED_STRICT=1)");
                    }
                    // Non-strict: do not substitute TfIdf here — empty so callers
                    // cannot treat a wrong-size vector as a valid External embedding.
                    finalResults.emplace_back();
                    continue;
                }
                finalResults.push_back(normalizeVector(vec));
            }
            continue;
        }

        std::cerr << "[EmbeddingEngine] " << client->backendName() << " embed failed";
        if (!embedded.error.empty()) {
            std::cerr << ": " << embedded.error;
        }
        std::cerr << '\n';
        if (embedStrictModeEnabled()) {
            throw std::runtime_error("External embedding failed (THOTH_EMBED_STRICT=1)");
        }
        std::cerr << "[EmbeddingEngine] Falling back micro-batch items to TfIdf.\n";
        for (const auto& text : microBatch) {
            finalResults.push_back(normalizeVector(embedTfIdf(text)));
        }
    }

    return finalResults;
}

std::vector<float> EmbeddingEngine::embedSimple(const std::string& text) {
    std::vector<float> vec;
    vec.reserve(text.size());
    for (unsigned char c : text) vec.push_back(static_cast<float>(c));
    return vec;
}

std::vector<float> EmbeddingEngine::embedTfIdf(const std::string& text) {
    std::lock_guard<std::mutex> lock(engineMutex);
    std::vector<float> vec(VOCAB_SIZE, 0.0f);
    auto tokens = tokenize(text);
    if (tokens.empty()) return vec;

    std::unordered_map<std::string, float> tf;
    for (const auto& t : tokens) tf[t] += 1.0f;

    for (const auto& [term, count] : tf) {
        size_t idx = hashToIndex(term);
        float termFreq = count / static_cast<float>(tokens.size());
        vec[idx] = termFreq * calculateIdf(term);
    }
    return vec;
}

std::vector<float> EmbeddingEngine::embedWordHash(const std::string& text) {
    std::vector<float> vec(VOCAB_SIZE, 0.0f);
    auto tokens = tokenize(text);
    for (const auto& t : tokens) {
        vec[hashToIndex(t)] += 1.0f;
    }
    return vec;
}

std::vector<float> EmbeddingEngine::embedExternal(const std::string& text) {
    Thoth::InferenceClient* client = nullptr;
    try {
        std::lock_guard<std::mutex> lock(engineMutex);
        ensureInferenceClientUnlocked();
        client = inference_client_.get();
    } catch (const std::exception& e) {
        logEmbedFailure(nullptr, "client_unavailable", e.what());
        if (embedStrictModeEnabled()) {
            return {};
        }
        return embedTfIdf(text);
    }
    if (!client) {
        logEmbedFailure(nullptr, "client_unavailable", "inference client not initialized");
        if (embedStrictModeEnabled()) {
            return {};
        }
        return embedTfIdf(text);
    }

    const size_t MAX_CHAR_LIMIT = 8000;
    std::string safeText = text;
    if (safeText.size() > MAX_CHAR_LIMIT) {
        std::cerr << "[WARN] Truncating large single-item chunk for embedding (" << safeText.size() << " chars)\n";
        safeText = Thoth::Utf8::truncatePrefix(safeText, MAX_CHAR_LIMIT);
    }

    Thoth::InferenceEmbedRequest request;
    request.model = getModelName();
    request.inputs = {safeText};

    const auto started = std::chrono::steady_clock::now();
    const auto embedded = client->embed(request);
    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::steady_clock::now() - started)
                                .count();
    const int expected_dim = getDimension();
    const bool output_usable = singleOutputUsable(embedded, expected_dim);
    const bool fallback_used = !output_usable && !embedStrictModeEnabled();
    recordProviderEmbedRequest(1, embedded, elapsed_ms, output_usable, fallback_used);
    if (embedded.ok && !embedded.embeddings.empty()) {
        const auto& vec = embedded.embeddings.front();
        if (static_cast<int>(vec.size()) != getDimension()) {
            logEmbedFailure(client,
                            "dimension_mismatch",
                            "got " + std::to_string(vec.size()) + " expected "
                                + std::to_string(getDimension()));
            if (embedStrictModeEnabled()) {
                return {};
            }
            return embedTfIdf(text);
        }
        return embedded.embeddings.front();
    }

    logEmbedFailure(client, "embed_request", embedded.error);
    if (embedStrictModeEnabled()) {
        return {};
    }
    return embedTfIdf(text);
}

std::vector<std::string> EmbeddingEngine::tokenize(const std::string& text) const {
    std::vector<std::string> tokens;
    std::string token;
    for (char c : text) {
        if (std::isalnum(static_cast<unsigned char>(c))) {
            token += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        } else if (!token.empty()) {
            tokens.push_back(token);
            token.clear();
        }
    }
    if (!token.empty()) tokens.push_back(token);
    return tokens;
}

size_t EmbeddingEngine::hashToIndex(const std::string& term) const {
    return std::hash<std::string>{}(term) % VOCAB_SIZE;
}

float EmbeddingEngine::calculateIdf(const std::string& term) const {
    auto it = documentFreq.find(term);
    if (it == documentFreq.end() || it->second == 0) return 0.0f;
    return std::log((1.0f + static_cast<float>(documents.size())) / (1.0f + static_cast<float>(it->second))) + 1.0f;
}

void EmbeddingEngine::updateVocabulary(const std::string& text) {
    std::lock_guard<std::mutex> lock(engineMutex);
    auto tokens = tokenize(text);
    for (const auto& t : tokens) {
        globalTermFreq[t] += 1.0f;
        documentFreq[t] += 1;
    }
    documents.push_back(text);
}

std::vector<float> EmbeddingEngine::normalizeVector(std::vector<float> vec) const {
    if (vec.empty()) return vec;
    float norm = 0.0f;
    for (float v : vec) norm += v * v;
    norm = std::sqrt(norm);
    if (norm > 1e-9f) {
        for (float& v : vec) v /= norm;
    }
    return vec;
}

std::string EmbeddingEngine::getModelName() const {
    if (config && !config->embedding_model.empty()) return config->embedding_model;
    return "nomic-embed-text:v1.5";
}

int EmbeddingEngine::getDimension() const {
    if (method == Method::External) return 768;
    return VOCAB_SIZE;
}

bool EmbeddingEngine::acceptsStoredEmbedding(const std::vector<float>& embedding) const {
    if (embedding.empty()) {
        return false;
    }
    return static_cast<int>(embedding.size()) == getDimension();
}

std::string EmbeddingEngine::makeCompatibilityId() const {
    Method selected;
    {
        std::lock_guard<std::mutex> lock(engineMutex);
        selected = this->method;
    }
    const char* methodToken = "Unknown";
    switch (selected) {
        case Method::Simple: methodToken = "Simple"; break;
        case Method::TfIdf: methodToken = "TfIdf"; break;
        case Method::WordHash: methodToken = "WordHash"; break;
        case Method::External: methodToken = "External"; break;
    }
    const std::string model =
        (selected == Method::External) ? getModelName() : std::string(methodToken);
    return std::string("ecid1|") + methodToken + "|" + std::to_string(getDimension()) + "|"
        + std::to_string(getInternalVersion()) + "|" + std::to_string(model.size()) + "|"
        + model;
}

bool EmbeddingEngine::compatibilityIdsEqual(const std::string& a, const std::string& b) {
    return !a.empty() && a == b;
}

void EmbeddingEngine::setInferenceClientForTests(std::unique_ptr<Thoth::InferenceClient> client) {
    std::lock_guard<std::mutex> lock(engineMutex);
    inference_client_ = std::move(client);
}

bool EmbeddingEngine::saveState(const std::string& path) const {
    return true;
}

bool EmbeddingEngine::loadState(const std::string& path) {
    return true;
}
