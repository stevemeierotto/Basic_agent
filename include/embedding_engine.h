#pragma once
#include <string>
#include <vector>
#include <unordered_map>
#include <mutex>
#include <memory>

class Config;

namespace Thoth {
class InferenceClient;
}

class EmbeddingEngine {
public:
    enum class Method {
        Simple,
        TfIdf,
        WordHash,
        External
    };

    explicit EmbeddingEngine(Method method = Method::TfIdf, Config* config = nullptr);
    ~EmbeddingEngine();

    void setMethod(Method method);
    Method getMethod() const { return method; }

    // Get current model name and dimension for metadata tracking
    std::string getModelName() const;
    int getDimension() const;
    int getInternalVersion() const { return 2; } // Increment when schema changes

    /**
     * True when embedding is non-empty and matches getDimension() for this engine.
     * Use before persisting vectors from an External engine so TfIdf fallback
     * (10k) cannot be stored as if it were a valid External embedding (768).
     * Intentional Method::TfIdf engines accept 10000-d vectors.
     */
    bool acceptsStoredEmbedding(const std::vector<float>& embedding) const;

    /**
     * Canonical embedding compatibility id (Repair 2):
     *   ecid1|<method>|<dim>|<schema>|<n>|<model>
     * where <n> is the byte length of <model> (model may contain ':' / '|').
     * External uses getModelName(); local methods use a fixed method token as model.
     */
    std::string makeCompatibilityId() const;

    /** Exact byte equality; empty or unequal → not compatible (fail-closed). */
    static bool compatibilityIdsEqual(const std::string& a, const std::string& b);

    // Create embedding vector for text
    std::vector<float> embed(const std::string& text);

    // Create embedding vectors for multiple texts (Phase 2.3)
    std::vector<std::vector<float>> embedBatch(const std::vector<std::string>& texts);

    /** Test-only: inject InferenceClient (mirrors LLMInterface). */
    void setInferenceClientForTests(std::unique_ptr<Thoth::InferenceClient> client);

    // Save/load engine state (method + TF-IDF vocab/stats)
    bool saveState(const std::string& filepath) const;
    bool loadState(const std::string& filepath);

    // Normalize once and return
    std::vector<float> normalizeVector(std::vector<float> vec) const;

    void updateVocabulary(const std::string& text);

private:
    Method method;
    Config* config;
    static constexpr size_t VOCAB_SIZE = 10000;
    std::vector<std::string> documents; // tracks all indexed texts
    // TF-IDF state
    std::unordered_map<std::string, float> globalTermFreq;
    std::unordered_map<std::string, size_t> documentFreq;

    // Embedding implementations
    std::vector<float> embedSimple(const std::string& text);
    std::vector<float> embedTfIdf(const std::string& text);
    std::vector<float> embedWordHash(const std::string& text);
    std::vector<float> embedExternal(const std::string& text);

    // Helpers
    std::vector<std::string> tokenize(const std::string& text) const;
    size_t hashToIndex(const std::string& term) const;
    float calculateIdf(const std::string& term) const;

    void ensureInferenceClient();
    /** Caller holds engineMutex. */
    void ensureInferenceClientUnlocked();

    std::unique_ptr<Thoth::InferenceClient> inference_client_;
    mutable std::mutex engineMutex;
};
