#include "../include/chunkers/chunker.h"
#include "../include/utf8_text.h"
#include <iostream>   // if you log warnings
#include <regex>      // if functions use regex
#include <sstream>    // if you split content by lines
#include <algorithm>  // if you clamp or transform
#include <string>
#include <vector>
#include <filesystem>

namespace fs = std::filesystem;

namespace Chunker {

namespace {
std::string normalizedChunkPath(const std::string& filePath) {
    try {
        return fs::absolute(filePath).lexically_normal().string();
    } catch (...) {
        return filePath;
    }
}
} // namespace

std::vector<CodeChunk> createSmartChunks(const std::string& filePath,
                                                      const std::string& content) {
    std::vector<CodeChunk> chunks;
    auto ext = fs::path(filePath).extension().string();

    try {
        if (ext == ".md") {
            chunks = chunkByParagraphs(filePath, content);
        } else if (ext == ".txt") {
            // Prefer size-based chunking for novels/long text
            chunks = chunkBySize(filePath, content);
            if (chunks.empty()) {
                std::cerr << "[WARN] Size-based chunking produced no chunks for .txt file: "
                          << filePath << ". Falling back to paragraph-based.\n";
                chunks = chunkByParagraphs(filePath, content);
            }
        } else if (ext == ".cpp" || ext == ".h") {
            chunks = chunkByFunctions(filePath, content);
        } else {
            chunks = chunkBySize(filePath, content);
        }

        if (chunks.empty()) {
            std::cerr << "[ERROR] No chunks created for file: " << filePath
                      << ". Forcing single size-based chunk.\n";
            chunks = chunkBySize(filePath, content);
        }
    } catch (const std::exception& ex) {
        std::cerr << "[ERROR] Exception during chunking (" << filePath << "): "
                  << ex.what() << "\nFalling back to size-based chunking.\n";
        chunks = chunkBySize(filePath, content);
    }

    std::cerr << "[DEBUG] createSmartChunks produced " << chunks.size()
              << " chunk(s) for file: " << filePath << "\n";

    return chunks;
}

std::vector<CodeChunk> chunkByParagraphs(
    const std::string& filePath, const std::string& content)
{
    std::vector<CodeChunk> result;
    std::istringstream stream(content);
    std::string paragraph;
    std::string currentChunk;
    int lineNum = 1;
    int chunkStart = 1;

    while (std::getline(stream, paragraph)) {
        if (paragraph.empty()) {
            if (!currentChunk.empty()) {
                CodeChunk chunk;
                chunk.fileName = normalizedChunkPath(filePath);
                chunk.symbolName = "";
                chunk.startLine = chunkStart;
                chunk.endLine = lineNum - 1;
                chunk.code = currentChunk;
                result.push_back(chunk);

                currentChunk.clear();
                chunkStart = lineNum + 1;
            }
        } else {
            currentChunk += paragraph + "\n";
        }
        lineNum++;
    }

    // Add final chunk if exists
    if (!currentChunk.empty()) {
        CodeChunk chunk;
        chunk.fileName = normalizedChunkPath(filePath);
        chunk.symbolName = "";
        chunk.startLine = chunkStart;
        chunk.endLine = lineNum;
        chunk.code = currentChunk;
        result.push_back(chunk);
    }

    return result;
}

std::vector<CodeChunk> chunkByFunctions(
    const std::string& filePath, const std::string& content)
{
    std::vector<CodeChunk> result;
    std::istringstream stream(content);
    std::string line;
    std::string currentChunk;
    int lineNum = 1;
    int chunkStart = 1;

    std::regex functionRegex(R"(\s*([\w:~]+\s+)*[\w:~]+\s*\([^)]*\)\s*\{?)");

    while (std::getline(stream, line)) {
        currentChunk += line + "\n";

        if (std::regex_match(line, functionRegex) || (lineNum - chunkStart) > 50) {
            if (!currentChunk.empty()) {
                CodeChunk chunk;
                chunk.fileName = normalizedChunkPath(filePath);
                chunk.symbolName = "";
                chunk.startLine = chunkStart;
                chunk.endLine = lineNum;
                chunk.code = currentChunk;
                result.push_back(chunk);

                currentChunk.clear();
                chunkStart = lineNum + 1;
            }
        }
        lineNum++;
    }

    if (!currentChunk.empty()) {
        CodeChunk chunk;
        chunk.fileName = normalizedChunkPath(filePath);
        chunk.symbolName = "";
        chunk.startLine = chunkStart;
        chunk.endLine = lineNum;
        chunk.code = currentChunk;
        result.push_back(chunk);
    }

    return result;
}

std::vector<CodeChunk> chunkBySize(
    const std::string& filePath, const std::string& content)
{
    std::vector<CodeChunk> result;

    try {
        if (content.empty()) {
            std::cerr << "[WARN] chunkBySize called with empty content: "
                      << filePath << "\n";
            return result;
        }

        constexpr size_t TARGET_CHUNK_SIZE = 2048; // reduced from 4096
        constexpr size_t MAX_CHUNK_SIZE    = 8000; // hard cap (~2000 tokens)
        constexpr size_t OVERLAP           = 512;  
        const std::string separators = ".!?"; 

        size_t pos = 0;
        size_t totalSize = content.size();

        while (pos < totalSize) {
            size_t chunkEnd = pos + TARGET_CHUNK_SIZE;
            if (chunkEnd > totalSize) chunkEnd = totalSize;

            // Extend chunkEnd to next sentence boundary, but don't exceed MAX_CHUNK_SIZE
            size_t sentencePos = chunkEnd;
            while (sentencePos < totalSize && 
                   sentencePos < pos + MAX_CHUNK_SIZE &&
                   separators.find(content[sentencePos]) == std::string::npos) {
                ++sentencePos;
            }
            if (sentencePos < totalSize && sentencePos < pos + MAX_CHUNK_SIZE) {
                chunkEnd = sentencePos + 1; 
            } else if (chunkEnd < totalSize) {
                const size_t safeEnd = Thoth::Utf8::floorBoundary(content, chunkEnd);
                if (safeEnd > pos) {
                    chunkEnd = safeEnd;
                }
            }

            CodeChunk chunk;
            chunk.fileName = normalizedChunkPath(filePath);
            chunk.symbolName = "";
            chunk.startLine = 0; // not tracked for plain text
            chunk.endLine   = 0;
            chunk.code = content.substr(pos, chunkEnd - pos);

            // Remove null bytes
            chunk.code.erase(std::remove(chunk.code.begin(), chunk.code.end(), '\0'), chunk.code.end());

            // Skip chunks with too few word characters to avoid zero-norm embeddings
            size_t word_chars = std::count_if(chunk.code.begin(), chunk.code.end(),
                                              [](unsigned char c){ return std::isalnum(c) != 0; });
            if (word_chars < 20) { // increased threshold for better embedding quality
                std::cerr << "[WARN] Skipping low-content chunk at pos=" << pos
                          << " for file: " << filePath << "\n";
            } else {
                result.push_back(std::move(chunk));
            }

            if (chunkEnd >= totalSize) break; // reached end

            // advance with overlap
            const size_t previousPos = pos;
            if (chunkEnd < OVERLAP) pos = 0;
            else pos = Thoth::Utf8::floorBoundary(content, chunkEnd - OVERLAP);
            if (pos <= previousPos) pos = chunkEnd;
        }

        if (result.empty()) {
            std::cerr << "[ERROR] chunkBySize produced 0 valid chunks for file: "
                      << filePath << "\n";
        } else {
            std::cerr << "[DEBUG] chunkBySize produced " << result.size()
                      << " context-aware chunks for file: " << filePath << "\n";
        }

    } catch (const std::exception& ex) {
        std::cerr << "[EXCEPTION] chunkBySize failed for file: "
                  << filePath << " error=" << ex.what() << "\n";
    }

    return result;
}

} // namespace Chunker





