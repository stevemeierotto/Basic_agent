/*
 * Copyright (c) 2026 Steve Meierotto
 *
 * Thoth — project-root path sandbox
 *
 * Licensed under the MIT License (see LICENSE in project root)
 */
#ifndef THOTH_PROJECT_PATH_SANDBOX_H
#define THOTH_PROJECT_PATH_SANDBOX_H

#include <filesystem>
#include <string>

namespace Thoth {

inline bool pathIsInsideRoot(const std::filesystem::path& candidate,
                             const std::filesystem::path& root) {
    auto candidate_it = candidate.begin();
    for (auto root_it = root.begin(); root_it != root.end(); ++root_it, ++candidate_it) {
        if (root_it->empty()) {
            return true;
        }
        if (candidate_it == candidate.end() || *candidate_it != *root_it) {
            return false;
        }
    }
    return true;
}

inline bool hasDotDotComponent(const std::filesystem::path& path) {
    for (const auto& part : path) {
        if (part == "..") {
            return true;
        }
    }
    return false;
}

/**
 * Resolve a project-relative path and require the resolved location to stay
 * under the project root. Absolute paths, `..` components, and symbolic-link
 * escapes are rejected. Empty relative paths are allowed only when
 * allow_empty is true.
 */
inline bool resolveInsideProjectRoot(const std::string& project_root,
                                     const std::string& relative_path,
                                     std::filesystem::path& resolved,
                                     bool allow_empty = false) {
    namespace fs = std::filesystem;
    resolved.clear();
    if (project_root.empty()) {
        return false;
    }
    if (relative_path.empty()) {
        if (!allow_empty) {
            return false;
        }
        std::error_code ec;
        resolved = fs::weakly_canonical(fs::absolute(project_root), ec);
        return !ec;
    }

    const fs::path requested(relative_path);
    if (requested.is_absolute() || hasDotDotComponent(requested)) {
        return false;
    }

    std::error_code ec;
    const fs::path root = fs::weakly_canonical(fs::absolute(project_root), ec);
    if (ec) {
        return false;
    }
    const fs::path candidate = fs::weakly_canonical(root / requested, ec);
    if (ec) {
        return false;
    }
    if (!pathIsInsideRoot(candidate, root)) {
        return false;
    }
    resolved = candidate;
    return true;
}

}  // namespace Thoth

#endif
