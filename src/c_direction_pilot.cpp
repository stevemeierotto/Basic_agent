/*
 * Copyright (c) 2026 Steve Meierotto
 *
 * Thoth — GRAG C-direction offline pilot harness helpers (protocol v1.0)
 *
 * Licensed under the MIT License (see LICENSE in project root)
 */

#include "../include/c_direction_pilot.h"
#include "../include/alp_sha256.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>

namespace fs = std::filesystem;

namespace Thoth {
namespace CDirectionPilot {
namespace {

std::string readFileBytes(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("cannot open " + path);
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

Label labelFromJson(const nlohmann::json& j) {
    return parseLabel(j.get<std::string>());
}

std::unordered_map<std::string, Label> expectedLabels(
    const ProblemFixture& problem, int k) {
    std::unordered_map<std::string, Label> out;
    const std::size_t kk = static_cast<std::size_t>(std::max(0, k));
    std::unordered_map<std::string, bool> initial_known;
    for (const auto& id : problem.initial_known_ids) {
        initial_known[id] = true;
    }
    std::unordered_map<std::string, bool> distractor;
    for (const auto& id : problem.distractor_ids) {
        distractor[id] = true;
    }
    std::unordered_map<std::string, bool> acquired;
    for (std::size_t i = 0; i < problem.acquisition_order.size() && i < kk; ++i) {
        acquired[problem.acquisition_order[i]] = true;
    }
    std::unordered_map<std::string, bool> still_missing;
    for (std::size_t i = kk; i < problem.acquisition_order.size(); ++i) {
        still_missing[problem.acquisition_order[i]] = true;
    }
    for (const auto& chunk : problem.chunks) {
        if (distractor[chunk.id]) {
            out[chunk.id] = Label::Distractor;
        } else if (initial_known[chunk.id] || acquired[chunk.id]) {
            out[chunk.id] = Label::Known;
        } else if (still_missing[chunk.id]) {
            out[chunk.id] = Label::Missing;
        } else {
            throw std::runtime_error("chunk not classified: " + chunk.id);
        }
    }
    return out;
}

std::uint32_t lcgNext(std::uint32_t& state) {
    state = state * 1664525u + 1013904223u;
    return state;
}

float idcgMissing(int n_missing, int k) {
    const int ideal = std::min(n_missing, k);
    float idcg = 0.0f;
    for (int i = 0; i < ideal; ++i) {
        idcg += 1.0f / std::log2(static_cast<float>(i + 2));
    }
    return idcg;
}

} // namespace

RetrievalConfig makePhase1Config() {
    RetrievalConfig cfg;
    cfg.mode = RetrievalMode::GRAG;
    cfg.grag_directional = true;
    cfg.direction_threshold = kDirectionThreshold;
    cfg.wq = kWq;
    cfg.wd = kWd;
    cfg.wt = kWt;
    cfg.keyword_weight = kWk;
    cfg.top_k = kTopK;
    cfg.graph_weight = 0.0f; // offline pilot: no graph memory
    return cfg;
}

bool primaryWeightsMatched(const RetrievalConfig& a, const RetrievalConfig& b) {
    auto near = [](float x, float y) { return std::fabs(x - y) < 1e-6f; };
    return near(a.wq, b.wq) && near(a.wd, b.wd) && near(a.wt, b.wt)
        && near(a.keyword_weight, b.keyword_weight)
        && near(a.direction_threshold, b.direction_threshold)
        && a.grag_directional == b.grag_directional;
}

float vectorL2Norm(const std::vector<float>& v) {
    float s = 0.0f;
    for (float x : v) {
        s += x * x;
    }
    return std::sqrt(s);
}

std::vector<float> rescaleDirectionFixedAlpha(const std::vector<float>& direction,
                                              float tau,
                                              float fixed_alpha,
                                              bool* degenerate) {
    if (degenerate) {
        *degenerate = false;
    }
    const float n = vectorL2Norm(direction);
    if (n <= 1e-12f || tau <= 0.0f) {
        if (degenerate) {
            *degenerate = true;
        }
        return {};
    }
    const float target = fixed_alpha * tau;
    const float scale = target / n;
    std::vector<float> out = direction;
    for (float& x : out) {
        x *= scale;
    }
    return out;
}

std::vector<float> randomUnitDirection(std::size_t dim, std::uint32_t seed) {
    std::vector<float> v(dim, 0.0f);
    std::uint32_t state = seed ? seed : 1u;
    for (std::size_t i = 0; i < dim; ++i) {
        // Map to (-1, 1)
        const float u = static_cast<float>(lcgNext(state) >> 8) / static_cast<float>(1u << 24);
        v[i] = u * 2.0f - 1.0f;
    }
    const float n = vectorL2Norm(v);
    if (n <= 1e-12f) {
        v[0] = 1.0f;
        return v;
    }
    for (float& x : v) {
        x /= n;
    }
    return v;
}

std::vector<float> matchDirectionNorm(const std::vector<float>& ref,
                                      const std::vector<float>& direction) {
    const float ref_n = vectorL2Norm(ref);
    const float dir_n = vectorL2Norm(direction);
    if (dir_n <= 1e-12f) {
        return std::vector<float>(ref.size(), 0.0f);
    }
    const float scale = ref_n / dir_n;
    std::vector<float> out = direction;
    if (out.size() != ref.size() && !ref.empty()) {
        out.assign(ref.size(), 0.0f);
        const std::size_t n = std::min(ref.size(), direction.size());
        for (std::size_t i = 0; i < n; ++i) {
            out[i] = direction[i] * scale;
        }
        return out;
    }
    for (float& x : out) {
        x *= scale;
    }
    return out;
}

Label parseLabel(const std::string& s) {
    if (s == "MISSING") {
        return Label::Missing;
    }
    if (s == "KNOWN") {
        return Label::Known;
    }
    if (s == "DISTRACTOR") {
        return Label::Distractor;
    }
    throw std::runtime_error("unknown label: " + s);
}

std::string labelToString(Label l) {
    switch (l) {
        case Label::Missing: return "MISSING";
        case Label::Known: return "KNOWN";
        case Label::Distractor: return "DISTRACTOR";
    }
    return "KNOWN";
}

Manifest loadManifest(const std::string& fixture_dir, std::string* error) {
    try {
        const std::string path = (fs::path(fixture_dir) / "manifest.json").string();
        const auto j = nlohmann::json::parse(readFileBytes(path));
        Manifest m;
        m.protocol_id = j.value("protocol_id", "");
        m.protocol_path = j.value("protocol_path", "");
        m.locked_date = j.value("locked_date", "");
        m.problem_count = j.value("problem_count", 0);
        for (const auto& e : j.at("problems")) {
            ManifestEntry me;
            me.problem_id = e.value("problem_id", "");
            me.domain = e.value("domain", "");
            me.file = e.value("file", "");
            me.sha256 = e.value("sha256", "");
            m.problems.push_back(std::move(me));
        }
        return m;
    } catch (const std::exception& ex) {
        if (error) {
            *error = ex.what();
        }
        return {};
    }
}

ProblemFixture loadProblemFile(const std::string& path, std::string* error) {
    try {
        const auto j = nlohmann::json::parse(readFileBytes(path));
        ProblemFixture p;
        p.problem_id = j.value("problem_id", "");
        p.domain = j.value("domain", "");
        p.goal = j.value("goal", "");
        p.query = j.value("query", "");
        for (const auto& c : j.at("chunks")) {
            p.chunks.push_back({c.value("id", ""), c.value("text", "")});
        }
        for (const auto& id : j.at("acquisition_order")) {
            p.acquisition_order.push_back(id.get<std::string>());
        }
        for (const auto& id : j.at("initial_known_ids")) {
            p.initial_known_ids.push_back(id.get<std::string>());
        }
        for (const auto& id : j.at("distractor_ids")) {
            p.distractor_ids.push_back(id.get<std::string>());
        }
        for (const auto& s : j.at("stages")) {
            StageFixture st;
            st.stage_id = s.value("stage_id", 0);
            st.c_repr = s.value("c_repr", "");
            if (s.contains("c_text") && !s["c_text"].is_null()) {
                st.c_text = s["c_text"].get<std::string>();
            }
            if (s.contains("acquired_chunk_ids")) {
                for (const auto& id : s["acquired_chunk_ids"]) {
                    st.acquired_chunk_ids.push_back(id.get<std::string>());
                }
            }
            for (auto it = s.at("labels").begin(); it != s.at("labels").end(); ++it) {
                st.labels[it.key()] = labelFromJson(it.value());
            }
            st.h1_eligible = s.value("h1_eligible", false);
            st.h3_geometry_only = s.value("h3_geometry_only", false);
            p.stages.push_back(std::move(st));
        }
        if (j.contains("contamination")) {
            p.contamination.stage_id_ref = j["contamination"].value("stage_id_ref", 0);
            p.contamination.c_text = j["contamination"].value("c_text", "");
        }
        p.unrelated_c_text = j.value("unrelated_c_text", "");
        p.unrelated_from_problem_id = j.value("unrelated_from_problem_id", "");
        return p;
    } catch (const std::exception& ex) {
        if (error) {
            *error = ex.what();
        }
        return {};
    }
}

bool verifyManifestIntegrity(const std::string& fixture_dir, std::string* error) {
    std::string err;
    const Manifest m = loadManifest(fixture_dir, &err);
    if (!err.empty() || m.problems.empty()) {
        if (error) {
            *error = err.empty() ? "empty manifest" : err;
        }
        return false;
    }
    if (m.protocol_id != kProtocolId) {
        if (error) {
            *error = "protocol_id mismatch: " + m.protocol_id;
        }
        return false;
    }
    if (m.problem_count != static_cast<int>(m.problems.size())) {
        if (error) {
            *error = "problem_count mismatch";
        }
        return false;
    }
    for (const auto& e : m.problems) {
        const std::string path = (fs::path(fixture_dir) / e.file).string();
        std::string bytes;
        try {
            bytes = readFileBytes(path);
        } catch (const std::exception& ex) {
            if (error) {
                *error = ex.what();
            }
            return false;
        }
        const std::string got = sha256Hex(bytes);
        if (got != e.sha256) {
            if (error) {
                *error = "sha256 mismatch for " + e.file + " got=" + got + " want=" + e.sha256;
            }
            return false;
        }
    }
    return true;
}

bool validateStageTransitions(const ProblemFixture& problem, std::string* error) {
    try {
        if (problem.stages.empty()) {
            if (error) {
                *error = "no stages";
            }
            return false;
        }
        for (const auto& st : problem.stages) {
            const auto expect = expectedLabels(problem, st.stage_id);
            if (expect.size() != st.labels.size()) {
                if (error) {
                    *error = "label size mismatch stage " + std::to_string(st.stage_id);
                }
                return false;
            }
            for (const auto& [id, lab] : expect) {
                const auto it = st.labels.find(id);
                if (it == st.labels.end() || it->second != lab) {
                    if (error) {
                        *error = "label mismatch stage " + std::to_string(st.stage_id)
                            + " chunk " + id;
                    }
                    return false;
                }
            }
            const int n_miss = static_cast<int>(std::count_if(
                st.labels.begin(), st.labels.end(),
                [](const auto& kv) { return kv.second == Label::Missing; }));
            const bool expect_h1 = n_miss >= 1;
            const bool expect_h3 = n_miss == 0;
            if (st.h1_eligible != expect_h1) {
                if (error) {
                    *error = "h1_eligible mismatch stage " + std::to_string(st.stage_id);
                }
                return false;
            }
            if (expect_h3 && !st.h3_geometry_only && st.stage_id > 0) {
                // Terminal full-acquisition stage must be geometry-only.
                if (error) {
                    *error = "terminal stage missing h3_geometry_only flag";
                }
                return false;
            }
            if (st.stage_id == 0 && st.c_repr != "zero_vector") {
                if (error) {
                    *error = "stage 0 must be zero_vector";
                }
                return false;
            }
        }
        // Acquisition transitions: each acq id MISSING at 0, KNOWN after its index.
        for (std::size_t i = 0; i < problem.acquisition_order.size(); ++i) {
            const std::string& cid = problem.acquisition_order[i];
            const auto& s0 = problem.stages.front();
            if (s0.labels.at(cid) != Label::Missing) {
                if (error) {
                    *error = "acquisition id not MISSING at stage 0: " + cid;
                }
                return false;
            }
            for (const auto& st : problem.stages) {
                if (st.stage_id <= 0) {
                    continue;
                }
                // stage_id k means first k acquired → index i known when stage_id >= i+1
                const bool known = static_cast<std::size_t>(st.stage_id) >= (i + 1);
                if ((st.labels.at(cid) == Label::Known) != known) {
                    if (error) {
                        *error = "transition failure " + cid + " stage "
                            + std::to_string(st.stage_id);
                    }
                    return false;
                }
            }
        }
        return true;
    } catch (const std::exception& ex) {
        if (error) {
            *error = ex.what();
        }
        return false;
    }
}

std::vector<const StageFixture*> h1EligibleStages(const ProblemFixture& problem) {
    std::vector<const StageFixture*> out;
    for (const auto& st : problem.stages) {
        if (st.h1_eligible && !st.h3_geometry_only) {
            out.push_back(&st);
        }
    }
    return out;
}

float missingOnlyNdcgAtK(const std::vector<std::string>& ranked_ids,
                         const std::unordered_map<std::string, Label>& labels,
                         int k) {
    int n_missing = 0;
    for (const auto& kv : labels) {
        if (kv.second == Label::Missing) {
            ++n_missing;
        }
    }
    const float idcg = idcgMissing(n_missing, k);
    if (idcg <= 1e-12f) {
        // No MISSING → retrieval-quality metric undefined; callers must exclude.
        return 0.0f;
    }
    float dcg = 0.0f;
    const int lim = std::min(k, static_cast<int>(ranked_ids.size()));
    for (int i = 0; i < lim; ++i) {
        const auto it = labels.find(ranked_ids[static_cast<std::size_t>(i)]);
        const float rel =
            (it != labels.end() && it->second == Label::Missing) ? 1.0f : 0.0f;
        dcg += rel / std::log2(static_cast<float>(i + 2));
    }
    return dcg / idcg;
}

H1Aggregate summarizeH1(const std::vector<float>& per_problem_deltas,
                        float delta_min,
                        float epsilon,
                        int bootstrap_replicates,
                        std::uint32_t bootstrap_seed) {
    H1Aggregate out;
    if (per_problem_deltas.empty()) {
        out.decision = "inconclusive";
        return out;
    }
    for (float d : per_problem_deltas) {
        if (d > epsilon) {
            ++out.signs.n_plus;
        } else if (d < -epsilon) {
            ++out.signs.n_minus;
        } else {
            ++out.signs.n_zero;
        }
    }
    std::vector<float> sorted = per_problem_deltas;
    std::sort(sorted.begin(), sorted.end());
    out.mean_delta = std::accumulate(per_problem_deltas.begin(), per_problem_deltas.end(), 0.0f)
        / static_cast<float>(per_problem_deltas.size());
    const std::size_t mid = sorted.size() / 2;
    if (sorted.size() % 2 == 1) {
        out.median_delta = sorted[mid];
    } else {
        out.median_delta = 0.5f * (sorted[mid - 1] + sorted[mid]);
    }

    // Percentile bootstrap of the mean.
    // Use mt19937 + uniform_int_distribution — LCG low bits are degenerate when
    // n is a power of two (each replicate becomes a permutation → CI collapses).
    std::vector<float> boots;
    boots.reserve(static_cast<std::size_t>(bootstrap_replicates));
    const std::size_t n = per_problem_deltas.size();
    std::mt19937 rng(bootstrap_seed ? bootstrap_seed : 1u);
    std::uniform_int_distribution<std::size_t> pick(0, n - 1);
    for (int b = 0; b < bootstrap_replicates; ++b) {
        float sum = 0.0f;
        for (std::size_t i = 0; i < n; ++i) {
            sum += per_problem_deltas[pick(rng)];
        }
        boots.push_back(sum / static_cast<float>(n));
    }
    std::sort(boots.begin(), boots.end());
    const std::size_t lo_i = static_cast<std::size_t>(0.025 * (boots.size() - 1));
    const std::size_t hi_i = static_cast<std::size_t>(0.975 * (boots.size() - 1));
    out.ci_low = boots[lo_i];
    out.ci_high = boots[hi_i];

    if (out.mean_delta >= delta_min && out.ci_low > 0.0f) {
        out.decision = "encouraging";
    } else if (out.mean_delta <= 0.0f || out.ci_high <= 0.0f) {
        out.decision = "discouraging";
    } else {
        out.decision = "inconclusive";
    }
    return out;
}

} // namespace CDirectionPilot
} // namespace Thoth
