/*
 * Copyright (c) 2026 Steve Meierotto
 *
 * Thoth — Deterministic evaluate tool (arithmetic / compare / Boolean)
 *
 * Licensed under the MIT License (see LICENSE in the project root)
 */

#include "../include/evaluate_tool.h"

#include <cmath>
#include <limits>
#include <sstream>
#include <string>
#include <unordered_set>

namespace {

constexpr const char* kVerificationScope = "arithmetic_comparison_boolean_only";
constexpr const char* kDisclaimer =
    "Results verify only the stated arithmetic/comparison/Boolean operations on the "
    "supplied operands. They do not verify operand provenance, document identity, or "
    "domain/policy interpretation.";
constexpr std::size_t kMaxOperations = 32;

const std::unordered_set<std::string> kBinaryNumeric = {
    "add", "sub", "mul", "div", "eq", "ne", "lt", "le", "gt", "ge",
};
const std::unordered_set<std::string> kBinaryBool = {"and", "or"};
const std::unordered_set<std::string> kUnaryBool = {"not"};

nlohmann::json errorResult(const std::string& message) {
    return {
        {"status", "error"},
        {"data", nlohmann::json::object()},
        {"error_message", message},
    };
}

bool isFiniteNumber(double v) {
    return std::isfinite(v);
}

bool parseNumber(const nlohmann::json& arg, double& out, std::string& err) {
    if (arg.is_number_integer() || arg.is_number_unsigned() || arg.is_number_float()) {
        out = arg.get<double>();
        if (!isFiniteNumber(out)) {
            err = "numeric operand must be finite (rejected NaN/Inf)";
            return false;
        }
        return true;
    }
    err = "numeric operand must be a JSON number";
    return false;
}

bool parseBool(const nlohmann::json& arg, bool& out, std::string& err) {
    if (arg.is_boolean()) {
        out = arg.get<bool>();
        return true;
    }
    err = "Boolean operand must be a JSON boolean (no truthiness coercion)";
    return false;
}

/** Stable decimal rendering for prompt/trajectory consumers. */
std::string formatNumber(double v) {
    std::ostringstream oss;
    oss.precision(15);
    oss << std::defaultfloat << v;
    return oss.str();
}

nlohmann::json numberResult(double v) {
    return v;
}

}  // namespace

nlohmann::json EvaluateTool::input_schema() const {
    return nlohmann::json::parse(R"({
        "type": "object",
        "properties": {
            "operations": {
                "type": "array",
                "minItems": 1,
                "maxItems": 32,
                "description": "Atomic batch of deterministic operations.",
                "items": {
                    "type": "object",
                    "properties": {
                        "op": {
                            "type": "string",
                            "description": "add|sub|mul|div|eq|ne|lt|le|gt|ge|and|or|not"
                        },
                        "args": {
                            "type": "array",
                            "description": "Operands; arity depends on op."
                        },
                        "id": {
                            "type": "string",
                            "description": "Optional caller id echoed in results."
                        }
                    },
                    "required": ["op", "args"],
                    "additionalProperties": false
                }
            }
        },
        "required": ["operations"],
        "additionalProperties": false
    })");
}

nlohmann::json EvaluateTool::execute(const nlohmann::json& input) const {
    try {
        if (!input.is_object()) {
            return errorResult("input must be a JSON object");
        }
        if (!input.contains("operations")) {
            return errorResult("missing required field 'operations'");
        }
        // WorkflowEngine / ToolRegistry may inject confirmed for the shared
        // confirmation protocol; evaluate ignores it. Reject any other keys.
        for (auto it = input.begin(); it != input.end(); ++it) {
            if (it.key() != "operations" && it.key() != "confirmed") {
                return errorResult(
                    "unexpected fields in input (only 'operations' allowed; "
                    "optional 'confirmed' ignored)");
            }
        }
        const auto& ops = input["operations"];
        if (!ops.is_array()) {
            return errorResult("'operations' must be an array");
        }
        if (ops.empty()) {
            return errorResult("'operations' must be non-empty");
        }
        if (ops.size() > kMaxOperations) {
            return errorResult("'operations' exceeds maxItems 32");
        }

        nlohmann::json results = nlohmann::json::array();
        for (std::size_t i = 0; i < ops.size(); ++i) {
            const auto& item = ops[i];
            if (!item.is_object()) {
                return errorResult("operations[" + std::to_string(i) + "] must be an object");
            }
            for (auto it = item.begin(); it != item.end(); ++it) {
                if (it.key() != "op" && it.key() != "args" && it.key() != "id") {
                    return errorResult("operations[" + std::to_string(i)
                                       + "] has unsupported field '" + it.key() + "'");
                }
            }
            if (!item.contains("op") || !item["op"].is_string()) {
                return errorResult("operations[" + std::to_string(i) + "].op must be a string");
            }
            if (!item.contains("args") || !item["args"].is_array()) {
                return errorResult("operations[" + std::to_string(i) + "].args must be an array");
            }
            if (item.contains("id") && !item["id"].is_string()) {
                return errorResult("operations[" + std::to_string(i) + "].id must be a string");
            }

            const std::string op = item["op"].get<std::string>();
            const auto& args = item["args"];
            nlohmann::json entry = nlohmann::json::object();
            if (item.contains("id")) {
                entry["id"] = item["id"];
            }
            entry["op"] = op;
            entry["args"] = args;

            if (kBinaryNumeric.count(op)) {
                if (args.size() != 2) {
                    return errorResult("operations[" + std::to_string(i) + "] op '" + op
                                       + "' requires exactly 2 numeric args");
                }
                double a = 0.0;
                double b = 0.0;
                std::string err;
                if (!parseNumber(args[0], a, err) || !parseNumber(args[1], b, err)) {
                    return errorResult("operations[" + std::to_string(i) + "]: " + err);
                }
                if (op == "add") {
                    const double r = a + b;
                    if (!isFiniteNumber(r)) {
                        return errorResult("operations[" + std::to_string(i)
                                           + "]: overflow/non-finite result");
                    }
                    entry["result"] = numberResult(r);
                    entry["result_rendered"] = formatNumber(r);
                } else if (op == "sub") {
                    const double r = a - b;
                    if (!isFiniteNumber(r)) {
                        return errorResult("operations[" + std::to_string(i)
                                           + "]: overflow/non-finite result");
                    }
                    entry["result"] = numberResult(r);
                    entry["result_rendered"] = formatNumber(r);
                } else if (op == "mul") {
                    const double r = a * b;
                    if (!isFiniteNumber(r)) {
                        return errorResult("operations[" + std::to_string(i)
                                           + "]: overflow/non-finite result");
                    }
                    entry["result"] = numberResult(r);
                    entry["result_rendered"] = formatNumber(r);
                } else if (op == "div") {
                    if (b == 0.0) {
                        return errorResult("operations[" + std::to_string(i)
                                           + "]: division by zero");
                    }
                    const double r = a / b;
                    if (!isFiniteNumber(r)) {
                        return errorResult("operations[" + std::to_string(i)
                                           + "]: overflow/non-finite result");
                    }
                    entry["result"] = numberResult(r);
                    entry["result_rendered"] = formatNumber(r);
                } else if (op == "eq") {
                    entry["result"] = (a == b);
                } else if (op == "ne") {
                    entry["result"] = (a != b);
                } else if (op == "lt") {
                    entry["result"] = (a < b);
                } else if (op == "le") {
                    entry["result"] = (a <= b);
                } else if (op == "gt") {
                    entry["result"] = (a > b);
                } else if (op == "ge") {
                    entry["result"] = (a >= b);
                }
            } else if (kBinaryBool.count(op)) {
                if (args.size() != 2) {
                    return errorResult("operations[" + std::to_string(i) + "] op '" + op
                                       + "' requires exactly 2 Boolean args");
                }
                bool a = false;
                bool b = false;
                std::string err;
                if (!parseBool(args[0], a, err) || !parseBool(args[1], b, err)) {
                    return errorResult("operations[" + std::to_string(i) + "]: " + err);
                }
                entry["result"] = (op == "and") ? (a && b) : (a || b);
            } else if (kUnaryBool.count(op)) {
                if (args.size() != 1) {
                    return errorResult("operations[" + std::to_string(i)
                                       + "] op 'not' requires exactly 1 Boolean arg");
                }
                bool a = false;
                std::string err;
                if (!parseBool(args[0], a, err)) {
                    return errorResult("operations[" + std::to_string(i) + "]: " + err);
                }
                entry["result"] = !a;
            } else {
                return errorResult("operations[" + std::to_string(i) + "]: unsupported op '"
                                   + op + "'");
            }

            results.push_back(std::move(entry));
        }

        return {
            {"status", "success"},
            {"data",
             {{"kind", "framework_computation"},
              {"verification_scope", kVerificationScope},
              {"disclaimer", kDisclaimer},
              {"ops", results}}},
            {"error_message", nullptr},
        };
    } catch (const std::exception& e) {
        return errorResult(std::string("evaluate exception: ") + e.what());
    } catch (...) {
        return errorResult("evaluate unknown exception");
    }
}
