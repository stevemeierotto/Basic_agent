/*
 * Copyright (c) 2026 Steve Meierotto
 *
 * Thoth — UTF-8 validation and code-point-safe byte boundaries for evidence text
 *
 * Licensed under the MIT License (see LICENSE in project root)
 */
#ifndef THOTH_UTF8_TEXT_H
#define THOTH_UTF8_TEXT_H

#include <cstddef>
#include <string>
#include <string_view>

namespace Thoth::Utf8 {

inline bool isContinuationByte(unsigned char b) {
    return (b & 0xC0) == 0x80;
}

/** Length (1-4) of the RFC 3629 well-formed sequence starting at text[pos], or 0 if malformed. */
inline std::size_t wellFormedSequenceLength(std::string_view text, std::size_t pos) {
    const std::size_t remaining = text.size() - pos;
    const auto at = [&](std::size_t i) { return static_cast<unsigned char>(text[pos + i]); };
    const unsigned char lead = at(0);
    if (lead < 0x80) {
        return 1;
    }
    std::size_t length = 0;
    unsigned char second_min = 0x80;
    unsigned char second_max = 0xBF;
    if (lead >= 0xC2 && lead <= 0xDF) {
        length = 2;
    } else if (lead == 0xE0) {
        length = 3;
        second_min = 0xA0;
    } else if ((lead >= 0xE1 && lead <= 0xEC) || lead == 0xEE || lead == 0xEF) {
        length = 3;
    } else if (lead == 0xED) {
        length = 3;
        second_max = 0x9F;
    } else if (lead == 0xF0) {
        length = 4;
        second_min = 0x90;
    } else if (lead >= 0xF1 && lead <= 0xF3) {
        length = 4;
    } else if (lead == 0xF4) {
        length = 4;
        second_max = 0x8F;
    } else {
        return 0;
    }
    if (remaining < length) {
        return 0;
    }
    if (at(1) < second_min || at(1) > second_max) {
        return 0;
    }
    for (std::size_t i = 2; i < length; ++i) {
        if (!isContinuationByte(at(i))) {
            return 0;
        }
    }
    return length;
}

inline bool isWellFormed(std::string_view text) {
    std::size_t pos = 0;
    while (pos < text.size()) {
        const std::size_t length = wellFormedSequenceLength(text, pos);
        if (length == 0) {
            return false;
        }
        pos += length;
    }
    return true;
}

/**
 * Copy well-formed UTF-8 unchanged; replace each byte that is not part of a
 * well-formed sequence with one ASCII space. Output byte length equals input.
 */
inline std::string replaceMalformedBytesPreservingLength(std::string_view text) {
    std::string out;
    out.reserve(text.size());
    std::size_t pos = 0;
    while (pos < text.size()) {
        const std::size_t length = wellFormedSequenceLength(text, pos);
        if (length == 0) {
            out.push_back(' ');
            ++pos;
        } else {
            out.append(text.data() + pos, length);
            pos += length;
        }
    }
    return out;
}

/**
 * Largest boundary <= pos that does not fall inside a multi-byte sequence.
 * Backs up at most three continuation bytes; malformed runs keep pos unchanged.
 */
inline std::size_t floorBoundary(std::string_view text, std::size_t pos) {
    if (pos == 0 || pos >= text.size()) {
        return pos >= text.size() ? text.size() : pos;
    }
    std::size_t b = pos;
    for (int steps = 0; steps < 3 && b > 0 && isContinuationByte(static_cast<unsigned char>(text[b])); ++steps) {
        --b;
    }
    if (isContinuationByte(static_cast<unsigned char>(text[b]))) {
        return pos;
    }
    return b;
}

/** Prefix of at most maxBytes bytes that never ends inside a multi-byte sequence. */
inline std::string truncatePrefix(const std::string& text, std::size_t maxBytes) {
    if (text.size() <= maxBytes) {
        return text;
    }
    return text.substr(0, floorBoundary(text, maxBytes));
}

} // namespace Thoth::Utf8

#endif // THOTH_UTF8_TEXT_H
