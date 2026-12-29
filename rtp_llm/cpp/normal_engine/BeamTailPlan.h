#pragma once

#include <cstddef>
#include <cstdint>

namespace rtp_llm {

// SM120 FlashInfer HND BF16. One contiguous row per K/V head, not one prefix
// of the flattened page. Zero means use the original full-page copy.
struct BeamTailPlan {
    static constexpr size_t tokens = 64;
    static constexpr size_t heads  = 8;
    static constexpr size_t row    = tokens * 128 * sizeof(uint16_t);
    static constexpr size_t page   = 2 * heads * row;

    // Skip only the proven common bytes, independently for each K and V head.
    static size_t deltaOffset(const int32_t* lengths, size_t count, int prefix) {
        if (prefix <= 0 || prefix % tokens == 0 || prefix % tokens == tokens - 1 ||
            !copyBytes(lengths, count, true) || lengths[0] - 1 != prefix) {
            return 0;
        }
        return (prefix % tokens) * (row / tokens);
    }

    static size_t copyBytes(const int32_t* lengths, size_t count, bool allow_long = false) {
        if (!count || lengths[0] <= 0) {
            return 0;
        }
        // Gather already subtracted the current token. Never trim a full page.
        const size_t valid = lengths[0] % tokens;
        if (valid == 0 || (!allow_long && valid > tokens / 2)) {
            return 0;
        }
        for (size_t i = 1; i < count; ++i) {
            if (lengths[i] != lengths[0]) {
                return 0;
            }
        }
        return valid * (row / tokens);
    }
};

}  // namespace rtp_llm
