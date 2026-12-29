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

    // The existing executor checks the SM120, BF16, dense HND 8x128
    // contract. Page geometry comes from the pool, never from a prompt.
    static bool supports(size_t width, bool adaptive) {
        return width == tokens || (adaptive && (width == 16 || width == 32));
    }
    static constexpr size_t token_bytes = row / tokens;

    // Skip only the proven common bytes, independently for each K and V head.
    static size_t deltaOffset(const int32_t* lengths, size_t count, int prefix, size_t width = tokens) {
        if (!supports(width, true) || prefix <= 0 || prefix % width == 0 || prefix % width == width - 1 ||
            !copyBytes(lengths, count, true, width) || lengths[0] - 1 != prefix) {
            return 0;
        }
        return (prefix % width) * token_bytes;
    }

    static size_t copyBytes(const int32_t* lengths, size_t count, bool allow_long = false, size_t width = tokens) {
        if (!supports(width, true) || !lengths || !count || lengths[0] <= 0) {
            return 0;
        }
        // Gather already subtracted the current token. Never trim a full page.
        const size_t valid = lengths[0] % width;
        if (valid == 0 || (!allow_long && valid > width / 2)) {
            return 0;
        }
        for (size_t i = 1; i < count; ++i) {
            if (lengths[i] != lengths[0]) {
                return 0;
            }
        }
        return valid * token_bytes;
    }
};

}  // namespace rtp_llm
