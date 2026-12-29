#include "rtp_llm/cpp/normal_engine/BeamTailPlan.h"
#include <array>
#include <cstring>
#include <vector>

// Standalone CPU reference for both K and V in the HND page.
int main() {
    using Plan = rtp_llm::BeamTailPlan;
    const int32_t mixed[] = {1, 2};
    const int32_t negative = -1;
    if (Plan::copyBytes(nullptr, 0) || Plan::copyBytes(mixed, 2) || Plan::copyBytes(&negative, 1)) {
        return 1;
    }
    std::vector<unsigned char> src(2 * 8 * 64 * 128 * 2);
    for (size_t i = 0; i < src.size(); ++i) {
        src[i] = static_cast<unsigned char>(1 + i % 251);
    }
    for (int32_t len = 0; len <= 2 * 64; ++len) {
        const std::array<int32_t, 2> lengths = {len, len};
        const size_t valid = len % 64;
        const size_t bytes = Plan::copyBytes(lengths.data(), lengths.size());
        if (bytes != (valid <= 32 ? valid * 256 : 0)) {
            return 2;
        }
        if (!bytes) {
            continue;
        }
        std::vector<unsigned char> dst(src.size(), 0);
        for (size_t base = 0; base < Plan::page; base += Plan::row) {
            std::memcpy(dst.data() + base, src.data() + base, bytes);
        }
        for (size_t i = 0; i < dst.size(); ++i) {
            const size_t token = (i / (128 * 2)) % 64;
            if (dst[i] != (token < valid ? src[i] : 0)) {
                return 3;
            }
        }
    }
    return 0;
}
