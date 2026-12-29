#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <vector>

namespace rtp_llm {

// A sibling fork can recycle *owned* rows, never a page returned to the pool.
// All checks precede mutation. Each old row is moved once, so block reference
// counts, group/layer aliases and the physical page multiset are unchanged.
template<class Batch, class Mapping>
bool recycleSiblingRows(Batch& batch, const std::vector<int>& parents, int prefix, int page_tokens, Mapping& mapping) {
    const int n = batch.batchSize();
    if (prefix <= 0 || page_tokens < 2 || prefix % page_tokens == 0 || prefix % page_tokens == page_tokens - 1 ||
        n < 2 || parents.size() != size_t(n) || mapping.size() != size_t(n - 1) || batch.groupNums() != 1) {
        return false;
    }
    // Prove the previous split copied a single parent into every other tail.
    const int root = mapping.front().src;
    std::unordered_set<int> expected;
    expected.reserve(n);
    expected.insert(root);
    for (const auto& edge : mapping) {
        if (edge.tag != mapping.front().tag || edge.src != root || !expected.insert(edge.dst).second) {
            return false;
        }
    }
    const auto& first = batch.blocks(0, 0);
    if (first.size() != size_t(prefix / page_tokens + 1)) {
        return false;
    }
    std::vector<int> refs(n, 0);
    for (int i = 0; i < n; ++i) {
        const auto& row = batch.cacheResource(i);
        const auto& ids = batch.blocks(i, 0);
        if (parents[i] < 0 || parents[i] >= n || ids.size() != first.size() || row.groupNums() != 1 ||
            row.reuseBlockNum() || row.lastBlockAligned() != batch.cacheResource(0).lastBlockAligned() ||
            !std::equal(first.begin(), first.end() - 1, ids.begin()) || !expected.erase(ids.back())) {
            return false;
        }
        ++refs[parents[i]];
    }
    std::vector<int> retired;
    for (int i = 0; i < n; ++i) {
        if (!refs[i]) {
            retired.push_back(i);
        }
    }
    if (retired.empty()) {
        return false;
    }
    // Like the normal allocator, the last child keeps the parent. Earlier
    // children receive an unselected sibling and the selected parent's keys.
    // The original mapping remains legal for a full-copy fallback.
    std::vector<int> owners(parents);
    const auto tag = mapping.front().tag;
    mapping.clear();
    for (int i = 0; i < n; ++i) {
        const int src = parents[i];
        if (--refs[src]) {
            const int dst = retired.back();
            retired.pop_back();
            owners[i] = dst;
            batch.cacheResource(dst).cacheKeys() = batch.cacheKeys(src);
            mapping.push_back({tag, batch.blocks(src, 0).back(), batch.blocks(dst, 0).back()});
        }
    }
    using Resource = typename std::decay<decltype(batch.cacheResource(0))>::type;
    std::vector<Resource> old;
    batch.resetAndReturnOldResources(n, old);
    for (int i = 0; i < n; ++i) {
        batch.moveBatchResource(i, std::move(old[owners[i]]));
    }
    return true;
}

}  // namespace rtp_llm
