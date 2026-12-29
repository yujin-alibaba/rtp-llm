#include "rtp_llm/cpp/engine_base/stream/BeamRecyclePlan.h"
#include "rtp_llm/cpp/normal_engine/BeamTailPlan.h"

#include <cassert>
#include <random>

namespace {
struct Pair {
    int tag = 0;
    int src, dst;
    Pair(int s, int d): src(s), dst(d) {}
    Pair(int t, int s, int d): tag(t), src(s), dst(d) {}
};
struct Row {
    std::vector<int> pages, keys;
    int reused = 0;
    int groupNums() const { return 1; }
    int reuseBlockNum() const { return reused; }
    bool lastBlockAligned() const { return false; }
    std::vector<int>& cacheKeys() { return keys; }
};
struct Batch {
    std::vector<Row> rows;
    explicit Batch(int n) {
        for (int i = 0; i < n; ++i) {
            rows.push_back({{1, 2, 100 + i}, {i}, 0});
        }
    }
    int batchSize() const { return int(rows.size()); }
    int groupNums() const { return 1; }
    Row& cacheResource(int i) { return rows.at(i); }
    const std::vector<int>& cacheKeys(int i) const { return rows.at(i).keys; }
    const std::vector<int>& blocks(int i, int = 0) const { return rows.at(i).pages; }
    void resetAndReturnOldResources(int n, std::vector<Row>& old) {
        old = std::move(rows);
        rows.resize(n);
    }
    void moveBatchResource(int i, Row&& row) { rows.at(i) = std::move(row); }
};
}  // namespace

int main() {
    using namespace rtp_llm;
    std::mt19937 rng(2316);
    for (int n : {2, 3, 16, 100, 200}) {
        for (int t = 1; t <= 62; ++t) {
            Batch b(n);
            std::vector<Pair> edges;
            std::vector<int> parents(n), tokens(n);
            for (int i = 0; i < n; ++i) {
                parents[i] = int(rng() % n);
                tokens[i]  = i;
                if (i) {
                    edges.push_back({100, 100 + i});
                }
            }
            parents[0] = parents[1];
            const bool ok = recycleSiblingRows(b, parents, 128 + t, 64, edges);
            assert(ok);
            std::unordered_set<int> targets, owners;
            for (const auto& e : edges) {
                assert(targets.insert(e.dst).second);
            }
            for (const auto& e : edges) {
                assert(!targets.count(e.src));
                tokens.at(e.dst - 100) = tokens.at(e.src - 100);
            }
            for (int i = 0; i < n; ++i) {
                int page = b.blocks(i).back();
                assert(owners.insert(page).second);
                assert(tokens.at(page - 100) == parents[i]);
                assert(b.cacheKeys(i).at(0) == parents[i]);
            }
            const int32_t lengths[] = {129 + t, 129 + t};
            assert(BeamTailPlan::deltaOffset(lengths, 2, 128 + t) == size_t(t * 256));
            assert(BeamTailPlan::copyBytes(lengths, 2, true) == size_t((t + 1) * 256));
        }
    }
    for (int test = 0; test < 13; ++test) {
        Batch b(3);
        int length = 150;
        std::vector<int> parents{0, 1, 1};
        std::vector<Pair> edges{{100, 101}, {100, 102}};
        switch (test) {
            case 0: length = 128; break;
            case 1: length = 191; break;
            case 2: parents[0] = -1; break;
            case 3: parents[2] = 3; break;
            case 4: parents.pop_back(); break;
            case 5: edges[1].src = 101; break;
            case 6: edges[1].dst = 101; break;
            case 7: b.rows[1].pages.back() = 110; break;
            case 8: b.rows[1].pages[0] = 9; break;
            case 9: b.rows[2].reused = 1; break;
            case 10: parents[2] = 2; break;
            case 11: edges.clear(); break;
            case 12: edges[1].tag = 1; break;
        }
        const auto before = b.rows;
        const auto old = edges;
        const bool ok = recycleSiblingRows(b, parents, length, 64, edges);
        assert(!ok && old.size() == edges.size());
        for (int i = 0; i < 3; ++i) {
            assert(before[i].pages == b.blocks(i) && before[i].keys == b.cacheKeys(i));
        }
    }
    const int32_t mismatch[] = {12, 13};
    assert(!BeamTailPlan::deltaOffset(mismatch, 2, 11));
    assert(!BeamTailPlan::deltaOffset(mismatch, 1, 10));
}
