// Atlas: a small HNSW (Hierarchical Navigable Small World) index, from scratch.
#pragma once
#include <algorithm>
#include <cmath>
#include <queue>
#include <random>
#include <utility>
#include <vector>

namespace atlas {

using Vec = std::vector<float>;
using Hit = std::pair<float, int>;   // (squared distance, node id)

inline float dist(const Vec& a, const Vec& b) {
    float s = 0;
    for (size_t i = 0; i < a.size(); ++i) { float d = a[i] - b[i]; s += d * d; }
    return s;
}

class HNSW {
public:
    explicit HNSW(int M = 16, int efConstruction = 100, bool diverse = true, unsigned seed = 42)
        : M_(std::max(M, 2)), efC_(efConstruction), diverse_(diverse), rng_(seed) {}

    void add(const Vec& v) {
        int id = static_cast<int>(data_.size());
        int level = randomLevel();
        data_.push_back(v);
        links_.emplace_back(level + 1);
        if (entry_ < 0) { entry_ = id; top_ = level; return; }

        int cur = entry_;
        for (int l = top_; l > level; --l) cur = greedy(v, cur, l);

        for (int l = std::min(level, top_); l >= 0; --l) {
            auto found = searchLayer(v, cur, efC_, l);
            cur = found.front().second;
            int maxLinks = (l == 0) ? 2 * M_ : M_;
            for (int other : select(found, M_)) {
                links_[id][l].push_back(other);
                links_[other][l].push_back(id);
                if ((int)links_[other][l].size() > maxLinks) prune(other, l, maxLinks);
            }
        }
        if (level > top_) { top_ = level; entry_ = id; }
    }

    std::vector<Hit> search(const Vec& q, int k, int efSearch) const {
        if (entry_ < 0) return {};
        int cur = entry_;
        for (int l = top_; l > 0; --l) cur = greedy(q, cur, l);
        auto res = searchLayer(q, cur, std::max(efSearch, k), 0);
        if ((int)res.size() > k) res.resize(k);
        return res;
    }

private:
    int M_, efC_, entry_ = -1, top_ = 0;
    bool diverse_;
    std::mt19937 rng_;
    std::vector<Vec> data_;
    std::vector<std::vector<std::vector<int>>> links_;  // node -> layer -> neighbours

    int randomLevel() {
        std::uniform_real_distribution<double> u(1e-12, 1.0);
        return static_cast<int>(-std::log(u(rng_)) / std::log((double)M_));
    }

    // Walk to the closest neighbour until no neighbour is closer.
    int greedy(const Vec& q, int cur, int layer) const {
        float best = dist(q, data_[cur]);
        for (bool moved = true; moved;) {
            moved = false;
            for (int n : links_[cur][layer]) {
                float d = dist(q, data_[n]);
                if (d < best) { best = d; cur = n; moved = true; }
            }
        }
        return cur;
    }

    // Best-first search keeping the ef closest nodes. Returns them nearest first.
    std::vector<Hit> searchLayer(const Vec& q, int start, int ef, int layer) const {
        std::vector<char> seen(data_.size(), 0);
        std::priority_queue<Hit, std::vector<Hit>, std::greater<Hit>> todo;  // min-heap
        std::priority_queue<Hit> best;                                       // max-heap
        float d0 = dist(q, data_[start]);
        todo.push({d0, start}); best.push({d0, start}); seen[start] = 1;

        while (!todo.empty()) {
            Hit c = todo.top(); todo.pop();
            if ((int)best.size() >= ef && c.first > best.top().first) break;
            for (int n : links_[c.second][layer]) {
                if (seen[n]) continue;
                seen[n] = 1;
                float d = dist(q, data_[n]);
                if ((int)best.size() < ef || d < best.top().first) {
                    todo.push({d, n}); best.push({d, n});
                    if ((int)best.size() > ef) best.pop();
                }
            }
        }
        std::vector<Hit> out;
        while (!best.empty()) { out.push_back(best.top()); best.pop(); }
        std::reverse(out.begin(), out.end());
        return out;
    }

    // Pick up to m neighbours from candidates sorted nearest first. With diverse_ on,
    // skip a candidate that is closer to an already chosen neighbour than to the node,
    // so links spread in different directions and clusters stay connected.
    std::vector<int> select(const std::vector<Hit>& cand, int m) const {
        std::vector<int> out;
        for (const auto& [d, id] : cand) {
            if ((int)out.size() >= m) break;
            bool keep = true;
            if (diverse_)
                for (int c : out)
                    if (dist(data_[id], data_[c]) < d) { keep = false; break; }
            if (keep) out.push_back(id);
        }
        return out;
    }

    void prune(int node, int layer, int keep) {
        auto& nb = links_[node][layer];
        std::vector<Hit> cand;
        for (int n : nb) cand.push_back({dist(data_[node], data_[n]), n});
        std::sort(cand.begin(), cand.end());
        nb = select(cand, keep);
    }
};

}  // namespace atlas
