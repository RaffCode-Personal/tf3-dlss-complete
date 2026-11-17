// Matching moving instances (vehicles) to their copy in the previous frame, for object motion vectors.
// Self-contained so harness/obj_match_test.cpp can test it without Vulkan.
//
// For an instance of a mesh at translation `cur`, last frame's copies of the same mesh are tried in
// this order:
//   1. exactly where a copy was (parked, stopped): one hash lookup, done by the caller;
//   2. where a copy was predicted to be, from the distance it moved the frame before (constant velocity).
//      Finds fast vehicles - a train at 300 km/h moves ~3 m per frame at 30 fps - and keeps neighbours
//      from swapping;
//   3. the nearest copy within kObjMatchDist (objects that just started moving);
//   4. the nearest copy within kObjMaxSearch if that's unambiguous: less than half as far as the next
//      copy. Catches vehicles that are already fast when first seen (no speed known yet). A train of
//      identical wagons (length L) is safe up to ~L/3 per frame.
// Every copy of last frame is used at most once, so two instances never share a previous position.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace objmatch {

constexpr float kObjMatchDist = 4.f;   // world units per frame, without a known speed
constexpr float kObjMaxSearch = 25.f;  // world units per frame: nothing in TF3 moves further between frames

struct PrevInst {
    float m[16];
    float vel[3];  // translation change from the frame before (0 if unknown)
    bool used;     // matched this frame already
};

inline uint64_t Mix(uint64_t h, uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
    return h;
}
inline uint64_t CellKey(int64_t x, int64_t y, int64_t z) {
    uint64_t k = Mix(Mix(Mix(0x51ed270b2747ull, (uint64_t)x), (uint64_t)y), (uint64_t)z);
    k ^= k >> 30;  // spread the bits: std::hash<uint64_t> passes them through unchanged
    k *= 0xbf58476d1ce4e5b9ull;
    k ^= k >> 27;
    return k;
}

struct Grid {
    float cell = 1.f;
    std::unordered_map<uint64_t, std::vector<uint32_t>> cells;
    void Build(const std::vector<PrevInst>& prev, float cellSize) {
        cell = cellSize;
        cells.clear();
        cells.reserve(prev.size());
        for (uint32_t i = 0; i < (uint32_t)prev.size(); ++i) {
            const float* m = prev[i].m;
            cells[CellKey((int64_t)std::floor(m[12] / cell), (int64_t)std::floor(m[13] / cell),
                          (int64_t)std::floor(m[14] / cell))]
                .push_back(i);
        }
    }
    template <class F>
    void ForNear(const float* t, F&& f) const {  // every copy in the 3x3x3 cells around t
        int64_t cx = (int64_t)std::floor(t[0] / cell), cy = (int64_t)std::floor(t[1] / cell),
                cz = (int64_t)std::floor(t[2] / cell);
        for (int64_t dx = -1; dx <= 1; ++dx)
            for (int64_t dy = -1; dy <= 1; ++dy)
                for (int64_t dz = -1; dz <= 1; ++dz) {
                    auto it = cells.find(CellKey(cx + dx, cy + dy, cz + dz));
                    if (it != cells.end())
                        for (uint32_t k : it->second) f(k);
                }
    }
};

// Grids for one mesh's copies, built on first use.
constexpr size_t kGridMin = 512;  // fewer copies than this: a plain scan is faster than building a grid

struct MeshGrids {
    bool fineBuilt = false, coarseBuilt = false;
    float fineRadius = kObjMatchDist;
    Grid fine, coarse;
};

// Exact-position lookup (step 1): open addressing in flat arrays, rebuilt every frame without a heap
// allocation per entry (a node-based map spends most of its time in malloc at 10000+ vehicles).
struct ExactTable {
    struct Slot {
        uint64_t key;  // 0 = empty
        uint64_t mesh;
        uint32_t index;
    };
    std::vector<Slot> slots;
    size_t mask = 0;
    void Reset(size_t n) {
        size_t size = 64;
        while (size < n * 2) size <<= 1;
        slots.assign(size, Slot{0, 0, 0});
        mask = size - 1;
    }
    // splitmix64 finaliser: positions on a regular grid give keys whose low bits barely differ, and
    // linear probing on those would walk long runs
    static uint64_t Spread(uint64_t k) {
        k ^= k >> 30;
        k *= 0xbf58476d1ce4e5b9ull;
        k ^= k >> 27;
        k *= 0x94d049bb133111ebull;
        k ^= k >> 31;
        return k | 1;  // never 0
    }
    void Insert(uint64_t key, uint64_t mesh, uint32_t index) {
        if (!mask) return;
        key = Spread(key ^ (mesh * 0x9e3779b97f4a7c15ull));
        for (size_t i = key & mask;; i = (i + 1) & mask)
            if (!slots[i].key) {
                slots[i] = {key, mesh, index};
                return;
            } else if (slots[i].key == key && slots[i].mesh == mesh)
                return;  // two copies at exactly the same spot: the first one wins
    }
    int Find(uint64_t key, uint64_t mesh) const {
        if (!mask) return -1;
        key = Spread(key ^ (mesh * 0x9e3779b97f4a7c15ull));
        for (size_t i = key & mask; slots[i].key; i = (i + 1) & mask)
            if (slots[i].key == key && slots[i].mesh == mesh) return (int)slots[i].index;
        return -1;
    }
};

enum class How { None, Predicted, Near, Far };

// Steps 2 and 3: best unused copy for an instance at translation t (t[0..2]), or -1.
inline int FindClose(const float* t, std::vector<PrevInst>& prev, MeshGrids& g, How* how = nullptr) {
    if (prev.empty()) return -1;
    if (!g.fineBuilt) {
        float maxV2 = 0.f;
        for (const auto& p : prev) maxV2 = std::max(maxV2, p.vel[0] * p.vel[0] + p.vel[1] * p.vel[1] + p.vel[2] * p.vel[2]);
        // far enough to reach the fastest copy's predicted position, with some slack
        g.fineRadius = std::min(kObjMaxSearch, std::max(kObjMatchDist, 1.5f * std::sqrt(maxV2) + 0.5f));
        if (prev.size() >= kGridMin) g.fine.Build(prev, g.fineRadius);
        g.fineBuilt = true;
    }
    int best = -1;
    float bestCost = 1e30f;
    bool bestPredicted = false;
    const float r2 = g.fineRadius * g.fineRadius, near2 = kObjMatchDist * kObjMatchDist;
    auto visit = [&](uint32_t k) {
        const PrevInst& p = prev[k];
        if (p.used) return;
        float ox = t[0] - p.m[12], oy = t[1] - p.m[13], oz = t[2] - p.m[14];
        float d2 = ox * ox + oy * oy + oz * oz;
        if (d2 > r2) return;
        float cost = 1e30f;
        bool predicted = false;
        float v2 = p.vel[0] * p.vel[0] + p.vel[1] * p.vel[1] + p.vel[2] * p.vel[2];
        if (v2 > 0.f) {  // 2. predicted position, tolerance grows with speed
            float ex = ox - p.vel[0], ey = oy - p.vel[1], ez = oz - p.vel[2];
            float e2 = ex * ex + ey * ey + ez * ez, tol = 0.25f + 0.5f * std::sqrt(v2);
            if (e2 < tol * tol) cost = e2, predicted = true;
        }
        if (d2 < near2 && d2 < cost) cost = d2, predicted = false;  // 3. nearby
        if (cost < bestCost) bestCost = cost, best = (int)k, bestPredicted = predicted;
    };
    if (prev.size() >= kGridMin) g.fine.ForNear(t, visit);
    else for (uint32_t k = 0; k < (uint32_t)prev.size(); ++k) visit(k);
    if (how) *how = best < 0 ? How::None : bestPredicted ? How::Predicted : How::Near;
    return best;
}

// Step 4, only after every instance of the mesh had its chance at steps 1-3 (else a vehicle that just
// came into view could take the copy of one that is still to be matched).
inline int FindFar(const float* t, std::vector<PrevInst>& prev, MeshGrids& g) {
    if (prev.empty()) return -1;
    if (!g.coarseBuilt) {
        if (prev.size() >= kGridMin) g.coarse.Build(prev, kObjMaxSearch);
        g.coarseBuilt = true;
    }
    float d1 = 1e30f, d2nd = 1e30f;
    int farIdx = -1;
    const float max2 = kObjMaxSearch * kObjMaxSearch;
    auto visit = [&](uint32_t k) {
        const PrevInst& p = prev[k];
        if (p.used) return;
        float ox = t[0] - p.m[12], oy = t[1] - p.m[13], oz = t[2] - p.m[14];
        float d = ox * ox + oy * oy + oz * oz;
        if (d > max2) return;
        if (d < d1) d2nd = d1, d1 = d, farIdx = (int)k;
        else if (d < d2nd) d2nd = d;
    };
    if (prev.size() >= kGridMin) g.coarse.ForNear(t, visit);
    else for (uint32_t k = 0; k < (uint32_t)prev.size(); ++k) visit(k);
    return farIdx >= 0 && d1 * 4.f < d2nd ? farIdx : -1;  // squared: less than half as far as the next copy
}

// Matches every instance of one mesh (translations at cur[i*3]) against last frame's copies.
// out[i] = index into prev, or -1. Marks matched copies used. exact(i) does step 1 (or returns -1).
template <class Exact>
void MatchAll(const float* cur, uint32_t n, std::vector<PrevInst>& prev, MeshGrids& g, Exact&& exact,
              std::vector<int>& out, uint32_t* predicted = nullptr) {
    out.assign(n, -1);
    for (uint32_t i = 0; i < n; ++i) {
        int k = exact(i);
        if (k >= 0 && !prev[k].used) out[i] = k, prev[k].used = true;
    }
    for (uint32_t i = 0; i < n; ++i) {
        if (out[i] >= 0) continue;
        How how;
        int k = FindClose(cur + i * 3, prev, g, &how);
        if (k >= 0) {
            out[i] = k, prev[k].used = true;
            if (predicted && how == How::Predicted) ++*predicted;
        }
    }
    for (uint32_t i = 0; i < n; ++i) {
        if (out[i] >= 0) continue;
        int k = FindFar(cur + i * 3, prev, g);
        if (k >= 0) out[i] = k, prev[k].used = true;
    }
}

}  // namespace objmatch
