// Tests layer/src/obj_match.h (matching moving instances to last frame's copies) on synthetic traffic.
// Build: c++ -std=c++17 -O2 -I layer/src harness/obj_match_test.cpp -o obj_match_test
#include "obj_match.h"

#include <cstdio>
#include <functional>
#include <random>
#include <string>

using namespace objmatch;

namespace {
int g_failed = 0;
void Check(bool ok, const std::string& name, const char* detail = "") {
    std::printf("%s  %s%s%s\n", ok ? "pass" : "FAIL", name.c_str(), *detail ? ": " : "", detail);
    if (!ok) ++g_failed;
}

// One mesh, n copies; pos(i, frame) gives copy i's translation. Runs `frames` frames through the matcher
// the way the layer does (exact hash first, velocity carried), counting wrong and missing matches.
struct Result {
    uint64_t wrong = 0, missing = 0, total = 0, predicted = 0;
};
Result Run(uint32_t n, uint32_t frames, const std::function<bool(uint32_t, uint32_t, float*)>& pos,
           uint32_t warmup = 0) {
    Result r;
    std::vector<PrevInst> prev;
    std::vector<uint32_t> prevId;  // ground truth: which copy each prev entry is
    for (uint32_t f = 0; f < frames; ++f) {
        std::vector<float> t;
        std::vector<uint32_t> ids;
        for (uint32_t i = 0; i < n; ++i) {
            float p[3];
            if (!pos(i, f, p)) continue;  // not drawn this frame
            t.insert(t.end(), p, p + 3);
            ids.push_back(i);
        }
        // the layer's order is the game's draw order, which needn't be stable: shuffle
        std::vector<uint32_t> order(ids.size());
        for (uint32_t k = 0; k < order.size(); ++k) order[k] = k;
        std::shuffle(order.begin(), order.end(), std::mt19937(f * 7919u + 1));
        std::vector<float> ts(t.size());
        std::vector<uint32_t> is(ids.size());
        for (uint32_t k = 0; k < order.size(); ++k) {
            std::memcpy(&ts[k * 3], &t[order[k] * 3], 12);
            is[k] = ids[order[k]];
        }
        std::vector<int> match;
        MeshGrids grids;
        uint32_t pred = 0;
        MatchAll(ts.data(), (uint32_t)is.size(), prev, grids,
                 [&](uint32_t i) -> int {
                     for (uint32_t k = 0; k < prev.size(); ++k)
                         if (!std::memcmp(&prev[k].m[12], &ts[i * 3], 12)) return (int)k;
                     return -1;
                 },
                 match, &pred);
        std::vector<PrevInst> next;
        std::vector<uint32_t> nextId;
        for (uint32_t k = 0; k < is.size(); ++k) {
            bool hadPrev = false;
            for (uint32_t id : prevId) hadPrev |= id == is[k];
            if (f >= warmup) {
                if (match[k] >= 0 && prevId[match[k]] != is[k]) ++r.wrong;
                if (match[k] < 0 && hadPrev) ++r.missing;
                if (hadPrev) ++r.total;
            }
            PrevInst p{};
            p.m[0] = p.m[5] = p.m[10] = p.m[15] = 1.f;
            std::memcpy(&p.m[12], &ts[k * 3], 12);
            if (match[k] >= 0)
                for (int a = 0; a < 3; ++a) p.vel[a] = ts[k * 3 + a] - prev[match[k]].m[12 + a];
            next.push_back(p);
            nextId.push_back(is[k]);
        }
        if (f >= warmup) r.predicted += pred;
        prev.swap(next);
        prevId.swap(nextId);
    }
    return r;
}
std::string Detail(const Result& r) {
    char b[160];
    std::snprintf(b, sizeof b, "%llu matches checked, %llu wrong, %llu missing, %llu by speed",
                  (unsigned long long)r.total, (unsigned long long)r.wrong, (unsigned long long)r.missing,
                  (unsigned long long)r.predicted);
    return b;
}
}  // namespace

int main() {
    // A train of 12 identical wagons (22 m long) at constant speed v per frame, several speeds.
    for (float v : {0.5f, 2.f, 3.5f, 6.f, 7.f}) {
        Result r = Run(12, 60, [&](uint32_t i, uint32_t f, float* p) {
            p[0] = 100.f + v * f - 22.f * i, p[1] = 50.f, p[2] = 0.f;
            return true;
        });
        Check(r.wrong == 0 && r.missing == 0, "train of identical wagons at " + std::to_string(v) + " m/frame",
              Detail(r).c_str());
    }
    // The same train accelerating from standstill to 9 m/frame (faster than a fixed radius could ever take):
    // speed is learned on the way.
    {
        Result r = Run(12, 200, [&](uint32_t i, uint32_t f, float* p) {
            float t = (float)f, x = t < 120 ? 0.5f * 0.075f * t * t : 540.f + 9.f * (t - 120);
            p[0] = x - 22.f * i, p[1] = 50.f, p[2] = 0.f;
            return true;
        });
        Check(r.wrong == 0 && r.missing == 0, "train accelerating to 9 m/frame", Detail(r).c_str());
    }
    // Two trains of the same wagons passing each other on parallel tracks 4.5 m apart, 3 m/frame each.
    {
        Result r = Run(16, 80, [&](uint32_t i, uint32_t f, float* p) {
            bool b = i >= 8;
            uint32_t k = i % 8;
            p[0] = b ? 300.f - 3.f * f + 22.f * k : 3.f * f - 22.f * k;
            p[1] = b ? 4.5f : 0.f, p[2] = 0.f;
            return true;
        });
        Check(r.wrong == 0 && r.missing == 0, "two trains passing on parallel tracks", Detail(r).c_str());
    }
    // Stop-and-go queue of identical cars, 6 m apart, half of them parked at any time.
    {
        Result r = Run(40, 120, [&](uint32_t i, uint32_t f, float* p) {
            float base = 6.f * i;
            float phase = std::fmod((float)f + 3.f * i, 20.f);
            float moveT = phase < 10.f ? phase : 10.f;
            p[0] = base + 0.25f * moveT + 2.5f * std::floor(((float)f + 3.f * i) / 20.f);
            p[1] = 0.f, p[2] = 0.f;
            return true;
        });
        Check(r.wrong == 0 && r.missing == 0, "stop-and-go queue of identical cars", Detail(r).c_str());
    }
    // A fast vehicle (8 m/frame) entering view: not drawn on the first frames, then seen with no speed known.
    {
        Result r = Run(3, 40, [&](uint32_t i, uint32_t f, float* p) {
            p[0] = 8.f * f - 40.f * i, p[1] = 0.f, p[2] = 0.f;
            return p[0] > 0.f;  // culled while left of x = 0
        });
        Check(r.wrong == 0 && r.missing == 0, "fast vehicles entering the view", Detail(r).c_str());
    }
    // A new vehicle appearing 10 m from one moving copy must not take its match (step 4 runs last).
    {
        Result r = Run(2, 30, [&](uint32_t i, uint32_t f, float* p) {
            if (i == 0) p[0] = 1.f * f, p[1] = 0.f, p[2] = 0.f;
            else p[0] = 1.f * f + 10.f, p[1] = 0.f, p[2] = 0.f;
            return i == 0 || f % 2 == 0;  // the second one blinks in and out of view
        });
        Check(r.wrong == 0, "a vehicle popping into view next to a moving copy", Detail(r).c_str());
    }
    // A busy city: 3000 copies of one car model, 1 in 20 moving at random speeds/directions, the rest parked.
    {
        std::mt19937 rng(42);
        std::uniform_real_distribution<float> u(0.f, 1.f);
        struct Car { float x, y, vx, vy; bool moving; };
        std::vector<Car> cars(3000);
        for (auto& c : cars) {
            c.x = u(rng) * 2000.f, c.y = u(rng) * 2000.f;
            c.moving = u(rng) < 0.05f;
            float a = u(rng) * 6.283f, s = 0.1f + 1.4f * u(rng);
            c.vx = c.moving ? s * std::cos(a) : 0.f, c.vy = c.moving ? s * std::sin(a) : 0.f;
        }
        Result r = Run((uint32_t)cars.size(), 60, [&](uint32_t i, uint32_t f, float* p) {
            p[0] = cars[i].x + cars[i].vx * f, p[1] = cars[i].y + cars[i].vy * f, p[2] = 0.f;
            return true;
        });
        Check(r.wrong == 0 && r.missing == 0, "city of 3000 identical cars, 1 in 20 moving", Detail(r).c_str());
    }
    std::printf(g_failed ? "obj_match_test: %d FAILED\n" : "obj_match_test: all passed\n", g_failed);
    return g_failed ? 1 : 0;
}
