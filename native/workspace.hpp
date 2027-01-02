#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace magi2 {
// All row sizes in phase_a and phase_b are expressed in BF16 elements. The
// CUDA kernel aliases the two arenas only after the previous stage completes.
struct Workspace {
    int tiles;
    int m;
    size_t phase_a;
    size_t phase_b;
    size_t bytes;
    size_t before_rot;
    size_t before_output;

    Workspace(int n, int experts, int tile, bool mma, bool i8) {
        // Sum ceil(count[e]/T) <= ceil(sum(count)/T) + (experts - 1).
        tiles = (8 * n + tile - 1) / tile + experts - 1;
        m = tiles * tile;
        before_rot = size_t(experts) * 4096 * (i8 ? 256 : 512);
        before_output = size_t(experts) * 512 * (i8 ? 1024 : 2048);
        if (i8) {
            const size_t gate = before_rot + 768ull * n + 256ull * m + 2ull * (m + n);
            phase_a = (std::max(gate, size_t(1026) * m) + 7) & ~size_t(7);
        } else {
            phase_a = std::max(before_rot + size_t(512) * (m + n), size_t(2048) * m);
        }
        phase_b = std::max(size_t(mma ? 2048 : 4096) * m, before_output + size_t(512) * m);
        // Keep 256 histogram buckets for the fixed-width prefix sum.
        bytes = (phase_a + phase_b) * sizeof(uint16_t) + 3 * tiles * sizeof(void*) +
                (257 + tiles + m + n * 8) * sizeof(int32_t);
    }
};
}
