#pragma once

#include <cstddef>
#include <vector>

namespace rknpu2 {

struct MatrixSegmentN {
    int offset_n;
    int size_n;
    int core_id;
};

// Split aligned output channels evenly. Each additional round uses the same core order.
inline std::vector<MatrixSegmentN> compute_n_segments(int n, const std::vector<int> & cores, int alignment, int tile_n = 0) {
    if (cores.empty() || n <= 0) {
        return {};
    }

    // RK3588 INT8 matmul slows down above 32768 output channels per core.
    size_t count = cores.size();
    if (tile_n > 0 && (size_t) n > 32768 * count) {
        const size_t round_size = tile_n * count;
        count *= (n + round_size - 1) / round_size;
    }

    const int blocks = n / alignment;
    const int base = (int) (blocks / count);
    const size_t extra = blocks % count;
    std::vector<MatrixSegmentN> segments;
    segments.reserve(count);
    int offset = 0;
    for (size_t i = 0; i < count; ++i) {
        const int size = (base + (i < extra ? 1 : 0)) * alignment;
        segments.push_back({ offset, size, cores[i % cores.size()] });
        offset += size;
    }
    return segments;
}

} // namespace rknpu2
