#include "rknpu2-segmentation.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

static void check_split(int n, const std::vector<int> & cores, int tile, size_t rounds) {
    const int alignment = 32;
    const auto segments = rknpu2::compute_n_segments(n, cores, alignment, tile);
    if (segments.size() != cores.size() * rounds) {
        std::fprintf(stderr, "Unexpected segment count for N=%d, cores=%zu, tile=%d\n", n, cores.size(), tile);
        std::exit(1);
    }

    int offset = 0;
    int min_size = n;
    int max_size = 0;
    for (size_t i = 0; i < segments.size(); ++i) {
        const auto & s = segments[i];
        if (s.offset_n != offset || s.core_id != cores[i % cores.size()] ||
            s.size_n < 0 || s.size_n % alignment != 0 || (rounds > 1 && (s.size_n == 0 || s.size_n > tile))) {
            std::fprintf(stderr, "Invalid segment %zu for N=%d, cores=%zu, tile=%d\n", i, n, cores.size(), tile);
            std::exit(1);
        }
        min_size = std::min(min_size, s.size_n);
        max_size = std::max(max_size, s.size_n);
        offset += s.size_n;
    }
    if (offset != n || max_size - min_size > alignment) {
        std::fprintf(stderr, "Unbalanced or incomplete split for N=%d, cores=%zu, tile=%d\n", n, cores.size(), tile);
        std::exit(1);
    }
}

int main() {
    check_split(32, { 0, 1, 2 }, 8192, 1);
    check_split(32768, { 2 }, 8192, 1);
    check_split(32800, { 2 }, 8192, 5);
    check_split(65536, { 0, 2 }, 8192, 1);
    check_split(65568, { 0, 2 }, 8192, 5);
    check_split(98304, { 0, 1, 2 }, 8192, 1);
    check_split(98336, { 0, 1, 2 }, 8192, 5);
    check_split(131072, { 0, 2 }, 8192, 8);
    check_split(248320, { 0, 1, 2 }, 0, 1);
    check_split(248320, { 0, 1, 2 }, 4096, 21);
    check_split(248320, { 0, 1, 2 }, 8192, 11);
    check_split(248320, { 0, 1, 2 }, 16384, 6);
    return 0;
}
