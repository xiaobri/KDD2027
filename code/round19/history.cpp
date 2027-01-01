// Stable undirected CSR. The cursor at prediction time is the exclusive
// upper bound of the history. Both orientations are appended for loops.
#include <algorithm>
#include <cstdint>
#include <vector>

using i32 = int32_t;
using i64 = int64_t;
extern "C" void fill(i32 n, i32 nodes, const i32 *uv, const i64 *time,
                     i32 *offset, i32 *neighbor, i64 *when) {
    std::fill(offset, offset + nodes + 1, 0);
    for (int i = 0; i < 2 * n; ++i) ++offset[uv[i] + 1];
    for (int v = 0; v < nodes; ++v) offset[v + 1] += offset[v];
    std::vector<i32> next(offset, offset + nodes);
    for (int i = 0; i < 2 * n; ++i) {
        const i32 j = next[uv[i]]++;
        neighbor[j] = uv[i ^ 1];
        when[j] = time[i / 2];
    }
}

extern "C" void lookup(i32 nodes, const i32 *uv, const i64 *time, const i32 *offset,
                       i32 rows, const i64 *ix, i32 width, const i32 *dst,
                       i32 *result) {
    std::vector<i32> next(offset, offset + nodes);
    int at = 0;
    for (int i = 0; i < rows; ++i) {
        const i64 r = ix[i];
        while (time[at] < time[r]) {
            ++next[uv[2 * at]];
            ++next[uv[2 * at + 1]];
            ++at;
        }
        *result++ = next[uv[2 * r]];
        for (int k = 0; k < width; ++k) *result++ = next[*dst++];
    }
}
