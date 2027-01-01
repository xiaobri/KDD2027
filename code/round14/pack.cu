// One CUDA lane per byte field. A half warp owns one candidate.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

__global__ void split_pack(const uint8_t *raw, uint8_t *kept, __half *sums, int candidates) {
    const int pos = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = pos >> 4;
    if (row >= candidates) return;
    const int field = pos & 15;
    const unsigned mask = (threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu;
    const int scale[16] = {0,20,20,3,5,5,20,3,20,3,20,3,20,3,10,3};
    int q[8], total = 0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        q[k] = int(raw[row * 128 + 16 * k + field]);
        total += q[k];
    }
    const int m = __shfl_sync(mask, total, 0, 16) / 255;
    long long best = -1;
    int key = q[0];
    // At two records both distances are equal. Keep the earlier slot.
    if (m > 2) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (k < m) {
                const int v = (q[k] * m - total) * scale[field];
                long long d = v * v;
                #pragma unroll
                for (int b = 8; b >= 1; b >>= 1) d += __shfl_xor_sync(mask, d, b, 16);
                if (d > best) {
                    best = d;
                    key = q[k];
                }
            }
        }
    }
    kept[pos] = uint8_t(key);
    sums[pos] = __int2half_rn(total - key);
}

extern "C" int pack_cuda(const uint8_t *raw, uint8_t *kept, __half *sums,
                         int candidates, cudaStream_t stream) {
    split_pack<<<(candidates + 7)/8, 128, 0, stream>>>(raw, kept, sums, candidates);
    return int(cudaGetLastError());
}
