#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <stdio.h>
#include <math.h>

// ============================================================================
// GGML Quantization Block Structures (exact byte-level layout)
// ============================================================================
#pragma pack(push, 1)
struct block_q8_0 {
    uint16_t d;         // half
    int8_t qs[32];      // 32 int8 values
}; // 34 bytes

struct block_q4_K {
    uint16_t d;         // half
    uint16_t dmin;      // half
    uint8_t scales[12]; // 8x 6-bit scales + 8x 6-bit mins
    uint8_t qs[128];    // 256 4-bit values
}; // 144 bytes

struct block_q6_K {
    uint8_t ql[128];    // lower 4 bits
    uint8_t qh[64];     // upper 2 bits
    int8_t  scales[16]; // 8-bit scales
    uint16_t d;         // half
}; // 210 bytes
#pragma pack(pop)

// 4-byte aligned GPU activation Q8_1 block (for sm_89 __dp4a!)
struct alignas(4) block_q8_1_gpu {
    float d;       // scale = amax / 127
    float s;       // d * sum(qs[0..31])
    int8_t qs[32]; // 32 quantized int8 values
}; // 40 bytes per 32 floats

__device__ __forceinline__ float half_u16_to_f32(uint16_t h) {
    __half hh;
    memcpy(&hh, &h, sizeof(uint16_t));
    return __half2float(hh);
}

__device__ __forceinline__ float bf16_u16_to_f32(uint16_t h) {
    return __uint_as_float((uint32_t)h << 16);
}

__device__ __forceinline__ void get_scale_min_k4_dev(int j, const uint8_t* __restrict__ q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)  | ((q[j]     >> 6) << 4);
    }
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ int warp_reduce_sum_i32(int v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_f32(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

// ============================================================================
// 1. F32 -> Q8_1 Activation Quantizer (1 warp per 32 floats, <2 us!)
// ============================================================================
__global__ void quantize_f32_to_q81_kernel(
    const float* __restrict__ x,
    block_q8_1_gpu* __restrict__ y,
    int in_dim,
    int rows
) {
    int nb = in_dim >> 5;
    int global_warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int total_blocks = rows * nb;
    if (global_warp >= total_blocks) return;

    const float* xb = x + (size_t)global_warp * 32;
    float v = xb[lane];
    float amax = warp_reduce_max(fabsf(v));
    amax = __shfl_sync(0xFFFFFFFFu, amax, 0);
    float d = amax / 127.0f;
    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = max(-127, min(127, __float2int_rn(v * id)));
    int sum_q = warp_reduce_sum_i32(q);
    y[global_warp].qs[lane] = (int8_t)q;
    if (lane == 0) {
        y[global_warp].d = d;
        y[global_warp].s = d * (float)sum_q;
    }
}

static block_q8_1_gpu* g_q81_scratch = nullptr;
static size_t g_q81_scratch_blocks = 0;

static inline block_q8_1_gpu* ensure_q81_scratch(size_t blocks) {
    if (blocks > g_q81_scratch_blocks) {
        if (g_q81_scratch) cudaFree(g_q81_scratch);
        cudaMalloc(&g_q81_scratch, blocks * sizeof(block_q8_1_gpu));
        g_q81_scratch_blocks = blocks;
    }
    return g_q81_scratch;
}

static inline block_q8_1_gpu* quantize_on_stream(const float* X, int in_dim, int rows, cudaStream_t st) {
    int nb = in_dim >> 5;
    int total_blocks = rows * nb;
    block_q8_1_gpu* dst = ensure_q81_scratch((size_t)total_blocks);
    int grid = (total_blocks + 7) / 8;
    quantize_f32_to_q81_kernel<<<grid, 256, 0, st>>>(X, dst, in_dim, rows);
    return dst;
}

// ============================================================================
// 2. Dot Products: Q4_K (__dp4a), Q6_K (Coalesced Row-Planar & AoS __dp4a), BF16 (uint4), F32
// ============================================================================
// Row-Planar Coalesced Q6_K super-group: 8 consecutive Q6_K blocks (2048 weights) repacked in-place
// into 1680 bytes (0 extra VRAM, 16-byte aligned!) for 5 coalesced uint4 loads per 2048 weights!
// Layout per 1680-byte super-group:
//   [   0 ..  512): uint4 ql_a[32]   (blk 0..3 for each lane)
//   [ 512 .. 1024): uint4 ql_b[32]   (blk 4..7 for each lane)
//   [1024 .. 1280): uint4 qh_a[16]   (blk 0..3 for each qh_idx = (lane>>4)*8 + (lane&7))
//   [1280 .. 1536): uint4 qh_b[16]   (blk 4..7 for each qh_idx)
//   [1536 .. 1664): uint4 sc_p[8]    (sc_lo/sc_hi packed int8 pairs for blk 0..7, k=(h<<2)|(p<<1)|(t>>2))
//   [1664 .. 1680): uint4 d_vec      (8x fp16 d for blk 0..7)
__device__ __forceinline__ float dot_q6k_planar_4blks(
    uint4 ql4,
    uint4 qh4,
    uint32_t sc01,
    uint32_t sc23,
    uint32_t d01,
    uint32_t d23,
    const block_q8_1_gpu* __restrict__ xq_base,
    int xb_lo_off,
    int xb_hi_off,
    int t,
    int qh_sh_lo,
    int qh_sh_hi
) {
    float acc = 0.0f;
    auto step_blk = [&](uint32_t qlw, uint32_t qhw, uint32_t sc_pair, float d, const block_q8_1_gpu* xb) {
        uint32_t u_lo = (qlw & 0x0F0F0F0Fu) | (((qhw >> qh_sh_lo) & 0x03030303u) << 4);
        uint32_t nm_lo = (~u_lo) & 0x20202020u;
        int32_t  q_lo = (int32_t)((u_lo & 0x1F1F1F1Fu) | nm_lo | (nm_lo << 1) | (nm_lo << 2));

        uint32_t u_hi = ((qlw >> 4) & 0x0F0F0F0Fu) | (((qhw >> qh_sh_hi) & 0x03030303u) << 4);
        uint32_t nm_hi = (~u_hi) & 0x20202020u;
        int32_t  q_hi = (int32_t)((u_hi & 0x1F1F1F1Fu) | nm_hi | (nm_hi << 1) | (nm_hi << 2));

        const block_q8_1_gpu& xb1 = xb[xb_lo_off];
        const block_q8_1_gpu& xb2 = xb[xb_hi_off];
        int32_t x1 = *((const int32_t*)(xb1.qs + t * 4));
        int32_t x2 = *((const int32_t*)(xb2.qs + t * 4));

        int32_t p1 = __dp4a(q_lo, x1, 0);
        int32_t p2 = __dp4a(q_hi, x2, 0);
        int32_t sc1 = (int32_t)(int8_t)(sc_pair & 0xFFu);
        int32_t sc2 = (int32_t)(int8_t)((sc_pair >> 8) & 0xFFu);
        acc = fmaf(d, (float)(sc1 * p1) * xb1.d + (float)(sc2 * p2) * xb2.d, acc);
    };
    step_blk(ql4.x, qh4.x, sc01 & 0xFFFFu, half_u16_to_f32((uint16_t)(d01 & 0xFFFFu)), xq_base + 0);
    step_blk(ql4.y, qh4.y, sc01 >> 16,     half_u16_to_f32((uint16_t)(d01 >> 16)),     xq_base + 8);
    step_blk(ql4.z, qh4.z, sc23 & 0xFFFFu, half_u16_to_f32((uint16_t)(d23 & 0xFFFFu)), xq_base + 16);
    step_blk(ql4.w, qh4.w, sc23 >> 16,     half_u16_to_f32((uint16_t)(d23 >> 16)),     xq_base + 24);
    return acc;
}

__global__ void gemv_q6k_planar_dp4a_kernel(
    const uint8_t* __restrict__ W,
    const block_q8_1_gpu* __restrict__ XQ,
    float* __restrict__ Y,
    int out_dim,
    int in_dim,
    int batch
) {
    int b = blockIdx.y;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp_id;
    if (row >= out_dim || b >= batch) return;

    int n_sg = in_dim >> 11; // groups of 2048 elems (8 blocks = 1680B)
    const int h = lane >> 4;
    const int p = (lane >> 3) & 1;
    const int t = lane & 7;
    const int qh_idx = (h << 3) | t;
    const int sc_key = (h << 2) | (p << 1) | (t >> 2);
    const int qh_sh_lo = p * 2;
    const int qh_sh_hi = 4 + p * 2;
    const int xb_lo_off = h * 4 + p;
    const int xb_hi_off = h * 4 + p + 2;

    const uint8_t* w_row = W + (size_t)row * (size_t)n_sg * 1680;
    const block_q8_1_gpu* xq = XQ + (size_t)b * (in_dim >> 5);
    float acc = 0.0f;

    for (int sg = 0; sg < n_sg; ++sg) {
        const uint8_t* base = w_row + (size_t)sg * 1680;
        const block_q8_1_gpu* xg = xq + (size_t)sg * 64;
        uint4 sc_v = __ldg((const uint4*)(base + 1536) + sc_key);
        uint4 d_v  = __ldg((const uint4*)(base + 1664));
        {
            uint4 ql_a = __ldg((const uint4*)(base + 0)    + lane);
            uint4 qh_a = __ldg((const uint4*)(base + 1024) + qh_idx);
            acc += dot_q6k_planar_4blks(ql_a, qh_a, sc_v.x, sc_v.y, d_v.x, d_v.y, xg + 0,  xb_lo_off, xb_hi_off, t, qh_sh_lo, qh_sh_hi);
        }
        {
            uint4 ql_b = __ldg((const uint4*)(base + 512)  + lane);
            uint4 qh_b = __ldg((const uint4*)(base + 1280) + qh_idx);
            acc += dot_q6k_planar_4blks(ql_b, qh_b, sc_v.z, sc_v.w, d_v.z, d_v.w, xg + 32, xb_lo_off, xb_hi_off, t, qh_sh_lo, qh_sh_hi);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) Y[(size_t)b * out_dim + row] = acc;
}

template<int B>
__global__ void gemm_q6k_planar_dp4a_batch_t_kernel(
    const uint8_t* __restrict__ W,
    const block_q8_1_gpu* __restrict__ XQ,
    float* __restrict__ Y,
    int out_dim,
    int in_dim
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp_id;
    if (row >= out_dim) return;

    int n_sg = in_dim >> 11;
    int nb_q8 = in_dim >> 5;
    const int h = lane >> 4;
    const int p = (lane >> 3) & 1;
    const int t = lane & 7;
    const int qh_idx = (h << 3) | t;
    const int sc_key = (h << 2) | (p << 1) | (t >> 2);
    const int qh_sh_lo = p * 2;
    const int qh_sh_hi = 4 + p * 2;
    const int xb_lo_off = h * 4 + p;
    const int xb_hi_off = h * 4 + p + 2;

    const uint8_t* w_row = W + (size_t)row * (size_t)n_sg * 1680;
    float acc[B];
    #pragma unroll
    for (int b = 0; b < B; ++b) acc[b] = 0.0f;

    auto accum_sub = [&](uint4 ql4, uint4 qh4, uint32_t sc01, uint32_t sc23, uint32_t d01, uint32_t d23, int xoff) {
        auto step_b = [&](uint32_t qlw, uint32_t qhw, uint32_t sc_pair, float d, int boff) {
            uint32_t u_lo = (qlw & 0x0F0F0F0Fu) | (((qhw >> qh_sh_lo) & 0x03030303u) << 4);
            uint32_t nm_lo = (~u_lo) & 0x20202020u;
            int32_t  q_lo = (int32_t)((u_lo & 0x1F1F1F1Fu) | nm_lo | (nm_lo << 1) | (nm_lo << 2));

            uint32_t u_hi = ((qlw >> 4) & 0x0F0F0F0Fu) | (((qhw >> qh_sh_hi) & 0x03030303u) << 4);
            uint32_t nm_hi = (~u_hi) & 0x20202020u;
            int32_t  q_hi = (int32_t)((u_hi & 0x1F1F1F1Fu) | nm_hi | (nm_hi << 1) | (nm_hi << 2));

            float dsc1 = d * (float)(int8_t)(sc_pair & 0xFFu);
            float dsc2 = d * (float)(int8_t)((sc_pair >> 8) & 0xFFu);
            #pragma unroll
            for (int b = 0; b < B; ++b) {
                const block_q8_1_gpu& xb1 = XQ[(size_t)b * nb_q8 + boff + xb_lo_off];
                const block_q8_1_gpu& xb2 = XQ[(size_t)b * nb_q8 + boff + xb_hi_off];
                int32_t x1 = *((const int32_t*)(xb1.qs + t * 4));
                int32_t x2 = *((const int32_t*)(xb2.qs + t * 4));
                acc[b] += dsc1 * xb1.d * (float)__dp4a(q_lo, x1, 0)
                        + dsc2 * xb2.d * (float)__dp4a(q_hi, x2, 0);
            }
        };
        step_b(ql4.x, qh4.x, sc01 & 0xFFFFu, half_u16_to_f32((uint16_t)(d01 & 0xFFFFu)), xoff + 0);
        step_b(ql4.y, qh4.y, sc01 >> 16,     half_u16_to_f32((uint16_t)(d01 >> 16)),     xoff + 8);
        step_b(ql4.z, qh4.z, sc23 & 0xFFFFu, half_u16_to_f32((uint16_t)(d23 & 0xFFFFu)), xoff + 16);
        step_b(ql4.w, qh4.w, sc23 >> 16,     half_u16_to_f32((uint16_t)(d23 >> 16)),     xoff + 24);
    };

    for (int sg = 0; sg < n_sg; ++sg) {
        const uint8_t* base = w_row + (size_t)sg * 1680;
        uint4 sc_v = __ldg((const uint4*)(base + 1536) + sc_key);
        uint4 d_v  = __ldg((const uint4*)(base + 1664));
        {
            uint4 ql_a = __ldg((const uint4*)(base + 0)    + lane);
            uint4 qh_a = __ldg((const uint4*)(base + 1024) + qh_idx);
            accum_sub(ql_a, qh_a, sc_v.x, sc_v.y, d_v.x, d_v.y, sg * 64 + 0);
        }
        {
            uint4 ql_b = __ldg((const uint4*)(base + 512)  + lane);
            uint4 qh_b = __ldg((const uint4*)(base + 1280) + qh_idx);
            accum_sub(ql_b, qh_b, sc_v.z, sc_v.w, d_v.z, d_v.w, sg * 64 + 32);
        }
    }

    #pragma unroll
    for (int b = 0; b < B; ++b) {
        float s = warp_reduce_sum(acc[b]);
        if (lane == 0) Y[(size_t)b * out_dim + row] = s;
    }
}

__device__ __forceinline__ float dot_row_q4k_dp4a(
    const block_q4_K* __restrict__ w_row,
    const block_q8_1_gpu* __restrict__ xq,
    int nb,
    int lane
) {
    const int j = lane >> 3;
    const int t = lane & 7;
    float acc = 0.0f;

    for (int blk = 0; blk < nb; ++blk) {
        const block_q4_K* bptr = &w_row[blk];
        uint32_t dd = __ldg((const uint32_t*)bptr);
        float d    = half_u16_to_f32((uint16_t)(dd & 0xFFFFu));
        float dmin = half_u16_to_f32((uint16_t)(dd >> 16));

        uint8_t sc1, m1, sc2, m2;
        get_scale_min_k4_dev(2 * j,     bptr->scales, sc1, m1);
        get_scale_min_k4_dev(2 * j + 1, bptr->scales, sc2, m2);

        uint32_t q4 = __ldg((const uint32_t*)(bptr->qs + j * 32 + t * 4));
        int32_t q_lo = (int32_t)(q4 & 0x0F0F0F0Fu);
        int32_t q_hi = (int32_t)((q4 >> 4) & 0x0F0F0F0Fu);

        const block_q8_1_gpu& xb1 = xq[blk * 8 + 2 * j];
        const block_q8_1_gpu& xb2 = xq[blk * 8 + 2 * j + 1];
        int32_t x1 = *((const int32_t*)(xb1.qs + t * 4));
        int32_t x2 = *((const int32_t*)(xb2.qs + t * 4));

        int32_t p1 = __dp4a(q_lo, x1, 0);
        int32_t p2 = __dp4a(q_hi, x2, 0);

        float val = d * ((float)sc1 * xb1.d * (float)p1 + (float)sc2 * xb2.d * (float)p2);
        if (t == 0) {
            val -= dmin * ((float)m1 * xb1.s + (float)m2 * xb2.s);
        }
        acc += val;
    }
    return warp_reduce_sum(acc);
}

__device__ __forceinline__ uint32_t load_u32_2b(const uint8_t* __restrict__ p) {
    uint16_t lo = __ldg((const uint16_t*)p);
    uint16_t hi = __ldg((const uint16_t*)(p + 2));
    return (uint32_t)lo | ((uint32_t)hi << 16);
}

// Ultra-fast 1-pass sm_89 __dp4a Q6_K x Q8_1 dot product (ZERO SMEM, ZERO __syncthreads(), ZERO h-loop!)
// 32 lanes cover ALL 256 elements in ONE pass:
//   h = lane >> 4 (0..1 -> 128-elem half)
//   p = (lane >> 3) & 1 (0 -> ql[0..31], 1 -> ql[32..63])
//   t = lane & 7 (0..7 -> 4 consecutive bytes!)
// Each lane loads ql ONCE and qh ONCE -> 2x __dp4a (low nibbles + high nibbles)!
__device__ __forceinline__ float dot_row_q6k_dp4a(
    const block_q6_K* __restrict__ w_row,
    const block_q8_1_gpu* __restrict__ xq,
    int nb,
    int lane
) {
    const int h = lane >> 4;            // 0 or 1
    const int p = (lane >> 3) & 1;      // 0 or 1
    const int t = lane & 7;             // 0..7
    const int ql_off = h * 64 + p * 32 + t * 4;
    const int qh_off = h * 32 + t * 4;
    const int qh_sh_lo = p * 2;         // 0 or 2
    const int qh_sh_hi = 4 + p * 2;     // 4 or 6
    const int sc_lo_idx = h * 8 + p * 2 + (t >> 2);
    const int sc_hi_idx = h * 8 + (p + 2) * 2 + (t >> 2);
    const int xb_lo_off = h * 4 + p;
    const int xb_hi_off = h * 4 + p + 2;
    float acc = 0.0f;

    for (int blk = 0; blk < nb; ++blk) {
        const block_q6_K* bptr = &w_row[blk];
        float d = half_u16_to_f32(__ldg(&bptr->d));

        uint32_t ql4 = load_u32_2b(bptr->ql + ql_off);
        uint32_t qh4 = load_u32_2b(bptr->qh + qh_off);

        uint32_t u_lo = (ql4 & 0x0F0F0F0Fu) | (((qh4 >> qh_sh_lo) & 0x03030303u) << 4);
        uint32_t nm_lo = (~u_lo) & 0x20202020u;
        int32_t  q_lo = (int32_t)((u_lo & 0x1F1F1F1Fu) | nm_lo | (nm_lo << 1) | (nm_lo << 2));

        uint32_t u_hi = ((ql4 >> 4) & 0x0F0F0F0Fu) | (((qh4 >> qh_sh_hi) & 0x03030303u) << 4);
        uint32_t nm_hi = (~u_hi) & 0x20202020u;
        int32_t  q_hi = (int32_t)((u_hi & 0x1F1F1F1Fu) | nm_hi | (nm_hi << 1) | (nm_hi << 2));

        const block_q8_1_gpu& xb1 = xq[blk * 8 + xb_lo_off];
        const block_q8_1_gpu& xb2 = xq[blk * 8 + xb_hi_off];
        int32_t x1 = *((const int32_t*)(xb1.qs + t * 4));
        int32_t x2 = *((const int32_t*)(xb2.qs + t * 4));

        int32_t p1 = __dp4a(q_lo, x1, 0);
        int32_t p2 = __dp4a(q_hi, x2, 0);
        int32_t sc1 = (int32_t)__ldg(&bptr->scales[sc_lo_idx]);
        int32_t sc2 = (int32_t)__ldg(&bptr->scales[sc_hi_idx]);

        acc = fmaf(d, (float)(sc1 * p1) * xb1.d + (float)(sc2 * p2) * xb2.d, acc);
    }
    return warp_reduce_sum(acc);
}

__device__ __forceinline__ float dot_row_q6k_f32(
    const block_q6_K* __restrict__ w_row,
    const float* __restrict__ x_row,
    int nb,
    int lane
) {
    float acc = 0.0f;
    int is = lane >> 4;
    for (int blk = 0; blk < nb; ++blk) {
        const block_q6_K* bptr = &w_row[blk];
        float d = half_u16_to_f32(__ldg(&bptr->d));
        const float* xb = x_row + blk * 256;

        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint8_t* ql = bptr->ql + h * 64;
            const uint8_t* qh = bptr->qh + h * 32;
            const int8_t*  sc = bptr->scales + h * 8;
            const float* xh = xb + h * 128;

            uint8_t ql0 = __ldg(&ql[lane]);
            uint8_t ql1 = __ldg(&ql[lane + 32]);
            uint8_t qhb = __ldg(&qh[lane]);

            int q1 = ((ql0 & 0xF) | (((qhb >> 0) & 3) << 4)) - 32;
            int q2 = ((ql1 & 0xF) | (((qhb >> 2) & 3) << 4)) - 32;
            int q3 = ((ql0 >> 4)  | (((qhb >> 4) & 3) << 4)) - 32;
            int q4 = ((ql1 >> 4)  | (((qhb >> 6) & 3) << 4)) - 32;

            float s = 0.0f;
            s = fmaf((float)((int)__ldg(&sc[is + 0]) * q1), xh[lane + 0],  s);
            s = fmaf((float)((int)__ldg(&sc[is + 2]) * q2), xh[lane + 32], s);
            s = fmaf((float)((int)__ldg(&sc[is + 4]) * q3), xh[lane + 64], s);
            s = fmaf((float)((int)__ldg(&sc[is + 6]) * q4), xh[lane + 96], s);
            acc = fmaf(d, s, acc);
        }
    }
    return warp_reduce_sum(acc);
}

// ============================================================================
// 3. GEMV & Weight-Reuse Batch GEMM (Q4_K, Q6_K, BF16, F32)
// ============================================================================
// Q8_0 x Q8_1 using sm_89 __dp4a! (32 lanes = 4 groups of 8 lanes -> 128 elems/iter, 220+ GB/s!)
__device__ __forceinline__ float dot_row_q80_dp4a(
    const block_q8_0* __restrict__ w_row,
    const block_q8_1_gpu* __restrict__ xq,
    int nb,
    int lane
) {
    const int g = lane >> 3; // 0..3
    const int t = lane & 7;  // 0..7
    float acc = 0.0f;
    for (int blk = g; blk < nb; blk += 4) {
        const block_q8_0* bptr = &w_row[blk];
        float dw = half_u16_to_f32(__ldg(&bptr->d));
        int32_t w4 = (int32_t)load_u32_2b((const uint8_t*)(bptr->qs + t * 4));
        int32_t x4 = *((const int32_t*)(xq[blk].qs + t * 4));
        acc = fmaf(dw * xq[blk].d, (float)__dp4a(w4, x4, 0), acc);
    }
    return warp_reduce_sum(acc);
}

// Q8_0 GEMV (B=1) and Weight-Reuse Batch GEMM (B=2..8)
__global__ void gemv_q80_kernel(const block_q8_0* __restrict__ W, const block_q8_1_gpu* __restrict__ XQ, float* __restrict__ Y, int out_dim, int in_dim, int batch) {
    int b = blockIdx.y;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp_id;
    if (row >= out_dim || b >= batch) return;
    int nb = in_dim >> 5;
    const block_q8_1_gpu* xq = XQ + (size_t)b * nb;
    float acc = dot_row_q80_dp4a(W + (size_t)row * nb, xq, nb, lane);
    if (lane == 0) Y[(size_t)b * out_dim + row] = acc;
}

// 4-warp cooperative wide-K Q8_0 GEMV for small out_dim (e.g. router [2048 -> 256]!)
__global__ void gemv_q80_wide_k_kernel(const block_q8_0* __restrict__ W, const block_q8_1_gpu* __restrict__ XQ, float* __restrict__ Y, int out_dim, int in_dim) {
    int row = blockIdx.x;
    if (row >= out_dim) return;
    int wid = threadIdx.x >> 5;  // 0..3
    int lane = threadIdx.x & 31; // 0..31
    int nb = in_dim >> 5;
    const block_q8_0* w_row = W + (size_t)row * nb;
    const int g = wid * 4 + (lane >> 3); // 0..15 (16 blocks = 512 elems per iter!)
    const int t = lane & 7;
    float acc = 0.0f;
    for (int blk = g; blk < nb; blk += 16) {
        const block_q8_0* bptr = &w_row[blk];
        float dw = half_u16_to_f32(__ldg(&bptr->d));
        int32_t w4 = (int32_t)load_u32_2b((const uint8_t*)(bptr->qs + t * 4));
        int32_t x4 = *((const int32_t*)(XQ[blk].qs + t * 4));
        acc = fmaf(dw * XQ[blk].d, (float)__dp4a(w4, x4, 0), acc);
    }
    acc = warp_reduce_sum(acc);
    __shared__ float smem[4];
    if (lane == 0) smem[wid] = acc;
    __syncthreads();
    if (wid == 0 && lane == 0) {
        Y[row] = smem[0] + smem[1] + smem[2] + smem[3];
    }
}

// 4-warp cooperative wide-K Q8_0 GEMM for small out_dim (e.g. router [2048 -> 256]) with weight reuse across batch=2..8!
__global__ void gemm_q80_wide_k_batch_kernel(const block_q8_0* __restrict__ W, const block_q8_1_gpu* __restrict__ XQ, float* __restrict__ Y, int out_dim, int in_dim, int batch) {
    int row = blockIdx.x;
    if (row >= out_dim) return;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int nb = in_dim >> 5;
    const block_q8_0* w_row = W + (size_t)row * nb;
    const int g = wid * 4 + (lane >> 3);
    const int t = lane & 7;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int blk = g; blk < nb; blk += 16) {
        const block_q8_0* bptr = &w_row[blk];
        float dw = half_u16_to_f32(__ldg(&bptr->d));
        int32_t w4 = (int32_t)load_u32_2b((const uint8_t*)(bptr->qs + t * 4));
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            if (b >= batch) break;
            const block_q8_1_gpu& xb = XQ[(size_t)b * nb + blk];
            int32_t x4 = *((const int32_t*)(xb.qs + t * 4));
            acc[b] = fmaf(dw * xb.d, (float)__dp4a(w4, x4, 0), acc[b]);
        }
    }
    __shared__ float smem[4][8];
    for (int b = 0; b < batch; ++b) {
        float s = warp_reduce_sum(acc[b]);
        if (lane == 0) smem[wid][b] = s;
    }
    __syncthreads();
    if (wid == 0 && lane < batch) {
        Y[(size_t)lane * out_dim + row] = smem[0][lane] + smem[1][lane] + smem[2][lane] + smem[3][lane];
    }
}

__global__ void gemm_q80_batch_kernel(const block_q8_0* __restrict__ W, const block_q8_1_gpu* __restrict__ XQ, float* __restrict__ Y, int out_dim, int in_dim, int batch) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp_id;
    if (row >= out_dim) return;
    int nb = in_dim >> 5;
    const int g = lane >> 3;
    const int t = lane & 7;
    const block_q8_0* w_row = W + (size_t)row * nb;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int blk = g; blk < nb; blk += 4) {
        const block_q8_0* bptr = &w_row[blk];
        float dw = half_u16_to_f32(__ldg(&bptr->d));
        int32_t w4 = (int32_t)load_u32_2b((const uint8_t*)(bptr->qs + t * 4));
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            if (b >= batch) break;
            const block_q8_1_gpu& xb = XQ[(size_t)b * nb + blk];
            int32_t x4 = *((const int32_t*)(xb.qs + t * 4));
            acc[b] = fmaf(dw * xb.d, (float)__dp4a(w4, x4, 0), acc[b]);
        }
    }
    for (int b = 0; b < batch; ++b) {
        float s = warp_reduce_sum(acc[b]);
        if (lane == 0) Y[(size_t)b * out_dim + row] = s;
    }
}

// FUSED HC Down+Inject + Scale(1/hc) + SiLU/Split (Q8_0, 4-warp wide-K per row -> 260 blocks x 4 warps = 1040 warps!)
__global__ void hc_down_inject_silu_q80_b1_kernel(
    const block_q8_0* __restrict__ W,   // [out_dim (260 or 256), hc_dim (8192)] Q8_0
    const block_q8_1_gpu* __restrict__ XQ,
    float* __restrict__ lo_out,         // [hc_lr (256)]
    float* __restrict__ inject_out,     // [hc (4)] or nullptr
    int out_dim,
    int in_dim,
    int hc_lr,
    int hc
) {
    int row = blockIdx.x;
    if (row >= out_dim) return;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int nb = in_dim >> 5; // 256 blocks
    const block_q8_0* w_row = W + (size_t)row * nb;
    const int g = wid * 4 + (lane >> 3);
    const int t = lane & 7;
    float acc = 0.0f;
    for (int blk = g; blk < nb; blk += 16) {
        const block_q8_0* bptr = &w_row[blk];
        float dw = half_u16_to_f32(__ldg(&bptr->d));
        int32_t w4 = (int32_t)load_u32_2b((const uint8_t*)(bptr->qs + t * 4));
        int32_t x4 = *((const int32_t*)(XQ[blk].qs + t * 4));
        acc = fmaf(dw * XQ[blk].d, (float)__dp4a(w4, x4, 0), acc);
    }
    acc = warp_reduce_sum(acc);
    __shared__ float smem[4];
    if (lane == 0) smem[wid] = acc;
    __syncthreads();
    if (wid == 0 && lane == 0) {
        float val = (smem[0] + smem[1] + smem[2] + smem[3]) * (1.0f / (float)hc);
        if (row < hc_lr) {
            lo_out[row] = silu_f32(val);
        } else if (inject_out != nullptr) {
            inject_out[row - hc_lr] = val;
        }
    }
}

// FUSED HC Up (Q8_0 [256 -> 8192]) + Sigmoid Gate + Stream Mean -> mixed[2048]!
// Each warp computes ONE output dim `d` across ALL 4 streams `s = 0..3`, reusing lo_q81 in registers 4x!
// Eliminates d_hc_gate (5 MB/tok) + eliminates 80 kernel launches/tok!
__global__ void hc_up_pre_gated_q80_b1_kernel(
    const block_q8_0* __restrict__ W_up,   // [4 * 2048, 256] Q8_0 (nb = 8)
    const block_q8_1_gpu* __restrict__ LOQ,// [8] Q8_1 blocks of lo[256]
    const float* __restrict__ xn,          // [4, 2048]
    float* __restrict__ mixed_out,         // [2048]
    int n_embd,
    int hc,
    int hc_lr
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int d = blockIdx.x * 8 + warp_id;
    if (d >= n_embd) return;

    const int nb = hc_lr >> 5; // 8
    const int g = lane >> 3;   // 0..3
    const int t = lane & 7;    // 0..7

    // Load lo_q81 (2 blocks per lane for hc_lr=256!) ONCE into registers and reuse across all 4 streams!
    int32_t x0 = *((const int32_t*)(LOQ[g].qs + t * 4));
    float  xd0 = LOQ[g].d;
    int32_t x1 = *((const int32_t*)(LOQ[g + 4].qs + t * 4));
    float  xd1 = LOQ[g + 4].d;

    float sum = 0.0f;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const block_q8_0* w_row = W_up + (size_t)(s * n_embd + d) * nb;
        const block_q8_0* b0 = &w_row[g];
        const block_q8_0* b1 = &w_row[g + 4];
        float dw0 = half_u16_to_f32(__ldg(&b0->d));
        float dw1 = half_u16_to_f32(__ldg(&b1->d));
        int32_t w0 = (int32_t)load_u32_2b((const uint8_t*)(b0->qs + t * 4));
        int32_t w1 = (int32_t)load_u32_2b((const uint8_t*)(b1->qs + t * 4));
        float g_val = fmaf(dw0 * xd0, (float)__dp4a(w0, x0, 0), dw1 * xd1 * (float)__dp4a(w1, x1, 0));
        g_val = warp_reduce_sum(g_val);
        if (lane == 0) {
            sum = fmaf(xn[(size_t)s * n_embd + d], sigmoid_f32(g_val), sum);
        }
    }
    if (lane == 0) {
        mixed_out[d] = sum * (1.0f / (float)hc);
    }
}

// FUSED Batched HC Down+Inject + Scale(1/hc) + SiLU/Split (Q8_0, 4-warp wide-K, weight reuse across batch=2..8!)
__global__ void hc_down_inject_silu_q80_batch_kernel(
    const block_q8_0* __restrict__ W,
    const block_q8_1_gpu* __restrict__ XQ,
    float* __restrict__ lo_out,     // [batch, hc_lr]
    float* __restrict__ inject_out, // [batch, hc] or nullptr
    int out_dim,
    int in_dim,
    int hc_lr,
    int hc,
    int batch
) {
    int row = blockIdx.x;
    if (row >= out_dim) return;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int nb = in_dim >> 5;
    const block_q8_0* w_row = W + (size_t)row * nb;
    const int g = wid * 4 + (lane >> 3);
    const int t = lane & 7;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int blk = g; blk < nb; blk += 16) {
        const block_q8_0* bptr = &w_row[blk];
        float dw = half_u16_to_f32(__ldg(&bptr->d));
        int32_t w4 = (int32_t)load_u32_2b((const uint8_t*)(bptr->qs + t * 4));
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            if (b >= batch) break;
            const block_q8_1_gpu& xb = XQ[(size_t)b * nb + blk];
            int32_t x4 = *((const int32_t*)(xb.qs + t * 4));
            acc[b] = fmaf(dw * xb.d, (float)__dp4a(w4, x4, 0), acc[b]);
        }
    }
    __shared__ float smem[4][8];
    for (int b = 0; b < batch; ++b) {
        float s = warp_reduce_sum(acc[b]);
        if (lane == 0) smem[wid][b] = s;
    }
    __syncthreads();
    if (wid == 0 && lane < batch) {
        float val = (smem[0][lane] + smem[1][lane] + smem[2][lane] + smem[3][lane]) * (1.0f / (float)hc);
        if (row < hc_lr) {
            lo_out[(size_t)lane * hc_lr + row] = silu_f32(val);
        } else if (inject_out != nullptr) {
            inject_out[(size_t)lane * hc + (row - hc_lr)] = val;
        }
    }
}

// FUSED Batched HC Up (Q8_0 [256 -> 8192]) + Sigmoid Gate + Stream Mean -> mixed[batch, 2048]!
// Reads W_up ONCE and reuses across batch=2..4!
__global__ void hc_up_pre_gated_q80_batch_kernel(
    const block_q8_0* __restrict__ W_up,
    const block_q8_1_gpu* __restrict__ LOQ, // [batch, 8]
    const float* __restrict__ xn,           // [batch, 4, 2048]
    float* __restrict__ mixed_out,          // [batch, 2048]
    int n_embd,
    int hc,
    int hc_lr,
    int batch
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int d = blockIdx.x * 8 + warp_id;
    if (d >= n_embd) return;

    const int nb = hc_lr >> 5; // 8
    const int g = lane >> 3;   // 0..3
    const int t = lane & 7;    // 0..7

    int32_t x0[8], x1[8];
    float xd0[8], xd1[8];
    float sum[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = 0; b < batch; ++b) {
        const block_q8_1_gpu* lb = LOQ + (size_t)b * nb;
        x0[b] = *((const int32_t*)(lb[g].qs + t * 4));
        xd0[b] = lb[g].d;
        x1[b] = *((const int32_t*)(lb[g + 4].qs + t * 4));
        xd1[b] = lb[g + 4].d;
    }

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const block_q8_0* w_row = W_up + (size_t)(s * n_embd + d) * nb;
        const block_q8_0* b0 = &w_row[g];
        const block_q8_0* b1 = &w_row[g + 4];
        float dw0 = half_u16_to_f32(__ldg(&b0->d));
        float dw1 = half_u16_to_f32(__ldg(&b1->d));
        int32_t w0 = (int32_t)load_u32_2b((const uint8_t*)(b0->qs + t * 4));
        int32_t w1 = (int32_t)load_u32_2b((const uint8_t*)(b1->qs + t * 4));
        for (int b = 0; b < batch; ++b) {
            float g_val = fmaf(dw0 * xd0[b], (float)__dp4a(w0, x0[b], 0), dw1 * xd1[b] * (float)__dp4a(w1, x1[b], 0));
            g_val = warp_reduce_sum(g_val);
            if (lane == 0) {
                sum[b] = fmaf(xn[((size_t)b * hc + s) * n_embd + d], sigmoid_f32(g_val), sum[b]);
            }
        }
    }
    if (lane == 0) {
        float inv_hc = 1.0f / (float)hc;
        for (int b = 0; b < batch; ++b) {
            mixed_out[(size_t)b * n_embd + d] = sum[b] * inv_hc;
        }
    }
}

__global__ void gemv_q4k_kernel(const block_q4_K* __restrict__ W, const block_q8_1_gpu* __restrict__ XQ, float* __restrict__ Y, int out_dim, int in_dim, int batch) {
    int b = blockIdx.y;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp_id;
    if (row >= out_dim || b >= batch) return;
    int nb = in_dim >> 8;
    const block_q8_1_gpu* xq = XQ + (size_t)b * (in_dim >> 5);
    float acc = dot_row_q4k_dp4a(W + (size_t)row * nb, xq, nb, lane);
    if (lane == 0) Y[(size_t)b * out_dim + row] = acc;
}

template<int B, int WARPS_PER_BLK>
__global__ void gemm_q4k_batch_t_kernel(const block_q4_K* __restrict__ W, const block_q8_1_gpu* __restrict__ XQ, float* __restrict__ Y, int out_dim, int in_dim) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * WARPS_PER_BLK + warp_id;
    if (row >= out_dim) return;

    int nb = in_dim >> 8;
    int nb_q8 = in_dim >> 5;
    const int j = lane >> 3;
    const int t = lane & 7;
    const block_q4_K* w_row = W + (size_t)row * nb;
    float acc[B];
    #pragma unroll
    for (int b = 0; b < B; ++b) acc[b] = 0.0f;

    for (int blk = 0; blk < nb; ++blk) {
        const block_q4_K* bptr = &w_row[blk];
        uint32_t dd = __ldg((const uint32_t*)bptr);
        float d    = half_u16_to_f32((uint16_t)(dd & 0xFFFFu));
        float dmin = half_u16_to_f32((uint16_t)(dd >> 16));
        uint8_t sc1, m1, sc2, m2;
        get_scale_min_k4_dev(2 * j,     bptr->scales, sc1, m1);
        get_scale_min_k4_dev(2 * j + 1, bptr->scales, sc2, m2);
        uint32_t q4 = __ldg((const uint32_t*)(bptr->qs + j * 32 + t * 4));
        int32_t q_lo = (int32_t)(q4 & 0x0F0F0F0Fu);
        int32_t q_hi = (int32_t)((q4 >> 4) & 0x0F0F0F0Fu);
        float d_sc1 = d * (float)sc1, d_sc2 = d * (float)sc2;
        float dm1 = dmin * (float)m1, dm2 = dmin * (float)m2;

        #pragma unroll
        for (int b = 0; b < B; ++b) {
            const block_q8_1_gpu& xb1 = XQ[(size_t)b * nb_q8 + blk * 8 + 2 * j];
            const block_q8_1_gpu& xb2 = XQ[(size_t)b * nb_q8 + blk * 8 + 2 * j + 1];
            int32_t x1 = *((const int32_t*)(xb1.qs + t * 4));
            int32_t x2 = *((const int32_t*)(xb2.qs + t * 4));
            float val = d_sc1 * xb1.d * (float)__dp4a(q_lo, x1, 0)
                      + d_sc2 * xb2.d * (float)__dp4a(q_hi, x2, 0);
            if (t == 0) val -= (dm1 * xb1.s + dm2 * xb2.s);
            acc[b] += val;
        }
    }
    #pragma unroll
    for (int b = 0; b < B; ++b) {
        float s = warp_reduce_sum(acc[b]);
        if (lane == 0) Y[(size_t)b * out_dim + row] = s;
    }
}

__global__ void gemm_q4k_batch_kernel(const block_q4_K* __restrict__ W, const block_q8_1_gpu* __restrict__ XQ, float* __restrict__ Y, int out_dim, int in_dim, int batch) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp_id;
    if (row >= out_dim) return;

    int nb = in_dim >> 8;
    int nb_q8 = in_dim >> 5;
    const int j = lane >> 3;
    const int t = lane & 7;
    const block_q4_K* w_row = W + (size_t)row * nb;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int blk = 0; blk < nb; ++blk) {
        const block_q4_K* bptr = &w_row[blk];
        uint32_t dd = __ldg((const uint32_t*)bptr);
        float d    = half_u16_to_f32((uint16_t)(dd & 0xFFFFu));
        float dmin = half_u16_to_f32((uint16_t)(dd >> 16));
        uint8_t sc1, m1, sc2, m2;
        get_scale_min_k4_dev(2 * j,     bptr->scales, sc1, m1);
        get_scale_min_k4_dev(2 * j + 1, bptr->scales, sc2, m2);
        uint32_t q4 = __ldg((const uint32_t*)(bptr->qs + j * 32 + t * 4));
        int32_t q_lo = (int32_t)(q4 & 0x0F0F0F0Fu);
        int32_t q_hi = (int32_t)((q4 >> 4) & 0x0F0F0F0Fu);
        float d_sc1 = d * (float)sc1, d_sc2 = d * (float)sc2;
        float dm1 = dmin * (float)m1, dm2 = dmin * (float)m2;

        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            if (b >= batch) break;
            const block_q8_1_gpu& xb1 = XQ[(size_t)b * nb_q8 + blk * 8 + 2 * j];
            const block_q8_1_gpu& xb2 = XQ[(size_t)b * nb_q8 + blk * 8 + 2 * j + 1];
            int32_t x1 = *((const int32_t*)(xb1.qs + t * 4));
            int32_t x2 = *((const int32_t*)(xb2.qs + t * 4));
            float val = d_sc1 * xb1.d * (float)__dp4a(q_lo, x1, 0)
                      + d_sc2 * xb2.d * (float)__dp4a(q_hi, x2, 0);
            if (t == 0) val -= (dm1 * xb1.s + dm2 * xb2.s);
            acc[b] += val;
        }
    }
    for (int b = 0; b < batch; ++b) {
        float s = warp_reduce_sum(acc[b]);
        if (lane == 0) Y[(size_t)b * out_dim + row] = s;
    }
}

template<int B>
__global__ void gemm_q6k_dp4a_batch_t_kernel(
    const block_q6_K* __restrict__ W,
    const block_q8_1_gpu* __restrict__ XQ,
    float* __restrict__ Y,
    int out_dim,
    int in_dim
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp_id;
    if (row >= out_dim) return;

    int nb = in_dim >> 8;
    int nb_q8 = in_dim >> 5;
    const int h = lane >> 4;
    const int p = (lane >> 3) & 1;
    const int t = lane & 7;
    const int ql_off = h * 64 + p * 32 + t * 4;
    const int qh_off = h * 32 + t * 4;
    const int qh_sh_lo = p * 2;
    const int qh_sh_hi = 4 + p * 2;
    const int sc_lo_idx = h * 8 + p * 2 + (t >> 2);
    const int sc_hi_idx = h * 8 + (p + 2) * 2 + (t >> 2);
    const int xb_lo_off = h * 4 + p;
    const int xb_hi_off = h * 4 + p + 2;

    const block_q6_K* w_row = W + (size_t)row * nb;
    float acc[B];
    #pragma unroll
    for (int b = 0; b < B; ++b) acc[b] = 0.0f;

    for (int blk = 0; blk < nb; ++blk) {
        const block_q6_K* bptr = &w_row[blk];
        float d = half_u16_to_f32(__ldg(&bptr->d));

        uint32_t ql4 = load_u32_2b(bptr->ql + ql_off);
        uint32_t qh4 = load_u32_2b(bptr->qh + qh_off);

        uint32_t u_lo = (ql4 & 0x0F0F0F0Fu) | (((qh4 >> qh_sh_lo) & 0x03030303u) << 4);
        uint32_t nm_lo = (~u_lo) & 0x20202020u;
        int32_t  q_lo = (int32_t)((u_lo & 0x1F1F1F1Fu) | nm_lo | (nm_lo << 1) | (nm_lo << 2));

        uint32_t u_hi = ((ql4 >> 4) & 0x0F0F0F0Fu) | (((qh4 >> qh_sh_hi) & 0x03030303u) << 4);
        uint32_t nm_hi = (~u_hi) & 0x20202020u;
        int32_t  q_hi = (int32_t)((u_hi & 0x1F1F1F1Fu) | nm_hi | (nm_hi << 1) | (nm_hi << 2));

        float dsc1 = d * (float)((int32_t)__ldg(&bptr->scales[sc_lo_idx]));
        float dsc2 = d * (float)((int32_t)__ldg(&bptr->scales[sc_hi_idx]));

        #pragma unroll
        for (int b = 0; b < B; ++b) {
            const block_q8_1_gpu& xb1 = XQ[(size_t)b * nb_q8 + blk * 8 + xb_lo_off];
            const block_q8_1_gpu& xb2 = XQ[(size_t)b * nb_q8 + blk * 8 + xb_hi_off];
            int32_t x1 = *((const int32_t*)(xb1.qs + t * 4));
            int32_t x2 = *((const int32_t*)(xb2.qs + t * 4));
            acc[b] += dsc1 * xb1.d * (float)__dp4a(q_lo, x1, 0)
                    + dsc2 * xb2.d * (float)__dp4a(q_hi, x2, 0);
        }
    }
    #pragma unroll
    for (int b = 0; b < B; ++b) {
        float s = warp_reduce_sum(acc[b]);
        if (lane == 0) Y[(size_t)b * out_dim + row] = s;
    }
}

// Ultra-fast 1-pass sm_89 __dp4a Q6_K x Q8_1 Weight-Reuse Batch GEMM (B=2..8)!
// Unpacks each Q6_K weight block ONCE and reuses across all B tokens -> cuts LM Head & Q6_K layers in HALF!
__global__ void gemm_q6k_dp4a_batch_kernel(
    const block_q6_K* __restrict__ W,
    const block_q8_1_gpu* __restrict__ XQ,
    float* __restrict__ Y,
    int out_dim,
    int in_dim,
    int batch
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp_id;
    if (row >= out_dim) return;

    int nb = in_dim >> 8;
    int nb_q8 = in_dim >> 5;
    const int h = lane >> 4;
    const int p = (lane >> 3) & 1;
    const int t = lane & 7;
    const int ql_off = h * 64 + p * 32 + t * 4;
    const int qh_off = h * 32 + t * 4;
    const int qh_sh_lo = p * 2;
    const int qh_sh_hi = 4 + p * 2;
    const int sc_lo_idx = h * 8 + p * 2 + (t >> 2);
    const int sc_hi_idx = h * 8 + (p + 2) * 2 + (t >> 2);
    const int xb_lo_off = h * 4 + p;
    const int xb_hi_off = h * 4 + p + 2;

    const block_q6_K* w_row = W + (size_t)row * nb;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int blk = 0; blk < nb; ++blk) {
        const block_q6_K* bptr = &w_row[blk];
        float d = half_u16_to_f32(__ldg(&bptr->d));

        uint32_t ql4 = load_u32_2b(bptr->ql + ql_off);
        uint32_t qh4 = load_u32_2b(bptr->qh + qh_off);

        uint32_t u_lo = (ql4 & 0x0F0F0F0Fu) | (((qh4 >> qh_sh_lo) & 0x03030303u) << 4);
        uint32_t nm_lo = (~u_lo) & 0x20202020u;
        int32_t  q_lo = (int32_t)((u_lo & 0x1F1F1F1Fu) | nm_lo | (nm_lo << 1) | (nm_lo << 2));

        uint32_t u_hi = ((ql4 >> 4) & 0x0F0F0F0Fu) | (((qh4 >> qh_sh_hi) & 0x03030303u) << 4);
        uint32_t nm_hi = (~u_hi) & 0x20202020u;
        int32_t  q_hi = (int32_t)((u_hi & 0x1F1F1F1Fu) | nm_hi | (nm_hi << 1) | (nm_hi << 2));

        float dsc1 = d * (float)((int32_t)__ldg(&bptr->scales[sc_lo_idx]));
        float dsc2 = d * (float)((int32_t)__ldg(&bptr->scales[sc_hi_idx]));

        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            if (b >= batch) break;
            const block_q8_1_gpu& xb1 = XQ[(size_t)b * nb_q8 + blk * 8 + xb_lo_off];
            const block_q8_1_gpu& xb2 = XQ[(size_t)b * nb_q8 + blk * 8 + xb_hi_off];
            int32_t x1 = *((const int32_t*)(xb1.qs + t * 4));
            int32_t x2 = *((const int32_t*)(xb2.qs + t * 4));
            float val = dsc1 * xb1.d * (float)__dp4a(q_lo, x1, 0)
                      + dsc2 * xb2.d * (float)__dp4a(q_hi, x2, 0);
            acc[b] += val;
        }
    }
    for (int b = 0; b < batch; ++b) {
        float s = warp_reduce_sum(acc[b]);
        if (lane == 0) Y[(size_t)b * out_dim + row] = s;
    }
}

__global__ void gemv_q6k_dp4a_kernel(const block_q6_K* __restrict__ W, const block_q8_1_gpu* __restrict__ XQ, float* __restrict__ Y, int out_dim, int in_dim, int batch) {
    int b = blockIdx.y;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp_id;
    if (row >= out_dim || b >= batch) return;
    int nb = in_dim >> 8;
    const block_q8_1_gpu* xq = XQ + (size_t)b * (in_dim >> 5);
    float acc = dot_row_q6k_dp4a(W + (size_t)row * nb, xq, nb, lane);
    if (lane == 0) Y[(size_t)b * out_dim + row] = acc;
}

__global__ void gemv_q6k_kernel(const block_q6_K* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y, int out_dim, int in_dim, int batch) {
    extern __shared__ float sx[];
    int b = blockIdx.y;
    if (b >= batch) return;
    const float* x_g = X + (size_t)b * in_dim;
    for (int i = threadIdx.x; i < in_dim; i += blockDim.x) sx[i] = x_g[i];
    __syncthreads();

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp_id;
    if (row >= out_dim) return;
    int nb = in_dim >> 8;
    float acc = dot_row_q6k_f32(W + (size_t)row * nb, sx, nb, lane);
    if (lane == 0) Y[(size_t)b * out_dim + row] = acc;
}

__global__ void gemm_q6k_batch_kernel(const block_q6_K* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y, int out_dim, int in_dim, int batch) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp_id;
    if (row >= out_dim) return;

    int nb = in_dim >> 8;
    int is = lane >> 4;
    const block_q6_K* w_row = W + (size_t)row * nb;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int blk = 0; blk < nb; ++blk) {
        const block_q6_K* bptr = &w_row[blk];
        float d = half_u16_to_f32(__ldg(&bptr->d));
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint8_t* ql = bptr->ql + h * 64;
            const uint8_t* qh = bptr->qh + h * 32;
            const int8_t*  sc = bptr->scales + h * 8;
            uint8_t ql0 = __ldg(&ql[lane]);
            uint8_t ql1 = __ldg(&ql[lane + 32]);
            uint8_t qhb = __ldg(&qh[lane]);
            float w1 = d * (float)((int)__ldg(&sc[is + 0]) * (((ql0 & 0xF) | (((qhb >> 0) & 3) << 4)) - 32));
            float w2 = d * (float)((int)__ldg(&sc[is + 2]) * (((ql1 & 0xF) | (((qhb >> 2) & 3) << 4)) - 32));
            float w3 = d * (float)((int)__ldg(&sc[is + 4]) * (((ql0 >> 4)  | (((qhb >> 4) & 3) << 4)) - 32));
            float w4 = d * (float)((int)__ldg(&sc[is + 6]) * (((ql1 >> 4)  | (((qhb >> 6) & 3) << 4)) - 32));

            int xoff = blk * 256 + h * 128;
            #pragma unroll
            for (int b = 0; b < 8; ++b) {
                if (b >= batch) break;
                const float* xh = X + (size_t)b * in_dim + xoff;
                float s = acc[b];
                s = fmaf(w1, __ldg(&xh[lane + 0]),  s);
                s = fmaf(w2, __ldg(&xh[lane + 32]), s);
                s = fmaf(w3, __ldg(&xh[lane + 64]), s);
                s = fmaf(w4, __ldg(&xh[lane + 96]), s);
                acc[b] = s;
            }
        }
    }
    for (int b = 0; b < batch; ++b) {
        float s = warp_reduce_sum(acc[b]);
        if (lane == 0) Y[(size_t)b * out_dim + row] = s;
    }
}

// Vectorized uint4 BF16 GEMV (saturates 227 GB/s GDDR6 on hc_*, ssm_beta_alpha, indexer!)
__global__ void gemv_bf16_kernel(const uint16_t* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y, int out_dim, int in_dim, int batch) {
    int b = blockIdx.y;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp_id;
    if (row >= out_dim || b >= batch) return;

    const uint16_t* w_row = W + (size_t)row * in_dim;
    const float* x_row = X + (size_t)b * in_dim;
    float acc = 0.0f;

    int n8 = in_dim >> 3; // groups of 8 BF16 = 16 bytes (uint4)
    const uint4* w4 = (const uint4*)w_row;
    for (int i = lane; i < n8; i += 32) {
        uint4 v = __ldg(&w4[i]);
        const float* xp = x_row + i * 8;
        float4 x0 = __ldg((const float4*)(xp));
        float4 x1 = __ldg((const float4*)(xp + 4));
        acc = fmaf(bf16_u16_to_f32((uint16_t)(v.x & 0xFFFFu)), x0.x, acc);
        acc = fmaf(bf16_u16_to_f32((uint16_t)(v.x >> 16)),     x0.y, acc);
        acc = fmaf(bf16_u16_to_f32((uint16_t)(v.y & 0xFFFFu)), x0.z, acc);
        acc = fmaf(bf16_u16_to_f32((uint16_t)(v.y >> 16)),     x0.w, acc);
        acc = fmaf(bf16_u16_to_f32((uint16_t)(v.z & 0xFFFFu)), x1.x, acc);
        acc = fmaf(bf16_u16_to_f32((uint16_t)(v.z >> 16)),     x1.y, acc);
        acc = fmaf(bf16_u16_to_f32((uint16_t)(v.w & 0xFFFFu)), x1.z, acc);
        acc = fmaf(bf16_u16_to_f32((uint16_t)(v.w >> 16)),     x1.w, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) Y[(size_t)b * out_dim + row] = acc;
}

__global__ void gemm_bf16_batch_kernel(const uint16_t* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y, int out_dim, int in_dim, int batch) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp_id;
    if (row >= out_dim) return;

    const uint4* w4 = (const uint4*)(W + (size_t)row * in_dim);
    int n8 = in_dim >> 3;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int i = lane; i < n8; i += 32) {
        uint4 v = __ldg(&w4[i]);
        float w0 = bf16_u16_to_f32((uint16_t)(v.x & 0xFFFFu));
        float w1 = bf16_u16_to_f32((uint16_t)(v.x >> 16));
        float w2 = bf16_u16_to_f32((uint16_t)(v.y & 0xFFFFu));
        float w3 = bf16_u16_to_f32((uint16_t)(v.y >> 16));
        float w4f = bf16_u16_to_f32((uint16_t)(v.z & 0xFFFFu));
        float w5 = bf16_u16_to_f32((uint16_t)(v.z >> 16));
        float w6 = bf16_u16_to_f32((uint16_t)(v.w & 0xFFFFu));
        float w7 = bf16_u16_to_f32((uint16_t)(v.w >> 16));

        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            if (b >= batch) break;
            const float* xp = X + (size_t)b * in_dim + i * 8;
            float4 x0 = __ldg((const float4*)(xp));
            float4 x1 = __ldg((const float4*)(xp + 4));
            float s = acc[b];
            s = fmaf(w0, x0.x, s); s = fmaf(w1, x0.y, s);
            s = fmaf(w2, x0.z, s); s = fmaf(w3, x0.w, s);
            s = fmaf(w4f, x1.x, s); s = fmaf(w5, x1.y, s);
            s = fmaf(w6, x1.z, s); s = fmaf(w7, x1.w, s);
            acc[b] = s;
        }
    }
    for (int b = 0; b < batch; ++b) {
        float s = warp_reduce_sum(acc[b]);
        if (lane == 0) Y[(size_t)b * out_dim + row] = s;
    }
}

// Cooperative 4-warp-per-row BF16 GEMV for small out_dim & wide in_dim (e.g. hc_*_down_inject [8192 -> 260]!)
// Launches out_dim=260 blocks x 4 warps = 1,040 warps -> 100% SM saturation on RTX 4060!
__global__ void gemv_bf16_wide_k_kernel(const uint16_t* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y, int out_dim, int in_dim) {
    int row = blockIdx.x;
    if (row >= out_dim) return;
    int wid = threadIdx.x >> 5;  // 0..3
    int lane = threadIdx.x & 31; // 0..31

    const uint4* w4 = (const uint4*)(W + (size_t)row * in_dim);
    int n8 = in_dim >> 3;
    float acc = 0.0f;
    for (int i = wid * 32 + lane; i < n8; i += 128) {
        uint4 v = __ldg(&w4[i]);
        const float* xp = X + i * 8;
        float4 x0 = __ldg((const float4*)(xp));
        float4 x1 = __ldg((const float4*)(xp + 4));
        acc = fmaf(bf16_u16_to_f32((uint16_t)(v.x & 0xFFFFu)), x0.x, acc);
        acc = fmaf(bf16_u16_to_f32((uint16_t)(v.x >> 16)),     x0.y, acc);
        acc = fmaf(bf16_u16_to_f32((uint16_t)(v.y & 0xFFFFu)), x0.z, acc);
        acc = fmaf(bf16_u16_to_f32((uint16_t)(v.y >> 16)),     x0.w, acc);
        acc = fmaf(bf16_u16_to_f32((uint16_t)(v.z & 0xFFFFu)), x1.x, acc);
        acc = fmaf(bf16_u16_to_f32((uint16_t)(v.z >> 16)),     x1.y, acc);
        acc = fmaf(bf16_u16_to_f32((uint16_t)(v.w & 0xFFFFu)), x1.z, acc);
        acc = fmaf(bf16_u16_to_f32((uint16_t)(v.w >> 16)),     x1.w, acc);
    }
    acc = warp_reduce_sum(acc);
    __shared__ float smem[4];
    if (lane == 0) smem[wid] = acc;
    __syncthreads();
    if (wid == 0 && lane == 0) {
        Y[row] = smem[0] + smem[1] + smem[2] + smem[3];
    }
}

// 4-warp-per-row F32 GEMV for small out_dim (e.g. ffn_gate_inp [2048 -> 256] router!)
__global__ void gemv_f32_wide_k_kernel(const float* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y, int out_dim, int in_dim) {
    int row = blockIdx.x;
    if (row >= out_dim) return;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    const float4* w4 = (const float4*)(W + (size_t)row * in_dim);
    const float4* x4 = (const float4*)X;
    int n4 = in_dim >> 2;
    float acc = 0.0f;
    for (int i = wid * 32 + lane; i < n4; i += 128) {
        float4 wv = __ldg(&w4[i]);
        float4 xv = __ldg(&x4[i]);
        acc = fmaf(wv.x, xv.x, acc);
        acc = fmaf(wv.y, xv.y, acc);
        acc = fmaf(wv.z, xv.z, acc);
        acc = fmaf(wv.w, xv.w, acc);
    }
    acc = warp_reduce_sum(acc);
    __shared__ float smem[4];
    if (lane == 0) smem[wid] = acc;
    __syncthreads();
    if (wid == 0 && lane == 0) {
        Y[row] = smem[0] + smem[1] + smem[2] + smem[3];
    }
}

__global__ void gemv_f32_kernel(const float* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y, int out_dim, int in_dim, int batch) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    int b = blockIdx.y;
    if (row >= out_dim || b >= batch) return;
    const float* w_row = W + (size_t)row * in_dim;
    const float* x_row = X + (size_t)b * in_dim;
    float acc = 0.0f;
    for (int i = lane; i < in_dim; i += 32) acc = fmaf(__ldg(&w_row[i]), x_row[i], acc);
    acc = warp_reduce_sum(acc);
    if (lane == 0) Y[(size_t)b * out_dim + row] = acc;
}

// Fused Shared Expert Gate + Up + SwiGLU (Q4_K)
__global__ void fused_ffn_gate_up_silu_q4k_kernel(
    const block_q4_K* __restrict__ W_gate,
    const block_q4_K* __restrict__ W_up,
    const block_q8_1_gpu* __restrict__ XQ,
    float* __restrict__ out,
    int out_dim,
    int in_dim,
    int batch
) {
    int b = blockIdx.y;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp_id;
    if (row >= out_dim || b >= batch) return;

    int nb = in_dim >> 8;
    const block_q8_1_gpu* xq = XQ + (size_t)b * (in_dim >> 5);
    float g = dot_row_q4k_dp4a(W_gate + (size_t)row * nb, xq, nb, lane);
    float u = dot_row_q4k_dp4a(W_up   + (size_t)row * nb, xq, nb, lane);
    if (lane == 0) out[(size_t)b * out_dim + row] = silu_f32(g) * u;
}

__global__ void fused_ffn_gate_up_silu_q4k_batch_kernel(
    const block_q4_K* __restrict__ W_gate,
    const block_q4_K* __restrict__ W_up,
    const block_q8_1_gpu* __restrict__ XQ,
    float* __restrict__ out,
    int out_dim,
    int in_dim,
    int batch
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp_id;
    if (row >= out_dim) return;

    int nb = in_dim >> 8;
    int nb_q8 = in_dim >> 5;
    const int j = lane >> 3;
    const int t = lane & 7;
    const block_q4_K* wg_row = W_gate + (size_t)row * nb;
    const block_q4_K* wu_row = W_up   + (size_t)row * nb;
    float ga[8] = {0,0,0,0,0,0,0,0};
    float ua[8] = {0,0,0,0,0,0,0,0};

    for (int blk = 0; blk < nb; ++blk) {
        const block_q4_K* bg = &wg_row[blk];
        uint32_t ddg = __ldg((const uint32_t*)bg);
        float dg = half_u16_to_f32((uint16_t)(ddg & 0xFFFFu));
        float dmg = half_u16_to_f32((uint16_t)(ddg >> 16));
        uint8_t gsc1, gm1, gsc2, gm2;
        get_scale_min_k4_dev(2 * j,     bg->scales, gsc1, gm1);
        get_scale_min_k4_dev(2 * j + 1, bg->scales, gsc2, gm2);
        uint32_t gq4 = __ldg((const uint32_t*)(bg->qs + j * 32 + t * 4));
        int32_t g_lo = (int32_t)(gq4 & 0x0F0F0F0Fu);
        int32_t g_hi = (int32_t)((gq4 >> 4) & 0x0F0F0F0Fu);

        const block_q4_K* bu = &wu_row[blk];
        uint32_t ddu = __ldg((const uint32_t*)bu);
        float du = half_u16_to_f32((uint16_t)(ddu & 0xFFFFu));
        float dmu = half_u16_to_f32((uint16_t)(ddu >> 16));
        uint8_t usc1, um1, usc2, um2;
        get_scale_min_k4_dev(2 * j,     bu->scales, usc1, um1);
        get_scale_min_k4_dev(2 * j + 1, bu->scales, usc2, um2);
        uint32_t uq4 = __ldg((const uint32_t*)(bu->qs + j * 32 + t * 4));
        int32_t u_lo = (int32_t)(uq4 & 0x0F0F0F0Fu);
        int32_t u_hi = (int32_t)((uq4 >> 4) & 0x0F0F0F0Fu);

        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            if (b >= batch) break;
            const block_q8_1_gpu& xb1 = XQ[(size_t)b * nb_q8 + blk * 8 + 2 * j];
            const block_q8_1_gpu& xb2 = XQ[(size_t)b * nb_q8 + blk * 8 + 2 * j + 1];
            int32_t x1 = *((const int32_t*)(xb1.qs + t * 4));
            int32_t x2 = *((const int32_t*)(xb2.qs + t * 4));
            float gv = dg * ((float)gsc1 * xb1.d * (float)__dp4a(g_lo, x1, 0) + (float)gsc2 * xb2.d * (float)__dp4a(g_hi, x2, 0));
            float uv = du * ((float)usc1 * xb1.d * (float)__dp4a(u_lo, x1, 0) + (float)usc2 * xb2.d * (float)__dp4a(u_hi, x2, 0));
            if (t == 0) {
                gv -= dmg * ((float)gm1 * xb1.s + (float)gm2 * xb2.s);
                uv -= dmu * ((float)um1 * xb1.s + (float)um2 * xb2.s);
            }
            ga[b] += gv;
            ua[b] += uv;
        }
    }
    for (int b = 0; b < batch; ++b) {
        float g = warp_reduce_sum(ga[b]);
        float u = warp_reduce_sum(ua[b]);
        if (lane == 0) out[(size_t)b * out_dim + row] = silu_f32(g) * u;
    }
}

// ============================================================================
// 4. Hyper-Connections (hc = 4, n_embd = 2048, low_rank = 256)
// ============================================================================
__global__ void hc_init_kernel(const float* __restrict__ tok_emb, float* __restrict__ res_hc, int n_embd, int hc, int batch) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * hc * n_embd;
    if (idx >= total) return;
    int d = idx % n_embd;
    int b = idx / (hc * n_embd);
    res_hc[idx] = tok_emb[(size_t)b * n_embd + d];
}

// Grouped RMSNorm over each stream s in [0..hc) using w_norm[s * n_embd + d]
__global__ void hc_group_rmsnorm_kernel(
    const float* __restrict__ res_hc,
    const float* __restrict__ w_norm,
    float* __restrict__ xn_out,
    int n_embd,
    int hc,
    int batch,
    float eps
) {
    int bs = blockIdx.x; // b * hc + s
    if (bs >= batch * hc) return;
    int s = bs % hc;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;

    const float* xr = res_hc + (size_t)bs * n_embd;
    const float* wr = w_norm + (size_t)s * n_embd;
    float* yr = xn_out + (size_t)bs * n_embd;

    float sq = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        float v = xr[i];
        sq += v * v;
    }
    sq = warp_reduce_sum(sq);
    __shared__ float smem[32];
    if (lane == 0) smem[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / (float)n_embd + eps);
    }
    __syncthreads();
    float inv_rms = smem[0];

    for (int i = tid; i < n_embd; i += blockDim.x) {
        yr[i] = xr[i] * inv_rms * wr[i];
    }
}

// Scales lo_inject[b, 0..hc_lr+hc] by (1/hc), applies SiLU to [0..hc_lr], splits inject[0..hc]
__global__ void hc_down_silu_split_kernel(
    const float* __restrict__ lo_inject,
    float* __restrict__ lo_out,
    float* __restrict__ inject_out, // may be nullptr for output_hc_down
    int hc_lr,
    int hc,
    int batch
) {
    int b = blockIdx.x;
    if (b >= batch) return;
    int tid = threadIdx.x;
    float inv_hc = 1.0f / (float)hc;
    int stride = (inject_out != nullptr) ? (hc_lr + hc) : hc_lr;
    const float* src = lo_inject + (size_t)b * stride;
    float* dst_lo = lo_out + (size_t)b * hc_lr;

    for (int i = tid; i < hc_lr; i += blockDim.x) {
        dst_lo[i] = silu_f32(src[i] * inv_hc);
    }
    if (inject_out != nullptr && tid < hc) {
        inject_out[(size_t)b * hc + tid] = src[hc_lr + tid] * inv_hc;
    }
}

// Fused HC pre-gate: mixed[b, d] = (1/hc) * sum_{s=0..hc-1} xn[b, s, d] * sigmoid(gate[b, s, d])
__global__ void hc_pre_gated_kernel(
    const float* __restrict__ xn,
    const float* __restrict__ gate,
    float* __restrict__ mixed_out,
    int n_embd,
    int hc,
    int batch
) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (d >= n_embd || b >= batch) return;
    float inv_hc = 1.0f / (float)hc;
    const float* xb = xn + (size_t)b * hc * n_embd + d;
    const float* gb = gate + (size_t)b * hc * n_embd + d;
    float sum = 0.0f;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        if (s < hc) {
            sum = fmaf(xb[(size_t)s * n_embd], sigmoid_f32(gb[(size_t)s * n_embd]), sum);
        }
    }
    mixed_out[(size_t)b * n_embd + d] = sum * inv_hc;
}

// HC combine: res_hc[b, s, d] += (2 * sigmoid(inject[b, s])) * block_out[b, d]
__global__ void hc_combine_kernel(
    float* __restrict__ res_hc,
    const float* __restrict__ block_out,
    const float* __restrict__ inject,
    int n_embd,
    int hc,
    int batch
) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (d >= n_embd || b >= batch) return;
    float bv = block_out[(size_t)b * n_embd + d];
    float* rb = res_hc + (size_t)b * hc * n_embd + d;
    const float* inj = inject + (size_t)b * hc;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        if (s < hc) {
            float w = 2.0f * sigmoid_f32(inj[s]);
            rb[(size_t)s * n_embd] = fmaf(w, bv, rb[(size_t)s * n_embd]);
        }
    }
}

// ============================================================================
// 5. PLE / Engram Fusion + Dilated Causal Conv1D (blk.1, kern=4, dil=3)
// ============================================================================
__global__ void ple_gate_and_norm_kernel(
    const float* __restrict__ ple_key,      // [batch, hc, n_embd]
    const float* __restrict__ ple_val,      // [batch, n_embd]
    const float* __restrict__ res_hc,       // [batch, hc, n_embd]
    const float* __restrict__ w_norm_key,   // [hc, n_embd]
    const float* __restrict__ w_norm_query, // [hc, n_embd]
    const float* __restrict__ w_norm_conv,  // [hc, n_embd]
    float* __restrict__ gated_out,          // [batch, hc, n_embd]
    float* __restrict__ norm_conv_out,      // [batch, hc, n_embd]
    int n_embd,
    int hc,
    int batch,
    float eps
) {
    int bs = blockIdx.x; // b * hc + s
    if (bs >= batch * hc) return;
    int b = bs / hc;
    int s = bs % hc;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;

    const float* kr = ple_key + (size_t)bs * n_embd;
    const float* qr = res_hc  + (size_t)bs * n_embd;
    const float* vr = ple_val + (size_t)b  * n_embd;
    const float* wk = w_norm_key   + (size_t)s * n_embd;
    const float* wq = w_norm_query + (size_t)s * n_embd;
    const float* wc = w_norm_conv  + (size_t)s * n_embd;

    __shared__ float smem[32];
    __shared__ float inv_k, inv_q, gate_val, inv_g;

    float sq_k = 0.0f, sq_q = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        float kv = kr[i], qv = qr[i];
        sq_k += kv * kv;
        sq_q += qv * qv;
    }
    sq_k = warp_reduce_sum(sq_k);
    if (lane == 0) smem[wid] = sq_k;
    __syncthreads();
    if (wid == 0) {
        float v = warp_reduce_sum((lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f);
        if (lane == 0) inv_k = rsqrtf(v / (float)n_embd + eps);
    }
    __syncthreads();

    sq_q = warp_reduce_sum(sq_q);
    if (lane == 0) smem[wid] = sq_q;
    __syncthreads();
    if (wid == 0) {
        float v = warp_reduce_sum((lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f);
        if (lane == 0) inv_q = rsqrtf(v / (float)n_embd + eps);
    }
    __syncthreads();

    float dot = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        float kn = kr[i] * inv_k * wk[i];
        float qn = qr[i] * inv_q * wq[i];
        dot += kn * qn;
    }
    dot = warp_reduce_sum(dot);
    if (lane == 0) smem[wid] = dot;
    __syncthreads();
    if (wid == 0) {
        float v = warp_reduce_sum((lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f);
        if (lane == 0) {
            float sc = v * rsqrtf((float)n_embd);
            float sgn = (sc > 0.0f) ? 1.0f : ((sc < 0.0f) ? -1.0f : 0.0f);
            float mag = sqrtf(fmaxf(fabsf(sc), 1e-6f));
            gate_val = sigmoid_f32(sgn * mag);
        }
    }
    __syncthreads();

    float gv = gate_val;
    float* gout = gated_out + (size_t)bs * n_embd;
    float sq_g = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        float val = vr[i] * gv;
        gout[i] = val;
        sq_g += val * val;
    }
    sq_g = warp_reduce_sum(sq_g);
    if (lane == 0) smem[wid] = sq_g;
    __syncthreads();
    if (wid == 0) {
        float v = warp_reduce_sum((lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f);
        if (lane == 0) inv_g = rsqrtf(v / (float)n_embd + eps);
    }
    __syncthreads();

    float* nout = norm_conv_out + (size_t)bs * n_embd;
    float ig = inv_g;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        nout[i] = gout[i] * ig * wc[i];
    }
}

// Causal dilated depthwise conv1d (kern=4, dil=3, hist=9) + SiLU + res_hc += gated + conv_out
__global__ void ple_dilated_conv_add_kernel(
    const float* __restrict__ norm_conv_in, // [batch, hc_dim]
    const float* __restrict__ gated_in,     // [batch, hc_dim]
    const uint16_t* __restrict__ conv_w,    // [hc_dim, 4] BF16
    float* __restrict__ conv_hist,          // [9, hc_dim] F32 (oldest=0, newest=8)
    float* __restrict__ res_hc,             // [batch, hc_dim] F32 (updated in-place!)
    int hc_dim,
    int batch,
    int commit_state
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hc_dim) return;

    const int HIST = 9; // (4 - 1) * 3
    float w0 = bf16_u16_to_f32(conv_w[(size_t)c * 4 + 0]);
    float w1 = bf16_u16_to_f32(conv_w[(size_t)c * 4 + 1]);
    float w2 = bf16_u16_to_f32(conv_w[(size_t)c * 4 + 2]);
    float w3 = bf16_u16_to_f32(conv_w[(size_t)c * 4 + 3]);

    // Load 9 history values into registers
    float h[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        h[i] = conv_hist[(size_t)i * hc_dim + c];
    }

    for (int t = 0; t < batch; ++t) {
        float x_cur = norm_conv_in[(size_t)t * hc_dim + c];
        // Taps: k=0 -> t-9 (h[0]), k=1 -> t-6 (h[3]), k=2 -> t-3 (h[6]), k=3 -> t (x_cur)
        float cv = w0 * h[0] + w1 * h[3] + w2 * h[6] + w3 * x_cur;
        float g  = gated_in[(size_t)t * hc_dim + c];
        res_hc[(size_t)t * hc_dim + c] += g + silu_f32(cv);

        // Shift window left by 1
        #pragma unroll
        for (int i = 0; i < 8; ++i) h[i] = h[i + 1];
        h[8] = x_cur;
    }

    if (commit_state) {
        #pragma unroll
        for (int i = 0; i < 9; ++i) {
            conv_hist[(size_t)i * hc_dim + c] = h[i];
        }
    }
}

// ============================================================================
// 6. Gated DeltaNet (30 layers: conv1d k=4 -> SiLU -> L2 norm -> GDN -> sigmoid gate)
// ============================================================================
__global__ void gdn_conv_silu_kernel(
    const float* __restrict__ qkvz,      // [batch, 12288] (first 8192 = Q[2048]|K[2048]|V[4096])
    const float* __restrict__ conv_w,    // [8192, 4] F32
    float* __restrict__ conv_hist,       // [3, 8192] F32 (oldest=0, newest=2)
    float* __restrict__ q_out,           // [batch, 2048]
    float* __restrict__ k_out,           // [batch, 2048]
    float* __restrict__ v_out,           // [batch, 4096]
    int batch,
    int commit_state
) {
    const int CONV_DIM = 8192;
    const int QKVZ_STRIDE = 12288;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= CONV_DIM) return;

    float w0 = conv_w[(size_t)c * 4 + 0];
    float w1 = conv_w[(size_t)c * 4 + 1];
    float w2 = conv_w[(size_t)c * 4 + 2];
    float w3 = conv_w[(size_t)c * 4 + 3];

    float h0 = conv_hist[0 * CONV_DIM + c];
    float h1 = conv_hist[1 * CONV_DIM + c];
    float h2 = conv_hist[2 * CONV_DIM + c];

    for (int t = 0; t < batch; ++t) {
        float x = qkvz[(size_t)t * QKVZ_STRIDE + c];
        float y = silu_f32(w0 * h0 + w1 * h1 + w2 * h2 + w3 * x);
        if (c < 2048) {
            q_out[(size_t)t * 2048 + c] = y;
        } else if (c < 4096) {
            k_out[(size_t)t * 2048 + (c - 2048)] = y;
        } else {
            v_out[(size_t)t * 4096 + (c - 4096)] = y;
        }
        h0 = h1; h1 = h2; h2 = x;
    }

    if (commit_state) {
        conv_hist[0 * CONV_DIM + c] = h0;
        conv_hist[1 * CONV_DIM + c] = h1;
        conv_hist[2 * CONV_DIM + c] = h2;
    }
}

// L2 norm over head_dim=128: x / sqrt(sum(x^2) + eps) (exact build_gdn_l2_norm!)
__global__ void gdn_l2norm_qk_kernel(float* __restrict__ Q, float* __restrict__ K, int num_k_heads, int head_dim, int batch, float eps) {
    int bh = blockIdx.x; // [0 .. 2 * batch * num_k_heads)
    int total_half = batch * num_k_heads;
    float* ptr = (bh < total_half)
        ? (Q + (size_t)bh * head_dim)
        : (K + (size_t)(bh - total_half) * head_dim);
    int tid = threadIdx.x; // 128 threads
    float v = ptr[tid];
    float sq = warp_reduce_sum(v * v);
    __shared__ float smem[4];
    int lane = tid & 31;
    int wid = tid >> 5;
    if (lane == 0) smem[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < 4) ? smem[lane] : 0.0f;
        s = warp_reduce_sum(s);
        if (lane == 0) smem[0] = rsqrtf(s + eps);
    }
    __syncthreads();
    ptr[tid] = v * smem[0];
}

__global__ void gdn_beta_alpha_kernel(
    const float* __restrict__ ba,      // [batch, 64] -> beta[0..32], alpha[32..64]
    const float* __restrict__ dt_bias, // [32]
    const float* __restrict__ ssm_a,   // [32] (negative -exp(A_log))
    float* __restrict__ beta_out,      // [batch, 32]
    float* __restrict__ g_out,         // [batch, 32]
    int num_v_heads,
    int batch
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch * num_v_heads) return;
    int b = idx / num_v_heads;
    int h = idx % num_v_heads;
    float bv = ba[(size_t)b * (2 * num_v_heads) + h];
    float av = ba[(size_t)b * (2 * num_v_heads) + num_v_heads + h];
    beta_out[idx] = sigmoid_f32(bv);
    g_out[idx]    = softplus_f32(av + dt_bias[h]) * ssm_a[h];
}

// Warp-sharded Gated DeltaNet step (S_v = 128, H_k = 16, H_v = 32, cols_per_warp = 4, lanes_per_col = 8, rows_per_lane = 16)
// Matches llama.cpp gated_delta_net_cuda bit-for-bit!
__global__ void gdn_step_128_kernel(
    const float* __restrict__ Q,    // [batch, 16, 128]
    const float* __restrict__ K,    // [batch, 16, 128]
    const float* __restrict__ V,    // [batch, 32, 128]
    const float* __restrict__ G,    // [batch, 32]
    const float* __restrict__ Beta, // [batch, 32]
    float* __restrict__ state,      // [32, 128, 128] transposed: state[h][col][row]
    float* __restrict__ out,        // [batch, 32, 128]
    int batch,
    int commit_state
) {
    constexpr int S_v = 128;
    constexpr int H_v = 32;
    constexpr int cols_per_warp = 4;
    constexpr int lanes_per_col = 8;
    constexpr int rows_per_lane = 16; // 128 / 8

    const int h_idx = blockIdx.x;      // 0..31
    const int iq1   = h_idx & 15;      // h_idx % 16 (exact match to gdn.cu fastmodulo!)
    const int lane  = threadIdx.x;     // 0..31
    const int col_in_warp = lane >> 3; // 0..3
    const int lane_in_col = lane & 7;  // 0..7
    const int col = (blockIdx.z * blockDim.y + threadIdx.y) * cols_per_warp + col_in_warp;

    float* st_col = state + ((size_t)h_idx * S_v + col) * S_v;
    float s_shard[rows_per_lane];
    #pragma unroll
    for (int r = 0; r < rows_per_lane; ++r) {
        s_shard[r] = st_col[r * lanes_per_col + lane_in_col];
    }

    const float scale = 0.08838834764831845f; // 1 / sqrt(128)

    for (int t = 0; t < batch; ++t) {
        const float* q_t = Q + ((size_t)t * 16 + iq1) * S_v;
        const float* k_t = K + ((size_t)t * 16 + iq1) * S_v;
        const float  v_c = V[((size_t)t * H_v + h_idx) * S_v + col];
        const float  g_val = expf(G[(size_t)t * H_v + h_idx]);
        const float  beta_val = Beta[(size_t)t * H_v + h_idx];

        float k_reg[rows_per_lane];
        float q_reg[rows_per_lane];
        #pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
            int i = r * lanes_per_col + lane_in_col;
            k_reg[r] = k_t[i];
            q_reg[r] = q_t[i];
        }

        float kv_shard = 0.0f;
        #pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
            kv_shard = fmaf(s_shard[r], k_reg[r], kv_shard);
        }
        // Butterfly sum across 8 lanes_per_col (gives every lane the full sum!)
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            kv_shard += __shfl_xor_sync(0xFFFFFFFFu, kv_shard, off, 8);
        }
        float delta_col = (v_c - g_val * kv_shard) * beta_val;

        float attn_partial = 0.0f;
        #pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
            s_shard[r] = fmaf(k_reg[r], delta_col, g_val * s_shard[r]);
            attn_partial = fmaf(s_shard[r], q_reg[r], attn_partial);
        }
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            attn_partial += __shfl_down_sync(0xFFFFFFFFu, attn_partial, off, 8);
        }
        if (lane_in_col == 0) {
            out[((size_t)t * H_v + h_idx) * S_v + col] = attn_partial * scale;
        }
    }

    if (commit_state) {
        #pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
            st_col[r * lanes_per_col + lane_in_col] = s_shard[r];
        }
    }
}

// Per-head RMSNorm(gdn_out, ssm_norm_w) * sigmoid(z) (qwen4exp uses SIGMOID, not SiLU!)
__global__ void gdn_norm_sigmoid_gate_kernel(
    const float* __restrict__ gdn_out,   // [batch, 32, 128]
    const float* __restrict__ ssm_norm_w,// [128]
    const float* __restrict__ qkvz,      // [batch, 12288], z starts at offset 8192
    float* __restrict__ final_out,       // [batch, 4096]
    int batch,
    float eps
) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x; // 128 threads
    if (h >= 32 || b >= batch) return;

    const float* x = gdn_out + ((size_t)b * 32 + h) * 128;
    const float* z = qkvz + (size_t)b * 12288 + 8192 + (size_t)h * 128;
    float* y = final_out + ((size_t)b * 32 + h) * 128;

    float v = x[tid];
    float sq = warp_reduce_sum(v * v);
    __shared__ float smem[4];
    int lane = tid & 31;
    int wid = tid >> 5;
    if (lane == 0) smem[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float s = warp_reduce_sum((lane < 4) ? smem[lane] : 0.0f);
        if (lane == 0) smem[0] = rsqrtf(s * (1.0f / 128.0f) + eps);
    }
    __syncthreads();
    y[tid] = (v * smem[0] * ssm_norm_w[tid]) * sigmoid_f32(z[tid]);
}

// ============================================================================
// 7. Qwen Sparse Attention (QSA): Q-split/norm/IMRoPE, KV Q8 store, Indexer, FlashDecoding
// ============================================================================
// Interleaved q_full [batch, 16, 512] -> q_out [batch, 16, 256] (normed + partial NeoX RoPE 64/256) + gate_out [batch, 16, 256]
__global__ void qsa_q_norm_rope_split_kernel(
    const float* __restrict__ q_full,
    const float* __restrict__ q_norm_w,
    const int32_t* __restrict__ positions,
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    int n_head,
    int head_dim,
    int rope_dims,
    int batch,
    float eps,
    float freq_base
) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x; // 256 threads
    if (h >= n_head || b >= batch) return;

    const float* q_src = q_full + ((size_t)b * n_head + h) * (head_dim * 2);
    const float* g_src = q_src + head_dim;
    float* q_dst = q_out + ((size_t)b * n_head + h) * head_dim;
    float* g_dst = gate_out + ((size_t)b * n_head + h) * head_dim;

    g_dst[tid] = g_src[tid];

    float v = q_src[tid];
    float sq = warp_reduce_sum(v * v);
    __shared__ float smem[8];
    int lane = tid & 31;
    int wid = tid >> 5;
    if (lane == 0) smem[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float s = warp_reduce_sum((lane < 8) ? smem[lane] : 0.0f);
        if (lane == 0) smem[0] = rsqrtf(s / (float)head_dim + eps);
    }
    __syncthreads();

    __shared__ float qbuf[256];
    qbuf[tid] = v * smem[0] * q_norm_w[tid];
    __syncthreads();

    int half_rot = rope_dims >> 1; // 32
    if (tid < half_rot) {
        float pos = (float)positions[b];
        float inv_freq = powf(freq_base, -2.0f * (float)tid / (float)rope_dims);
        float theta = pos * inv_freq;
        float c = cosf(theta), s = sinf(theta);
        float x0 = qbuf[tid];
        float x1 = qbuf[tid + half_rot];
        q_dst[tid]            = x0 * c - x1 * s;
        q_dst[tid + half_rot] = x0 * s + x1 * c;
    } else if (tid >= rope_dims) {
        q_dst[tid] = qbuf[tid];
    }
}

// K RMSNorm + partial NeoX RoPE (64/256) + Q8_0 store; V raw (NO norm!) + Q8_0 store
__global__ void qsa_kv_store_q8_kernel(
    const float* __restrict__ K_in,
    const float* __restrict__ V_in,
    const float* __restrict__ k_norm_w,
    const int32_t* __restrict__ positions,
    int8_t* __restrict__ k_cache,
    int8_t* __restrict__ v_cache,
    int n_head_kv,
    int head_dim,
    int rope_dims,
    int cache_cap,
    int batch,
    float eps,
    float freq_base
) {
    int head = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x; // 256 threads
    int lane = tid & 31;
    int wid = tid >> 5;
    if (head >= n_head_kv || b >= batch) return;

    const float* kh = K_in + ((size_t)b * n_head_kv + head) * head_dim;
    const float* vh = V_in + ((size_t)b * n_head_kv + head) * head_dim;

    float kv = kh[tid];
    float sq = warp_reduce_sum(kv * kv);
    __shared__ float smem[8];
    if (lane == 0) smem[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float s = warp_reduce_sum((lane < 8) ? smem[lane] : 0.0f);
        if (lane == 0) smem[0] = rsqrtf(s / (float)head_dim + eps);
    }
    __syncthreads();

    __shared__ float kbuf[256];
    __shared__ float krot[256];
    kbuf[tid] = kv * smem[0] * k_norm_w[tid];
    __syncthreads();

    int pos = positions[b];
    int half_rot = rope_dims >> 1; // 32
    if (tid < half_rot) {
        float inv_freq = powf(freq_base, -2.0f * (float)tid / (float)rope_dims);
        float theta = (float)pos * inv_freq;
        float c = cosf(theta), s = sinf(theta);
        float x0 = kbuf[tid], x1 = kbuf[tid + half_rot];
        krot[tid]            = x0 * c - x1 * s;
        krot[tid + half_rot] = x0 * s + x1 * c;
    } else if (tid >= rope_dims) {
        krot[tid] = kbuf[tid];
    }
    __syncthreads();

    int slot = pos % cache_cap;
    size_t total_elems = (size_t)cache_cap * n_head_kv * head_dim;
    size_t elem_off = ((size_t)slot * n_head_kv + head) * head_dim;
    size_t sc_off   = ((size_t)slot * n_head_kv + head) * (head_dim >> 5);
    __half* k_scales = (__half*)(k_cache + total_elems);
    __half* v_scales = (__half*)(v_cache + total_elems);

    // 8 warps = 8 blocks of 32 elements for head_dim=256!
    float kr = krot[tid];
    float kamax = __shfl_sync(0xFFFFFFFFu, warp_reduce_max(fabsf(kr)), 0);
    float kd = kamax / 127.0f;
    float kid = (kamax > 0.0f) ? (127.0f / kamax) : 0.0f;
    k_cache[elem_off + tid] = (int8_t)max(-127, min(127, __float2int_rn(kr * kid)));
    if (lane == 0) k_scales[sc_off + wid] = __float2half(kd);

    float vv = vh[tid];
    float vamax = __shfl_sync(0xFFFFFFFFu, warp_reduce_max(fabsf(vv)), 0);
    float vd = vamax / 127.0f;
    float vid = (vamax > 0.0f) ? (127.0f / vamax) : 0.0f;
    v_cache[elem_off + tid] = (int8_t)max(-127, min(127, __float2int_rn(vv * vid)));
    if (lane == 0) v_scales[sc_off + wid] = __float2half(vd);
}

// QSA Indexer: store k_raw in 16-slot ring buffer (4 KB/layer instead of 16 MB/layer!), pool blocks of 4
__global__ void qsa_indexer_store_raw_kernel(
    const float* __restrict__ k_raw_in,    // [batch, 128]
    const int32_t* __restrict__ positions,
    __half* __restrict__ k_raw_cache,      // [64, 128] ring buffer
    int idx_dim,
    int cache_cap,
    int batch
) {
    int tid = threadIdx.x; // 128 threads
    int b = blockIdx.x;
    if (b >= batch || tid >= idx_dim) return;
    int pos = positions[b] & 63;
    k_raw_cache[(size_t)pos * idx_dim + tid] = __float2half(k_raw_in[(size_t)b * idx_dim + tid]);
}

__global__ void qsa_indexer_pool_and_q_kernel(
    float* __restrict__ q_idx,             // [batch, 4, 128] (in-place norm + IMRoPE)
    const float* __restrict__ q_norm_w,    // [128]
    const float* __restrict__ k_norm_w,    // [128]
    const int32_t* __restrict__ positions,
    const __half* __restrict__ k_raw_cache,// [cache_cap, 128]
    __half* __restrict__ k_pool_cache,     // [cache_cap/4, 128]
    int idx_n_head,
    int idx_dim,
    int rope_dims,
    int cache_cap,
    int batch,
    float eps,
    float freq_base
) {
    // blockIdx.x: 0..idx_n_head-1 = Q heads, idx_n_head = pool K if (pos+1)%4 == 0
    int kind = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x; // 128 threads
    int lane = tid & 31;
    int wid = tid >> 5;
    if (b >= batch) return;

    int pos = positions[b];
    __shared__ float smem[4];
    __shared__ float buf[128];

    if (kind < idx_n_head) {
        float* qh = q_idx + ((size_t)b * idx_n_head + kind) * idx_dim;
        float v = qh[tid];
        float sq = warp_reduce_sum(v * v);
        if (lane == 0) smem[wid] = sq;
        __syncthreads();
        if (wid == 0) {
            float s = warp_reduce_sum((lane < 4) ? smem[lane] : 0.0f);
            if (lane == 0) smem[0] = rsqrtf(s / (float)idx_dim + eps);
        }
        __syncthreads();
        buf[tid] = v * smem[0] * q_norm_w[tid];
        __syncthreads();

        int half_rot = rope_dims >> 1;
        if (tid < half_rot) {
            float theta = (float)pos * powf(freq_base, -2.0f * (float)tid / (float)rope_dims);
            float c = cosf(theta), s = sinf(theta);
            qh[tid]            = buf[tid] * c - buf[tid + half_rot] * s;
            qh[tid + half_rot] = buf[tid] * s + buf[tid + half_rot] * c;
        } else if (tid >= rope_dims) {
            qh[tid] = buf[tid];
        }
    } else if ((pos & 3) == 3) {
        // Block (pos / 4) just completed: average 4 raw keys from 64-slot ring buffer, RMSNorm, IMRoPE!
        int p0 = pos - 3;
        float avg = 0.25f * (
            __half2float(k_raw_cache[(size_t)((p0 + 0) & 63) * idx_dim + tid]) +
            __half2float(k_raw_cache[(size_t)((p0 + 1) & 63) * idx_dim + tid]) +
            __half2float(k_raw_cache[(size_t)((p0 + 2) & 63) * idx_dim + tid]) +
            __half2float(k_raw_cache[(size_t)((p0 + 3) & 63) * idx_dim + tid])
        );
        float sq = warp_reduce_sum(avg * avg);
        if (lane == 0) smem[wid] = sq;
        __syncthreads();
        if (wid == 0) {
            float s = warp_reduce_sum((lane < 4) ? smem[lane] : 0.0f);
            if (lane == 0) smem[0] = rsqrtf(s / (float)idx_dim + eps);
        }
        __syncthreads();
        buf[tid] = avg * smem[0] * k_norm_w[tid];
        __syncthreads();

        int blk_id = p0 >> 2;
        __half* dst = k_pool_cache + (size_t)blk_id * idx_dim;
        int half_rot = rope_dims >> 1;
        if (tid < half_rot) {
            float theta = (float)p0 * powf(freq_base, -2.0f * (float)tid / (float)rope_dims);
            float c = cosf(theta), s = sinf(theta);
            dst[tid]            = __float2half(buf[tid] * c - buf[tid + half_rot] * s);
            dst[tid + half_rot] = __float2half(buf[tid] * s + buf[tid + half_rot] * c);
        } else if (tid >= rope_dims) {
            dst[tid] = __float2half(buf[tid]);
        }
    }
}

// QSA Lightning Indexer scoring: score[b, blk] = (1/sqrt(128)) * sum_{h=0..3} ReLU(q[b,h] . k_pool[blk])
__global__ void qsa_indexer_score_kernel(
    const float* __restrict__ q_idx,         // [batch, 4, 128]
    const __half* __restrict__ k_pool_cache, // [cache_cap/4, 128]
    const int32_t* __restrict__ positions,
    float* __restrict__ scores_out,          // [batch, max_pools]
    int max_pools,
    int top_k_blocks,
    int batch
) {
    int b = blockIdx.y;
    if (b >= batch) return;
    int pos = positions[b];
    int n_pool = (pos + 1) >> 2;
    if (n_pool <= top_k_blocks) return; // dense path, skip scoring!

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int blk = blockIdx.x * 8 + warp_id;
    if (blk >= n_pool) return;

    const __half* kp = k_pool_cache + (size_t)blk * 128;
    float k0 = __half2float(__ldg(&kp[lane + 0]));
    float k1 = __half2float(__ldg(&kp[lane + 32]));
    float k2 = __half2float(__ldg(&kp[lane + 64]));
    float k3 = __half2float(__ldg(&kp[lane + 96]));

    float total = 0.0f;
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        const float* qh = q_idx + ((size_t)b * 4 + h) * 128;
        float dot = qh[lane + 0] * k0 + qh[lane + 32] * k1 + qh[lane + 64] * k2 + qh[lane + 96] * k3;
        dot = warp_reduce_sum(dot);
        if (lane == 0) total += fmaxf(dot, 0.0f);
    }
    if (lane == 0) {
        scores_out[(size_t)b * max_pools + blk] = total * 0.08838834764831845f; // 1/sqrt(128)
    }
}

// Fast GPU Top-512 block selector (exact threshold search over float bits -> <15 us for 8192 pools!)
__global__ void qsa_indexer_topk512_kernel(
    const float* __restrict__ scores,        // [batch, max_pools]
    const int32_t* __restrict__ positions,
    int32_t* __restrict__ sel_blocks_out,    // [batch, 512]
    int32_t* __restrict__ n_sel_blocks_out,  // [batch] (-1 = dense, else 512)
    int max_pools,
    int top_k_blocks,
    int batch
) {
    int b = blockIdx.x;
    if (b >= batch) return;
    int tid = threadIdx.x; // 256 threads
    int pos = positions[b];
    int n_pool = (pos + 1) >> 2;

    if (n_pool <= top_k_blocks) {
        if (tid == 0) n_sel_blocks_out[b] = -1;
        return;
    }

    const float* sc = scores + (size_t)b * max_pools;
    __shared__ uint32_t s_lo, s_hi, s_mid;
    __shared__ int32_t s_cnt;
    __shared__ int32_t s_out_pos;

    // All non-negative float scores have monotonic IEEE-754 u32 order!
    // Binary search on 32-bit float representation to find exact 512th largest threshold in 31 iterations!
    if (tid == 0) {
        s_lo = 0u;
        s_hi = 0x7F7FFFFFu;
    }
    __syncthreads();

    for (int iter = 0; iter < 31; ++iter) {
        if (tid == 0) {
            s_mid = s_lo + ((s_hi - s_lo + 1u) >> 1);
            s_cnt = 0;
        }
        __syncthreads();
        uint32_t mid = s_mid;
        int local_cnt = 0;
        for (int i = tid; i < n_pool; i += blockDim.x) {
            uint32_t u = __float_as_uint(sc[i]);
            if (u >= mid) local_cnt++;
        }
        local_cnt = warp_reduce_sum_i32(local_cnt);
        if ((tid & 31) == 0 && local_cnt > 0) atomicAdd(&s_cnt, local_cnt);
        __syncthreads();
        if (tid == 0) {
            if (s_cnt >= top_k_blocks) s_lo = mid;
            else s_hi = mid - 1u;
        }
        __syncthreads();
    }

    uint32_t thresh = s_lo;
    if (tid == 0) {
        s_out_pos = 0;
        n_sel_blocks_out[b] = top_k_blocks;
    }
    __syncthreads();

    int32_t* dst = sel_blocks_out + (size_t)b * top_k_blocks;
    // Pass 1: strictly > thresh
    for (int i = tid; i < n_pool; i += blockDim.x) {
        if (__float_as_uint(sc[i]) > thresh) {
            int p = atomicAdd(&s_out_pos, 1);
            if (p < top_k_blocks) dst[p] = i;
        }
    }
    __syncthreads();
    // Pass 2: equal == thresh to fill remaining slots up to top_k_blocks
    for (int i = tid; i < n_pool; i += blockDim.x) {
        if (__float_as_uint(sc[i]) == thresh) {
            int p = atomicAdd(&s_out_pos, 1);
            if (p < top_k_blocks) dst[p] = i;
        }
    }
}

#define ATTN_SPLITS 32

// Zero-Syncthreads Q8_0 Warp FlashDecoding for QSA (dense when n_sel < 0, sparse top-512 blocks + tail when n_sel >= 0!)
__global__ void qsa_attention_q8_split_kernel(
    const float* __restrict__ Q,
    const int8_t* __restrict__ k_cache,
    const int8_t* __restrict__ v_cache,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ sel_blocks,   // [batch, 512]
    const int32_t* __restrict__ n_sel_blocks, // [batch] (-1 = dense, else 512)
    float* __restrict__ partial_o,            // [batch, n_head, ATTN_SPLITS, 256]
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int n_head,
    int n_head_kv,
    int head_dim,
    int cache_cap,
    int top_k_blocks,
    float kq_scale,
    int batch
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int split_id = blockIdx.x * 4 + wid;
    int h = blockIdx.y;
    int b = blockIdx.z;
    if (split_id >= ATTN_SPLITS || h >= n_head || b >= batch) return;

    int kv_h = h / (n_head / n_head_kv);
    int cur_pos = positions[b];
    int n_sel = n_sel_blocks[b];
    int tail_start = (cur_pos + 1) & ~3;
    int tail_len = (cur_pos + 1) - tail_start;
    int total_len = (n_sel < 0) ? (cur_pos + 1) : (n_sel * 4 + tail_len);

    int chunk = (total_len + ATTN_SPLITS - 1) / ATTN_SPLITS;
    int idx_begin = split_id * chunk;
    int idx_end   = min(total_len, idx_begin + chunk);

    size_t meta_idx = ((size_t)b * n_head + h) * ATTN_SPLITS + split_id;
    float* po = partial_o + meta_idx * head_dim;

    if (idx_begin >= idx_end) {
        if (lane == 0) {
            partial_m[meta_idx] = -1e30f;
            partial_l[meta_idx] = 0.0f;
        }
        return;
    }

    // head_dim = 256 -> 8 elems per lane = ONE int2 (8-byte) load per K/V token!
    const int lane_base = lane * 8;
    const float* qh = Q + ((size_t)b * n_head + h) * head_dim + lane_base;
    float qv[8], ov[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        qv[i] = qh[i] * kq_scale;
        ov[i] = 0.0f;
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;

    size_t total_elems = (size_t)cache_cap * n_head_kv * head_dim;
    const __half* k_scales = (const __half*)(k_cache + total_elems);
    const __half* v_scales = (const __half*)(v_cache + total_elems);
    const int nb = head_dim >> 5;  // 8
    const int sb = lane_base >> 5; // 0..7
    const int32_t* sb_row = sel_blocks + (size_t)b * top_k_blocks;
    int sel_tok_count = n_sel * 4;

    for (int idx = idx_begin; idx < idx_end; ++idx) {
        int p;
        if (n_sel < 0) {
            p = idx;
        } else if (idx < sel_tok_count) {
            p = (sb_row[idx >> 2] << 2) + (idx & 3);
        } else {
            p = tail_start + (idx - sel_tok_count);
        }

        int slot = p % cache_cap;
        size_t elem_off = ((size_t)slot * n_head_kv + kv_h) * head_dim + lane_base;
        size_t sc_off   = ((size_t)slot * n_head_kv + kv_h) * nb + sb;

        float ks = __half2float(__ldg(&k_scales[sc_off]));
        float vs = __half2float(__ldg(&v_scales[sc_off]));

        int2 kpack = __ldg((const int2*)(k_cache + elem_off));
        const int8_t* kb = (const int8_t*)&kpack;
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) dot = fmaf(qv[i], (float)kb[i], dot);
        dot *= ks;

        float score = warp_reduce_sum(dot);
        score = __shfl_sync(0xFFFFFFFFu, score, 0);

        float new_max = fmaxf(m_max, score);
        float alpha = expf(m_max - new_max);
        float beta  = expf(score - new_max);
        l_sum = l_sum * alpha + beta;
        float bvs = beta * vs;

        int2 vpack = __ldg((const int2*)(v_cache + elem_off));
        const int8_t* vb = (const int8_t*)&vpack;
        #pragma unroll
        for (int i = 0; i < 8; ++i) ov[i] = fmaf(bvs, (float)vb[i], ov[i] * alpha);
        m_max = new_max;
    }

    if (lane == 0) {
        partial_m[meta_idx] = m_max;
        partial_l[meta_idx] = l_sum;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) po[lane_base + i] = ov[i];
}

// Reduce FlashDecoding splits AND apply sigmoid(gate) in one fused pass!
__global__ void qsa_attention_reduce_gated_kernel(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const float* __restrict__ gate,
    float* __restrict__ out,
    int n_head,
    int head_dim,
    int batch
) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x; // 256 threads == head_dim
    if (h >= n_head || b >= batch || tid >= head_dim) return;

    size_t base = ((size_t)b * n_head + h) * ATTN_SPLITS;
    float g_max = -1e30f;
    for (int s = 0; s < ATTN_SPLITS; ++s) {
        float ms = partial_m[base + s];
        if (ms > g_max) g_max = ms;
    }
    float g_l = 0.0f;
    float o = 0.0f;
    for (int s = 0; s < ATTN_SPLITS; ++s) {
        float ls = partial_l[base + s];
        if (ls <= 0.0f) continue;
        float w = expf(partial_m[base + s] - g_max);
        g_l += ls * w;
        o = fmaf(w, partial_o[(base + s) * head_dim + tid], o);
    }
    float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
    size_t out_off = ((size_t)b * n_head + h) * head_dim + tid;
    out[out_off] = (o * inv_l) * sigmoid_f32(gate[out_off]);
}

// Advance PLE conv_hist[9, hc_dim] by exactly `n_accepted` tokens from saved_nc[0..n_accepted, hc_dim]!
__global__ void ple_commit_replay_kernel(
    const float* __restrict__ saved_nc,
    float* __restrict__ conv_hist,
    int hc_dim,
    int n_accepted
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hc_dim || n_accepted <= 0) return;
    float h[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) h[i] = conv_hist[(size_t)i * hc_dim + c];
    for (int t = 0; t < n_accepted; ++t) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) h[i] = h[i + 1];
        h[8] = saved_nc[(size_t)t * hc_dim + c];
    }
    #pragma unroll
    for (int i = 0; i < 9; ++i) conv_hist[(size_t)i * hc_dim + c] = h[i];
}

// Advance GDN conv_hist[3, 8192] by exactly `n_accepted` tokens from saved_qkv_raw[0..n_accepted, 8192]!
__global__ void gdn_conv_commit_replay_kernel(
    const float* __restrict__ saved_qkvz, // [batch, 12288] (first 8192 are raw qkv)
    float* __restrict__ conv_hist,        // [3, 8192]
    int n_accepted
) {
    const int CONV_DIM = 8192;
    const int QKVZ_STRIDE = 12288;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= CONV_DIM || n_accepted <= 0) return;
    float h0 = conv_hist[0 * CONV_DIM + c];
    float h1 = conv_hist[1 * CONV_DIM + c];
    float h2 = conv_hist[2 * CONV_DIM + c];
    for (int t = 0; t < n_accepted; ++t) {
        h0 = h1; h1 = h2;
        h2 = saved_qkvz[(size_t)t * QKVZ_STRIDE + c];
    }
    conv_hist[0 * CONV_DIM + c] = h0;
    conv_hist[1 * CONV_DIM + c] = h1;
    conv_hist[2 * CONV_DIM + c] = h2;
}

// Advance GDN ssm_state[32, 128, 128] in-place by exactly `n_accepted` steps (zero-copy rollback!)
__global__ void gdn_state_commit_replay_kernel(
    const float* __restrict__ K,    // [batch, 16, 128]
    const float* __restrict__ V,    // [batch, 32, 128]
    const float* __restrict__ G,    // [batch, 32]
    const float* __restrict__ Beta, // [batch, 32]
    float* __restrict__ state,      // [32, 128, 128]
    int n_accepted
) {
    if (n_accepted <= 0) return;
    constexpr int S_v = 128;
    constexpr int H_v = 32;
    constexpr int cols_per_warp = 4;
    constexpr int lanes_per_col = 8;
    constexpr int rows_per_lane = 16;

    const int h_idx = blockIdx.x;
    const int iq1   = h_idx & 15;
    const int lane  = threadIdx.x;
    const int col_in_warp = lane >> 3;
    const int lane_in_col = lane & 7;
    const int col = (blockIdx.z * blockDim.y + threadIdx.y) * cols_per_warp + col_in_warp;

    float* st_col = state + ((size_t)h_idx * S_v + col) * S_v;
    float s_shard[rows_per_lane];
    #pragma unroll
    for (int r = 0; r < rows_per_lane; ++r) {
        s_shard[r] = st_col[r * lanes_per_col + lane_in_col];
    }

    for (int t = 0; t < n_accepted; ++t) {
        const float* k_t = K + ((size_t)t * 16 + iq1) * S_v;
        const float  v_c = V[((size_t)t * H_v + h_idx) * S_v + col];
        const float  g_val = expf(G[(size_t)t * H_v + h_idx]);
        const float  beta_val = Beta[(size_t)t * H_v + h_idx];

        float k_reg[rows_per_lane];
        float kv_shard = 0.0f;
        #pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
            k_reg[r] = k_t[r * lanes_per_col + lane_in_col];
            kv_shard = fmaf(s_shard[r], k_reg[r], kv_shard);
        }
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            kv_shard += __shfl_xor_sync(0xFFFFFFFFu, kv_shard, off, 8);
        }
        float delta_col = (v_c - g_val * kv_shard) * beta_val;
        #pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
            s_shard[r] = fmaf(k_reg[r], delta_col, g_val * s_shard[r]);
        }
    }

    #pragma unroll
    for (int r = 0; r < rows_per_lane; ++r) {
        st_col[r * lanes_per_col + lane_in_col] = s_shard[r];
    }
}

// ============================================================================
// 8. MoE 256 Top-8 SwiGLU + Gated Shared Expert + Mapped Doorbell!
// ============================================================================
struct alignas(64) FqBatchDoorbell {
    volatile uint32_t gpu_ready;
    volatile uint32_t cpu_done;
    int32_t batch;
    int32_t n_hot;
    int32_t n_cold;
    int32_t all_eids[8 * 8];
    int32_t cold_ids[8 * 8];
    float   cold_weights[8 * 8];
    float   x_in[8 * 2048];
    float   cold_out[8 * 2048];
};

__device__ __forceinline__ void block_parallel_top8_256(
    float my_val,
    int tid,
    int32_t* out_ids,
    float* out_probs
) {
    int lane = tid & 31;
    int wid = tid >> 5;
    __shared__ float s_wmax[8];
    __shared__ int32_t s_widx[8];
    __shared__ float s_scalar;
    __shared__ float s_bval;
    __shared__ int32_t s_bidx;

    // 1. Parallel block max
    float v = my_val;
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
    if (lane == 0) s_wmax[wid] = v;
    __syncthreads();
    if (wid == 0) {
        float wv = (lane < 8) ? s_wmax[lane] : -1e30f;
        for (int off = 4; off > 0; off >>= 1) wv = fmaxf(wv, __shfl_down_sync(0xFFFFFFFFu, wv, off));
        if (lane == 0) s_scalar = wv;
    }
    __syncthreads();

    // 2. Parallel expf & block sum
    float e = expf(my_val - s_scalar);
    float s = warp_reduce_sum(e);
    if (lane == 0) s_wmax[wid] = s;
    __syncthreads();
    if (wid == 0) {
        float ws = (lane < 8) ? s_wmax[lane] : 0.0f;
        ws = warp_reduce_sum(ws);
        if (lane == 0) s_scalar = (ws > 0.0f) ? (1.0f / ws) : 0.0f;
    }
    __syncthreads();

    float my_p = e * s_scalar;

    // 3. Parallel Top-8 selection across 256 threads
    for (int k = 0; k < 8; ++k) {
        float kv = my_p;
        int32_t ki = tid;
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, kv, off);
            int32_t oi = __shfl_down_sync(0xFFFFFFFFu, ki, off);
            if (ov > kv) { kv = ov; ki = oi; }
        }
        if (lane == 0) {
            s_wmax[wid] = kv;
            s_widx[wid] = ki;
        }
        __syncthreads();
        if (wid == 0) {
            float kv2 = (lane < 8) ? s_wmax[lane] : -2.0f;
            int32_t ki2 = (lane < 8) ? s_widx[lane] : 0;
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xFFFFFFFFu, kv2, off);
                int32_t oi = __shfl_down_sync(0xFFFFFFFFu, ki2, off);
                if (ov > kv2) { kv2 = ov; ki2 = oi; }
            }
            if (lane == 0) {
                s_bval = kv2;
                s_bidx = ki2;
            }
        }
        __syncthreads();
        if (tid == s_bidx) my_p = -2.0f;
        if (tid == 0) {
            out_ids[k] = s_bidx;
            out_probs[k] = s_bval;
        }
    }
}

__global__ void router_doorbell_batch_256_kernel(
    const float* __restrict__ logits,             // [batch, 256]
    const int32_t* __restrict__ layer_slot_table, // [256]
    const float* __restrict__ d_moe_in,           // [batch, 2048]
    int32_t* __restrict__ d_hot_slots,            // [batch, 8]
    float* __restrict__ d_hot_weights,            // [batch, 8]
    FqBatchDoorbell* db,
    const volatile uint32_t* d_seq_ptr,
    int dim,
    int batch
) {
    int tid = threadIdx.x; // 256 threads
    __shared__ int32_t s_best_id[8];
    __shared__ float s_best_p[8];
    __shared__ int32_t s_ncold;

    if (tid == 0) {
        db->batch = batch;
        db->n_hot = 0;
        db->n_cold = 0;
        s_ncold = 0;
    }
    __syncthreads();

    for (int b = 0; b < batch; ++b) {
        block_parallel_top8_256(logits[(size_t)b * 256 + tid], tid, s_best_id, s_best_p);
        if (tid == 0) {
            float wsum_all = 0.0f;
            for (int k = 0; k < 8; ++k) wsum_all += s_best_p[k];
            float inv_all = (wsum_all > 0.0f) ? (1.0f / wsum_all) : 0.0f;

            // Cache-Aware Dynamic Top-K: keep top-4 always + all HOT VRAM experts;
            // prune weak COLD DDR4 misses (k >= 4, weight < 8%) and renormalize remaining weights!
            bool keep[8];
            int slots[8];
            float kept_sum = 0.0f;
            for (int k = 0; k < 8; ++k) {
                int sl = layer_slot_table[s_best_id[k]];
                slots[k] = sl;
                float w_raw = s_best_p[k] * inv_all;
                if (k >= 4 && sl < 0 && w_raw < 0.08f) {
                    keep[k] = false;
                } else {
                    keep[k] = true;
                    kept_sum += s_best_p[k];
                }
            }
            float inv_kept = (kept_sum > 0.0f) ? (1.0f / kept_sum) : 0.0f;

            for (int k = 0; k < 8; ++k) {
                int bk = b * 8 + k;
                int eid = s_best_id[k];
                int sl = slots[k];
                db->all_eids[bk] = eid;
                if (!keep[k]) {
                    d_hot_slots[bk] = -1;
                    d_hot_weights[bk] = 0.0f;
                    db->cold_ids[bk] = -1;
                    db->cold_weights[bk] = 0.0f;
                } else if (sl >= 0) {
                    d_hot_slots[bk] = sl;
                    d_hot_weights[bk] = s_best_p[k] * inv_kept;
                    db->cold_ids[bk] = -1;
                    db->cold_weights[bk] = 0.0f;
                    db->n_hot++;
                } else {
                    d_hot_slots[bk] = -1;
                    d_hot_weights[bk] = 0.0f;
                    db->cold_ids[bk] = eid;
                    db->cold_weights[bk] = s_best_p[k] * inv_kept;
                    db->n_cold++;
                    s_ncold++;
                }
            }
        }
        __syncthreads();
    }

    if (s_ncold > 0) {
        int tot = batch * dim;
        for (int i = tid; i < tot; i += blockDim.x) {
            db->x_in[i] = d_moe_in[i];
        }
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t seq = *d_seq_ptr;
        __threadfence_system();
        db->gpu_ready = seq;
        __threadfence_system();
    }
}

__global__ void merge_moe_doorbell_batch_hc_combine_kernel(
    float* __restrict__ res_hc,          // [batch, hc, n_embd]
    const float* __restrict__ shexp_out, // [batch, n_embd]
    const float* __restrict__ shexp_g,   // [batch]
    const float* __restrict__ moe_hot,   // [batch, n_embd]
    FqBatchDoorbell* db,
    const float* __restrict__ inject,    // [batch, hc]
    int n_embd,
    int hc,
    int batch,
    const volatile uint32_t* d_seq_ptr
) {
    int tid = threadIdx.x; // 256 threads
    __shared__ int32_t s_nhot, s_ncold;
    if (tid == 0) {
        uint32_t seq = *d_seq_ptr;
        s_nhot = db->n_hot;
        s_ncold = db->n_cold;
        if (s_ncold > 0) {
            while (db->cpu_done < seq) {
                __nanosleep(50);
            }
            __threadfence_system();
        }
    }
    __syncthreads();

    int has_hot = (s_nhot > 0);
    int has_cold = (s_ncold > 0);

    for (int b = 0; b < batch; ++b) {
        float sg = shexp_g[b];
        float w[4];
        #pragma unroll
        for (int s = 0; s < 4; ++s) w[s] = (s < hc) ? (2.0f * sigmoid_f32(inject[(size_t)b * hc + s])) : 0.0f;
        float* rb = res_hc + (size_t)b * hc * n_embd;
        for (int d = tid; d < n_embd; d += blockDim.x) {
            size_t off = (size_t)b * n_embd + d;
            float blk_out = sg * shexp_out[off]
                          + (has_hot  ? moe_hot[off]      : 0.0f)
                          + (has_cold ? db->cold_out[off] : 0.0f);
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                if (s < hc) {
                    rb[(size_t)s * n_embd + d] = fmaf(w[s], blk_out, rb[(size_t)s * n_embd + d]);
                }
            }
        }
    }
}

struct alignas(64) FqLayerDoorbell {
    volatile uint32_t gpu_ready;
    volatile uint32_t cpu_done;
    int32_t n_hot;
    int32_t n_cold;
    int32_t all_eids[8];
    int32_t cold_ids[8];
    float   cold_weights[8];
    float   x_in[2048];
    float   cold_out[2048];
};

__global__ void router_top8_256_kernel(
    const float* __restrict__ logits, // [batch, 256]
    int32_t* __restrict__ out_ids,    // [batch, 8]
    float* __restrict__ out_weights,  // [batch, 8]
    int batch
) {
    int b = blockIdx.x;
    if (b >= batch) return;
    int tid = threadIdx.x; // 256 threads
    __shared__ int32_t s_best_id[8];
    __shared__ float s_best_w[8];
    block_parallel_top8_256(logits[(size_t)b * 256 + tid], tid, s_best_id, s_best_w);
    if (tid == 0) {
        float wsum = 0.0f;
        for (int k = 0; k < 8; ++k) wsum += s_best_w[k];
        float inv_wsum = (wsum > 0.0f) ? (1.0f / wsum) : 0.0f;
        for (int k = 0; k < 8; ++k) {
            out_ids[(size_t)b * 8 + k] = s_best_id[k];
            out_weights[(size_t)b * 8 + k] = s_best_w[k] * inv_wsum;
        }
    }
}

__global__ void router_doorbell_256_kernel(
    const float* __restrict__ logits,             // [256]
    const int32_t* __restrict__ layer_slot_table, // [256]
    const float* __restrict__ d_moe_in,           // [2048]
    int32_t* __restrict__ d_hot_slots,            // [8]
    float* __restrict__ d_hot_weights,            // [8]
    FqLayerDoorbell* db,
    const volatile uint32_t* d_seq_ptr,
    int dim
) {
    int tid = threadIdx.x; // 256 threads
    __shared__ int32_t s_best_id[8];
    __shared__ float s_best_p[8];
    __shared__ int32_t s_ncold;

    block_parallel_top8_256(logits[tid], tid, s_best_id, s_best_p);

    if (tid == 0) {
        float wsum_all = 0.0f;
        for (int k = 0; k < 8; ++k) wsum_all += s_best_p[k];
        float inv_all = (wsum_all > 0.0f) ? (1.0f / wsum_all) : 0.0f;

        // Cache-Aware Dynamic Top-K: keep top-4 always + all HOT VRAM experts;
        // prune weak COLD DDR4 misses (k >= 4, weight < 8%) and renormalize remaining weights!
        bool keep[8];
        int slots[8];
        float kept_sum = 0.0f;
        for (int k = 0; k < 8; ++k) {
            int sl = layer_slot_table[s_best_id[k]];
            slots[k] = sl;
            float w_raw = s_best_p[k] * inv_all;
            if (k >= 4 && sl < 0 && w_raw < 0.08f) {
                keep[k] = false;
            } else {
                keep[k] = true;
                kept_sum += s_best_p[k];
            }
        }
        float inv_kept = (kept_sum > 0.0f) ? (1.0f / kept_sum) : 0.0f;

        int n_hot = 0, n_cold = 0;
        for (int k = 0; k < 8; ++k) {
            int eid = s_best_id[k];
            int sl = slots[k];
            db->all_eids[k] = eid;
            if (!keep[k]) {
                d_hot_slots[k] = -1;
                d_hot_weights[k] = 0.0f;
                db->cold_ids[k] = -1;
                db->cold_weights[k] = 0.0f;
            } else if (sl >= 0) {
                d_hot_slots[k] = sl;
                d_hot_weights[k] = s_best_p[k] * inv_kept;
                db->cold_ids[k] = -1;
                db->cold_weights[k] = 0.0f;
                n_hot++;
            } else {
                d_hot_slots[k] = -1;
                d_hot_weights[k] = 0.0f;
                db->cold_ids[k] = eid;
                db->cold_weights[k] = s_best_p[k] * inv_kept;
                n_cold++;
            }
        }
        db->n_hot = n_hot;
        db->n_cold = n_cold;
        s_ncold = n_cold;
    }
    __syncthreads();

    if (s_ncold > 0) {
        for (int i = tid; i < dim; i += blockDim.x) {
            db->x_in[i] = d_moe_in[i];
        }
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t seq = *d_seq_ptr;
        __threadfence_system();
        db->gpu_ready = seq;
        __threadfence_system();
    }
}

// GPU Hot-Expert Gate+Up+SwiGLU (interleaved Q4_K, weight-reuse deduplication across batch tokens!)
__global__ void hot_moe_gate_up_swiglu_kernel(
    const uint8_t* __restrict__ vram_gate_up_pool,
    size_t gate_up_slot_stride,
    const block_q8_1_gpu* __restrict__ XQ,
    const int32_t* __restrict__ hot_slots,
    float* __restrict__ mid_out,
    int n_embd,
    int n_ff,
    int batch
) {
    int bk = blockIdx.y;
    int slot = hot_slots[bk];
    if (slot < 0) return;

    int tot = batch * 8;
    // 2-way weight-reuse dedup is strictly valid only for batch == 2 (at most 2 occurrences of any slot,
    // since each token's Top-8 has distinct experts). For batch >= 3 (e.g. batch=8 prefill), a hot slot
    // can appear 3..8 times, so every bk computes directly with zero skipped outputs!
    if (batch == 2) {
        for (int j = 0; j < bk; ++j) {
            if (hot_slots[j] == slot) return; // handled by earlier j with weight reuse!
        }
    }

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp_id;
    if (row >= n_ff) return;

    int nb = n_embd >> 8;
    int nb_q8 = n_embd >> 5;
    const block_q4_K* exp_gu = (const block_q4_K*)(vram_gate_up_pool + (size_t)slot * gate_up_slot_stride);
    const block_q4_K* wg = exp_gu + (size_t)(2 * row) * nb;
    const block_q4_K* wu = exp_gu + (size_t)(2 * row + 1) * nb;

    int b0 = bk >> 3;
    int match_b = -1;
    int match_bk = -1;
    if (batch == 2) {
        for (int j = bk + 1; j < tot; ++j) {
            if (hot_slots[j] == slot) {
                match_bk = j;
                match_b = j >> 3;
                break;
            }
        }
    }

    if (match_bk < 0) {
        const block_q8_1_gpu* xq = XQ + (size_t)b0 * nb_q8;
        float g = dot_row_q4k_dp4a(wg, xq, nb, lane);
        float u = dot_row_q4k_dp4a(wu, xq, nb, lane);
        if (lane == 0) mid_out[(size_t)bk * n_ff + row] = silu_f32(g) * u;
    } else {
        // Weight-reuse Gate+Up across shared hot expert (1 GDDR6 read for 2 tokens!)
        const int j_lane = lane >> 3;
        const int t_lane = lane & 7;
        float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
        const block_q8_1_gpu* xq0 = XQ + (size_t)b0 * nb_q8;
        const block_q8_1_gpu* xq1 = XQ + (size_t)match_b * nb_q8;
        for (int blk = 0; blk < nb; ++blk) {
            const block_q8_1_gpu& xb0_1 = xq0[blk * 8 + 2 * j_lane];
            const block_q8_1_gpu& xb0_2 = xq0[blk * 8 + 2 * j_lane + 1];
            const block_q8_1_gpu& xb1_1 = xq1[blk * 8 + 2 * j_lane];
            const block_q8_1_gpu& xb1_2 = xq1[blk * 8 + 2 * j_lane + 1];
            int32_t x0a = *((const int32_t*)(xb0_1.qs + t_lane * 4));
            int32_t x0b = *((const int32_t*)(xb0_2.qs + t_lane * 4));
            int32_t x1a = *((const int32_t*)(xb1_1.qs + t_lane * 4));
            int32_t x1b = *((const int32_t*)(xb1_2.qs + t_lane * 4));

            auto run_one = [&](const block_q4_K* bp, float& acc0, float& acc1) {
                uint32_t dd = __ldg((const uint32_t*)bp);
                float d = half_u16_to_f32((uint16_t)(dd & 0xFFFFu));
                float dmin = half_u16_to_f32((uint16_t)(dd >> 16));
                uint8_t sc1, m1, sc2, m2;
                get_scale_min_k4_dev(2 * j_lane,     bp->scales, sc1, m1);
                get_scale_min_k4_dev(2 * j_lane + 1, bp->scales, sc2, m2);
                uint32_t q4 = __ldg((const uint32_t*)(bp->qs + j_lane * 32 + t_lane * 4));
                int32_t q_lo = (int32_t)(q4 & 0x0F0F0F0Fu);
                int32_t q_hi = (int32_t)((q4 >> 4) & 0x0F0F0F0Fu);
                float ds1 = d * (float)sc1, ds2 = d * (float)sc2;
                float dm1 = dmin * (float)m1, dm2 = dmin * (float)m2;
                float v0 = ds1 * xb0_1.d * (float)__dp4a(q_lo, x0a, 0) + ds2 * xb0_2.d * (float)__dp4a(q_hi, x0b, 0);
                float v1 = ds1 * xb1_1.d * (float)__dp4a(q_lo, x1a, 0) + ds2 * xb1_2.d * (float)__dp4a(q_hi, x1b, 0);
                if (t_lane == 0) {
                    v0 -= (dm1 * xb0_1.s + dm2 * xb0_2.s);
                    v1 -= (dm1 * xb1_1.s + dm2 * xb1_2.s);
                }
                acc0 += v0; acc1 += v1;
            };
            run_one(&wg[blk], g0, g1);
            run_one(&wu[blk], u0, u1);
        }
        g0 = warp_reduce_sum(g0); u0 = warp_reduce_sum(u0);
        g1 = warp_reduce_sum(g1); u1 = warp_reduce_sum(u1);
        if (lane == 0) {
            mid_out[(size_t)bk * n_ff + row] = silu_f32(g0) * u0;
            mid_out[(size_t)match_bk * n_ff + row] = silu_f32(g1) * u1;
        }
    }
}

// Weight-Reuse GPU Hot-Expert Down (processes ALL batch tokens per block & reuses matching hot slots!)
__global__ void hot_moe_down_q4k_batch_reuse_kernel(
    const uint8_t* __restrict__ vram_down_pool,
    size_t down_slot_stride,
    const block_q8_1_gpu* __restrict__ mid_q81,
    const int32_t* __restrict__ hot_slots,
    const float* __restrict__ exp_weights,
    float* __restrict__ out,
    int n_embd,
    int n_ff,
    int batch
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + wid;
    if (row >= n_embd) return;

    int nb = n_ff >> 8;     // 2
    int nb_q8 = n_ff >> 5;  // 16
    int tot = batch * 8;
    const int j_lane = lane >> 3;
    const int t_lane = lane & 7;

    float total[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t done_mask = 0u;

    for (int k = 0; k < tot; ++k) {
        if (done_mask & (1u << k)) continue;
        int slot = hot_slots[k];
        if (slot < 0) continue;

        int peers[4];
        int n_peers = 0;
        for (int p = k; p < tot && n_peers < 4; ++p) {
            if (hot_slots[p] == slot) {
                peers[n_peers++] = p;
                done_mask |= (1u << p);
            }
        }

        const block_q4_K* dn = (const block_q4_K*)(vram_down_pool + (size_t)slot * down_slot_stride) + (size_t)row * nb;
        if (n_peers == 1) {
            const block_q8_1_gpu* sq = mid_q81 + (size_t)k * nb_q8;
            float dsum = dot_row_q4k_dp4a(dn, sq, nb, lane);
            if (lane == 0) total[k >> 3] += exp_weights[k] * dsum;
        } else {
            float pa[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int blk = 0; blk < nb; ++blk) {
                const block_q4_K* bp = &dn[blk];
                uint32_t dd = __ldg((const uint32_t*)bp);
                float d = half_u16_to_f32((uint16_t)(dd & 0xFFFFu));
                float dmin = half_u16_to_f32((uint16_t)(dd >> 16));
                uint8_t sc1, m1, sc2, m2;
                get_scale_min_k4_dev(2 * j_lane,     bp->scales, sc1, m1);
                get_scale_min_k4_dev(2 * j_lane + 1, bp->scales, sc2, m2);
                uint32_t q4 = __ldg((const uint32_t*)(bp->qs + j_lane * 32 + t_lane * 4));
                int32_t q_lo = (int32_t)(q4 & 0x0F0F0F0Fu);
                int32_t q_hi = (int32_t)((q4 >> 4) & 0x0F0F0F0Fu);
                float ds1 = d * (float)sc1, ds2 = d * (float)sc2;
                float dm1 = dmin * (float)m1, dm2 = dmin * (float)m2;
                for (int i = 0; i < n_peers; ++i) {
                    const block_q8_1_gpu* sq = mid_q81 + (size_t)peers[i] * nb_q8;
                    const block_q8_1_gpu& xb1 = sq[blk * 8 + 2 * j_lane];
                    const block_q8_1_gpu& xb2 = sq[blk * 8 + 2 * j_lane + 1];
                    int32_t x1 = *((const int32_t*)(xb1.qs + t_lane * 4));
                    int32_t x2 = *((const int32_t*)(xb2.qs + t_lane * 4));
                    float v = ds1 * xb1.d * (float)__dp4a(q_lo, x1, 0) + ds2 * xb2.d * (float)__dp4a(q_hi, x2, 0);
                    if (t_lane == 0) v -= (dm1 * xb1.s + dm2 * xb2.s);
                    pa[i] += v;
                }
            }
            for (int i = 0; i < n_peers; ++i) {
                int pi = peers[i];
                total[pi >> 3] += exp_weights[pi] * pa[i];
            }
        }
    }
    for (int b = 0; b < batch; ++b) {
        float s = warp_reduce_sum(total[b]);
        if (lane == 0) out[(size_t)b * n_embd + row] = s;
    }
}

__global__ void hot_moe_down_q6k_dp4a_batch_reuse_kernel(
    const uint8_t* __restrict__ vram_down_pool,
    size_t down_slot_stride,
    const block_q8_1_gpu* __restrict__ mid_q81,
    const int32_t* __restrict__ hot_slots,
    const float* __restrict__ exp_weights,
    float* __restrict__ out,
    int n_embd,
    int n_ff,
    int batch
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + wid;
    if (row >= n_embd) return;

    int nb = n_ff >> 8;    // 2
    int nb_q8 = n_ff >> 5; // 16
    int tot = batch * 8;
    const int h = lane >> 4;
    const int p_half = (lane >> 3) & 1;
    const int t = lane & 7;
    const int ql_off = h * 64 + p_half * 32 + t * 4;
    const int qh_off = h * 32 + t * 4;
    const int qh_sh_lo = p_half * 2;
    const int qh_sh_hi = 4 + p_half * 2;
    const int sc_lo_idx = h * 8 + p_half * 2 + (t >> 2);
    const int sc_hi_idx = h * 8 + (p_half + 2) * 2 + (t >> 2);
    const int xb_lo_off = h * 4 + p_half;
    const int xb_hi_off = h * 4 + p_half + 2;

    float total[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t done_mask = 0u;

    for (int k = 0; k < tot; ++k) {
        if (done_mask & (1u << k)) continue;
        int slot = hot_slots[k];
        if (slot < 0) continue;

        int peers[4];
        int n_peers = 0;
        for (int p = k; p < tot && n_peers < 4; ++p) {
            if (hot_slots[p] == slot) {
                peers[n_peers++] = p;
                done_mask |= (1u << p);
            }
        }

        const block_q6_K* dn = (const block_q6_K*)(vram_down_pool + (size_t)slot * down_slot_stride) + (size_t)row * nb;
        if (n_peers == 1) {
            const block_q8_1_gpu* sq = mid_q81 + (size_t)k * nb_q8;
            float dsum = dot_row_q6k_dp4a(dn, sq, nb, lane);
            if (lane == 0) total[k >> 3] += exp_weights[k] * dsum;
        } else {
            float pa[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int blk = 0; blk < nb; ++blk) {
                const block_q6_K* bp = &dn[blk];
                float d = half_u16_to_f32(__ldg(&bp->d));
                uint32_t ql4 = load_u32_2b(bp->ql + ql_off);
                uint32_t qh4 = load_u32_2b(bp->qh + qh_off);
                uint32_t u_lo = (ql4 & 0x0F0F0F0Fu) | (((qh4 >> qh_sh_lo) & 0x03030303u) << 4);
                uint32_t nm_lo = (~u_lo) & 0x20202020u;
                int32_t  q_lo = (int32_t)((u_lo & 0x1F1F1F1Fu) | nm_lo | (nm_lo << 1) | (nm_lo << 2));
                uint32_t u_hi = ((ql4 >> 4) & 0x0F0F0F0Fu) | (((qh4 >> qh_sh_hi) & 0x03030303u) << 4);
                uint32_t nm_hi = (~u_hi) & 0x20202020u;
                int32_t  q_hi = (int32_t)((u_hi & 0x1F1F1F1Fu) | nm_hi | (nm_hi << 1) | (nm_hi << 2));
                float dsc1 = d * (float)(int32_t)__ldg(&bp->scales[sc_lo_idx]);
                float dsc2 = d * (float)(int32_t)__ldg(&bp->scales[sc_hi_idx]);
                for (int i = 0; i < n_peers; ++i) {
                    const block_q8_1_gpu* sq = mid_q81 + (size_t)peers[i] * nb_q8;
                    const block_q8_1_gpu& xb1 = sq[blk * 8 + xb_lo_off];
                    const block_q8_1_gpu& xb2 = sq[blk * 8 + xb_hi_off];
                    int32_t x1 = *((const int32_t*)(xb1.qs + t * 4));
                    int32_t x2 = *((const int32_t*)(xb2.qs + t * 4));
                    pa[i] += dsc1 * xb1.d * (float)__dp4a(q_lo, x1, 0) + dsc2 * xb2.d * (float)__dp4a(q_hi, x2, 0);
                }
            }
            for (int i = 0; i < n_peers; ++i) {
                int pi = peers[i];
                total[pi >> 3] += exp_weights[pi] * pa[i];
            }
        }
    }
    for (int b = 0; b < batch; ++b) {
        float s = warp_reduce_sum(total[b]);
        if (lane == 0) out[(size_t)b * n_embd + row] = s;
    }
}

// GPU Hot-Expert Down (supports Q4_K via __dp4a AND Q6_K via __dp4a!)
__global__ void hot_moe_down_q4k_kernel(
    const uint8_t* __restrict__ vram_down_pool,
    size_t down_slot_stride,
    const block_q8_1_gpu* __restrict__ mid_q81,
    const int32_t* __restrict__ hot_slots,
    const float* __restrict__ exp_weights,
    float* __restrict__ out,
    int n_embd,
    int n_ff,
    int batch
) {
    int b = blockIdx.y;
    if (b >= batch) return;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + wid;
    if (row >= n_embd) return;

    int nb = n_ff >> 8;     // 2
    int nb_q8 = n_ff >> 5;  // 16
    float total = 0.0f;
    for (int k = 0; k < 8; ++k) {
        int bk = b * 8 + k;
        int slot = hot_slots[bk];
        if (slot < 0) continue;
        float w = exp_weights[bk];
        const block_q8_1_gpu* sq = mid_q81 + (size_t)bk * nb_q8;
        const block_q4_K* dn = (const block_q4_K*)(vram_down_pool + (size_t)slot * down_slot_stride);
        total += w * dot_row_q4k_dp4a(dn + (size_t)row * nb, sq, nb, lane);
    }
    if (lane == 0) out[(size_t)b * n_embd + row] = total;
}

__global__ void hot_moe_down_q6k_dp4a_kernel(
    const uint8_t* __restrict__ vram_down_pool,
    size_t down_slot_stride,
    const block_q8_1_gpu* __restrict__ mid_q81,
    const int32_t* __restrict__ hot_slots,
    const float* __restrict__ exp_weights,
    float* __restrict__ out,
    int n_embd,
    int n_ff,
    int batch
) {
    int b = blockIdx.y;
    if (b >= batch) return;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + wid;
    if (row >= n_embd) return;

    int nb = n_ff >> 8;    // 2
    int nb_q8 = n_ff >> 5; // 16
    float total = 0.0f;
    for (int k = 0; k < 8; ++k) {
        int bk = b * 8 + k;
        int slot = hot_slots[bk];
        if (slot < 0) continue;
        float w = exp_weights[bk];
        const block_q8_1_gpu* sq = mid_q81 + (size_t)bk * nb_q8;
        const block_q6_K* dn = (const block_q6_K*)(vram_down_pool + (size_t)slot * down_slot_stride);
        total += w * dot_row_q6k_dp4a(dn + (size_t)row * nb, sq, nb, lane);
    }
    if (lane == 0) out[(size_t)b * n_embd + row] = total;
}

// Compute scalar shared-expert gate: sigmoid(dot(shexp_gate_w, x)) per batch item
__global__ void shexp_gate_scalar_kernel(
    const float* __restrict__ shexp_gate_w, // [n_embd]
    const float* __restrict__ x,            // [batch, n_embd]
    float* __restrict__ gate_out,           // [batch]
    int n_embd,
    int batch
) {
    int b = blockIdx.x;
    if (b >= batch) return;
    int tid = threadIdx.x; // 256 threads
    int lane = tid & 31;
    int wid = tid >> 5;
    const float* xr = x + (size_t)b * n_embd;
    float acc = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) acc = fmaf(shexp_gate_w[i], xr[i], acc);
    acc = warp_reduce_sum(acc);
    __shared__ float smem[8];
    if (lane == 0) smem[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        float s = warp_reduce_sum((lane < 8) ? smem[lane] : 0.0f);
        if (lane == 0) gate_out[b] = sigmoid_f32(s);
    }
}

// Merge MoE (hot + cold + shexp_gate * shexp_out) AND apply hc_combine directly into res_hc!
__global__ void merge_moe_hc_combine_kernel(
    float* __restrict__ res_hc,          // [batch, hc, n_embd]
    const float* __restrict__ shexp_out, // [batch, n_embd]
    const float* __restrict__ shexp_g,   // [batch]
    const float* __restrict__ moe_hot,   // [batch, n_embd]
    const float* __restrict__ moe_cold,  // [batch, n_embd]
    const float* __restrict__ inject,    // [batch, hc]
    int n_embd,
    int hc,
    int batch,
    int has_hot,
    int has_cold
) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (d >= n_embd || b >= batch) return;
    size_t off = (size_t)b * n_embd + d;
    float blk_out = shexp_g[b] * shexp_out[off]
                  + (has_hot  ? moe_hot[off]  : 0.0f)
                  + (has_cold ? moe_cold[off] : 0.0f);
    float* rb = res_hc + (size_t)b * hc * n_embd + d;
    const float* inj = inject + (size_t)b * hc;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        if (s < hc) {
            rb[(size_t)s * n_embd] = fmaf(2.0f * sigmoid_f32(inj[s]), blk_out, rb[(size_t)s * n_embd]);
        }
    }
}

// Doorbell B=1 fused wait + merge + HC combine!
__global__ void merge_moe_doorbell_hc_combine_kernel(
    float* __restrict__ res_hc,          // [hc, n_embd]
    const float* __restrict__ shexp_out, // [n_embd]
    const float* __restrict__ shexp_g,   // [1]
    const float* __restrict__ moe_hot,   // [n_embd]
    FqLayerDoorbell* db,
    const float* __restrict__ inject,    // [hc]
    int n_embd,
    int hc,
    const volatile uint32_t* d_seq_ptr
) {
    int tid = threadIdx.x; // 256 threads
    __shared__ int32_t s_nhot, s_ncold;
    __shared__ float s_w[4], s_sg;

    if (tid == 0) {
        uint32_t seq = *d_seq_ptr;
        s_nhot = db->n_hot;
        s_ncold = db->n_cold;
        if (s_ncold > 0) {
            while (db->cpu_done < seq) {
                __nanosleep(50);
            }
            __threadfence_system();
        }
        s_sg = shexp_g[0];
        for (int s = 0; s < hc; ++s) s_w[s] = 2.0f * sigmoid_f32(inject[s]);
    }
    __syncthreads();

    int has_hot = (s_nhot > 0);
    int has_cold = (s_ncold > 0);
    float sg = s_sg;

    for (int d = tid; d < n_embd; d += blockDim.x) {
        float blk_out = sg * shexp_out[d]
                      + (has_hot  ? moe_hot[d]      : 0.0f)
                      + (has_cold ? db->cold_out[d] : 0.0f);
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            if (s < hc) {
                res_hc[(size_t)s * n_embd + d] = fmaf(s_w[s], blk_out, res_hc[(size_t)s * n_embd + d]);
            }
        }
    }
}

// ============================================================================
// 9. MTP Input Prep: [enorm(e) ; hnorm(h)_s] per stream s -> [batch, hc, 2*n_embd]
// ============================================================================
__global__ void mtp_enorm_hnorm_concat_kernel(
    const float* __restrict__ tok_emb, // [batch, n_embd]
    const float* __restrict__ h_trunk, // [batch, hc, n_embd]
    const float* __restrict__ w_enorm, // [n_embd]
    const float* __restrict__ w_hnorm, // [hc, n_embd]
    float* __restrict__ out_concat,    // [batch, hc, 2 * n_embd]
    int n_embd,
    int hc,
    int batch,
    float eps
) {
    int bs = blockIdx.x; // b * hc + s
    if (bs >= batch * hc) return;
    int b = bs / hc;
    int s = bs % hc;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;

    const float* er = tok_emb + (size_t)b  * n_embd;
    const float* hr = h_trunk + (size_t)bs * n_embd;
    const float* wh = w_hnorm + (size_t)s  * n_embd;
    float* dst = out_concat + (size_t)bs * (2 * n_embd);

    __shared__ float smem[32];
    __shared__ float inv_e, inv_h;

    float sq_e = 0.0f, sq_h = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        float ev = er[i], hv = hr[i];
        sq_e += ev * ev;
        sq_h += hv * hv;
    }
    sq_e = warp_reduce_sum(sq_e);
    if (lane == 0) smem[wid] = sq_e;
    __syncthreads();
    if (wid == 0) {
        float v = warp_reduce_sum((lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f);
        if (lane == 0) inv_e = rsqrtf(v / (float)n_embd + eps);
    }
    __syncthreads();

    sq_h = warp_reduce_sum(sq_h);
    if (lane == 0) smem[wid] = sq_h;
    __syncthreads();
    if (wid == 0) {
        float v = warp_reduce_sum((lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f);
        if (lane == 0) inv_h = rsqrtf(v / (float)n_embd + eps);
    }
    __syncthreads();

    for (int i = tid; i < n_embd; i += blockDim.x) {
        dst[i]          = er[i] * inv_e * w_enorm[i];
        dst[n_embd + i] = hr[i] * inv_h * wh[i];
    }
}

// ============================================================================
// 10. In-Graph GPU Min-P (0.05) + Temperature Gumbel-Max / Argmax Sampler (NO softcap!)
// ============================================================================
__device__ __forceinline__ float hash_u01(uint32_t seed, uint32_t idx) {
    uint32_t x = seed ^ (idx * 0x9E3779B9u);
    x ^= x >> 16; x *= 0x85EBCA6Bu;
    x ^= x >> 13; x *= 0xC2B2AE35u;
    x ^= x >> 16;
    return ((float)(x >> 8) + 0.5f) * (1.0f / 16777216.0f);
}

__global__ void argmax_f32_stage1_kernel(const float* __restrict__ logits, float* __restrict__ blk_max_val, int32_t* __restrict__ blk_max_idx, int n) {
    int tid = threadIdx.x, bid = blockIdx.x, stride = gridDim.x * blockDim.x;
    float best_v = -1e30f; int best_i = 0;
    for (int i = bid * blockDim.x + tid; i < n; i += stride) {
        float v = logits[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    __shared__ float sv[256]; __shared__ int32_t si[256];
    sv[tid] = best_v; si[tid] = best_i;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && sv[tid + s] > sv[tid]) { sv[tid] = sv[tid + s]; si[tid] = si[tid + s]; }
        __syncthreads();
    }
    if (tid == 0) { blk_max_val[bid] = sv[0]; blk_max_idx[bid] = si[0]; }
}

__global__ void reduce_max_scalar_kernel(
    const float* __restrict__ blk_max_val,
    const int32_t* __restrict__ blk_max_idx,
    const volatile uint32_t* __restrict__ host_ctrl,
    float* __restrict__ out_max_val,
    int32_t* __restrict__ out_max_idx,
    uint32_t* __restrict__ out_ctrl_vram,
    int n_blocks
) {
    int tid = threadIdx.x;
    __shared__ float sv[256];
    __shared__ int32_t si[256];
    sv[tid] = (tid < n_blocks) ? blk_max_val[tid] : -1e30f;
    si[tid] = (tid < n_blocks) ? blk_max_idx[tid] : 0;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && sv[tid + s] > sv[tid]) {
            sv[tid] = sv[tid + s];
            si[tid] = si[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_max_val[0] = sv[0];
        if (out_max_idx) out_max_idx[0] = si[0];
        if (out_ctrl_vram) {
            out_ctrl_vram[0] = host_ctrl ? host_ctrl[1] : 0u;
            out_ctrl_vram[1] = host_ctrl ? host_ctrl[2] : 0u;
            out_ctrl_vram[2] = host_ctrl ? host_ctrl[3] : 0u;
        }
    }
}

__global__ void sample_topk_minp_stage1_kernel(
    const float* __restrict__ logits,
    const uint32_t* __restrict__ ctrl_vram,
    const float* __restrict__ d_max_raw_ptr,
    float* __restrict__ cand_val,    // [256 * 32]
    int32_t* __restrict__ cand_idx,  // [256 * 32]
    int32_t* __restrict__ cand_cnt,  // [256]
    int n
) {
    int tid = threadIdx.x, bid = blockIdx.x, stride = gridDim.x * blockDim.x;
    float temp = __uint_as_float(ctrl_vram[0]);
    uint32_t seed = ctrl_vram[1];
    uint32_t packed = ctrl_vram[2];
    int top_k = (int)(packed >> 16);
    float min_p = (float)(packed & 0xFFFFu) * (1.0f / 65535.0f);

    if (temp <= 0.01f || top_k == 1) {
        if (tid == 0) cand_cnt[bid] = 0;
        return;
    }

    float max_raw = d_max_raw_ptr[0];
    float minp_cutoff = (min_p > 1e-6f) ? (max_raw + temp * logf(min_p)) : -1e30f;

    __shared__ float sv[256];
    __shared__ int32_t si[256];
    __shared__ int32_t stid[256];

    if (top_k >= 2 && top_k <= 32) {
        float rv[8];
        int32_t ri[8];
        int count = 0;
        for (int i = bid * blockDim.x + tid; i < n; i += stride) {
            float v = logits[i];
            if (v >= minp_cutoff && count < 8) {
                rv[count] = v;
                ri[count] = i;
                count++;
            }
        }
        int32_t emitted = 0;
        for (int step = 0; step < top_k; ++step) {
            float bv = -1e30f;
            int32_t bi = -1;
            int bslot = -1;
            for (int c = 0; c < count; ++c) {
                if (rv[c] > bv) {
                    bv = rv[c];
                    bi = ri[c];
                    bslot = c;
                }
            }
            sv[tid] = bv;
            si[tid] = bi;
            stid[tid] = tid;
            __syncthreads();
            for (int s = 128; s > 0; s >>= 1) {
                if (tid < s && sv[tid + s] > sv[tid]) {
                    sv[tid] = sv[tid + s];
                    si[tid] = si[tid + s];
                    stid[tid] = stid[tid + s];
                }
                __syncthreads();
            }
            if (sv[0] <= -1e29f) break;
            if (tid == 0) {
                cand_val[bid * 32 + step] = sv[0];
                cand_idx[bid * 32 + step] = si[0];
            }
            emitted = step + 1;
            if (tid == stid[0] && bslot >= 0) {
                rv[bslot] = -1e30f;
            }
            __syncthreads();
        }
        if (tid == 0) cand_cnt[bid] = emitted;
    } else {
        float inv_t = 1.0f / temp;
        float best_v = -1e30f;
        int32_t best_i = -1;
        for (int i = bid * blockDim.x + tid; i < n; i += stride) {
            float raw = logits[i];
            if (raw >= minp_cutoff) {
                float u = hash_u01(seed, (uint32_t)i);
                float g = -logf(-logf(u));
                float v = raw * inv_t + g;
                if (v > best_v) { best_v = v; best_i = i; }
            }
        }
        sv[tid] = best_v;
        si[tid] = best_i;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s && sv[tid + s] > sv[tid]) {
                sv[tid] = sv[tid + s];
                si[tid] = si[tid + s];
            }
            __syncthreads();
        }
        if (tid == 0) {
            if (sv[0] > -1e29f && si[0] >= 0) {
                cand_val[bid * 32] = sv[0];
                cand_idx[bid * 32] = si[0];
                cand_cnt[bid] = 1;
            } else {
                cand_cnt[bid] = 0;
            }
        }
    }
}

__global__ void sample_topk_minp_stage2_kernel(
    const uint32_t* __restrict__ ctrl_vram,
    const int32_t* __restrict__ d_max_idx_ptr,
    const float* __restrict__ cand_val,
    const int32_t* __restrict__ cand_idx,
    const int32_t* __restrict__ cand_cnt,
    int32_t* __restrict__ out_idx
) {
    int tid = threadIdx.x; // 0..255 (1-to-1 with 256 blocks!)
    float temp = __uint_as_float(ctrl_vram[0]);
    uint32_t seed = ctrl_vram[1];
    uint32_t packed = ctrl_vram[2];
    int top_k = (int)(packed >> 16);

    if (temp <= 0.01f || top_k == 1) {
        if (tid == 0) out_idx[0] = d_max_idx_ptr[0];
        return;
    }

    int cnt = cand_cnt[tid];
    int ptr = 0;
    __shared__ float sv[256];
    __shared__ int32_t si[256];
    __shared__ int32_t stid[256];

    if (top_k >= 2 && top_k <= 32) {
        __shared__ float gtop_v[32];
        __shared__ int32_t gtop_i[32];
        int k_found = 0;
        for (int step = 0; step < top_k; ++step) {
            bool has = (ptr < cnt);
            sv[tid] = has ? cand_val[tid * 32 + ptr] : -1e30f;
            si[tid] = has ? cand_idx[tid * 32 + ptr] : -1;
            stid[tid] = tid;
            __syncthreads();
            for (int s = 128; s > 0; s >>= 1) {
                if (tid < s && sv[tid + s] > sv[tid]) {
                    sv[tid] = sv[tid + s];
                    si[tid] = si[tid + s];
                    stid[tid] = stid[tid + s];
                }
                __syncthreads();
            }
            if (sv[0] <= -1e29f) break;
            if (tid == 0) {
                gtop_v[step] = sv[0];
                gtop_i[step] = si[0];
            }
            k_found = step + 1;
            if (tid == stid[0]) ptr++;
            __syncthreads();
        }
        if (k_found <= 0) {
            if (tid == 0) out_idx[0] = d_max_idx_ptr[0];
            return;
        }
        float inv_t = 1.0f / temp;
        float gv = -1e30f;
        int32_t gi = -1;
        if (tid < k_found) {
            int32_t id = gtop_i[tid];
            float u = hash_u01(seed, (uint32_t)id);
            float g = -logf(-logf(u));
            gv = gtop_v[tid] * inv_t + g;
            gi = id;
        }
        sv[tid] = gv;
        si[tid] = gi;
        __syncthreads();
        for (int s = 16; s > 0; s >>= 1) {
            if (tid < s && sv[tid + s] > sv[tid]) {
                sv[tid] = sv[tid + s];
                si[tid] = si[tid + s];
            }
            __syncthreads();
        }
        if (tid == 0) out_idx[0] = (si[0] >= 0) ? si[0] : d_max_idx_ptr[0];
    } else {
        sv[tid] = (cnt > 0) ? cand_val[tid * 32] : -1e30f;
        si[tid] = (cnt > 0) ? cand_idx[tid * 32] : -1;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s && sv[tid + s] > sv[tid]) {
                sv[tid] = sv[tid + s];
                si[tid] = si[tid + s];
            }
            __syncthreads();
        }
        if (tid == 0) out_idx[0] = (si[0] >= 0) ? si[0] : d_max_idx_ptr[0];
    }
}

__global__ void argmax_f32_stage2_kernel(const float* __restrict__ blk_max_val, const int32_t* __restrict__ blk_max_idx, int32_t* __restrict__ out_idx, int n_blocks) {
    int tid = threadIdx.x;
    __shared__ float sv[256]; __shared__ int32_t si[256];
    sv[tid] = (tid < n_blocks) ? blk_max_val[tid] : -1e30f;
    si[tid] = (tid < n_blocks) ? blk_max_idx[tid] : 0;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && sv[tid + s] > sv[tid]) { sv[tid] = sv[tid + s]; si[tid] = si[tid + s]; }
        __syncthreads();
    }
    if (tid == 0) out_idx[0] = si[0];
}

// Scratch buffers for FlashDecoding + Indexer + Argmax + TopK/MinP Sampler (pre-allocated before Graph capture!)
static float*   g_attn_po = nullptr;
static float*   g_attn_pm = nullptr;
static float*   g_attn_pl = nullptr;
static float*   g_idx_scores = nullptr;
static int32_t* g_idx_sel_blocks = nullptr;
static int32_t* g_idx_n_sel = nullptr;
static int      g_idx_max_pools = 0;
static float*   g_argmax_val = nullptr;
static int32_t* g_argmax_idx = nullptr;
static float*   g_samp_cand_val = nullptr;
static int32_t* g_samp_cand_idx = nullptr;
static int32_t* g_samp_cand_cnt = nullptr;

// ============================================================================
// C FFI Exports
// ============================================================================
extern "C" {

void* fg_cuda_malloc(size_t bytes) {
    void* p = nullptr;
    cudaError_t e = cudaMalloc(&p, bytes);
    if (e != cudaSuccess) {
        fprintf(stderr, "cudaMalloc(%zu) failed: %s\n", bytes, cudaGetErrorString(e));
        return nullptr;
    }
    return p;
}
void fg_cuda_free(void* ptr) { if (ptr) cudaFree(ptr); }

void* fg_cuda_malloc_host(size_t bytes) {
    void* p = nullptr;
    cudaError_t e = cudaHostAlloc(&p, bytes, cudaHostAllocDefault);
    if (e != cudaSuccess) {
        fprintf(stderr, "cudaHostAlloc(%zu) failed: %s\n", bytes, cudaGetErrorString(e));
        return nullptr;
    }
    return p;
}
void* fg_cuda_malloc_mapped(size_t bytes, void** dev_ptr_out) {
    void* p = nullptr;
    cudaError_t e = cudaHostAlloc(&p, bytes, cudaHostAllocMapped);
    if (e != cudaSuccess) {
        fprintf(stderr, "cudaHostAllocMapped(%zu) failed: %s\n", bytes, cudaGetErrorString(e));
        return nullptr;
    }
    memset(p, 0, bytes);
    cudaHostGetDevicePointer(dev_ptr_out, p, 0);
    return p;
}
void fg_cuda_free_host(void* ptr) { if (ptr) cudaFreeHost(ptr); }

int fg_cuda_memcpy_h2d(void* dst, const void* src, size_t bytes) {
    return (cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice) == cudaSuccess) ? 0 : -1;
}
int fg_cuda_memcpy_d2h(void* dst, const void* src, size_t bytes) {
    return (cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost) == cudaSuccess) ? 0 : -1;
}
int fg_cuda_memcpy_d2d(void* dst, const void* src, size_t bytes) {
    return (cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToDevice) == cudaSuccess) ? 0 : -1;
}
int fg_cuda_memcpy_d2d_async(void* dst, const void* src, size_t bytes, void* stream) {
    return (cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, (cudaStream_t)stream) == cudaSuccess) ? 0 : -1;
}
int fg_cuda_memcpy_h2d_async(void* dst, const void* src, size_t bytes, void* stream) {
    return (cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, (cudaStream_t)stream) == cudaSuccess) ? 0 : -1;
}
int fg_cuda_memcpy_d2h_async(void* dst, const void* src, size_t bytes, void* stream) {
    return (cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, (cudaStream_t)stream) == cudaSuccess) ? 0 : -1;
}
int fg_cuda_memset(void* dst, int val, size_t bytes) {
    return (cudaMemset(dst, val, bytes) == cudaSuccess) ? 0 : -1;
}
void* fg_cuda_stream_create() { cudaStream_t s = nullptr; cudaStreamCreate(&s); return (void*)s; }
void fg_cuda_stream_destroy(void* s) { if (s) cudaStreamDestroy((cudaStream_t)s); }
int fg_cuda_stream_sync(void* s) { return (cudaStreamSynchronize((cudaStream_t)s) == cudaSuccess) ? 0 : -1; }
int fg_cuda_stream_query(void* s) { return (cudaStreamQuery((cudaStream_t)s) == cudaSuccess) ? 0 : 1; }
int fg_cuda_device_sync() { return (cudaDeviceSynchronize() == cudaSuccess) ? 0 : -1; }
void fg_cuda_mem_info(size_t* free_b, size_t* total_b) { cudaMemGetInfo(free_b, total_b); }

void fg_cuda_init_graph_scratch(int max_batch, int max_ctx) {
    ensure_q81_scratch((size_t)max_batch * 512);
    if (!g_argmax_val) {
        cudaMalloc(&g_argmax_val, 260 * sizeof(float));
        cudaMalloc(&g_argmax_idx, 260 * sizeof(int32_t));
    }
    if (!g_samp_cand_val) {
        cudaMalloc(&g_samp_cand_val, (size_t)256 * 32 * sizeof(float));
        cudaMalloc(&g_samp_cand_idx, (size_t)256 * 32 * sizeof(int32_t));
        cudaMalloc(&g_samp_cand_cnt, (size_t)256 * sizeof(int32_t));
    }
    if (!g_attn_po) {
        cudaMalloc(&g_attn_po, (size_t)max_batch * 16 * ATTN_SPLITS * 256 * sizeof(float));
        cudaMalloc(&g_attn_pm, (size_t)max_batch * 16 * ATTN_SPLITS * sizeof(float));
        cudaMalloc(&g_attn_pl, (size_t)max_batch * 16 * ATTN_SPLITS * sizeof(float));
    }
    int max_pools = (max_ctx + 3) / 4;
    if (max_pools > g_idx_max_pools) {
        if (g_idx_scores) cudaFree(g_idx_scores);
        if (g_idx_sel_blocks) cudaFree(g_idx_sel_blocks);
        if (g_idx_n_sel) cudaFree(g_idx_n_sel);
        cudaMalloc(&g_idx_scores, (size_t)max_batch * max_pools * sizeof(float));
        cudaMalloc(&g_idx_sel_blocks, (size_t)max_batch * 512 * sizeof(int32_t));
        cudaMalloc(&g_idx_n_sel, (size_t)max_batch * sizeof(int32_t));
        g_idx_max_pools = max_pools;
    }
}

void fg_cuda_graph_begin_capture(void* stream) {
    cudaStreamBeginCapture((cudaStream_t)stream, cudaStreamCaptureModeGlobal);
}
void* fg_cuda_graph_end_capture(void* stream) {
    cudaGraph_t graph = nullptr;
    cudaError_t e1 = cudaStreamEndCapture((cudaStream_t)stream, &graph);
    if (e1 != cudaSuccess || !graph) {
        fprintf(stderr, "cudaStreamEndCapture failed: %s\n", cudaGetErrorString(e1));
        return nullptr;
    }
    cudaGraphExec_t exec = nullptr;
    cudaError_t e2 = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
    cudaGraphDestroy(graph);
    if (e2 != cudaSuccess) {
        fprintf(stderr, "cudaGraphInstantiate failed: %s\n", cudaGetErrorString(e2));
        return nullptr;
    }
    return (void*)exec;
}
int fg_cuda_graph_launch(void* graph_exec, void* stream) {
    return (cudaGraphLaunch((cudaGraphExec_t)graph_exec, (cudaStream_t)stream) == cudaSuccess) ? 0 : -1;
}
void fg_cuda_graph_destroy(void* graph_exec) {
    if (graph_exec) cudaGraphExecDestroy((cudaGraphExec_t)graph_exec);
}

static void fg_cuda_gemv_quantized(int qtype, const void* W, const block_q8_1_gpu* xq, float* Y, int out_dim, int in_dim, int batch, cudaStream_t st) {
    if (qtype == 114) {
        dim3 grid((out_dim + 7) / 8, 1);
        if (batch == 2) {
            gemm_q6k_planar_dp4a_batch_t_kernel<2><<<grid, 256, 0, st>>>((const uint8_t*)W, xq, Y, out_dim, in_dim);
        } else if (batch == 3) {
            gemm_q6k_planar_dp4a_batch_t_kernel<3><<<grid, 256, 0, st>>>((const uint8_t*)W, xq, Y, out_dim, in_dim);
        } else if (batch == 4) {
            gemm_q6k_planar_dp4a_batch_t_kernel<4><<<grid, 256, 0, st>>>((const uint8_t*)W, xq, Y, out_dim, in_dim);
        } else {
            dim3 g1((out_dim + 7) / 8, batch);
            gemv_q6k_planar_dp4a_kernel<<<g1, 256, 0, st>>>((const uint8_t*)W, xq, Y, out_dim, in_dim, batch);
        }
        return;
    }
    if (qtype == 14) {
        dim3 grid((out_dim + 7) / 8, 1);
        if (batch == 2) {
            gemm_q6k_dp4a_batch_t_kernel<2><<<grid, 256, 0, st>>>((const block_q6_K*)W, xq, Y, out_dim, in_dim);
        } else if (batch == 3) {
            gemm_q6k_dp4a_batch_t_kernel<3><<<grid, 256, 0, st>>>((const block_q6_K*)W, xq, Y, out_dim, in_dim);
        } else if (batch == 4) {
            gemm_q6k_dp4a_batch_t_kernel<4><<<grid, 256, 0, st>>>((const block_q6_K*)W, xq, Y, out_dim, in_dim);
        } else if (batch >= 5 && batch <= 8) {
            gemm_q6k_dp4a_batch_kernel<<<grid, 256, 0, st>>>((const block_q6_K*)W, xq, Y, out_dim, in_dim, batch);
        } else {
            dim3 g1((out_dim + 7) / 8, batch);
            gemv_q6k_dp4a_kernel<<<g1, 256, 0, st>>>((const block_q6_K*)W, xq, Y, out_dim, in_dim, batch);
        }
        return;
    }
    if (qtype == 8) {
        if (batch == 1 && out_dim <= 512 && in_dim >= 2048) {
            gemv_q80_wide_k_kernel<<<out_dim, 128, 0, st>>>((const block_q8_0*)W, xq, Y, out_dim, in_dim);
        } else if (batch >= 2 && batch <= 8 && out_dim <= 512 && in_dim >= 2048) {
            gemm_q80_wide_k_batch_kernel<<<out_dim, 128, 0, st>>>((const block_q8_0*)W, xq, Y, out_dim, in_dim, batch);
        } else if (batch >= 2 && batch <= 8) {
            dim3 grid((out_dim + 7) / 8, 1);
            gemm_q80_batch_kernel<<<grid, 256, 0, st>>>((const block_q8_0*)W, xq, Y, out_dim, in_dim, batch);
        } else {
            dim3 grid((out_dim + 7) / 8, batch);
            gemv_q80_kernel<<<grid, 256, 0, st>>>((const block_q8_0*)W, xq, Y, out_dim, in_dim, batch);
        }
        return;
    }
    if (batch == 2) {
        if (out_dim <= 512) {
            gemm_q4k_batch_t_kernel<2, 4><<<dim3((out_dim + 3) / 4, 1), 128, 0, st>>>((const block_q4_K*)W, xq, Y, out_dim, in_dim);
        } else {
            gemm_q4k_batch_t_kernel<2, 8><<<dim3((out_dim + 7) / 8, 1), 256, 0, st>>>((const block_q4_K*)W, xq, Y, out_dim, in_dim);
        }
    } else if (batch == 3) {
        if (out_dim <= 512) {
            gemm_q4k_batch_t_kernel<3, 4><<<dim3((out_dim + 3) / 4, 1), 128, 0, st>>>((const block_q4_K*)W, xq, Y, out_dim, in_dim);
        } else {
            gemm_q4k_batch_t_kernel<3, 8><<<dim3((out_dim + 7) / 8, 1), 256, 0, st>>>((const block_q4_K*)W, xq, Y, out_dim, in_dim);
        }
    } else if (batch == 4) {
        if (out_dim <= 512) {
            gemm_q4k_batch_t_kernel<4, 4><<<dim3((out_dim + 3) / 4, 1), 128, 0, st>>>((const block_q4_K*)W, xq, Y, out_dim, in_dim);
        } else {
            gemm_q4k_batch_t_kernel<4, 8><<<dim3((out_dim + 7) / 8, 1), 256, 0, st>>>((const block_q4_K*)W, xq, Y, out_dim, in_dim);
        }
    } else if (batch >= 5 && batch <= 8) {
        dim3 grid((out_dim + 7) / 8, 1);
        gemm_q4k_batch_kernel<<<grid, 256, 0, st>>>((const block_q4_K*)W, xq, Y, out_dim, in_dim, batch);
    } else {
        dim3 grid((out_dim + 7) / 8, batch);
        gemv_q4k_kernel<<<grid, 256, 0, st>>>((const block_q4_K*)W, xq, Y, out_dim, in_dim, batch);
    }
}

void fq_cuda_quantize_q81(const float* X, void* out_q81, int in_dim, int rows, void* stream) {
    int nb = in_dim >> 5;
    int total_blocks = rows * nb;
    int grid = (total_blocks + 7) / 8;
    quantize_f32_to_q81_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(X, (block_q8_1_gpu*)out_q81, in_dim, rows);
}

void fg_cuda_gemv(int qtype, const void* W, const float* X, float* Y, int out_dim, int in_dim, int batch, void* stream) {
    cudaStream_t st = (cudaStream_t)stream;
    if (qtype == 0) {
        if (batch == 1 && out_dim <= 512 && (in_dim & 3) == 0) {
            gemv_f32_wide_k_kernel<<<out_dim, 128, 0, st>>>((const float*)W, X, Y, out_dim, in_dim);
        } else {
            dim3 grid((out_dim + 3) / 4, batch);
            gemv_f32_kernel<<<grid, 128, 0, st>>>((const float*)W, X, Y, out_dim, in_dim, batch);
        }
        return;
    }
    if (qtype == 30) {
        if (batch == 1 && out_dim <= 512 && in_dim >= 2048) {
            gemv_bf16_wide_k_kernel<<<out_dim, 128, 0, st>>>((const uint16_t*)W, X, Y, out_dim, in_dim);
        } else if (batch >= 2 && batch <= 8) {
            dim3 grid((out_dim + 7) / 8, 1);
            gemm_bf16_batch_kernel<<<grid, 256, 0, st>>>((const uint16_t*)W, X, Y, out_dim, in_dim, batch);
        } else {
            dim3 grid((out_dim + 7) / 8, batch);
            gemv_bf16_kernel<<<grid, 256, 0, st>>>((const uint16_t*)W, X, Y, out_dim, in_dim, batch);
        }
        return;
    }
    block_q8_1_gpu* xq = quantize_on_stream(X, in_dim, batch, st);
    fg_cuda_gemv_quantized(qtype, W, xq, Y, out_dim, in_dim, batch, st);
}

void fg_cuda_gemv_q81(int qtype, const void* W, const void* XQ, float* Y, int out_dim, int in_dim, int batch, void* stream) {
    fg_cuda_gemv_quantized(qtype, W, (const block_q8_1_gpu*)XQ, Y, out_dim, in_dim, batch, (cudaStream_t)stream);
}

void fq_cuda_shexp_gate_up_silu_q4k_q81(
    const void* W_gate, const void* W_up, const void* XQ, float* out,
    int out_dim, int in_dim, int batch, void* stream
) {
    cudaStream_t st = (cudaStream_t)stream;
    const block_q8_1_gpu* xq = (const block_q8_1_gpu*)XQ;
    if (batch >= 2 && batch <= 8) {
        dim3 grid((out_dim + 7) / 8, 1);
        fused_ffn_gate_up_silu_q4k_batch_kernel<<<grid, 256, 0, st>>>(
            (const block_q4_K*)W_gate, (const block_q4_K*)W_up, xq, out, out_dim, in_dim, batch);
    } else {
        dim3 grid((out_dim + 7) / 8, batch);
        fused_ffn_gate_up_silu_q4k_kernel<<<grid, 256, 0, st>>>(
            (const block_q4_K*)W_gate, (const block_q4_K*)W_up, xq, out, out_dim, in_dim, batch);
    }
}

void fq_cuda_shexp_gate_up_silu_q4k(
    const void* W_gate, const void* W_up, const float* X, float* out,
    int out_dim, int in_dim, int batch, void* stream
) {
    cudaStream_t st = (cudaStream_t)stream;
    block_q8_1_gpu* xq = quantize_on_stream(X, in_dim, batch, st);
    fq_cuda_shexp_gate_up_silu_q4k_q81(W_gate, W_up, xq, out, out_dim, in_dim, batch, stream);
}

void fq_cuda_hc_mix_fused_q80_b1(
    const float* res_hc, const float* w_norm,
    const void* w_down_q80, int down_out_dim,
    const void* w_up_q80,
    float* xn_buf, float* lo_buf, float* inject_out, float* mixed_out,
    int n_embd, int hc, int hc_lr, float eps, void* stream
) {
    cudaStream_t st = (cudaStream_t)stream;
    int hc_dim = hc * n_embd;
    hc_group_rmsnorm_kernel<<<hc, 256, 0, st>>>(res_hc, w_norm, xn_buf, n_embd, hc, 1, eps);
    block_q8_1_gpu* xnq = quantize_on_stream(xn_buf, hc_dim, 1, st);
    hc_down_inject_silu_q80_b1_kernel<<<down_out_dim, 128, 0, st>>>(
        (const block_q8_0*)w_down_q80, xnq, lo_buf, inject_out, down_out_dim, hc_dim, hc_lr, hc);
    block_q8_1_gpu* loq = quantize_on_stream(lo_buf, hc_lr, 1, st);
    hc_up_pre_gated_q80_b1_kernel<<<(n_embd + 7) / 8, 256, 0, st>>>(
        (const block_q8_0*)w_up_q80, loq, xn_buf, mixed_out, n_embd, hc, hc_lr);
}

void fq_cuda_hc_mix_fused_q80_batch(
    const float* res_hc, const float* w_norm,
    const void* w_down_q80, int down_out_dim,
    const void* w_up_q80,
    float* xn_buf, float* lo_buf, float* inject_out, float* mixed_out,
    int n_embd, int hc, int hc_lr, int batch, float eps, void* stream
) {
    cudaStream_t st = (cudaStream_t)stream;
    int hc_dim = hc * n_embd;
    hc_group_rmsnorm_kernel<<<batch * hc, 256, 0, st>>>(res_hc, w_norm, xn_buf, n_embd, hc, batch, eps);
    block_q8_1_gpu* xnq = quantize_on_stream(xn_buf, hc_dim, batch, st);
    hc_down_inject_silu_q80_batch_kernel<<<down_out_dim, 128, 0, st>>>(
        (const block_q8_0*)w_down_q80, xnq, lo_buf, inject_out, down_out_dim, hc_dim, hc_lr, hc, batch);
    block_q8_1_gpu* loq = quantize_on_stream(lo_buf, hc_lr, batch, st);
    hc_up_pre_gated_q80_batch_kernel<<<(n_embd + 7) / 8, 256, 0, st>>>(
        (const block_q8_0*)w_up_q80, loq, xn_buf, mixed_out, n_embd, hc, hc_lr, batch);
}

void fq_cuda_hc_init(const float* tok_emb, float* res_hc, int n_embd, int hc, int batch, void* stream) {
    int total = batch * hc * n_embd;
    hc_init_kernel<<<(total + 255) / 256, 256, 0, (cudaStream_t)stream>>>(tok_emb, res_hc, n_embd, hc, batch);
}

void fq_cuda_hc_group_rmsnorm(const float* res_hc, const float* w_norm, float* xn_out, int n_embd, int hc, int batch, float eps, void* stream) {
    hc_group_rmsnorm_kernel<<<batch * hc, 256, 0, (cudaStream_t)stream>>>(res_hc, w_norm, xn_out, n_embd, hc, batch, eps);
}

void fq_cuda_hc_down_silu_split(const float* lo_inject, float* lo_out, float* inject_out, int hc_lr, int hc, int batch, void* stream) {
    hc_down_silu_split_kernel<<<batch, 256, 0, (cudaStream_t)stream>>>(lo_inject, lo_out, inject_out, hc_lr, hc, batch);
}

void fq_cuda_hc_pre_gated(const float* xn, const float* gate, float* mixed_out, int n_embd, int hc, int batch, void* stream) {
    dim3 grid((n_embd + 255) / 256, batch);
    hc_pre_gated_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(xn, gate, mixed_out, n_embd, hc, batch);
}

void fq_cuda_hc_combine(float* res_hc, const float* block_out, const float* inject, int n_embd, int hc, int batch, void* stream) {
    dim3 grid((n_embd + 255) / 256, batch);
    hc_combine_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(res_hc, block_out, inject, n_embd, hc, batch);
}

// Spin-wait until CPU finishes parallel QD16 Engram NVMe lookup (overlaps with Layer 0!)
__global__ void wait_ple_ready_kernel(const volatile uint32_t* d_ctrl_ptr, const volatile uint32_t* d_ple_ready_ptr) {
    if (threadIdx.x == 0) {
        uint32_t seq = d_ctrl_ptr[0];
        while (*d_ple_ready_ptr < seq) {
            __nanosleep(50);
        }
        __threadfence_system();
    }
}

void fq_cuda_wait_ple_ready(const void* d_ctrl_ptr, const void* d_ple_ready_ptr, void* stream) {
    wait_ple_ready_kernel<<<1, 1, 0, (cudaStream_t)stream>>>(
        (const volatile uint32_t*)d_ctrl_ptr, (const volatile uint32_t*)d_ple_ready_ptr);
}

void fq_cuda_ple_gate_and_norm(
    const float* ple_key, const float* ple_val, const float* res_hc,
    const float* w_norm_key, const float* w_norm_query, const float* w_norm_conv,
    float* gated_out, float* norm_conv_out, int n_embd, int hc, int batch, float eps, void* stream
) {
    ple_gate_and_norm_kernel<<<batch * hc, 256, 0, (cudaStream_t)stream>>>(
        ple_key, ple_val, res_hc, w_norm_key, w_norm_query, w_norm_conv,
        gated_out, norm_conv_out, n_embd, hc, batch, eps);
}

void fq_cuda_ple_dilated_conv_add(
    const float* norm_conv_in, const float* gated_in, const void* conv_w_bf16,
    float* conv_hist, float* res_hc, int hc_dim, int batch, int commit_state, void* stream
) {
    ple_dilated_conv_add_kernel<<<(hc_dim + 255) / 256, 256, 0, (cudaStream_t)stream>>>(
        norm_conv_in, gated_in, (const uint16_t*)conv_w_bf16, conv_hist, res_hc, hc_dim, batch, commit_state);
}

void fq_cuda_gdn_forward(
    const float* qkvz, const float* ba,
    const float* conv_w, const float* dt_bias, const float* ssm_a, const float* ssm_norm_w,
    float* conv_hist, float* ssm_state,
    float* q_buf, float* k_buf, float* v_buf, float* beta_buf, float* g_buf, float* gdn_out, float* final_out,
    int batch, float eps, int commit_state, void* stream
) {
    cudaStream_t st = (cudaStream_t)stream;
    gdn_conv_silu_kernel<<<8192 / 256, 256, 0, st>>>(qkvz, conv_w, conv_hist, q_buf, k_buf, v_buf, batch, commit_state);
    gdn_l2norm_qk_kernel<<<2 * batch * 16, 128, 0, st>>>(q_buf, k_buf, 16, 128, batch, eps);
    gdn_beta_alpha_kernel<<<(batch * 32 + 255) / 256, 256, 0, st>>>(ba, dt_bias, ssm_a, beta_buf, g_buf, 32, batch);
    dim3 gdn_grid(32, 1, 128 / 16); // 32 V heads, 8 blocks * 4 warps * 4 cols = 128 cols
    dim3 gdn_blk(32, 4, 1);
    gdn_step_128_kernel<<<gdn_grid, gdn_blk, 0, st>>>(q_buf, k_buf, v_buf, g_buf, beta_buf, ssm_state, gdn_out, batch, commit_state);
    dim3 norm_grid(32, batch);
    gdn_norm_sigmoid_gate_kernel<<<norm_grid, 128, 0, st>>>(gdn_out, ssm_norm_w, qkvz, final_out, batch, eps);
}

void fq_cuda_qsa_q_norm_rope_split(
    const float* q_full, const float* q_norm_w, const int32_t* positions,
    float* q_out, float* gate_out, int n_head, int head_dim, int rope_dims, int batch,
    float eps, float freq_base, void* stream
) {
    dim3 grid(n_head, batch);
    qsa_q_norm_rope_split_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(
        q_full, q_norm_w, positions, q_out, gate_out, n_head, head_dim, rope_dims, batch, eps, freq_base);
}

void fq_cuda_qsa_kv_store_q8(
    const float* K_in, const float* V_in, const float* k_norm_w, const int32_t* positions,
    void* k_cache, void* v_cache, int n_head_kv, int head_dim, int rope_dims, int cache_cap,
    int batch, float eps, float freq_base, void* stream
) {
    dim3 grid(n_head_kv, batch);
    qsa_kv_store_q8_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(
        K_in, V_in, k_norm_w, positions, (int8_t*)k_cache, (int8_t*)v_cache,
        n_head_kv, head_dim, rope_dims, cache_cap, batch, eps, freq_base);
}

void fq_cuda_qsa_indexer_and_attn(
    const float* Q, const float* gate,
    const void* k_cache, const void* v_cache,
    float* idx_q, const float* idx_k_raw,
    const float* idx_q_norm, const float* idx_k_norm,
    void* idx_k_raw_cache, void* idx_k_pool_cache,
    const int32_t* positions,
    float* out,
    int n_head, int n_head_kv, int head_dim, int rope_dims, int cache_cap,
    int top_k_blocks, int batch, float eps, float freq_base, void* stream
) {
    cudaStream_t st = (cudaStream_t)stream;
    // 1. Store raw indexer keys for all batch tokens first (so pooling sees all 4 members even within same batch!)
    qsa_indexer_store_raw_kernel<<<batch, 128, 0, st>>>(idx_k_raw, positions, (__half*)idx_k_raw_cache, 128, cache_cap, batch);
    // 2. Pool any newly completed 4-token blocks & norm+IMRoPE q_idx
    dim3 pq_grid(4 + 1, batch);
    qsa_indexer_pool_and_q_kernel<<<pq_grid, 128, 0, st>>>(
        idx_q, idx_q_norm, idx_k_norm, positions,
        (const __half*)idx_k_raw_cache, (__half*)idx_k_pool_cache,
        4, 128, rope_dims, cache_cap, batch, eps, freq_base);
    // 3. Score pools (fast early-exit if pos < 2048!) & select top-512 blocks
    dim3 sc_grid((g_idx_max_pools + 7) / 8, batch);
    qsa_indexer_score_kernel<<<sc_grid, 256, 0, st>>>(
        idx_q, (const __half*)idx_k_pool_cache, positions, g_idx_scores, g_idx_max_pools, top_k_blocks, batch);
    qsa_indexer_topk512_kernel<<<batch, 256, 0, st>>>(
        g_idx_scores, positions, g_idx_sel_blocks, g_idx_n_sel, g_idx_max_pools, top_k_blocks, batch);
    // 4. Sparse Q8_0 FlashDecoding + fused sigmoid(gate)
    dim3 sp_grid((ATTN_SPLITS + 3) / 4, n_head, batch);
    qsa_attention_q8_split_kernel<<<sp_grid, 128, 0, st>>>(
        Q, (const int8_t*)k_cache, (const int8_t*)v_cache, positions,
        g_idx_sel_blocks, g_idx_n_sel, g_attn_po, g_attn_pm, g_attn_pl,
        n_head, n_head_kv, head_dim, cache_cap, top_k_blocks, 1.0f / sqrtf((float)head_dim), batch);
    dim3 rd_grid(n_head, batch);
    qsa_attention_reduce_gated_kernel<<<rd_grid, 256, 0, st>>>(
        g_attn_po, g_attn_pm, g_attn_pl, gate, out, n_head, head_dim, batch);
}

void fq_cuda_router_top8_256(const float* logits, int32_t* out_ids, float* out_weights, int batch, void* stream) {
    router_top8_256_kernel<<<batch, 256, 0, (cudaStream_t)stream>>>(logits, out_ids, out_weights, batch);
}

void fq_cuda_router_doorbell_256(
    const float* logits, const int32_t* layer_slot_table, const float* d_moe_in,
    int32_t* d_hot_slots, float* d_hot_weights, void* d_db_layer, const void* d_seq_ptr,
    int dim, void* stream
) {
    router_doorbell_256_kernel<<<1, 256, 0, (cudaStream_t)stream>>>(
        logits, layer_slot_table, d_moe_in, d_hot_slots, d_hot_weights,
        (FqLayerDoorbell*)d_db_layer, (const volatile uint32_t*)d_seq_ptr, dim);
}

void fq_cuda_moe_hot_experts_q81(
    const void* vram_gate_up_pool, size_t gate_up_slot_stride,
    const void* vram_down_pool, size_t down_slot_stride, int down_qtype,
    const void* XQ, const int32_t* hot_slots, const float* exp_weights,
    float* mid_buf, float* out_buf, int n_embd, int n_ff, int batch, void* stream
) {
    cudaStream_t st = (cudaStream_t)stream;
    const block_q8_1_gpu* xq = (const block_q8_1_gpu*)XQ;
    dim3 grid1((n_ff + 7) / 8, batch * 8);
    hot_moe_gate_up_swiglu_kernel<<<grid1, 256, 0, st>>>(
        (const uint8_t*)vram_gate_up_pool, gate_up_slot_stride, xq, hot_slots, mid_buf, n_embd, n_ff, batch);

    block_q8_1_gpu* mq = quantize_on_stream(mid_buf, n_ff, batch * 8, st);
    if (batch >= 2 && batch <= 4) {
        dim3 grid2((n_embd + 7) / 8, 1);
        if (down_qtype == 14) {
            hot_moe_down_q6k_dp4a_batch_reuse_kernel<<<grid2, 256, 0, st>>>(
                (const uint8_t*)vram_down_pool, down_slot_stride, mq, hot_slots, exp_weights, out_buf, n_embd, n_ff, batch);
        } else {
            hot_moe_down_q4k_batch_reuse_kernel<<<grid2, 256, 0, st>>>(
                (const uint8_t*)vram_down_pool, down_slot_stride, mq, hot_slots, exp_weights, out_buf, n_embd, n_ff, batch);
        }
    } else {
        dim3 grid2((n_embd + 7) / 8, batch);
        if (down_qtype == 14) {
            hot_moe_down_q6k_dp4a_kernel<<<grid2, 256, 0, st>>>(
                (const uint8_t*)vram_down_pool, down_slot_stride, mq, hot_slots, exp_weights, out_buf, n_embd, n_ff, batch);
        } else {
            hot_moe_down_q4k_kernel<<<grid2, 256, 0, st>>>(
                (const uint8_t*)vram_down_pool, down_slot_stride, mq, hot_slots, exp_weights, out_buf, n_embd, n_ff, batch);
        }
    }
}

void fq_cuda_moe_hot_experts(
    const void* vram_gate_up_pool, size_t gate_up_slot_stride,
    const void* vram_down_pool, size_t down_slot_stride, int down_qtype,
    const float* X, const int32_t* hot_slots, const float* exp_weights,
    float* mid_buf, float* out_buf, int n_embd, int n_ff, int batch, void* stream
) {
    cudaStream_t st = (cudaStream_t)stream;
    block_q8_1_gpu* xq = quantize_on_stream(X, n_embd, batch, st);
    fq_cuda_moe_hot_experts_q81(
        vram_gate_up_pool, gate_up_slot_stride, vram_down_pool, down_slot_stride, down_qtype,
        xq, hot_slots, exp_weights, mid_buf, out_buf, n_embd, n_ff, batch, stream);
}

void fq_cuda_shexp_gate_scalar(const float* shexp_gate_w, const float* x, float* gate_out, int n_embd, int batch, void* stream) {
    shexp_gate_scalar_kernel<<<batch, 256, 0, (cudaStream_t)stream>>>(shexp_gate_w, x, gate_out, n_embd, batch);
}

void fq_cuda_merge_moe_hc_combine(
    float* res_hc, const float* shexp_out, const float* shexp_g,
    const float* moe_hot, const float* moe_cold, const float* inject,
    int n_embd, int hc, int batch, int has_hot, int has_cold, void* stream
) {
    dim3 grid((n_embd + 255) / 256, batch);
    merge_moe_hc_combine_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(
        res_hc, shexp_out, shexp_g, moe_hot, moe_cold, inject, n_embd, hc, batch, has_hot, has_cold);
}

void fq_cuda_merge_moe_doorbell_hc_combine(
    float* res_hc, const float* shexp_out, const float* shexp_g,
    const float* moe_hot, void* d_db_layer, const float* inject,
    int n_embd, int hc, const void* d_seq_ptr, void* stream
) {
    merge_moe_doorbell_hc_combine_kernel<<<1, 256, 0, (cudaStream_t)stream>>>(
        res_hc, shexp_out, shexp_g, moe_hot, (FqLayerDoorbell*)d_db_layer,
        inject, n_embd, hc, (const volatile uint32_t*)d_seq_ptr);
}

void fq_cuda_mtp_enorm_hnorm_concat(
    const float* tok_emb, const float* h_trunk, const float* w_enorm, const float* w_hnorm,
    float* out_concat, int n_embd, int hc, int batch, float eps, void* stream
) {
    mtp_enorm_hnorm_concat_kernel<<<batch * hc, 256, 0, (cudaStream_t)stream>>>(
        tok_emb, h_trunk, w_enorm, w_hnorm, out_concat, n_embd, hc, batch, eps);
}

void fg_cuda_sample_gumbel(const float* logits, const void* d_ctrl_ptr, int32_t* out_id, int vocab, void* stream) {
    cudaStream_t st = (cudaStream_t)stream;
    uint32_t* ctrl_vram = (uint32_t*)(g_argmax_idx + 257);
    argmax_f32_stage1_kernel<<<256, 256, 0, st>>>(logits, g_argmax_val, g_argmax_idx, vocab);
    reduce_max_scalar_kernel<<<1, 256, 0, st>>>(
        g_argmax_val, g_argmax_idx, (const volatile uint32_t*)d_ctrl_ptr,
        g_argmax_val + 256, g_argmax_idx + 256, ctrl_vram, 256);
    sample_topk_minp_stage1_kernel<<<256, 256, 0, st>>>(
        logits, ctrl_vram, g_argmax_val + 256,
        g_samp_cand_val, g_samp_cand_idx, g_samp_cand_cnt, vocab);
    sample_topk_minp_stage2_kernel<<<1, 256, 0, st>>>(
        ctrl_vram, g_argmax_idx + 256,
        g_samp_cand_val, g_samp_cand_idx, g_samp_cand_cnt, out_id);
}

void fg_cuda_argmax_batch(const float* logits, int32_t* out_ids, int vocab, int batch, void* stream) {
    cudaStream_t st = (cudaStream_t)stream;
    for (int b = 0; b < batch; ++b) {
        argmax_f32_stage1_kernel<<<256, 256, 0, st>>>(logits + (size_t)b * vocab, g_argmax_val, g_argmax_idx, vocab);
        argmax_f32_stage2_kernel<<<1, 256, 0, st>>>(g_argmax_val, g_argmax_idx, out_ids + b, 256);
    }
}

void fq_cuda_ple_commit_replay(const float* saved_nc, float* conv_hist, int hc_dim, int n_accepted, void* stream) {
    if (n_accepted <= 0) return;
    ple_commit_replay_kernel<<<(hc_dim + 255) / 256, 256, 0, (cudaStream_t)stream>>>(saved_nc, conv_hist, hc_dim, n_accepted);
}

void fq_cuda_gdn_commit_replay(
    const float* saved_qkvz, const float* saved_k, const float* saved_v,
    const float* saved_g, const float* saved_beta,
    float* conv_hist, float* ssm_state, int n_accepted, void* stream
) {
    if (n_accepted <= 0) return;
    cudaStream_t st = (cudaStream_t)stream;
    gdn_conv_commit_replay_kernel<<<8192 / 256, 256, 0, st>>>(saved_qkvz, conv_hist, n_accepted);
    dim3 gdn_grid(32, 1, 128 / 16);
    dim3 gdn_blk(32, 4, 1);
    gdn_state_commit_replay_kernel<<<gdn_grid, gdn_blk, 0, st>>>(saved_k, saved_v, saved_g, saved_beta, ssm_state, n_accepted);
}

void fq_cuda_router_doorbell_batch_256(
    const float* logits, const int32_t* layer_slot_table, const float* d_moe_in,
    int32_t* d_hot_slots, float* d_hot_weights, void* d_db_layer, const void* d_seq_ptr,
    int dim, int batch, void* stream
) {
    router_doorbell_batch_256_kernel<<<1, 256, 0, (cudaStream_t)stream>>>(
        logits, layer_slot_table, d_moe_in, d_hot_slots, d_hot_weights,
        (FqBatchDoorbell*)d_db_layer, (const volatile uint32_t*)d_seq_ptr, dim, batch);
}

void fq_cuda_merge_moe_doorbell_batch_hc_combine(
    float* res_hc, const float* shexp_out, const float* shexp_g,
    const float* moe_hot, void* d_db_layer, const float* inject,
    int n_embd, int hc, int batch, const void* d_seq_ptr, void* stream
) {
    merge_moe_doorbell_batch_hc_combine_kernel<<<1, 256, 0, (cudaStream_t)stream>>>(
        res_hc, shexp_out, shexp_g, moe_hot, (FqBatchDoorbell*)d_db_layer,
        inject, n_embd, hc, batch, (const volatile uint32_t*)d_seq_ptr);
}

size_t fg_batch_doorbell_layer_stride() {
    return sizeof(FqBatchDoorbell);
}

size_t fg_doorbell_layer_stride() {
    return sizeof(FqLayerDoorbell);
}

// ============================================================================
// 11. DFlash2 Block-Diffusion Speculative Drafter Kernels
// ============================================================================
__global__ void dflash_rmsnorm_kernel(
    const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y,
    int n_embd, float eps
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const float* xr = x + (size_t)row * n_embd;
    float* yr = y + (size_t)row * n_embd;
    float ss = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        float v = xr[i];
        ss += v * v;
    }
    __shared__ float s_sum[8];
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xFFFFFFFFu, ss, off);
    if ((tid & 31) == 0) s_sum[tid >> 5] = ss;
    __syncthreads();
    if (tid < 8) {
        float v = (tid < (blockDim.x >> 5)) ? s_sum[tid] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFu, v, off);
        if (tid == 0) s_sum[0] = rsqrtf(v / (float)n_embd + eps);
    }
    __syncthreads();
    float rstd = s_sum[0];
    for (int i = tid; i < n_embd; i += blockDim.x) {
        yr[i] = xr[i] * rstd * w[i];
    }
}

__global__ void dflash_conv_prepare_kernel(
    const float* __restrict__ coeffs, // [batch, 512] = [side 0..2, tap 0..2, g 0..128]
    const float* __restrict__ x,      // [batch, H]
    const float* __restrict__ base,   // [2, H] (side 0)
    float* __restrict__ y,            // [batch, H]
    float* __restrict__ d1_out,       // [batch, 2, G]
    int block_size, int h, int n_groups
) {
    int t = blockIdx.x;
    int c = threadIdx.x + blockIdx.y * blockDim.x;
    if (c >= h) return;
    int gs = h / n_groups;
    int g = c / gs;
    int nc = 4 * n_groups;
    int pos = t % block_size;
    float acc = 0.0f;
    for (int j = 0; j < 2; ++j) {
        float d0 = coeffs[(size_t)t * nc + j * n_groups + g];
        float d1 = coeffs[(size_t)t * nc + (2 + j) * n_groups + g];
        if ((c % gs) == 0) d1_out[((size_t)t * 2 + j) * n_groups + g] = d1;
        if (pos >= j) {
            float coef = base[(size_t)j * h + c] + d0;
            acc += coef * x[(size_t)(t - j) * h + c];
        }
    }
    y[(size_t)t * h + c] = acc;
}

__global__ void dflash_conv_finish_add_rmsnorm_kernel(
    const float* __restrict__ x,        // [batch, H]
    const float* __restrict__ d1,       // [batch, 2, G]
    const float* __restrict__ base,     // [2, H] (side 1)
    const float* __restrict__ residual, // [batch, H]
    const float* __restrict__ w,        // [H]
    float* __restrict__ y_norm,         // [batch, H]
    float* __restrict__ res_out,        // [batch, H]
    int block_size, int h, int n_groups, float eps
) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    int gs = h / n_groups;
    int pos = t % block_size;
    float ss = 0.0f;
    for (int c = tid; c < h; c += blockDim.x) {
        int g = c / gs;
        float acc = 0.0f;
        for (int j = 0; j < 2; ++j) {
            if (pos >= j) {
                float d = d1[((size_t)t * 2 + j) * n_groups + g];
                float coef = base[(size_t)j * h + c] + d;
                acc += coef * x[(size_t)(t - j) * h + c];
            }
        }
        float s = acc + residual[(size_t)t * h + c];
        res_out[(size_t)t * h + c] = s;
        ss += s * s;
    }
    __shared__ float s_sum[8];
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xFFFFFFFFu, ss, off);
    if ((tid & 31) == 0) s_sum[tid >> 5] = ss;
    __syncthreads();
    if (tid < 8) {
        float v = (tid < (blockDim.x >> 5)) ? s_sum[tid] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFu, v, off);
        if (tid == 0) s_sum[0] = rsqrtf(v / (float)h + eps);
    }
    __syncthreads();
    float rstd = s_sum[0];
    for (int c = tid; c < h; c += blockDim.x) {
        y_norm[(size_t)t * h + c] = res_out[(size_t)t * h + c] * rstd * w[c];
    }
}

__global__ void dflash_qk_norm_rope_kernel(
    float* __restrict__ q,          // [batch, 16, 128] or nullptr
    float* __restrict__ k,          // [batch, 2, 128]
    const float* __restrict__ v,    // [batch, 2, 128] or nullptr
    const float* __restrict__ q_nw, // [128] or nullptr
    const float* __restrict__ k_nw, // [128]
    float* __restrict__ k_cache,    // [window, 2, 128] or nullptr
    float* __restrict__ v_cache,    // [window, 2, 128] or nullptr
    int start_pos, int window, int batch, float eps, float rope_theta
) {
    int b = blockIdx.x;
    int h = blockIdx.y; // 0..16 for Q (when q!=nullptr), 16..18 for K
    int tid = threadIdx.x; // 0..128
    if (b >= batch) return;
    int pos = start_pos + b;
    bool is_q = (h < 16);
    if (is_q && !q) return;
    int head_idx = is_q ? h : (h - 16);
    float* ptr = is_q ? (q + ((size_t)b * 16 + head_idx) * 128) : (k + ((size_t)b * 2 + head_idx) * 128);
    const float* nw = is_q ? q_nw : k_nw;

    float val = ptr[tid];
    float ss = val * val;
    __shared__ float s_buf[4];
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xFFFFFFFFu, ss, off);
    if ((tid & 31) == 0) s_buf[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = s_buf[0] + s_buf[1] + s_buf[2] + s_buf[3];
        s_buf[0] = rsqrtf(tot / 128.0f + eps);
    }
    __syncthreads();
    __shared__ float s_x[128];
    s_x[tid] = val * s_buf[0] * nw[tid];
    __syncthreads();

    // NeoX RoPE (half-split: 0..64 paired with 64..128)
    int half = 64;
    int i = tid % half;
    float freq = powf(rope_theta, -2.0f * (float)i / 128.0f);
    float ang = (float)pos * freq;
    float cs = cosf(ang), sn = sinf(ang);
    float x0 = s_x[i], x1 = s_x[i + half];
    float out_v = (tid < half) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);
    ptr[tid] = out_v;

    if (!is_q && k_cache && v_cache && v) {
        int slot = pos % window;
        size_t coff = ((size_t)slot * 2 + head_idx) * 128 + tid;
        k_cache[coff] = out_v;
        v_cache[coff] = v[((size_t)b * 2 + head_idx) * 128 + tid];
    }
}

__global__ void dflash_gqa_attn_kernel(
    const float* __restrict__ q,       // [block_len, 16, 128]
    const float* __restrict__ k_blk,   // [block_len, 2, 128]
    const float* __restrict__ v_blk,   // [block_len, 2, 128]
    const float* __restrict__ k_cache, // [window, 2, 128]
    const float* __restrict__ v_cache, // [window, 2, 128]
    float* __restrict__ out,           // [block_len, 16, 128]
    int ctx_start, int ctx_end, int window, int block_len
) {
    int bi = blockIdx.x;
    int qh = blockIdx.y; // 0..16
    int tid = threadIdx.x; // 0..128
    int kvh = qh >> 3; // 16Q / 2KV = 8
    const float* qp = q + ((size_t)bi * 16 + qh) * 128;
    float qv = qp[tid];
    float scale = rsqrtf(128.0f);

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc = 0.0f;
    __shared__ float s_red[4];

    int ctx_len = ctx_end - ctx_start;
    int total_k = ctx_len + block_len;
    for (int ki = 0; ki < total_k; ++ki) {
        const float* kp;
        const float* vp;
        if (ki < ctx_len) {
            int slot = (ctx_start + ki) % window;
            size_t off = ((size_t)slot * 2 + kvh) * 128;
            kp = k_cache + off;
            vp = v_cache + off;
        } else {
            int bj = ki - ctx_len;
            size_t off = ((size_t)bj * 2 + kvh) * 128;
            kp = k_blk + off;
            vp = v_blk + off;
        }
        float dot = qv * kp[tid];
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
        if ((tid & 31) == 0) s_red[tid >> 5] = dot;
        __syncthreads();
        if (tid == 0) s_red[0] = (s_red[0] + s_red[1] + s_red[2] + s_red[3]) * scale;
        __syncthreads();
        float sc = s_red[0];
        float m_new = fmaxf(m_max, sc);
        float alpha = expf(m_max - m_new);
        float p = expf(sc - m_new);
        l_sum = l_sum * alpha + p;
        acc = acc * alpha + p * vp[tid];
        m_max = m_new;
    }
    out[((size_t)bi * 16 + qh) * 128 + tid] = (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
}

__global__ void dflash_silu_mul_kernel(const float* gate, const float* up, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = gate[i];
    out[i] = (g / (1.0f + expf(-g))) * up[i];
}

__global__ void dflash_row_topk16_kernel(
    const float* __restrict__ logits, int32_t* __restrict__ out_ids, float* __restrict__ out_vals,
    int n_vocab
) {
    int row = blockIdx.x;
    int tid = threadIdx.x; // 0..256
    const float* lr = logits + (size_t)row * n_vocab;

    float top_v[16];
    int32_t top_i[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) { top_v[k] = -1e30f; top_i[k] = 0; }

    for (int idx = tid; idx < n_vocab; idx += blockDim.x) {
        float v = lr[idx];
        if (v > top_v[15]) {
            int pos = 15;
            while (pos > 0 && v > top_v[pos - 1]) {
                top_v[pos] = top_v[pos - 1];
                top_i[pos] = top_i[pos - 1];
                pos--;
            }
            top_v[pos] = v;
            top_i[pos] = idx;
        }
    }

    __shared__ float s_v[256];
    __shared__ int32_t s_i[256];
    __shared__ int32_t s_cur[256];
    s_cur[tid] = 0;

    for (int k = 0; k < 16; ++k) {
        int c = s_cur[tid];
        s_v[tid] = (c < 16) ? top_v[c] : -1e30f;
        s_i[tid] = (c < 16) ? top_i[c] : 0;
        __syncthreads();
        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) {
                if (s_v[tid + stride] > s_v[tid]) {
                    s_v[tid] = s_v[tid + stride];
                    s_i[tid] = s_i[tid + stride];
                }
            }
            __syncthreads();
        }
        int32_t win_id = s_i[0];
        float win_val = s_v[0];
        if (tid == 0) {
            out_ids[row * 16 + k] = win_id;
            out_vals[row * 16 + k] = win_val;
        }
        if (s_cur[tid] < 16 && top_i[s_cur[tid]] == win_id) {
            s_cur[tid]++;
        }
        __syncthreads();
    }
}

void fq_cuda_dflash_rmsnorm(const float* x, const float* w, float* y, int n_embd, int batch, float eps, void* stream) {
    dflash_rmsnorm_kernel<<<batch, 256, 0, (cudaStream_t)stream>>>(x, w, y, n_embd, eps);
}

void fq_cuda_dflash_conv_prepare(
    const float* coeffs, const float* x, const float* base, float* y, float* d1_out,
    int batch, int block_size, int h, int n_groups, void* stream
) {
    dim3 grid(batch, (h + 255) / 256);
    dflash_conv_prepare_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(coeffs, x, base, y, d1_out, block_size, h, n_groups);
}

void fq_cuda_dflash_conv_finish_add_rmsnorm(
    const float* x, const float* d1, const float* base, const float* residual, const float* w,
    float* y_norm, float* res_out, int batch, int block_size, int h, int n_groups, float eps, void* stream
) {
    dflash_conv_finish_add_rmsnorm_kernel<<<batch, 256, 0, (cudaStream_t)stream>>>(
        x, d1, base, residual, w, y_norm, res_out, block_size, h, n_groups, eps);
}

void fq_cuda_dflash_qk_norm_rope(
    float* q, float* k, const float* v, const float* q_nw, const float* k_nw,
    float* k_cache, float* v_cache, int start_pos, int window, int batch, float eps, float rope_theta, void* stream
) {
    dim3 grid(batch, q ? 18 : 2);
    if (!q) {
        // Launch with h offset by passing k-only? Use 18 blocks and skip q==nullptr cleanly!
        grid = dim3(batch, 18);
    }
    dflash_qk_norm_rope_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(
        q, k, v, q_nw, k_nw, k_cache, v_cache, start_pos, window, batch, eps, rope_theta);
}

void fq_cuda_dflash_gqa_attn(
    const float* q, const float* k_blk, const float* v_blk,
    const float* k_cache, const float* v_cache, float* out,
    int ctx_start, int ctx_end, int window, int block_len, void* stream
) {
    dim3 grid(block_len, 16);
    dflash_gqa_attn_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(
        q, k_blk, v_blk, k_cache, v_cache, out, ctx_start, ctx_end, window, block_len);
}

void fq_cuda_dflash_silu_mul(const float* gate, const float* up, float* out, int n, void* stream) {
    dflash_silu_mul_kernel<<<(n + 255) / 256, 256, 0, (cudaStream_t)stream>>>(gate, up, out, n);
}

void fq_cuda_dflash_row_topk16(const float* logits, int32_t* out_ids, float* out_vals, int n_vocab, int batch, void* stream) {
    dflash_row_topk16_kernel<<<batch, 256, 0, (cudaStream_t)stream>>>(logits, out_ids, out_vals, n_vocab);
}

// ============================================================================
// Rank-1 lm_head LoRA (e.g. Qwen4-35B-A3B Russian-Fix-LoRA): ~6 us, 1 MB VRAM
// ============================================================================
__global__ void lm_head_lora_r1_dot_kernel(
    const float* __restrict__ h,
    const float* __restrict__ lora_a,
    float* __restrict__ out_dot,
    int n_embd,
    float scale
) {
    int b = blockIdx.x;
    const float* hb = h + (size_t)b * n_embd;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        sum += hb[i] * lora_a[i];
    }
    __shared__ float sdata[8];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    sum = warp_reduce_sum(sum);
    if (lane == 0) sdata[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sdata[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) out_dot[b] = v * scale;
    }
}

__global__ void lm_head_lora_r1_add_kernel(
    float* __restrict__ logits,
    const float* __restrict__ lora_b,
    const float* __restrict__ dot_scaled,
    int n_vocab
) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (v >= n_vocab) return;
    logits[(size_t)b * n_vocab + v] += dot_scaled[b] * lora_b[v];
}

void fq_cuda_lm_head_lora_r1(
    const float* h,
    const float* lora_a,
    const float* lora_b,
    float* dot_scratch,
    float* logits,
    int n_embd,
    int n_vocab,
    int batch,
    float scale,
    void* stream
) {
    cudaStream_t st = (cudaStream_t)stream;
    lm_head_lora_r1_dot_kernel<<<batch, 256, 0, st>>>(h, lora_a, dot_scratch, n_embd, scale);
    dim3 grid((n_vocab + 255) / 256, batch);
    lm_head_lora_r1_add_kernel<<<grid, 256, 0, st>>>(logits, lora_b, dot_scratch, n_vocab);
}

} // extern "C"
