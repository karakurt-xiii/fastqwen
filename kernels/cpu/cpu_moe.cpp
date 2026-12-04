#include <immintrin.h>
#include <windows.h>
#include <stdint.h>
#include <math.h>
#include <string.h>
#include <atomic>
#include <thread>
#include <vector>
#include <algorithm>

#pragma pack(push, 1)
struct block_q4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qs[128];
}; // 144 bytes / 256 elems

struct block_q6_K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t  scales[16];
    uint16_t d;
}; // 210 bytes / 256 elems

// Activation quantization format (matches GGML Q8_K: 256 elements/block)
struct block_q8_K {
    float d;
    int8_t qs[256];
    int16_t bsums[16]; // exact sums of each 16-element chunk (for Q4_K dmin & Q6_K -32 offset!)
};
#pragma pack(pop)

static inline float fp16_to_fp32(uint16_t h) {
    __m128i v = _mm_cvtsi32_si128((int)h);
    return _mm_cvtss_f32(_mm_cvtph_ps(v));
}

static inline void get_scale_min_k4_cpu(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)  | ((q[j]     >> 6) << 4);
    }
}

static inline int32_t hsum128_epi32(__m128i s) {
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

static inline int32_t hsum256_epi32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    return hsum128_epi32(_mm_add_epi32(lo, hi));
}

static inline float silu_cpu(float x) {
    return x / (1.0f + expf(-x));
}

// ============================================================================
// Fast F32 -> Q8_K Activation Quantizer (used for both Q4_K and Q6_K!)
// ============================================================================
static void quantize_f32_to_q8_K(const float* __restrict x, block_q8_K* __restrict y, int n) {
    int nb = n >> 8;
    const __m256 signmask = _mm256_set1_ps(-0.0f);
    for (int b = 0; b < nb; ++b) {
        const float* xb = x + b * 256;
        __m256 vmax = _mm256_setzero_ps();
        for (int i = 0; i < 256; i += 8) {
            __m256 v = _mm256_andnot_ps(signmask, _mm256_loadu_ps(xb + i));
            vmax = _mm256_max_ps(vmax, v);
        }
        __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
        m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        m128 = _mm_max_ss(m128, _mm_movehdup_ps(m128));
        float amax = _mm_cvtss_f32(m128);

        if (amax == 0.0f) {
            y[b].d = 0.0f;
            memset(y[b].qs, 0, 256);
            memset(y[b].bsums, 0, sizeof(y[b].bsums));
            continue;
        }
        float id = 127.0f / amax;
        y[b].d = amax / 127.0f;
        __m256 vid = _mm256_set1_ps(id);

        for (int j = 0; j < 16; ++j) {
            const float* xj = xb + j * 16;
            __m256i q0 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(xj),     vid), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
            __m256i q1 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(xj + 8), vid), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
            y[b].bsums[j] = (int16_t)hsum256_epi32(_mm256_add_epi32(q0, q1));
            __m128i p0 = _mm_packs_epi32(_mm256_castsi256_si128(q0), _mm256_extracti128_si256(q0, 1));
            __m128i p1 = _mm_packs_epi32(_mm256_castsi256_si128(q1), _mm256_extracti128_si256(q1, 1));
            __m128i p8 = _mm_packs_epi16(p0, p1);
            _mm_storeu_si128((__m128i*)(y[b].qs + j * 16), p8);
        }
    }
}

// ============================================================================
// AVX2 Integer vpmaddubsw Kernels: Q4_K x Q8_K and Q6_K x Q8_K (single & batch!)
// ============================================================================
static inline float dot_q4k_q8k_1(const block_q4_K* __restrict w, const block_q8_K* __restrict x, int nb) {
    const __m256i mask4 = _mm256_set1_epi8(0x0F);
    float acc = 0.0f;

    for (int b = 0; b < nb; ++b) {
        _mm_prefetch((const char*)(w + b + 2), _MM_HINT_T0);
        const float d    = fp16_to_fp32(w[b].d);
        const float dmin = fp16_to_fp32(w[b].dmin);
        const uint8_t* sc_raw = w[b].scales;
        const uint8_t* qs = w[b].qs;
        const int8_t* xq = x[b].qs;
        const int16_t* bsums = x[b].bsums;

        __m256i vsum_pos = _mm256_setzero_si256();
        int32_t sum_min = 0;

        for (int j = 0; j < 4; ++j) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4_cpu(2 * j,     sc_raw, sc1, m1);
            get_scale_min_k4_cpu(2 * j + 1, sc_raw, sc2, m2);

            __m256i q = _mm256_loadu_si256((const __m256i*)(qs + j * 32));
            __m256i lo = _mm256_and_si256(q, mask4);
            __m256i hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), mask4);

            __m256i x0 = _mm256_loadu_si256((const __m256i*)(xq + j * 64));
            __m256i x1 = _mm256_loadu_si256((const __m256i*)(xq + j * 64 + 32));

            __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(lo, x0), _mm256_set1_epi16((short)sc1));
            __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(hi, x1), _mm256_set1_epi16((short)sc2));
            vsum_pos = _mm256_add_epi32(vsum_pos, _mm256_add_epi32(p0, p1));

            sum_min += (int32_t)m1 * ((int32_t)bsums[4 * j]     + (int32_t)bsums[4 * j + 1]);
            sum_min += (int32_t)m2 * ((int32_t)bsums[4 * j + 2] + (int32_t)bsums[4 * j + 3]);
        }
        acc += x[b].d * (d * (float)hsum256_epi32(vsum_pos) - dmin * (float)sum_min);
    }
    return acc;
}

static inline void dot_q4k_q8k_batch(
    const block_q4_K* __restrict w,
    const block_q8_K* const* __restrict xs,
    float* __restrict out,
    int nb,
    int M
) {
    const __m256i mask4 = _mm256_set1_epi8(0x0F);
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int b = 0; b < nb; ++b) {
        _mm_prefetch((const char*)(w + b + 2), _MM_HINT_T0);
        const float d    = fp16_to_fp32(w[b].d);
        const float dmin = fp16_to_fp32(w[b].dmin);
        const uint8_t* sc_raw = w[b].scales;
        const uint8_t* qs = w[b].qs;

        uint8_t sc[8], mn[8];
        for (int j = 0; j < 8; ++j) get_scale_min_k4_cpu(j, sc_raw, sc[j], mn[j]);

        __m256i lo[4], hi[4];
        for (int j = 0; j < 4; ++j) {
            __m256i q = _mm256_loadu_si256((const __m256i*)(qs + j * 32));
            lo[j] = _mm256_and_si256(q, mask4);
            hi[j] = _mm256_and_si256(_mm256_srli_epi16(q, 4), mask4);
        }

        for (int m = 0; m < M; ++m) {
            const block_q8_K& xb = xs[m][b];
            const int8_t* xq = xb.qs;

            __m256i vsum_pos = _mm256_setzero_si256();
            int32_t sum_min = 0;
            for (int j = 0; j < 4; ++j) {
                __m256i x0 = _mm256_loadu_si256((const __m256i*)(xq + j * 64));
                __m256i x1 = _mm256_loadu_si256((const __m256i*)(xq + j * 64 + 32));
                __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(lo[j], x0), _mm256_set1_epi16((short)sc[2 * j]));
                __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(hi[j], x1), _mm256_set1_epi16((short)sc[2 * j + 1]));
                vsum_pos = _mm256_add_epi32(vsum_pos, _mm256_add_epi32(p0, p1));
                sum_min += (int32_t)mn[2 * j]     * ((int32_t)xb.bsums[4 * j]     + (int32_t)xb.bsums[4 * j + 1]);
                sum_min += (int32_t)mn[2 * j + 1] * ((int32_t)xb.bsums[4 * j + 2] + (int32_t)xb.bsums[4 * j + 3]);
            }
            acc[m] += xb.d * (d * (float)hsum256_epi32(vsum_pos) - dmin * (float)sum_min);
        }
    }
    for (int m = 0; m < M; ++m) out[m] = acc[m];
}

// Vectorized 32-element Q6_K chunk dot: accumulates scaled positives into vsum and tracks 32*bsums separately!
static inline void q6k_group32_accum(
    __m256i u32,
    const int8_t* __restrict x32,
    int32_t sc_lo,
    int32_t sc_hi,
    int32_t bsum_lo,
    int32_t bsum_hi,
    __m256i& vsum_pos,
    int32_t& min_sum
) {
    __m256i xv = _mm256_loadu_si256((const __m256i*)x32);
    __m256i scales = _mm256_setr_epi16(
        (short)sc_lo, (short)sc_lo, (short)sc_lo, (short)sc_lo,
        (short)sc_lo, (short)sc_lo, (short)sc_lo, (short)sc_lo,
        (short)sc_hi, (short)sc_hi, (short)sc_hi, (short)sc_hi,
        (short)sc_hi, (short)sc_hi, (short)sc_hi, (short)sc_hi
    );
    __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(u32, xv), scales);
    vsum_pos = _mm256_add_epi32(vsum_pos, p);
    min_sum += sc_lo * bsum_lo + sc_hi * bsum_hi;
}

static inline float dot_q6k_q8k_1(const block_q6_K* __restrict w, const block_q8_K* __restrict x, int nb) {
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i m2 = _mm256_set1_epi8(0x03);
    float acc = 0.0f;

    for (int b = 0; b < nb; ++b) {
        _mm_prefetch((const char*)(w + b + 2), _MM_HINT_T0);
        const float d = fp16_to_fp32(w[b].d);
        const int8_t* xq = x[b].qs;
        const int16_t* bsums = x[b].bsums;
        __m256i vsum_pos = _mm256_setzero_si256();
        int32_t min_sum = 0;

        for (int h = 0; h < 2; ++h) {
            const uint8_t* ql = w[b].ql + h * 64;
            const uint8_t* qh = w[b].qh + h * 32;
            const int8_t*  sc = w[b].scales + h * 8;
            const int8_t*  xh = xq + h * 128;
            const int16_t* bs = bsums + h * 8;

            __m256i ql0 = _mm256_loadu_si256((const __m256i*)ql);
            __m256i ql1 = _mm256_loadu_si256((const __m256i*)(ql + 32));
            __m256i qhv = _mm256_loadu_si256((const __m256i*)qh);

            __m256i u0 = _mm256_or_si256(_mm256_and_si256(ql0, m4), _mm256_slli_epi16(_mm256_and_si256(qhv, m2), 4));
            __m256i u1 = _mm256_or_si256(_mm256_and_si256(ql1, m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), m2), 4));
            __m256i u2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), m2), 4));
            __m256i u3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), m2), 4));

            q6k_group32_accum(u0, xh + 0,  sc[0], sc[1], bs[0], bs[1], vsum_pos, min_sum);
            q6k_group32_accum(u1, xh + 32, sc[2], sc[3], bs[2], bs[3], vsum_pos, min_sum);
            q6k_group32_accum(u2, xh + 64, sc[4], sc[5], bs[4], bs[5], vsum_pos, min_sum);
            q6k_group32_accum(u3, xh + 96, sc[6], sc[7], bs[6], bs[7], vsum_pos, min_sum);
        }
        int32_t isum = hsum256_epi32(vsum_pos) - 32 * min_sum;
        acc += d * x[b].d * (float)isum;
    }
    return acc;
}

static inline void dot_q6k_q8k_batch(
    const block_q6_K* __restrict w,
    const block_q8_K* const* __restrict xs,
    float* __restrict out,
    int nb,
    int M
) {
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i m2 = _mm256_set1_epi8(0x03);
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int b = 0; b < nb; ++b) {
        _mm_prefetch((const char*)(w + b + 2), _MM_HINT_T0);
        const float d = fp16_to_fp32(w[b].d);
        __m256i vsum_pos[8];
        int32_t min_sum[8];
        for (int m = 0; m < M; ++m) {
            vsum_pos[m] = _mm256_setzero_si256();
            min_sum[m] = 0;
        }

        for (int h = 0; h < 2; ++h) {
            const uint8_t* ql = w[b].ql + h * 64;
            const uint8_t* qh = w[b].qh + h * 32;
            const int8_t*  sc = w[b].scales + h * 8;

            __m256i ql0 = _mm256_loadu_si256((const __m256i*)ql);
            __m256i ql1 = _mm256_loadu_si256((const __m256i*)(ql + 32));
            __m256i qhv = _mm256_loadu_si256((const __m256i*)qh);

            __m256i u0 = _mm256_or_si256(_mm256_and_si256(ql0, m4), _mm256_slli_epi16(_mm256_and_si256(qhv, m2), 4));
            __m256i u1 = _mm256_or_si256(_mm256_and_si256(ql1, m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), m2), 4));
            __m256i u2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), m2), 4));
            __m256i u3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), m2), 4));

            for (int m = 0; m < M; ++m) {
                const int8_t*  xh = xs[m][b].qs + h * 128;
                const int16_t* bs = xs[m][b].bsums + h * 8;
                q6k_group32_accum(u0, xh + 0,  sc[0], sc[1], bs[0], bs[1], vsum_pos[m], min_sum[m]);
                q6k_group32_accum(u1, xh + 32, sc[2], sc[3], bs[2], bs[3], vsum_pos[m], min_sum[m]);
                q6k_group32_accum(u2, xh + 64, sc[4], sc[5], bs[4], bs[5], vsum_pos[m], min_sum[m]);
                q6k_group32_accum(u3, xh + 96, sc[6], sc[7], bs[6], bs[7], vsum_pos[m], min_sum[m]);
            }
        }
        for (int m = 0; m < M; ++m) {
            int32_t isum = hsum256_epi32(vsum_pos[m]) - 32 * min_sum[m];
            acc[m] += d * xs[m][b].d * (float)isum;
        }
    }
    for (int m = 0; m < M; ++m) out[m] = acc[m];
}

// ============================================================================
// Persistent 6-Core Zen 3 Pinned Spin ThreadPool with 256-Expert Grouping!
// ============================================================================
static const int NUM_WORKERS = 6;
static const int MAX_BATCH_CPU = 64;
static const int MAX_EXPERTS = 256;

struct ExpertGroup {
    int eid;
    int count;          // 1..8
    int hid_offset;
    int tok_idx[8];
    float weights[8];
};

struct MoeState {
    const uint8_t* gate_up_base;
    const uint8_t* down_base;
    size_t gate_up_exp_bytes;
    size_t down_exp_bytes;
    int down_qtype; // 12 = Q4_K, 14 = Q6_K
    int n_embd;     // 2048 (8 Q8_K blocks)
    int n_ff;       // 512  (2 Q8_K blocks)
    int batch;
    float* out_batch;

    block_q8_K x_q8k[MAX_BATCH_CPU][16];
    block_q8_K hid_q8k[MAX_BATCH_CPU * 8][4];
    float hid_f32[MAX_BATCH_CPU * 8][1024];

    ExpertGroup groups[MAX_BATCH_CPU * 8];
    int n_groups;
    int phase; // 0 = gate_up + SwiGLU, 1 = down + weighted accumulate
};

static std::vector<std::thread> g_workers;
static std::atomic<uint32_t> g_epoch{0};
static std::atomic<uint32_t> g_done{0};
static std::atomic<bool> g_stop{false};
static bool g_pool_inited = false;
static MoeState g_st;

static void worker_run(int tid) {
    const int n_embd = g_st.n_embd;
    const int n_ff = g_st.n_ff;
    const int nb_in = n_embd >> 8; // 8 for 2048
    const int nb_ff = n_ff >> 8;   // 2 for 512

    if (g_st.phase == 0) {
        int r_start = (n_ff * tid) / NUM_WORKERS;
        int r_end   = (n_ff * (tid + 1)) / NUM_WORKERS;
        for (int gi = 0; gi < g_st.n_groups; ++gi) {
            const ExpertGroup& grp = g_st.groups[gi];
            const block_q4_K* gu = (const block_q4_K*)(g_st.gate_up_base + (size_t)grp.eid * g_st.gate_up_exp_bytes);
            if (grp.count == 1) {
                const block_q8_K* xq = g_st.x_q8k[grp.tok_idx[0]];
                float* hdst = g_st.hid_f32[grp.hid_offset];
                for (int r = r_start; r < r_end; ++r) {
                    const block_q4_K* gr = gu + (size_t)(2 * r) * nb_in;
                    const block_q4_K* ur = gr + nb_in;
                    _mm_prefetch((const char*)(gr + 2 * nb_in), _MM_HINT_T0);
                    float g = dot_q4k_q8k_1(gr, xq, nb_in);
                    float u = dot_q4k_q8k_1(ur, xq, nb_in);
                    hdst[r] = silu_cpu(g) * u;
                }
            } else {
                const block_q8_K* xs[8];
                for (int m = 0; m < grp.count; ++m) xs[m] = g_st.x_q8k[grp.tok_idx[m]];
                float g_out[8], u_out[8];
                for (int r = r_start; r < r_end; ++r) {
                    const block_q4_K* gr = gu + (size_t)(2 * r) * nb_in;
                    const block_q4_K* ur = gr + nb_in;
                    _mm_prefetch((const char*)(gr + 2 * nb_in), _MM_HINT_T0);
                    dot_q4k_q8k_batch(gr, xs, g_out, nb_in, grp.count);
                    dot_q4k_q8k_batch(ur, xs, u_out, nb_in, grp.count);
                    for (int m = 0; m < grp.count; ++m) {
                        g_st.hid_f32[grp.hid_offset + m][r] = silu_cpu(g_out[m]) * u_out[m];
                    }
                }
            }
        }
    } else if (g_st.phase == 1) {
        int r_start = (n_embd * tid) / NUM_WORKERS;
        int r_end   = (n_embd * (tid + 1)) / NUM_WORKERS;

        for (int gi = 0; gi < g_st.n_groups; ++gi) {
            const ExpertGroup& grp = g_st.groups[gi];
            const uint8_t* dn = g_st.down_base + (size_t)grp.eid * g_st.down_exp_bytes;
            if (grp.count == 1) {
                const block_q8_K* hq = g_st.hid_q8k[grp.hid_offset];
                float* out = g_st.out_batch + (size_t)grp.tok_idx[0] * n_embd;
                float w = grp.weights[0];
                if (g_st.down_qtype == 14) {
                    const block_q6_K* dn6 = (const block_q6_K*)dn;
                    for (int r = r_start; r < r_end; ++r) {
                        _mm_prefetch((const char*)(dn6 + (size_t)(r + 2) * nb_ff), _MM_HINT_T0);
                        out[r] += w * dot_q6k_q8k_1(dn6 + (size_t)r * nb_ff, hq, nb_ff);
                    }
                } else {
                    const block_q4_K* dn4 = (const block_q4_K*)dn;
                    for (int r = r_start; r < r_end; ++r) {
                        _mm_prefetch((const char*)(dn4 + (size_t)(r + 2) * nb_ff), _MM_HINT_T0);
                        out[r] += w * dot_q4k_q8k_1(dn4 + (size_t)r * nb_ff, hq, nb_ff);
                    }
                }
            } else {
                const block_q8_K* hs[8];
                float* outs[8];
                for (int m = 0; m < grp.count; ++m) {
                    hs[m] = g_st.hid_q8k[grp.hid_offset + m];
                    outs[m] = g_st.out_batch + (size_t)grp.tok_idx[m] * n_embd;
                }
                float vals[8];
                if (g_st.down_qtype == 14) {
                    const block_q6_K* dn6 = (const block_q6_K*)dn;
                    for (int r = r_start; r < r_end; ++r) {
                        _mm_prefetch((const char*)(dn6 + (size_t)(r + 2) * nb_ff), _MM_HINT_T0);
                        dot_q6k_q8k_batch(dn6 + (size_t)r * nb_ff, hs, vals, nb_ff, grp.count);
                        for (int m = 0; m < grp.count; ++m) outs[m][r] += grp.weights[m] * vals[m];
                    }
                } else {
                    const block_q4_K* dn4 = (const block_q4_K*)dn;
                    for (int r = r_start; r < r_end; ++r) {
                        _mm_prefetch((const char*)(dn4 + (size_t)(r + 2) * nb_ff), _MM_HINT_T0);
                        dot_q4k_q8k_batch(dn4 + (size_t)r * nb_ff, hs, vals, nb_ff, grp.count);
                        for (int m = 0; m < grp.count; ++m) outs[m][r] += grp.weights[m] * vals[m];
                    }
                }
            }
        }
    }
}

static void dispatch_pool() {
    g_done.store(0, std::memory_order_relaxed);
    uint32_t next = g_epoch.load(std::memory_order_relaxed) + 1;
    g_epoch.store(next, std::memory_order_release);
    worker_run(0);
    while (g_done.load(std::memory_order_acquire) < (uint32_t)(NUM_WORKERS - 1)) {
        _mm_pause();
    }
}

extern "C" {

void fg_cpu_pool_init() {
    if (g_pool_inited) return;
    g_stop.store(false);
    g_epoch.store(0);
    SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR)1);
    for (int t = 1; t < NUM_WORKERS; ++t) {
        g_workers.emplace_back([t]() {
            SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR)1 << (t * 2));
            SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
            uint32_t local = 0;
            while (!g_stop.load(std::memory_order_relaxed)) {
                while (g_epoch.load(std::memory_order_acquire) == local) {
                    if (g_stop.load(std::memory_order_relaxed)) return;
                    _mm_pause();
                }
                local++;
                worker_run(t);
                g_done.fetch_add(1, std::memory_order_release);
            }
        });
    }
    g_pool_inited = true;
}

void fg_cpu_pool_shutdown() {
    if (!g_pool_inited) return;
    g_stop.store(true, std::memory_order_release);
    for (auto& th : g_workers) th.join();
    g_workers.clear();
    g_pool_inited = false;
}

void fg_cpu_moe_forward(
    const uint8_t* gate_up_base,
    size_t gate_up_exp_bytes,
    const uint8_t* down_base,
    size_t down_exp_bytes,
    int down_qtype,
    const float* x_batch,
    const int32_t* exp_ids,
    const float* exp_weights,
    float* out_batch,
    int batch,
    int n_embd,
    int n_ff
) {
    if (!g_pool_inited) fg_cpu_pool_init();

    memset(out_batch, 0, (size_t)batch * n_embd * sizeof(float));

    int n_groups = 0;
    if (batch == 1) {
        for (int k = 0; k < 8; ++k) {
            int eid = exp_ids[k];
            if (eid < 0) continue;
            ExpertGroup& grp = g_st.groups[n_groups++];
            grp.eid = eid;
            grp.count = 1;
            grp.tok_idx[0] = 0;
            grp.weights[0] = exp_weights[k];
        }
    } else {
        int head[MAX_EXPERTS];
        for (int i = 0; i < MAX_EXPERTS; ++i) head[i] = -1;
        for (int b = 0; b < batch; ++b) {
            for (int k = 0; k < 8; ++k) {
                int eid = exp_ids[b * 8 + k];
                if (eid < 0 || eid >= MAX_EXPERTS) continue;
                int gi = head[eid];
                if (gi < 0 || g_st.groups[gi].count == 8) {
                    gi = n_groups++;
                    g_st.groups[gi].eid = eid;
                    g_st.groups[gi].count = 0;
                    head[eid] = gi;
                }
                ExpertGroup& grp = g_st.groups[gi];
                int m = grp.count++;
                grp.tok_idx[m] = b;
                grp.weights[m] = exp_weights[b * 8 + k];
            }
        }
    }

    if (n_groups == 0) return;

    for (int b = 0; b < batch; ++b) {
        quantize_f32_to_q8_K(x_batch + (size_t)b * n_embd, g_st.x_q8k[b], n_embd);
    }

    g_st.gate_up_base = gate_up_base;
    g_st.down_base = down_base;
    g_st.gate_up_exp_bytes = gate_up_exp_bytes;
    g_st.down_exp_bytes = down_exp_bytes;
    g_st.down_qtype = down_qtype;
    g_st.n_embd = n_embd;
    g_st.n_ff = n_ff;
    g_st.batch = batch;
    g_st.out_batch = out_batch;
    g_st.n_groups = n_groups;

    int hid_cursor = 0;
    for (int gi = 0; gi < n_groups; ++gi) {
        g_st.groups[gi].hid_offset = hid_cursor;
        hid_cursor += g_st.groups[gi].count;
    }

    g_st.phase = 0;
    dispatch_pool();

    for (int i = 0; i < hid_cursor; ++i) {
        quantize_f32_to_q8_K(g_st.hid_f32[i], g_st.hid_q8k[i], n_ff);
    }

    g_st.phase = 1;
    dispatch_pool();
}

// Must match FqLayerDoorbell in qwen4_kernels.cu byte-for-byte!
struct alignas(64) FqLayerDoorbellCpu {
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

void fg_cpu_doorbell_run_layer(
    void* h_db_layer,
    uint32_t seq,
    const uint8_t* gate_up_base,
    size_t gate_up_exp_bytes,
    const uint8_t* down_base,
    size_t down_exp_bytes,
    int down_qtype,
    int n_embd,
    int n_ff,
    int32_t* out_n_hot,
    int32_t* out_n_cold,
    int32_t* out_all_eids_8,
    // Return CPU wait-for-GPU vs CPU actual MoE compute microseconds!
    double* out_wait_us,
    double* out_work_us
) {
    LARGE_INTEGER freq, t0, t1, t2;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&t0);

    FqLayerDoorbellCpu* db = (FqLayerDoorbellCpu*)h_db_layer;
    while (db->gpu_ready < seq) {
        _mm_pause();
    }
    _mm_lfence();
    QueryPerformanceCounter(&t1);

    int nh = db->n_hot;
    int nc = db->n_cold;
    *out_n_hot = nh;
    *out_n_cold = nc;
    for (int k = 0; k < 8; ++k) out_all_eids_8[k] = db->all_eids[k];

    if (nc > 0) {
        fg_cpu_moe_forward(
            gate_up_base, gate_up_exp_bytes,
            down_base, down_exp_bytes, down_qtype,
            db->x_in, db->cold_ids, db->cold_weights,
            db->cold_out, 1, n_embd, n_ff
        );
        _mm_sfence();
        db->cpu_done = seq;
        _mm_sfence();
    }
    QueryPerformanceCounter(&t2);
    double inv_f = 1e6 / (double)freq.QuadPart;
    if (out_wait_us) *out_wait_us = (double)(t1.QuadPart - t0.QuadPart) * inv_f;
    if (out_work_us) *out_work_us = (double)(t2.QuadPart - t1.QuadPart) * inv_f;
}

// Must match FqBatchDoorbell in qwen4_kernels.cu byte-for-byte!
struct alignas(64) FqBatchDoorbellCpu {
    volatile uint32_t gpu_ready;
    volatile uint32_t cpu_done;
    int32_t batch;
    int32_t n_hot;
    int32_t n_cold;
    int32_t all_eids[4 * 8];
    int32_t cold_ids[4 * 8];
    float   cold_weights[4 * 8];
    float   x_in[4 * 2048];
    float   cold_out[4 * 2048];
};

void fg_cpu_doorbell_run_layer_batch(
    void* h_db_layer,
    uint32_t seq,
    const uint8_t* gate_up_base,
    size_t gate_up_exp_bytes,
    const uint8_t* down_base,
    size_t down_exp_bytes,
    int down_qtype,
    int n_embd,
    int n_ff,
    int32_t* out_n_hot,
    int32_t* out_n_cold,
    int32_t* out_all_eids_32,
    double* out_wait_us,
    double* out_work_us
) {
    LARGE_INTEGER freq, t0, t1, t2;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&t0);

    FqBatchDoorbellCpu* db = (FqBatchDoorbellCpu*)h_db_layer;
    while (db->gpu_ready < seq) {
        _mm_pause();
    }
    _mm_lfence();
    QueryPerformanceCounter(&t1);

    int batch = db->batch;
    int nh = db->n_hot;
    int nc = db->n_cold;
    *out_n_hot = nh;
    *out_n_cold = nc;
    for (int k = 0; k < batch * 8; ++k) out_all_eids_32[k] = db->all_eids[k];

    if (nc > 0) {
        fg_cpu_moe_forward(
            gate_up_base, gate_up_exp_bytes,
            down_base, down_exp_bytes, down_qtype,
            db->x_in, db->cold_ids, db->cold_weights,
            db->cold_out, batch, n_embd, n_ff
        );
        _mm_sfence();
        db->cpu_done = seq;
        _mm_sfence();
    }
    QueryPerformanceCounter(&t2);
    double inv_f = 1e6 / (double)freq.QuadPart;
    if (out_wait_us) *out_wait_us = (double)(t1.QuadPart - t0.QuadPart) * inv_f;
    if (out_work_us) *out_work_us = (double)(t2.QuadPart - t1.QuadPart) * inv_f;
}

// Dequantize one Q4_K row (e.g. token_embd[tok] for n_embd=2048) on CPU -> saves 273 MB VRAM!
void fg_cpu_dequant_q4k_row(const uint8_t* row_ptr, float* out, int n_embd) {
    const block_q4_K* blks = (const block_q4_K*)row_ptr;
    int nb = n_embd >> 8;
    for (int b = 0; b < nb; ++b) {
        float d    = fp16_to_fp32(blks[b].d);
        float dmin = fp16_to_fp32(blks[b].dmin);
        const uint8_t* qs = blks[b].qs;
        float* y = out + b * 256;
        for (int j = 0; j < 4; ++j) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4_cpu(2 * j,     blks[b].scales, sc1, m1);
            get_scale_min_k4_cpu(2 * j + 1, blks[b].scales, sc2, m2);
            float d1 = d * (float)sc1, dm1 = dmin * (float)m1;
            float d2 = d * (float)sc2, dm2 = dmin * (float)m2;
            const uint8_t* q = qs + j * 32;
            for (int l = 0; l < 32; ++l) {
                y[j * 64 + l]      = d1 * (float)(q[l] & 0x0F) - dm1;
                y[j * 64 + 32 + l] = d2 * (float)(q[l] >> 4)   - dm2;
            }
        }
    }
}

// Interleave separate ffn_gate_exps [n_exp, n_ff, row_bytes] & ffn_up_exps into [n_exp, n_ff, 2, row_bytes]
void fg_cpu_pack_interleaved_gate_up(
    const uint8_t* gate_base,
    const uint8_t* up_base,
    uint8_t* dst_base,
    int n_expert,
    int n_ff,
    size_t row_bytes
) {
    size_t single_exp_bytes = (size_t)n_ff * row_bytes;
    size_t pair_exp_bytes = single_exp_bytes * 2;
    std::vector<std::thread> threads;
    for (int t = 0; t < NUM_WORKERS; ++t) {
        int e0 = (n_expert * t) / NUM_WORKERS;
        int e1 = (n_expert * (t + 1)) / NUM_WORKERS;
        threads.emplace_back([&, e0, e1]() {
            for (int e = e0; e < e1; ++e) {
                const uint8_t* gsrc = gate_base + (size_t)e * single_exp_bytes;
                const uint8_t* usrc = up_base   + (size_t)e * single_exp_bytes;
                uint8_t* d = dst_base + (size_t)e * pair_exp_bytes;
                for (int r = 0; r < n_ff; ++r) {
                    memcpy(d + (size_t)(2 * r)     * row_bytes, gsrc + (size_t)r * row_bytes, row_bytes);
                    memcpy(d + (size_t)(2 * r + 1) * row_bytes, usrc + (size_t)r * row_bytes, row_bytes);
                }
            }
        });
    }
    for (auto& th : threads) th.join();
}

void* fg_alloc_aligned(size_t bytes) {
    return _aligned_malloc(bytes, 64);
}

void fg_free_aligned(void* ptr) {
    if (ptr) _aligned_free(ptr);
}

} // extern "C"
