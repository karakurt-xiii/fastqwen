#include <immintrin.h>
#include <windows.h>
#include <stdint.h>
#include <atomic>
#include <chrono>
#include <thread>
#include <vector>
#include <cstring>

extern "C" {

typedef struct {
    double ddr4_6t_gbps;
    double ddr4_12t_gbps;
    double avx2_q4_dot_gbps;
    double barrier_us;
} CpuBenchResult;

static double bench_ddr_threads(const uint8_t* buf, size_t total_bytes, int n_threads, bool pin_phys_cores, bool do_vpmadd) {
    std::vector<std::thread> threads;
    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    std::atomic<uint64_t> sink{0};

    const int iters = 12;
    size_t chunk = (total_bytes / n_threads) & ~255ULL;

    for (int t = 0; t < n_threads; ++t) {
        threads.emplace_back([&, t]() {
            if (pin_phys_cores) {
                // On Zen 3 6C/12T, physical cores are usually 0, 2, 4, 6, 8, 10
                DWORD_PTR mask = (DWORD_PTR)1 << (t * 2);
                SetThreadAffinityMask(GetCurrentThread(), mask);
            } else {
                DWORD_PTR mask = (DWORD_PTR)1 << t;
                SetThreadAffinityMask(GetCurrentThread(), mask);
            }
            SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);

            const uint8_t* ptr = buf + t * chunk;
            ready.fetch_add(1, std::memory_order_release);
            while (!go.load(std::memory_order_acquire)) { _mm_pause(); }

            __m256i acc0 = _mm256_setzero_si256();
            __m256i acc1 = _mm256_setzero_si256();
            __m256i xq = _mm256_set1_epi8(3);
            __m256i mask4 = _mm256_set1_epi8(0x0F);

            for (int it = 0; it < iters; ++it) {
                if (!do_vpmadd) {
                    for (size_t i = 0; i < chunk; i += 128) {
                        __m256i v0 = _mm256_load_si256((const __m256i*)(ptr + i));
                        __m256i v1 = _mm256_load_si256((const __m256i*)(ptr + i + 32));
                        __m256i v2 = _mm256_load_si256((const __m256i*)(ptr + i + 64));
                        __m256i v3 = _mm256_load_si256((const __m256i*)(ptr + i + 96));
                        acc0 = _mm256_xor_si256(acc0, _mm256_xor_si256(v0, v1));
                        acc1 = _mm256_xor_si256(acc1, _mm256_xor_si256(v2, v3));
                    }
                } else {
                    // Simulate Q4 unpack + vpmaddubsw + vpmaddepi16 dot product streaming
                    __m256i ones16 = _mm256_set1_epi16(1);
                    for (size_t i = 0; i < chunk; i += 64) {
                        _mm_prefetch((const char*)(ptr + i + 256), _MM_HINT_T0);
                        __m256i b0 = _mm256_load_si256((const __m256i*)(ptr + i));
                        __m256i b1 = _mm256_load_si256((const __m256i*)(ptr + i + 32));
                        __m256i lo0 = _mm256_and_si256(b0, mask4);
                        __m256i hi0 = _mm256_and_si256(_mm256_srli_epi16(b0, 4), mask4);
                        __m256i lo1 = _mm256_and_si256(b1, mask4);
                        __m256i hi1 = _mm256_and_si256(_mm256_srli_epi16(b1, 4), mask4);
                        __m256i p0 = _mm256_maddubs_epi16(lo0, xq);
                        __m256i p1 = _mm256_maddubs_epi16(hi0, xq);
                        __m256i p2 = _mm256_maddubs_epi16(lo1, xq);
                        __m256i p3 = _mm256_maddubs_epi16(hi1, xq);
                        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_add_epi16(p0, p1), ones16));
                        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_add_epi16(p2, p3), ones16));
                    }
                }
            }
            alignas(32) uint64_t tmp[4];
            _mm256_store_si256((__m256i*)tmp, _mm256_xor_si256(acc0, acc1));
            sink.fetch_add(tmp[0] ^ tmp[1] ^ tmp[2] ^ tmp[3], std::memory_order_relaxed);
        });
    }

    while (ready.load(std::memory_order_acquire) < n_threads) { _mm_pause(); }
    auto t0 = std::chrono::high_resolution_clock::now();
    go.store(true, std::memory_order_release);
    for (auto& th : threads) th.join();
    auto t1 = std::chrono::high_resolution_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();
    return ((double)(chunk * n_threads) * iters / 1e9) / sec;
}

int fg_bench_cpu(CpuBenchResult* res) {
    // Allocate 256 MB (way bigger than 16 MB L3!)
    const size_t bytes = 256ULL * 1024 * 1024;
    uint8_t* buf = (uint8_t*)_aligned_malloc(bytes, 64);
    if (!buf) return -1;
    // Touch all pages so Windows commits physical RAM
    for (size_t i = 0; i < bytes; i += 4096) buf[i] = (uint8_t)(i * 131);

    res->ddr4_6t_gbps = bench_ddr_threads(buf, bytes, 6, true, false);
    res->ddr4_12t_gbps = bench_ddr_threads(buf, bytes, 12, false, false);
    res->avx2_q4_dot_gbps = bench_ddr_threads(buf, bytes, 6, true, true);

    // Measure 6-core spin-barrier roundtrip latency
    std::atomic<uint32_t> epoch{0};
    std::atomic<uint32_t> done{0};
    std::atomic<bool> stop{false};
    std::vector<std::thread> pool;
    for (int t = 1; t < 6; ++t) {
        pool.emplace_back([&, t]() {
            SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR)1 << (t * 2));
            uint32_t local = 0;
            while (!stop.load(std::memory_order_relaxed)) {
                while (epoch.load(std::memory_order_acquire) == local) {
                    if (stop.load(std::memory_order_relaxed)) return;
                    _mm_pause();
                }
                local++;
                done.fetch_add(1, std::memory_order_release);
            }
        });
    }
    SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR)1);
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    const int trips = 5000;
    auto b0 = std::chrono::high_resolution_clock::now();
    for (int i = 1; i <= trips; ++i) {
        done.store(0, std::memory_order_relaxed);
        epoch.store((uint32_t)i, std::memory_order_release);
        while (done.load(std::memory_order_acquire) < 5) { _mm_pause(); }
    }
    auto b1 = std::chrono::high_resolution_clock::now();
    stop.store(true, std::memory_order_release);
    for (auto& th : pool) th.join();
    res->barrier_us = std::chrono::duration<double, std::micro>(b1 - b0).count() / trips;

    _aligned_free(buf);
    return 0;
}

} // extern "C"
