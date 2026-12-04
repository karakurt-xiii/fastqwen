#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

extern "C" int __stdcall QueryPerformanceCounter(int64_t* lpPerformanceCount);
extern "C" int __stdcall QueryPerformanceFrequency(int64_t* lpFrequency);

static inline double now_us() {
    int64_t t, f;
    QueryPerformanceCounter(&t);
    QueryPerformanceFrequency(&f);
    return (double)t * 1e6 / (double)f;
}

// Kernel 1: GDDR6 bandwidth test (read uint4 vectors = 16 bytes/thread)
__global__ void gddr_bw_kernel(const uint4* __restrict__ data, float* __restrict__ out, size_t n_vec4) {
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    uint32_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
    for (size_t i = tid; i < n_vec4; i += stride) {
        uint4 v = __ldg(&data[i]);
        acc0 ^= v.x;
        acc1 ^= v.y;
        acc2 ^= v.z;
        acc3 ^= v.w;
    }
    if (tid == 0) {
        out[0] = (float)(acc0 + acc1 + acc2 + acc3);
    }
}

// Kernel 2: Persistent GPU doorbell ping-pong test (measures true GPU->CPU->GPU zero-copy latency)
__global__ void doorbell_ping_kernel(volatile uint32_t* host_gpu2cpu, volatile uint32_t* host_cpu2gpu, uint32_t seq) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        __threadfence_system();
        *host_gpu2cpu = seq;
        __threadfence_system();
        // Spin wait on GPU for CPU completion
        while (*host_cpu2gpu < seq) {
            // brief sleep to avoid starving PCIe bus
            __nanosleep(100);
        }
    }
}

extern "C" {

typedef struct {
    double gddr_gbps;
    double pcie_h2d_gbps;
    double pcie_d2h_gbps;
    double sync_latency_us;
    double doorbell_rtt_us;
    size_t vram_free_mb;
    size_t vram_total_mb;
} GpuBenchResult;

int fg_bench_gpu(GpuBenchResult* res) {
    cudaError_t err;
    size_t free_b = 0, total_b = 0;
    err = cudaMemGetInfo(&free_b, &total_b);
    if (err != cudaSuccess) return -1;
    res->vram_free_mb = free_b / (1024 * 1024);
    res->vram_total_mb = total_b / (1024 * 1024);

    // 1. GDDR6 Read BW (512 MB buffer)
    const size_t gddr_bytes = 512ULL * 1024 * 1024;
    void* d_buf = nullptr;
    float* d_out = nullptr;
    cudaMalloc(&d_buf, gddr_bytes);
    cudaMalloc(&d_out, 64);
    cudaMemset(d_buf, 0x5A, gddr_bytes);

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);

    // Warmup
    gddr_bw_kernel<<<256, 256>>>((const uint4*)d_buf, d_out, gddr_bytes / 16);
    cudaDeviceSynchronize();

    const int iters = 20;
    cudaEventRecord(ev0);
    for (int i = 0; i < iters; ++i) {
        gddr_bw_kernel<<<256, 256>>>((const uint4*)d_buf, d_out, gddr_bytes / 16);
    }
    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);
    res->gddr_gbps = ((double)gddr_bytes * iters / 1e9) / (ms / 1000.0);

    // 2. PCIe Pinned H2D and D2H (256 MB)
    const size_t pcie_bytes = 256ULL * 1024 * 1024;
    void* h_pinned = nullptr;
    cudaHostAlloc(&h_pinned, pcie_bytes, cudaHostAllocDefault);
    memset(h_pinned, 0x33, pcie_bytes);

    cudaMemcpy(d_buf, h_pinned, pcie_bytes, cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();

    cudaEventRecord(ev0);
    for (int i = 0; i < 8; ++i) {
        cudaMemcpy(d_buf, h_pinned, pcie_bytes, cudaMemcpyHostToDevice);
    }
    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    cudaEventElapsedTime(&ms, ev0, ev1);
    res->pcie_h2d_gbps = ((double)pcie_bytes * 8 / 1e9) / (ms / 1000.0);

    cudaEventRecord(ev0);
    for (int i = 0; i < 8; ++i) {
        cudaMemcpy(h_pinned, d_buf, pcie_bytes, cudaMemcpyDeviceToHost);
    }
    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    cudaEventElapsedTime(&ms, ev0, ev1);
    res->pcie_d2h_gbps = ((double)pcie_bytes * 8 / 1e9) / (ms / 1000.0);

    // 3. Standard cudaDeviceSynchronize() empty launch latency
    double t0 = now_us();
    for (int i = 0; i < 500; ++i) {
        gddr_bw_kernel<<<1, 32>>>((const uint4*)d_buf, d_out, 32);
        cudaDeviceSynchronize();
    }
    double t1 = now_us();
    res->sync_latency_us = (t1 - t0) / 500.0;

    // 4. Zero-copy pinned doorbell roundtrip (async stream + CPU polling!)
    uint32_t* h_flags = nullptr;
    uint32_t* d_flags = nullptr;
    cudaHostAlloc(&h_flags, 128, cudaHostAllocMapped);
    cudaHostGetDevicePointer(&d_flags, h_flags, 0);
    volatile uint32_t* gpu2cpu = &h_flags[0];
    volatile uint32_t* cpu2gpu = &h_flags[16]; // separate cache line
    *gpu2cpu = 0;
    *cpu2gpu = 0;

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    // Queue 200 back-to-back pings on stream, CPU echoes each immediately!
    const int pings = 200;
    double dt0 = now_us();
    for (uint32_t s = 1; s <= pings; ++s) {
        doorbell_ping_kernel<<<1, 32, 0, stream>>>(&d_flags[0], &d_flags[16], s);
    }
    // Flush WDDM batch once!
    cudaStreamQuery(stream);
    for (uint32_t s = 1; s <= pings; ++s) {
        while (*gpu2cpu < s) {
            // busy spin
        }
        *cpu2gpu = s;
    }
    cudaStreamSynchronize(stream);
    double dt1 = now_us();
    res->doorbell_rtt_us = (dt1 - dt0) / pings;

    cudaStreamDestroy(stream);
    cudaFreeHost(h_flags);
    cudaFreeHost(h_pinned);
    cudaFree(d_buf);
    cudaFree(d_out);
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    return 0;
}

} // extern "C"
