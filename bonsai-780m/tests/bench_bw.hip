#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define HIP_CHECK(call) do { \
    hipError_t err = (call); \
    if (err != hipSuccess) { \
        std::fprintf(stderr, "HIP error %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(err)); \
        std::exit(1); \
    } \
} while (0)

__global__ void k_stream_read_u4(const uint4* __restrict__ ptr, size_t n_u4, uint32_t* __restrict__ sink) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    uint32_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
    size_t i = tid;
    const size_t step4 = stride * 4;
    for (; i + stride * 3 < n_u4; i += step4) {
        uint4 v0 = ptr[i];
        uint4 v1 = ptr[i + stride];
        uint4 v2 = ptr[i + stride * 2];
        uint4 v3 = ptr[i + stride * 3];
        acc0 ^= v0.x ^ v0.y ^ v0.z ^ v0.w;
        acc1 ^= v1.x ^ v1.y ^ v1.z ^ v1.w;
        acc2 ^= v2.x ^ v2.y ^ v2.z ^ v2.w;
        acc3 ^= v3.x ^ v3.y ^ v3.z ^ v3.w;
    }
    for (; i < n_u4; i += stride) {
        uint4 v = ptr[i];
        acc0 ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    uint32_t acc = acc0 ^ acc1 ^ acc2 ^ acc3;
    if (acc == 0xdeadbeefu) {
        sink[blockIdx.x] = acc;
    }
}

static void bench_ptr(const char* label, const void* d_ptr, size_t bytes, uint32_t* d_sink, int iters = 6) {
    const size_t n_u4 = bytes / sizeof(uint4);
    const int block = 256;
    const int grid  = 512; // 12 CU * ~42 blocks/CU

    // Warmup
    k_stream_read_u4<<<grid, block>>>(static_cast<const uint4*>(d_ptr), n_u4, d_sink);
    k_stream_read_u4<<<grid, block>>>(static_cast<const uint4*>(d_ptr), n_u4, d_sink);
    HIP_CHECK(hipDeviceSynchronize());

    hipEvent_t e0, e1;
    HIP_CHECK(hipEventCreate(&e0));
    HIP_CHECK(hipEventCreate(&e1));

    float best_ms = 1e30f;
    float sum_ms  = 0.0f;
    for (int it = 0; it < iters; ++it) {
        HIP_CHECK(hipEventRecord(e0));
        k_stream_read_u4<<<grid, block>>>(static_cast<const uint4*>(d_ptr), n_u4, d_sink);
        HIP_CHECK(hipEventRecord(e1));
        HIP_CHECK(hipEventSynchronize(e1));
        float ms = 0.0f;
        HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
        if (ms < best_ms) best_ms = ms;
        sum_ms += ms;
    }
    HIP_CHECK(hipEventDestroy(e0));
    HIP_CHECK(hipEventDestroy(e1));

    const double avg_s   = (sum_ms / iters) * 1e-3;
    const double best_s  = best_ms * 1e-3;
    const double gb_s    = (static_cast<double>(bytes) / avg_s) * 1e-9;
    const double best_gb = (static_cast<double>(bytes) / best_s) * 1e-9;
    const double gib_s   = (static_cast<double>(bytes) / avg_s) / (1024.0 * 1024.0 * 1024.0);
    const double tok_s   = gib_s / 5.79;

    std::printf("%-42s | %5.2f GiB | avg %6.2f ms | %6.2f GB/s (peak %6.2f GB/s) | max_tok/s = %5.2f\n",
                label,
                static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0),
                sum_ms / iters,
                gb_s,
                best_gb,
                tok_s);
}

int main() {
    const char* model_path = "/home/erolox/models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf";
    const size_t sz_2g   = 2ULL * 1024ULL * 1024ULL * 1024ULL;
    const size_t sz_579g = static_cast<size_t>(5.79 * 1024.0 * 1024.0 * 1024.0) & ~size_t(4095);

    uint32_t* d_sink = nullptr;
    HIP_CHECK(hipMalloc(&d_sink, 1024 * sizeof(uint32_t)));

    std::printf("=== gfx1103 Read-Only STREAM Bandwidth Benchmark ===\n");

    // 1. hipHostRegister on actual 5.79 GiB mmap'd GGUF file (same flags as engine.cpp)
    {
        int fd = ::open(model_path, O_RDONLY);
        if (fd < 0) { std::perror("open"); return 1; }
        struct stat st{};
        ::fstat(fd, &st);
        size_t fsz = static_cast<size_t>(st.st_size) & ~size_t(4095);
        void* map = ::mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (map == MAP_FAILED) { std::perror("mmap"); return 1; }
        ::madvise(map, fsz, MADV_WILLNEED);

        HIP_CHECK(hipHostRegister(map, fsz, hipHostRegisterMapped | hipHostRegisterReadOnly));
        void* d_ptr = nullptr;
        HIP_CHECK(hipHostGetDevicePointer(&d_ptr, map, 0));

        bench_ptr("1. hipHostRegister (mmap GGUF, RO|Mapped)", d_ptr, sz_579g, d_sink);

        HIP_CHECK(hipHostUnregister(map));
        ::munmap(map, fsz);
    }

    // 2. hipMalloc 2.0 GiB (fits in 3 GiB VRAM)
    {
        void* d_buf = nullptr;
        HIP_CHECK(hipMalloc(&d_buf, sz_2g));
        HIP_CHECK(hipMemset(d_buf, 0x5A, sz_2g));
        HIP_CHECK(hipDeviceSynchronize());

        bench_ptr("2. hipMalloc (2.00 GiB, fits in VRAM)", d_buf, sz_2g, d_sink);

        HIP_CHECK(hipFree(d_buf));
    }

    // 3. hipMalloc 5.79 GiB (spans VRAM + GTT)
    {
        void* d_buf = nullptr;
        hipError_t err = hipMalloc(&d_buf, sz_579g);
        if (err != hipSuccess) {
            std::printf("3. hipMalloc (5.79 GiB): FAILED (%s)\n", hipGetErrorString(err));
        } else {
            HIP_CHECK(hipMemset(d_buf, 0x5A, sz_579g));
            HIP_CHECK(hipDeviceSynchronize());

            bench_ptr("3. hipMalloc (5.79 GiB, VRAM + GTT)", d_buf, sz_579g, d_sink);

            HIP_CHECK(hipFree(d_buf));
        }
    }

    HIP_CHECK(hipFree(d_sink));
    return 0;
}
