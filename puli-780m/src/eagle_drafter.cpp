#include "eagle_drafter.hpp"
#include "dflash2.hpp" // for dflash_quantize_f32_to_q8_batch
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>

#define EG_HIP_CHECK(call) do { \
    hipError_t err__ = (call); \
    if (err__ != hipSuccess) { \
        std::fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(err__), __FILE__, __LINE__); \
        std::abort(); \
    } \
} while (0)

EagleDrafter::~EagleDrafter() {
    for (void* p : gpu_allocs_) (void)hipFree(p);
}

void* EagleDrafter::gpu_alloc(size_t nbytes) {
    void* ptr = nullptr;
    EG_HIP_CHECK(hipMalloc(&ptr, nbytes));
    gpu_allocs_.push_back(ptr);
    total_gpu_bytes_ += nbytes;
    return ptr;
}

void* EagleDrafter::gpu_upload(const void* src, size_t nbytes) {
    void* ptr = gpu_alloc(nbytes);
    EG_HIP_CHECK(hipMemcpy(ptr, src, nbytes, hipMemcpyHostToDevice));
    return ptr;
}

__half* EagleDrafter::read_fp16(FILE* f, size_t count) {
    std::vector<uint16_t> h(count);
    if (std::fread(h.data(), sizeof(uint16_t), count, f) != count) return nullptr;
    return static_cast<__half*>(gpu_upload(h.data(), count * sizeof(uint16_t)));
}

EagleQ4Mat EagleDrafter::read_q4(FILE* f, int M, int K) {
    EagleQ4Mat m;
    m.M = M;
    m.K = K;
    size_t qb = (size_t)M * (size_t)(K >> 1);
    size_t sb = (size_t)M * (size_t)(K >> 6) * sizeof(uint16_t);
    std::vector<uint8_t> hq(qb);
    std::vector<uint8_t> hs(sb);
    if (std::fread(hq.data(), 1, qb, f) != qb || std::fread(hs.data(), 1, sb, f) != sb) {
        m.M = 0;
        return m;
    }
    m.q = static_cast<uint8_t*>(gpu_upload(hq.data(), qb));
    m.s = static_cast<__half*>(gpu_upload(hs.data(), sb));
    return m;
}

bool EagleDrafter::load(const std::string& path, hipStream_t stream) {
    auto t0 = std::chrono::steady_clock::now();
    stream_ = stream;

    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        std::fprintf(stderr, "eagle: failed to open %s\n", path.c_str());
        return false;
    }

    struct Header {
        char magic[8];
        uint32_t target_dim, draft_dim, inter_dim, num_heads, num_kv, short_vocab;
    } hdr{};
    if (std::fread(&hdr, sizeof(hdr), 1, f) != 1 ||
        std::memcmp(hdr.magic, "PULIEAG1", 8) != 0 ||
        hdr.target_dim != EagleConfig::TARGET_DIM ||
        hdr.draft_dim  != EagleConfig::DRAFT_DIM ||
        hdr.inter_dim  != EagleConfig::INTER_DIM ||
        hdr.num_heads  != EagleConfig::NUM_HEADS ||
        hdr.num_kv     != EagleConfig::NUM_KV ||
        hdr.short_vocab != EagleConfig::SHORT_VOCAB) {
        std::fprintf(stderr, "eagle: invalid header in %s\n", path.c_str());
        std::fclose(f);
        return false;
    }

    short_to_full_.resize(EagleConfig::SHORT_VOCAB);
    if (std::fread(short_to_full_.data(), sizeof(int32_t), EagleConfig::SHORT_VOCAB, f) != EagleConfig::SHORT_VOCAB) {
        std::fclose(f);
        return false;
    }
    full_to_short_.assign(EagleConfig::FULL_VOCAB, 0);
    for (int i = 0; i < EagleConfig::SHORT_VOCAB; ++i) {
        int full = short_to_full_[i];
        if (full >= 0 && full < EagleConfig::FULL_VOCAB) full_to_short_[full] = i;
    }

    d_emb_short_ = read_fp16(f, (size_t)EagleConfig::SHORT_VOCAB * EagleConfig::DRAFT_DIM);
    d_norm1_w_   = read_fp16(f, EagleConfig::DRAFT_DIM);
    d_norm2_w_   = read_fp16(f, EagleConfig::DRAFT_DIM);
    d_final_nw_  = read_fp16(f, EagleConfig::DRAFT_DIM);
    d_q_norm_w_  = read_fp16(f, EagleConfig::HEAD_DIM);
    d_k_norm_w_  = read_fp16(f, EagleConfig::HEAD_DIM);

    fc_h_       = read_q4(f, EagleConfig::DRAFT_DIM,   EagleConfig::TARGET_DIM);
    fc_fuse_    = read_q4(f, EagleConfig::DRAFT_DIM,   EagleConfig::DRAFT_DIM * 2);
    q_proj_     = read_q4(f, EagleConfig::Q_DIM,       EagleConfig::DRAFT_DIM);
    k_proj_     = read_q4(f, EagleConfig::KV_DIM,      EagleConfig::DRAFT_DIM);
    v_proj_     = read_q4(f, EagleConfig::KV_DIM,      EagleConfig::DRAFT_DIM);
    o_proj_     = read_q4(f, EagleConfig::DRAFT_DIM,   EagleConfig::Q_DIM);
    gate_proj_  = read_q4(f, EagleConfig::INTER_DIM,   EagleConfig::DRAFT_DIM);
    up_proj_    = read_q4(f, EagleConfig::INTER_DIM,   EagleConfig::DRAFT_DIM);
    down_proj_  = read_q4(f, EagleConfig::DRAFT_DIM,   EagleConfig::INTER_DIM);
    head_short_ = read_q4(f, EagleConfig::SHORT_VOCAB, EagleConfig::DRAFT_DIM);
    std::fclose(f);

    if (!d_emb_short_ || head_short_.M == 0) {
        std::fprintf(stderr, "eagle: truncated weight file %s\n", path.c_str());
        return false;
    }

    size_t kv_bytes = (size_t)EagleConfig::CACHE_CAP * EagleConfig::KV_DIM * sizeof(__half);
    d_k_cache_ = static_cast<__half*>(gpu_alloc(kv_bytes));
    d_v_cache_ = static_cast<__half*>(gpu_alloc(kv_bytes));

    d_hproj_   = static_cast<float*>(gpu_alloc(EagleConfig::DRAFT_DIM * sizeof(float)));
    d_fuse_in_ = static_cast<float*>(gpu_alloc(EagleConfig::DRAFT_DIM * 2 * sizeof(float)));
    d_x_       = static_cast<float*>(gpu_alloc(EagleConfig::DRAFT_DIM * sizeof(float)));
    d_norm_    = static_cast<float*>(gpu_alloc(EagleConfig::DRAFT_DIM * sizeof(float)));
    d_q_       = static_cast<float*>(gpu_alloc(EagleConfig::Q_DIM * sizeof(float)));
    d_k_       = static_cast<float*>(gpu_alloc(EagleConfig::KV_DIM * sizeof(float)));
    d_v_       = static_cast<float*>(gpu_alloc(EagleConfig::KV_DIM * sizeof(float)));
    d_attn_    = static_cast<float*>(gpu_alloc(EagleConfig::Q_DIM * sizeof(float)));
    d_branch_  = static_cast<float*>(gpu_alloc(EagleConfig::DRAFT_DIM * sizeof(float)));
    d_mgate_   = static_cast<float*>(gpu_alloc(EagleConfig::INTER_DIM * sizeof(float)));
    d_mup_     = static_cast<float*>(gpu_alloc(EagleConfig::INTER_DIM * sizeof(float)));
    d_logits_  = static_cast<float*>(gpu_alloc(EagleConfig::SHORT_VOCAB * sizeof(float)));
    d_q8_      = static_cast<Q8Blk16*>(gpu_alloc((EagleConfig::TARGET_DIM / 16) * sizeof(Q8Blk16)));
    d_am_vals_ = static_cast<float*>(gpu_alloc(PULI_SAMPLE_BLOCKS * sizeof(float)));
    d_am_ids_  = static_cast<int*>(gpu_alloc(PULI_SAMPLE_BLOCKS * sizeof(int)));
    d_argmax_  = static_cast<int*>(gpu_alloc(sizeof(int)));

    pos_ = 0;
    loaded_ = true;
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "puli-780m: loaded PuliMiniEagle Q4 drafter (%.1f MiB GPU, V_short=%d) in %.1f ms\n",
                 (double)total_gpu_bytes_ / (1024.0 * 1024.0), EagleConfig::SHORT_VOCAB, ms);
    return true;
}

void EagleDrafter::reset_cache() {
    pos_ = 0;
}

void EagleDrafter::linear_q4(const EagleQ4Mat& mat, const float* d_in, float* d_out) {
    dflash_quantize_f32_to_q8_batch(d_in, d_q8_, mat.K, 1, stream_);
    puli_gemv_quad4_sdot4(mat.q, mat.s, d_q8_, d_out, mat.M, mat.K, stream_);
}

std::vector<int> EagleDrafter::propose(const float* d_target_norm_h, int tok_full, int draft_len) {
    if (!loaded_ || draft_len <= 0) return {};
    draft_len = std::min(draft_len, 8);

    // Project target d_norm_ [6656] -> d_hproj_ [1024] ONCE per verify cycle
    linear_q4(fc_h_, d_target_norm_h, d_hproj_);

    std::vector<int> out;
    out.reserve(draft_len);
    int cur_full = tok_full;

    for (int step = 0; step < draft_len; ++step) {
        int s_tok = (cur_full >= 0 && cur_full < EagleConfig::FULL_VOCAB) ? full_to_short_[cur_full] : 0;
        const float* h_in = (step == 0) ? d_hproj_ : d_norm_;

        eagle_concat_h_emb_f32(h_in, d_emb_short_, s_tok, d_fuse_in_, EagleConfig::DRAFT_DIM, stream_);
        linear_q4(fc_fuse_, d_fuse_in_, d_x_);

        // Attention block
        eagle_rmsnorm_fp16w_f32(d_x_, d_norm1_w_, d_norm_, EagleConfig::DRAFT_DIM, EagleConfig::RMS_EPS, stream_);
        dflash_quantize_f32_to_q8_batch(d_norm_, d_q8_, EagleConfig::DRAFT_DIM, 1, stream_);
        puli_gemv_quad4_sdot4(q_proj_.q, q_proj_.s, d_q8_, d_q_, q_proj_.M, q_proj_.K, stream_);
        puli_gemv_quad4_sdot4(k_proj_.q, k_proj_.s, d_q8_, d_k_, k_proj_.M, k_proj_.K, stream_);
        puli_gemv_quad4_sdot4(v_proj_.q, v_proj_.s, d_q8_, d_v_, v_proj_.M, v_proj_.K, stream_);

        eagle_qk_norm_rope_kv_write_f32(
            d_q_, d_k_, d_v_, d_q_norm_w_, d_k_norm_w_, d_k_cache_, d_v_cache_,
            pos_, EagleConfig::CACHE_CAP, EagleConfig::RMS_EPS, EagleConfig::ROPE_THETA, stream_
        );
        pos_++;

        eagle_gqa_attn_decode_f32(d_q_, d_k_cache_, d_v_cache_, d_attn_, pos_, EagleConfig::CACHE_CAP, stream_);
        linear_q4(o_proj_, d_attn_, d_branch_);
        eagle_res_add_f32(d_x_, d_branch_, EagleConfig::DRAFT_DIM, stream_);

        // SwiGLU MLP block
        eagle_rmsnorm_fp16w_f32(d_x_, d_norm2_w_, d_norm_, EagleConfig::DRAFT_DIM, EagleConfig::RMS_EPS, stream_);
        dflash_quantize_f32_to_q8_batch(d_norm_, d_q8_, EagleConfig::DRAFT_DIM, 1, stream_);
        puli_gemv_quad4_sdot4(gate_proj_.q, gate_proj_.s, d_q8_, d_mgate_, gate_proj_.M, gate_proj_.K, stream_);
        puli_gemv_quad4_sdot4(up_proj_.q,   up_proj_.s,   d_q8_, d_mup_,   up_proj_.M,   up_proj_.K,   stream_);
        puli_silu_mul_f32(d_mgate_, d_mup_, d_mgate_, EagleConfig::INTER_DIM, stream_);
        linear_q4(down_proj_, d_mgate_, d_branch_);
        eagle_res_add_f32(d_x_, d_branch_, EagleConfig::DRAFT_DIM, stream_);

        // Final norm -> z in d_norm_ (reused as next step's h_in!) -> shortlist head -> argmax
        eagle_rmsnorm_fp16w_f32(d_x_, d_final_nw_, d_norm_, EagleConfig::DRAFT_DIM, EagleConfig::RMS_EPS, stream_);
        linear_q4(head_short_, d_norm_, d_logits_);
        puli_argmax_f32(d_logits_, EagleConfig::SHORT_VOCAB, d_argmax_, d_am_vals_, d_am_ids_, stream_);

        int next_short = 0;
        EG_HIP_CHECK(hipMemcpyAsync(&next_short, d_argmax_, sizeof(int), hipMemcpyDeviceToHost, stream_));
        EG_HIP_CHECK(hipStreamSynchronize(stream_));

        int next_full = (next_short >= 0 && next_short < EagleConfig::SHORT_VOCAB) ? short_to_full_[next_short] : 0;
        if (next_full == 200001 || next_full == 200008) break;
        out.push_back(next_full);
        cur_full = next_full;
    }

    return out;
}
