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
        std::memcmp(hdr.magic, "PULIEAG2", 8) != 0 ||
        hdr.target_dim != EagleConfig::TARGET_DIM ||
        hdr.draft_dim  != EagleConfig::DRAFT_DIM ||
        hdr.inter_dim  != EagleConfig::INTER_DIM ||
        hdr.num_heads  != EagleConfig::NUM_HEADS ||
        hdr.num_kv     != EagleConfig::NUM_KV ||
        hdr.short_vocab < 256 || hdr.short_vocab > EagleConfig::FULL_VOCAB) {
        std::fprintf(stderr, "eagle: invalid PULIEAG2 header in %s\n", path.c_str());
        std::fclose(f);
        return false;
    }

    short_vocab_ = (int)hdr.short_vocab;
    short_to_full_.resize((size_t)short_vocab_);
    if (std::fread(short_to_full_.data(), sizeof(int32_t), (size_t)short_vocab_, f) != (size_t)short_vocab_) {
        std::fclose(f);
        return false;
    }
    d_short_to_full_ = static_cast<int32_t*>(gpu_upload(short_to_full_.data(), (size_t)short_vocab_ * sizeof(int32_t)));

    d_norm1_w_   = read_fp16(f, EagleConfig::DRAFT_DIM);
    d_norm2_w_   = read_fp16(f, EagleConfig::DRAFT_DIM);
    d_final_nw_  = read_fp16(f, EagleConfig::DRAFT_DIM);
    d_q_norm_w_  = read_fp16(f, EagleConfig::HEAD_DIM);
    d_k_norm_w_  = read_fp16(f, EagleConfig::HEAD_DIM);

    fc_h_      = read_q4(f, EagleConfig::DRAFT_DIM,  EagleConfig::TARGET_DIM);
    fc_e_      = read_q4(f, EagleConfig::DRAFT_DIM,  EagleConfig::TARGET_DIM);
    q_proj_    = read_q4(f, EagleConfig::Q_DIM,      EagleConfig::DRAFT_DIM);
    k_proj_    = read_q4(f, EagleConfig::KV_DIM,     EagleConfig::DRAFT_DIM);
    v_proj_    = read_q4(f, EagleConfig::KV_DIM,     EagleConfig::DRAFT_DIM);
    o_proj_    = read_q4(f, EagleConfig::DRAFT_DIM,  EagleConfig::Q_DIM);
    gate_proj_ = read_q4(f, EagleConfig::INTER_DIM,  EagleConfig::DRAFT_DIM);
    up_proj_   = read_q4(f, EagleConfig::INTER_DIM,  EagleConfig::DRAFT_DIM);
    down_proj_ = read_q4(f, EagleConfig::DRAFT_DIM,  EagleConfig::INTER_DIM);
    fc_out_    = read_q4(f, EagleConfig::TARGET_DIM, EagleConfig::DRAFT_DIM);
    std::fclose(f);

    if (!d_norm1_w_ || fc_out_.M == 0) {
        std::fprintf(stderr, "eagle: truncated PULIEAG2 weight file %s\n", path.c_str());
        return false;
    }

    size_t kv_bytes = (size_t)EagleConfig::CACHE_CAP * EagleConfig::KV_DIM * sizeof(__half);
    d_k_cache_ = static_cast<__half*>(gpu_alloc(kv_bytes));
    d_v_cache_ = static_cast<__half*>(gpu_alloc(kv_bytes));

    d_tok_id_  = static_cast<int*>(gpu_alloc(sizeof(int)));
    d_emb_vec_ = static_cast<float*>(gpu_alloc(EagleConfig::TARGET_DIM * sizeof(float)));
    d_h_hat_   = static_cast<float*>(gpu_alloc(EagleConfig::TARGET_DIM * sizeof(float)));
    d_hproj_   = static_cast<float*>(gpu_alloc(EagleConfig::DRAFT_DIM * sizeof(float)));
    d_x_       = static_cast<float*>(gpu_alloc(EagleConfig::DRAFT_DIM * sizeof(float)));
    d_norm_    = static_cast<float*>(gpu_alloc(EagleConfig::DRAFT_DIM * sizeof(float)));
    d_q_       = static_cast<float*>(gpu_alloc(EagleConfig::Q_DIM * sizeof(float)));
    d_k_       = static_cast<float*>(gpu_alloc(EagleConfig::KV_DIM * sizeof(float)));
    d_v_       = static_cast<float*>(gpu_alloc(EagleConfig::KV_DIM * sizeof(float)));
    d_attn_    = static_cast<float*>(gpu_alloc(EagleConfig::Q_DIM * sizeof(float)));
    d_branch_  = static_cast<float*>(gpu_alloc(EagleConfig::DRAFT_DIM * sizeof(float)));
    d_mgate_   = static_cast<float*>(gpu_alloc(EagleConfig::INTER_DIM * sizeof(float)));
    d_mup_     = static_cast<float*>(gpu_alloc(EagleConfig::INTER_DIM * sizeof(float)));
    d_logits_  = static_cast<float*>(gpu_alloc((size_t)short_vocab_ * sizeof(float)));
    d_q8_      = static_cast<Q8Blk16*>(gpu_alloc((EagleConfig::TARGET_DIM / 16) * sizeof(Q8Blk16)));
    d_am_vals_  = static_cast<float*>(gpu_alloc(PULI_SAMPLE_BLOCKS * sizeof(float)));
    d_am_vals2_ = static_cast<float*>(gpu_alloc(PULI_SAMPLE_BLOCKS * sizeof(float)));
    d_am_ids_   = static_cast<int*>(gpu_alloc(PULI_SAMPLE_BLOCKS * sizeof(int)));
    d_argmax_   = static_cast<int*>(gpu_alloc(sizeof(int)));
    d_margin_   = static_cast<float*>(gpu_alloc(sizeof(float)));

    pos_ = 0;
    loaded_ = true;
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "puli-780m: loaded PuliEagleV2 Q4 drafter (%.1f MiB GPU, V_short=%d, frozen Puli embed+head) in %.1f ms\n",
                 (double)total_gpu_bytes_ / (1024.0 * 1024.0), short_vocab_, ms);
    return true;
}

void EagleDrafter::reset_cache() {
    pos_ = 0;
}

void EagleDrafter::linear_q4(const EagleQ4Mat& mat, const float* d_in, float* d_out) {
    dflash_quantize_f32_to_q8_batch(d_in, d_q8_, mat.K, 1, stream_);
    puli_gemv_quad4_sdot4(mat.q, mat.s, d_q8_, d_out, mat.M, mat.K, stream_);
}

void EagleDrafter::ingest_step(
    const float* d_target_norm_h,
    int tok_full,
    const uint8_t* d_emb_q, const __half* d_emb_s, const __half* d_emb_d
) {
    if (!loaded_) return;
    EG_HIP_CHECK(hipMemcpyAsync(d_tok_id_, &tok_full, sizeof(int), hipMemcpyHostToDevice, stream_));
    puli_embed_token_f32(d_emb_q, d_emb_s, d_emb_d, d_tok_id_, d_emb_vec_, EagleConfig::RMS_EPS, stream_);

    linear_q4(fc_h_, d_target_norm_h, d_hproj_);
    linear_q4(fc_e_, d_emb_vec_, d_x_);
    eagle_res_add_f32(d_x_, d_hproj_, EagleConfig::DRAFT_DIM, stream_);

    eagle_rmsnorm_fp16w_f32(d_x_, d_norm1_w_, d_norm_, EagleConfig::DRAFT_DIM, EagleConfig::RMS_EPS, stream_);
    dflash_quantize_f32_to_q8_batch(d_norm_, d_q8_, EagleConfig::DRAFT_DIM, 1, stream_);
    puli_gemv_quad4_sdot4(k_proj_.q, k_proj_.s, d_q8_, d_k_, k_proj_.M, k_proj_.K, stream_);
    puli_gemv_quad4_sdot4(v_proj_.q, v_proj_.s, d_q8_, d_v_, v_proj_.M, v_proj_.K, stream_);

    eagle_qk_norm_rope_kv_write_f32(
        d_q_, d_k_, d_v_, d_q_norm_w_, d_k_norm_w_, d_k_cache_, d_v_cache_,
        pos_, EagleConfig::CACHE_CAP, EagleConfig::RMS_EPS, EagleConfig::ROPE_THETA, stream_
    );
    pos_++;
}

std::vector<int> EagleDrafter::propose(
    const float* d_target_norm_h,
    int tok_full,
    int draft_len,
    const uint8_t* d_emb_q, const __half* d_emb_s, const __half* d_emb_d,
    const uint8_t* d_head_q, const __half* d_head_s, const __half* d_head_d,
    float min_margin
) {
    if (!loaded_ || draft_len <= 0) return {};
    draft_len = std::min(draft_len, 8);

    std::vector<int> out;
    out.reserve(draft_len);
    int cur_full = tok_full;

    for (int step = 0; step < draft_len; ++step) {
        const float* h_in = (step == 0) ? d_target_norm_h : d_h_hat_;

        // 1. Exact Puli-1.5 pretrained embedding (ALL 202,048 tokens, 0 extra VRAM!)
        EG_HIP_CHECK(hipMemcpyAsync(d_tok_id_, &cur_full, sizeof(int), hipMemcpyHostToDevice, stream_));
        puli_embed_token_f32(d_emb_q, d_emb_s, d_emb_d, d_tok_id_, d_emb_vec_, EagleConfig::RMS_EPS, stream_);

        // 2. Additive fusion: x = fc_h(h_in) + fc_e(e)
        linear_q4(fc_h_, h_in, d_hproj_);
        linear_q4(fc_e_, d_emb_vec_, d_x_);
        eagle_res_add_f32(d_x_, d_hproj_, EagleConfig::DRAFT_DIM, stream_);

        // 3. Attention block (GQA 8:2, QK-Norm, RoPE 500k)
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

        // 4. SwiGLU MLP block
        eagle_rmsnorm_fp16w_f32(d_x_, d_norm2_w_, d_norm_, EagleConfig::DRAFT_DIM, EagleConfig::RMS_EPS, stream_);
        dflash_quantize_f32_to_q8_batch(d_norm_, d_q8_, EagleConfig::DRAFT_DIM, 1, stream_);
        puli_gemv_quad4_sdot4(gate_proj_.q, gate_proj_.s, d_q8_, d_mgate_, gate_proj_.M, gate_proj_.K, stream_);
        puli_gemv_quad4_sdot4(up_proj_.q,   up_proj_.s,   d_q8_, d_mup_,   up_proj_.M,   up_proj_.K,   stream_);
        puli_silu_mul_f32(d_mgate_, d_mup_, d_mgate_, EagleConfig::INTER_DIM, stream_);
        linear_q4(down_proj_, d_mgate_, d_branch_);
        eagle_res_add_f32(d_x_, d_branch_, EagleConfig::DRAFT_DIM, stream_);

        // 5. Predict next post-final-norm hidden state h_hat [6656] -> score via Puli's OWN frozen lm_head!
        eagle_rmsnorm_fp16w_f32(d_x_, d_final_nw_, d_norm_, EagleConfig::DRAFT_DIM, EagleConfig::RMS_EPS, stream_);
        linear_q4(fc_out_, d_norm_, d_h_hat_);

        puli_mul_fwht512_q8(d_h_hat_, d_head_d, d_q8_, EagleConfig::TARGET_DIM, stream_);
        puli_gemv_quad4_sdot4_indexed(
            d_head_q, d_head_s, d_short_to_full_, d_q8_, d_logits_, short_vocab_, EagleConfig::TARGET_DIM, stream_
        );
        eagle_argmax_margin_f32(
            d_logits_, short_vocab_, 0.19611613513818404f, 20.0f,
            d_am_vals_, d_am_ids_, d_am_vals2_, d_argmax_, d_margin_, stream_
        );

        int   next_short = 0;
        float margin     = 0.0f;
        EG_HIP_CHECK(hipMemcpyAsync(&next_short, d_argmax_, sizeof(int),   hipMemcpyDeviceToHost, stream_));
        EG_HIP_CHECK(hipMemcpyAsync(&margin,     d_margin_, sizeof(float), hipMemcpyDeviceToHost, stream_));
        EG_HIP_CHECK(hipStreamSynchronize(stream_));

        if (min_margin > 0.0f && margin < min_margin) {
            if (step > 0) pos_--;
            break;
        }

        int next_full = (next_short >= 0 && next_short < short_vocab_) ? short_to_full_[next_short] : 0;
        if (next_full == 200001 || next_full == 200008) break;
        out.push_back(next_full);
        cur_full = next_full;
    }

    return out;
}
