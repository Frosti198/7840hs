#include "dflash2.hpp"
#include "kernels_puli.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

#define DF_HIP_CHECK(call) do { \
    hipError_t err__ = (call); \
    if (err__ != hipSuccess) { \
        std::fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(err__), __FILE__, __LINE__); \
        std::abort(); \
    } \
} while (0)

static inline float bf16_u16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

DFlash2Drafter::~DFlash2Drafter() {
    for (void* p : gpu_allocs_) {
        (void)hipFree(p);
    }
}

void* DFlash2Drafter::gpu_alloc(size_t nbytes) {
    void* ptr = nullptr;
    DF_HIP_CHECK(hipMalloc(&ptr, nbytes));
    gpu_allocs_.push_back(ptr);
    total_gpu_bytes_ += nbytes;
    return ptr;
}

void* DFlash2Drafter::gpu_upload(const void* src, size_t nbytes) {
    void* ptr = gpu_alloc(nbytes);
    DF_HIP_CHECK(hipMemcpy(ptr, src, nbytes, hipMemcpyHostToDevice));
    return ptr;
}

DFlashQ4Mat DFlash2Drafter::upload_bf16_as_q4(
    const std::string& name, int M, int K, hip_bfloat16* d_tmp
) {
    DFlashQ4Mat mat;
    mat.M = M;
    mat.K = K;
    size_t q_bytes = (size_t)M * (size_t)(K >> 1);
    size_t s_bytes = (size_t)M * (size_t)(K >> 6) * sizeof(__half);
    mat.q = static_cast<uint8_t*>(gpu_alloc(q_bytes));
    mat.s = static_cast<__half*>(gpu_alloc(s_bytes));

    const auto* src = reinterpret_cast<const hip_bfloat16*>(st_.data(name));
    // Chunk rows so temporary GPU staging buffer stays <= 128 MiB
    const int max_elems = 64 * 1024 * 1024; // 128 MiB of BF16
    int chunk_rows = std::max(1, max_elems / K);

    for (int r0 = 0; r0 < M; r0 += chunk_rows) {
        int rows = std::min(chunk_rows, M - r0);
        size_t chunk_bytes = (size_t)rows * (size_t)K * sizeof(hip_bfloat16);
        DF_HIP_CHECK(hipMemcpyAsync(d_tmp, src + (size_t)r0 * K, chunk_bytes, hipMemcpyHostToDevice, stream_));
        dflash_quantize_bf16_to_quad4(
            d_tmp,
            mat.q + (size_t)r0 * (K >> 1),
            mat.s + (size_t)r0 * (K >> 6),
            rows, K, stream_
        );
        DF_HIP_CHECK(hipStreamSynchronize(stream_));
    }
    return mat;
}

bool DFlash2Drafter::load(const std::string& draft_dir, hipStream_t stream) {
    auto t0 = std::chrono::steady_clock::now();
    stream_ = stream;

    if (!st_.open(draft_dir + "/model.safetensors")) {
        std::fprintf(stderr, "dflash2: failed to open %s/model.safetensors\n", draft_dir.c_str());
        return false;
    }

    // Keep candidate selector codebooks on CPU via mmap (0 MiB GPU RAM!)
    h_pred_cb_ = reinterpret_cast<const uint16_t*>(st_.data("candidate_selector.predecessor_codebook"));
    h_succ_cb_ = reinterpret_cast<const uint16_t*>(st_.data("candidate_selector.successor_codebook"));

    // Temporary 128 MiB BF16 staging buffer for on-the-fly GPU Q4_0 quantization
    hip_bfloat16* d_tmp = nullptr;
    DF_HIP_CHECK(hipMalloc(&d_tmp, 64ULL * 1024 * 1024 * sizeof(hip_bfloat16)));

    auto upload_t = [&](const std::string& name) -> hip_bfloat16* {
        return static_cast<hip_bfloat16*>(gpu_upload(st_.data(name), st_.info(name).nbytes));
    };

    fc_              = upload_bf16_as_q4("fc.weight", DFlash2Config::HIDDEN, DFlash2Config::CONCAT_DIM, d_tmp);
    d_hidden_norm_   = upload_t("hidden_norm.weight");
    d_final_norm_    = upload_t("norm.weight");
    sel_hidden_proj_ = upload_bf16_as_q4("candidate_selector.hidden_projection.weight",
                                         DFlash2Config::SEL_RANK, DFlash2Config::HIDDEN, d_tmp);

    for (int i = 0; i < DFlash2Config::NUM_LAYERS; ++i) {
        std::string pfx = "layers." + std::to_string(i) + ".";
        auto& L = layers_[i];
        L.input_norm     = upload_t(pfx + "input_layernorm.weight");
        L.post_attn_norm = upload_t(pfx + "post_attention_layernorm.weight");

        L.attn_conv_base = upload_t(pfx + "attention_conv.base_kernel");
        L.attn_conv_proj = upload_bf16_as_q4(pfx + "attention_conv.kernel_projection.weight",
                                             DFlash2Config::CONV_PROJ_M, DFlash2Config::HIDDEN, d_tmp);
        L.mlp_conv_base  = upload_t(pfx + "mlp_conv.base_kernel");
        L.mlp_conv_proj  = upload_bf16_as_q4(pfx + "mlp_conv.kernel_projection.weight",
                                             DFlash2Config::CONV_PROJ_M, DFlash2Config::HIDDEN, d_tmp);

        L.q_proj = upload_bf16_as_q4(pfx + "self_attn.q_proj.weight", DFlash2Config::Q_DIM,  DFlash2Config::HIDDEN, d_tmp);
        L.k_proj = upload_bf16_as_q4(pfx + "self_attn.k_proj.weight", DFlash2Config::KV_DIM, DFlash2Config::HIDDEN, d_tmp);
        L.v_proj = upload_bf16_as_q4(pfx + "self_attn.v_proj.weight", DFlash2Config::KV_DIM, DFlash2Config::HIDDEN, d_tmp);
        L.o_proj = upload_bf16_as_q4(pfx + "self_attn.o_proj.weight", DFlash2Config::HIDDEN, DFlash2Config::Q_DIM,  d_tmp);
        L.q_norm = upload_t(pfx + "self_attn.q_norm.weight");
        L.k_norm = upload_t(pfx + "self_attn.k_norm.weight");

        L.gate_proj = upload_bf16_as_q4(pfx + "mlp.gate_proj.weight", DFlash2Config::INTER,  DFlash2Config::HIDDEN, d_tmp);
        L.up_proj   = upload_bf16_as_q4(pfx + "mlp.up_proj.weight",   DFlash2Config::INTER,  DFlash2Config::HIDDEN, d_tmp);
        L.down_proj = upload_bf16_as_q4(pfx + "mlp.down_proj.weight", DFlash2Config::HIDDEN, DFlash2Config::INTER,  d_tmp);

        size_t kv_bytes = (size_t)DFlash2Config::CACHE_CAP * DFlash2Config::KV_DIM * sizeof(__half);
        d_k_cache_[i] = static_cast<__half*>(gpu_alloc(kv_bytes));
        d_v_cache_[i] = static_cast<__half*>(gpu_alloc(kv_bytes));
    }

    DF_HIP_CHECK(hipFree(d_tmp));

    // Scratch buffers (sized for L <= 16)
    constexpr int MB = DFlash2Config::BLOCK_SIZE;
    d_in_tokens_ = static_cast<int*>(gpu_alloc(MB * sizeof(int)));
    d_h_         = static_cast<float*>(gpu_alloc((size_t)MB * DFlash2Config::HIDDEN * sizeof(float)));
    d_h_ctx_     = static_cast<float*>(gpu_alloc((size_t)MB * DFlash2Config::HIDDEN * sizeof(float)));
    d_norm_      = static_cast<float*>(gpu_alloc((size_t)MB * DFlash2Config::HIDDEN * sizeof(float)));
    d_conv_in_   = static_cast<float*>(gpu_alloc((size_t)MB * DFlash2Config::HIDDEN * sizeof(float)));
    d_conv_out_  = static_cast<float*>(gpu_alloc((size_t)MB * DFlash2Config::HIDDEN * sizeof(float)));
    d_dyn_       = static_cast<float*>(gpu_alloc((size_t)MB * DFlash2Config::CONV_PROJ_M * sizeof(float)));
    d_q_         = static_cast<float*>(gpu_alloc((size_t)MB * DFlash2Config::Q_DIM  * sizeof(float)));
    d_k_         = static_cast<float*>(gpu_alloc((size_t)MB * DFlash2Config::KV_DIM * sizeof(float)));
    d_v_         = static_cast<float*>(gpu_alloc((size_t)MB * DFlash2Config::KV_DIM * sizeof(float)));
    d_attn_      = static_cast<float*>(gpu_alloc((size_t)MB * DFlash2Config::Q_DIM  * sizeof(float)));
    d_mgate_     = static_cast<float*>(gpu_alloc((size_t)MB * DFlash2Config::INTER  * sizeof(float)));
    d_mup_       = static_cast<float*>(gpu_alloc((size_t)MB * DFlash2Config::INTER  * sizeof(float)));
    d_sel_h_     = static_cast<float*>(gpu_alloc((size_t)MB * DFlash2Config::SEL_RANK * sizeof(float)));
    d_q8_        = static_cast<Q8Blk16*>(gpu_alloc((size_t)MB * (DFlash2Config::CONCAT_DIM / 16) * sizeof(Q8Blk16)));
    d_topk_ids_  = static_cast<int*>(gpu_alloc((size_t)MB * DFlash2Config::SEL_TOPK * sizeof(int)));
    d_topk_vals_ = static_cast<float*>(gpu_alloc((size_t)MB * DFlash2Config::SEL_TOPK * sizeof(float)));

    loaded_ = true;
    cache_offset_ = 0;

    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::fprintf(stderr, "dflash2: loaded 5-layer Q4_0 drafter (%.2f GiB GPU, codebooks in CPU mmap) in %.2f s\n",
                 (double)total_gpu_bytes_ / (1024.0 * 1024.0 * 1024.0), ms / 1000.0);
    return true;
}

void DFlash2Drafter::reset_cache() {
    cache_offset_ = 0;
}

void DFlash2Drafter::linear_q4_batch(const DFlashQ4Mat& mat, const float* d_in, float* d_out, int B) {
    dflash_quantize_f32_to_q8_batch(d_in, d_q8_, mat.K, B, stream_);
    puli_gemm_quad4_sdot4_batch(mat.q, mat.s, d_q8_, d_out, mat.M, mat.K, B, stream_);
}

void DFlash2Drafter::ingest_context(const float* d_taps_S, int S) {
    if (!loaded_ || S <= 0) return;

    // h_ctx = RMSNorm(fc(target_hidden), hidden_norm)
    linear_q4_batch(fc_, d_taps_S, d_conv_in_, S);
    puli_rmsnorm_batch_f32(d_conv_in_, d_hidden_norm_, d_h_ctx_, DFlash2Config::HIDDEN, S, DFlash2Config::RMS_EPS, stream_);

    // Project K, V from h_ctx and append to each layer's rotating KV cache
    dflash_quantize_f32_to_q8_batch(d_h_ctx_, d_q8_, DFlash2Config::HIDDEN, S, stream_);
    for (int i = 0; i < DFlash2Config::NUM_LAYERS; ++i) {
        const auto& L = layers_[i];
        puli_gemm_quad4_sdot4_batch(L.k_proj.q, L.k_proj.s, d_q8_, d_k_, L.k_proj.M, L.k_proj.K, S, stream_);
        puli_gemm_quad4_sdot4_batch(L.v_proj.q, L.v_proj.s, d_q8_, d_v_, L.v_proj.M, L.v_proj.K, S, stream_);
        dflash_ctx_k_norm_rope_kv_write(
            d_k_, d_v_, L.k_norm, d_k_cache_[i], d_v_cache_[i],
            cache_offset_, S, DFlash2Config::CACHE_CAP,
            DFlash2Config::RMS_EPS, DFlash2Config::ROPE_THETA, stream_
        );
    }
    cache_offset_ += S;
}

std::vector<int> DFlash2Drafter::propose(
    int anchor_token,
    int draft_len,
    const uint8_t* d_emb_q, const __half* d_emb_s, const __half* d_emb_d,
    const uint8_t* d_head_q, const __half* d_head_s, const __half* d_head_d,
    float* d_shared_logits
) {
    if (!loaded_ || draft_len <= 0) return {};
    draft_len = std::min(draft_len, DFlash2Config::BLOCK_SIZE - 1);
    const int L = 1 + draft_len;

    int h_in[DFlash2Config::BLOCK_SIZE];
    h_in[0] = anchor_token;
    for (int i = 1; i < L; ++i) h_in[i] = DFlash2Config::MASK_TOKEN;
    DF_HIP_CHECK(hipMemcpyAsync(d_in_tokens_, h_in, (size_t)L * sizeof(int), hipMemcpyHostToDevice, stream_));

    // 1. Raw target embeddings (NO RMSNorm — matches Embedder(raw=True) in puli_mlx.py!)
    puli_embed_tokens_batch_raw_f32(d_emb_q, d_emb_s, d_emb_d, d_in_tokens_, L, d_h_, stream_);

    // 2. 5 DFlash2DecoderLayers
    for (int i = 0; i < DFlash2Config::NUM_LAYERS; ++i) {
        const auto& layer = layers_[i];

        // Attention block: input_layernorm -> attn_conv.prepare -> self_attn -> attn_conv.finish -> residual
        puli_rmsnorm_batch_f32(d_h_, layer.input_norm, d_norm_, DFlash2Config::HIDDEN, L, DFlash2Config::RMS_EPS, stream_);
        linear_q4_batch(layer.attn_conv_proj, d_norm_, d_dyn_, L);
        dflash_grouped_dyn_conv_f32(d_norm_, d_dyn_, layer.attn_conv_base, d_conv_in_, L, 0, stream_);

        // Q, K, V from d_conv_in_ (quantize d_conv_in_ once for all 3 projections!)
        dflash_quantize_f32_to_q8_batch(d_conv_in_, d_q8_, DFlash2Config::HIDDEN, L, stream_);
        puli_gemm_quad4_sdot4_batch(layer.q_proj.q, layer.q_proj.s, d_q8_, d_q_, layer.q_proj.M, layer.q_proj.K, L, stream_);
        puli_gemm_quad4_sdot4_batch(layer.k_proj.q, layer.k_proj.s, d_q8_, d_k_, layer.k_proj.M, layer.k_proj.K, L, stream_);
        puli_gemm_quad4_sdot4_batch(layer.v_proj.q, layer.v_proj.s, d_q8_, d_v_, layer.v_proj.M, layer.v_proj.K, L, stream_);

        // QK-Norm + RoPE at offset = cache_offset_
        dflash_prop_qk_norm_rope(
            d_q_, d_k_, layer.q_norm, layer.k_norm,
            cache_offset_, L, DFlash2Config::RMS_EPS, DFlash2Config::ROPE_THETA, stream_
        );

        // Bidirectional block + sliding window cached context attention
        dflash_gqa_attn_block_f32(
            d_q_, d_k_cache_[i], d_v_cache_[i], d_k_, d_v_, d_attn_,
            cache_offset_, DFlash2Config::CACHE_CAP, DFlash2Config::SLIDING_WIN, L, stream_
        );

        linear_q4_batch(layer.o_proj, d_attn_, d_conv_out_, L);
        dflash_grouped_dyn_conv_f32(d_conv_out_, d_dyn_, layer.attn_conv_base, d_conv_in_, L, 1, stream_);
        dflash_res_add_f32(d_h_, d_conv_in_, L * DFlash2Config::HIDDEN, stream_);

        // MLP block: post_attn_layernorm -> mlp_conv.prepare -> SwiGLU -> mlp_conv.finish -> residual
        puli_rmsnorm_batch_f32(d_h_, layer.post_attn_norm, d_norm_, DFlash2Config::HIDDEN, L, DFlash2Config::RMS_EPS, stream_);
        linear_q4_batch(layer.mlp_conv_proj, d_norm_, d_dyn_, L);
        dflash_grouped_dyn_conv_f32(d_norm_, d_dyn_, layer.mlp_conv_base, d_conv_in_, L, 0, stream_);

        dflash_quantize_f32_to_q8_batch(d_conv_in_, d_q8_, DFlash2Config::HIDDEN, L, stream_);
        puli_gemm_quad4_sdot4_batch(layer.gate_proj.q, layer.gate_proj.s, d_q8_, d_mgate_, layer.gate_proj.M, layer.gate_proj.K, L, stream_);
        puli_gemm_quad4_sdot4_batch(layer.up_proj.q,   layer.up_proj.s,   d_q8_, d_mup_,   layer.up_proj.M,   layer.up_proj.K,   L, stream_);
        puli_silu_mul_f32(d_mgate_, d_mup_, d_mgate_, L * DFlash2Config::INTER, stream_);

        linear_q4_batch(layer.down_proj, d_mgate_, d_conv_out_, L);
        dflash_grouped_dyn_conv_f32(d_conv_out_, d_dyn_, layer.mlp_conv_base, d_conv_in_, L, 1, stream_);
        dflash_res_add_f32(d_h_, d_conv_in_, L * DFlash2Config::HIDDEN, stream_);
    }

    // 3. Final norm on h[1 .. draft_len] (logits_start = 1)
    const float* d_h_draft = d_h_ + DFlash2Config::HIDDEN;
    puli_rmsnorm_batch_f32(d_h_draft, d_final_norm_, d_norm_, DFlash2Config::HIDDEN, draft_len, DFlash2Config::RMS_EPS, stream_);

    // 4. Target lm_head + softcap + top-16 extraction on GPU
    puli_mul_fwht512_q8_batch(d_norm_, d_head_d, d_q8_, DFlash2Config::HIDDEN, draft_len, stream_);
    puli_gemm_quad4_sdot4_batch(d_head_q, d_head_s, d_q8_, d_shared_logits,
                                DFlash2Config::VOCAB, DFlash2Config::HIDDEN, draft_len, stream_);
    dflash_softcap_topk16_f32(
        d_shared_logits, DFlash2Config::VOCAB, draft_len,
        DFlash2Config::OUT_MULT, DFlash2Config::SOFTCAP,
        d_topk_ids_, d_topk_vals_, stream_
    );

    // 5. CandidateSelector hidden_projection [draft_len, 256]
    linear_q4_batch(sel_hidden_proj_, d_norm_, d_sel_h_, draft_len);

    // Copy tiny top-16 + hidden_proj results to CPU (< 20 KiB total!)
    int   h_topk_ids[DFlash2Config::BLOCK_SIZE * DFlash2Config::SEL_TOPK];
    float h_topk_vals[DFlash2Config::BLOCK_SIZE * DFlash2Config::SEL_TOPK];
    float h_sel_h[DFlash2Config::BLOCK_SIZE * DFlash2Config::SEL_RANK];

    DF_HIP_CHECK(hipMemcpyAsync(h_topk_ids,  d_topk_ids_,  (size_t)draft_len * DFlash2Config::SEL_TOPK * sizeof(int),   hipMemcpyDeviceToHost, stream_));
    DF_HIP_CHECK(hipMemcpyAsync(h_topk_vals, d_topk_vals_, (size_t)draft_len * DFlash2Config::SEL_TOPK * sizeof(float), hipMemcpyDeviceToHost, stream_));
    DF_HIP_CHECK(hipMemcpyAsync(h_sel_h,     d_sel_h_,     (size_t)draft_len * DFlash2Config::SEL_RANK * sizeof(float), hipMemcpyDeviceToHost, stream_));
    DF_HIP_CHECK(hipStreamSynchronize(stream_));

    // 6. Greedy CandidateSelector path on CPU using mmap BF16 codebooks (< 0.02 ms)
    std::vector<int> path(draft_len);
    int pred = anchor_token;
    float vh[DFlash2Config::SEL_RANK];

    for (int pos = 0; pos < draft_len; ++pos) {
        const uint16_t* p_row = h_pred_cb_ + (size_t)pred * DFlash2Config::SEL_RANK;
        const float*    h_row = h_sel_h    + (size_t)pos  * DFlash2Config::SEL_RANK;
        for (int r = 0; r < DFlash2Config::SEL_RANK; ++r) {
            vh[r] = bf16_u16_to_f32(p_row[r]) * h_row[r];
        }

        float best_score = -1e30f;
        int   best_tok   = h_topk_ids[pos * DFlash2Config::SEL_TOPK];
        for (int k = 0; k < DFlash2Config::SEL_TOPK; ++k) {
            int cand = h_topk_ids[pos * DFlash2Config::SEL_TOPK + k];
            const uint16_t* s_row = h_succ_cb_ + (size_t)cand * DFlash2Config::SEL_RANK;
            float edge = 0.0f;
            for (int r = 0; r < DFlash2Config::SEL_RANK; ++r) {
                edge += vh[r] * bf16_u16_to_f32(s_row[r]);
            }
            float score = h_topk_vals[pos * DFlash2Config::SEL_TOPK + k] + edge;
            if (score > best_score) {
                best_score = score;
                best_tok = cand;
            }
        }
        pred = best_tok;
        path[pos] = best_tok;
    }

    return path;
}
