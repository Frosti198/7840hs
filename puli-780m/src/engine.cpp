#include "engine.hpp"
#include "kernels_puli.hpp"
#include "safetensors.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <sys/stat.h>
#include <thread>

#define HIP_CHECK(call) do { \
    hipError_t err__ = (call); \
    if (err__ != hipSuccess) { \
        std::fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(err__), __FILE__, __LINE__); \
        std::abort(); \
    } \
} while (0)

PuliEngine::~PuliEngine() {
    if (disk_kv_enabled_) {
        (void)save_disk_kv_cache();
    }
    if (exec_decode_)  (void)hipGraphExecDestroy(exec_decode_);
    if (graph_decode_) (void)hipGraphDestroy(graph_decode_);
    if (exec_prefill_)   (void)hipGraphExecDestroy(exec_prefill_);
    if (graph_prefill_)  (void)hipGraphDestroy(graph_prefill_);
    if (exec_verify_b2_) (void)hipGraphExecDestroy(exec_verify_b2_);
    if (graph_verify_b2_)(void)hipGraphDestroy(graph_verify_b2_);
    if (stream_)       (void)hipStreamDestroy(stream_);
    for (auto& sl : gpu_slabs_) {
        if (sl.base) (void)hipFree(sl.base);
    }
    for (void* p : gpu_allocs_) {
        (void)hipFree(p);
    }
}

void* PuliEngine::gpu_alloc(size_t nbytes) {
    // Pass 18: 256B-aligned GPU slab arena (replaces ~1,500 hipMalloc ioctls with ~7-8 slabs!)
    const size_t aligned = (nbytes + 255ULL) & ~255ULL;
    if (gpu_slabs_.empty() || gpu_slabs_.back().cap - gpu_slabs_.back().used < aligned) {
        size_t slab_cap = std::max<size_t>(aligned, 1024ULL << 20);
        uint8_t* ptr = nullptr;
        HIP_CHECK(hipMalloc(&ptr, slab_cap));
        gpu_slabs_.push_back({ptr, slab_cap, 0});
    }
    auto& sl = gpu_slabs_.back();
    void* out = sl.base + sl.used;
    sl.used += aligned;
    total_gpu_bytes_ += aligned;
    return out;
}

void* PuliEngine::gpu_upload(const void* src, size_t nbytes) {
    void* ptr = gpu_alloc(nbytes);
    HIP_CHECK(hipMemcpy(ptr, src, nbytes, hipMemcpyHostToDevice));
    return ptr;
}

void* PuliEngine::gpu_upload_async(const void* src, size_t nbytes) {
    void* ptr = gpu_alloc(nbytes);
    HIP_CHECK(hipMemcpyAsync(ptr, src, nbytes, hipMemcpyHostToDevice, stream_));
    return ptr;
}

bool PuliEngine::load(const std::string& model_dir, int max_ctx, bool use_graph, bool h2o_kv, int h2o_slots, bool int8_kv) {
    auto t0 = std::chrono::steady_clock::now();
    max_ctx_ = max_ctx;
    use_graph_ = use_graph;
    h2o_kv_ = h2o_kv;
    int8_kv_ = int8_kv && !h2o_kv;
    h2o_slots_ = h2o_slots;
    kv_gpu_bytes_ = 0;

    HIP_CHECK(hipStreamCreate(&stream_));
    puli_init_luts();

    // 1. Load scales.st (all layer norms, .d vectors, and .s scales)
    SafeTensorsFile scales_st;
    if (!scales_st.open(model_dir + "/scales.st")) return false;
    scales_st.prefetch();

    // 2. Load embedding.st
    {
        SafeTensorsFile emb_st;
        if (!emb_st.open(model_dir + "/embedding.st")) return false;
        emb_st.prefetch();
        const std::string k = "model.language_model.embed_tokens.weight";
        d_emb_q_ = static_cast<uint8_t*>(gpu_upload_async(emb_st.data(k + ".q"), emb_st.info(k + ".q").nbytes));
        d_emb_s_ = static_cast<__half*>(gpu_upload_async(emb_st.data(k + ".s"), emb_st.info(k + ".s").nbytes));
        d_emb_d_ = static_cast<__half*>(gpu_upload_async(emb_st.data(k + ".d"), emb_st.info(k + ".d").nbytes));
        HIP_CHECK(hipStreamSynchronize(stream_));
    }

    // 3. Load head.st
    {
        SafeTensorsFile head_st;
        if (!head_st.open(model_dir + "/head.st")) return false;
        head_st.prefetch();
        const std::string nk = "model.language_model.norm.weight";
        d_final_norm_ = static_cast<hip_bfloat16*>(gpu_upload_async(head_st.data(nk), head_st.info(nk).nbytes));

        const std::string hk = "lm_head.weight";
        head_.q = gpu_upload_async(head_st.data(hk + ".q"), head_st.info(hk + ".q").nbytes);
        head_.s = static_cast<__half*>(gpu_upload_async(head_st.data(hk + ".s"), head_st.info(hk + ".s").nbytes));
        head_.d = static_cast<__half*>(gpu_upload_async(head_st.data(hk + ".d"), head_st.info(hk + ".d").nbytes));
        head_.M = PuliConfig::VOCAB;
        head_.K = PuliConfig::HIDDEN;
        head_.is_int8 = false;
        HIP_CHECK(hipStreamSynchronize(stream_));
    }

    // Pass 16: 6-slot per-layer repack staging -> 0 mid-layer syncs + async prefetch of next layer!
    static constexpr int REPACK_SLOTS = 6;
    uint8_t* d_repack_q5[REPACK_SLOTS] = {};
    uint8_t* d_repack_g[REPACK_SLOTS]  = {};
    for (int r = 0; r < REPACK_SLOTS; ++r) {
        HIP_CHECK(hipMalloc(&d_repack_q5[r], 32 * 1024 * 1024));
        HIP_CHECK(hipMalloc(&d_repack_g[r],   4 * 1024 * 1024));
    }
    auto free_repack = [&]() {
        for (int r = 0; r < REPACK_SLOTS; ++r) {
            if (d_repack_q5[r]) (void)hipFree(d_repack_q5[r]);
            if (d_repack_g[r])  (void)hipFree(d_repack_g[r]);
        }
    };

    auto open_layer = [&](int idx, SafeTensorsFile& out) -> bool {
        char fname[64];
        std::snprintf(fname, sizeof(fname), "/layer-%02d.st", idx);
        if (!out.open(model_dir + fname)) return false;
        out.prefetch();
        return true;
    };

    SafeTensorsFile cur_lst, next_lst;
    if (!open_layer(0, cur_lst)) { free_repack(); return false; }

    // 4. Load 52 layers (overlaps NVMe prefetch of layer i+1 with async H2D + GPU repack of layer i!)
    for (int i = 0; i < PuliConfig::NUM_LAYERS; ++i) {
        if (i + 1 < PuliConfig::NUM_LAYERS) {
            if (!open_layer(i + 1, next_lst)) { free_repack(); return false; }
        }
        auto& lst = cur_lst;

        std::string pfx = std::to_string(i) + ".";
        auto& L = layers_[i];

        auto load_norm = [&](const std::string& name) -> hip_bfloat16* {
            std::string sk = pfx + name + ".weight";
            return static_cast<hip_bfloat16*>(gpu_upload_async(scales_st.data(sk), scales_st.info(sk).nbytes));
        };
        L.input_norm     = load_norm("input_layernorm");
        L.post_attn_norm = load_norm("post_attention_layernorm");
        L.pre_ffn_norm   = load_norm("pre_feedforward_layernorm");
        L.post_ffn_norm  = load_norm("post_feedforward_layernorm");

        int rslot = 0;
        auto load_ternary = [&](const std::string& name, int M, int K) -> TernaryMat {
            TernaryMat tm;
            tm.M = M;
            tm.K = K;
            std::string lk = name + ".weight";
            std::string sk = pfx + lk;
            const auto& qi = lst.info(lk + ".q");
            const auto& gi = lst.info(lk + ".g");
            int s_idx = rslot++;
            HIP_CHECK(hipMemcpyAsync(d_repack_q5[s_idx], lst.data(lk + ".q"), qi.nbytes, hipMemcpyHostToDevice, stream_));
            HIP_CHECK(hipMemcpyAsync(d_repack_g[s_idx],  lst.data(lk + ".g"), gi.nbytes, hipMemcpyHostToDevice, stream_));
            size_t blk_bytes = (size_t)M * (size_t)(K >> 7) * sizeof(PuliBlk128);
            tm.blk = static_cast<PuliBlk128*>(gpu_alloc(blk_bytes));
            puli_repack_ternary_5toblk128(d_repack_q5[s_idx], d_repack_g[s_idx], tm.blk, M, K, stream_);
            tm.r = static_cast<__half*>(gpu_upload_async(lst.data(lk + ".r"), lst.info(lk + ".r").nbytes));
            tm.s = static_cast<uint8_t*>(gpu_upload_async(scales_st.data(sk + ".s"), scales_st.info(sk + ".s").nbytes));
            tm.d = static_cast<__half*>(gpu_upload_async(scales_st.data(sk + ".d"), scales_st.info(sk + ".d").nbytes));
            return tm;
        };

        auto load_quad_or_i8 = [&](const std::string& name, int M, int K) -> QuadOrInt8Mat {
            QuadOrInt8Mat qm;
            qm.M = M;
            qm.K = K;
            std::string lk = name + ".weight";
            std::string sk = pfx + lk;
            const auto& qi = lst.info(lk + ".q");
            qm.is_int8 = (qi.dtype == "I8");
            qm.q = gpu_upload_async(lst.data(lk + ".q"), qi.nbytes);
            qm.s = static_cast<__half*>(gpu_upload_async(scales_st.data(sk + ".s"), scales_st.info(sk + ".s").nbytes));
            qm.d = static_cast<__half*>(gpu_upload_async(scales_st.data(sk + ".d"), scales_st.info(sk + ".d").nbytes));
            return qm;
        };

        L.q_proj    = load_ternary("self_attn.q_proj", PuliConfig::Q_DIM, PuliConfig::HIDDEN);
        L.k_proj    = load_quad_or_i8("self_attn.k_proj", PuliConfig::KV_DIM, PuliConfig::HIDDEN);
        L.v_proj    = load_quad_or_i8("self_attn.v_proj", PuliConfig::KV_DIM, PuliConfig::HIDDEN);
        L.attn_gate = load_ternary("self_attn.gate_proj", PuliConfig::Q_DIM, PuliConfig::HIDDEN);
        L.o_proj    = load_ternary("self_attn.o_proj", PuliConfig::HIDDEN, PuliConfig::Q_DIM);

        L.mlp_gate  = load_ternary("mlp.gate_proj", PuliConfig::INTER, PuliConfig::HIDDEN);
        L.mlp_up    = load_ternary("mlp.up_proj", PuliConfig::INTER, PuliConfig::HIDDEN);
        L.mlp_down  = load_ternary("mlp.down_proj", PuliConfig::HIDDEN, PuliConfig::INTER);

        // Single sync per layer before cur_lst unmaps and moves to next_lst
        HIP_CHECK(hipStreamSynchronize(stream_));
        cur_lst = std::move(next_lst);

        // Pass 22: Hybrid Sliding@4096 (2048 window + 2048 prefix-rewind headroom) : Global@max_ctx_
        // Cuts 32K INT8 KV from 845 MiB -> 304 MiB (-541 MiB VRAM!) while keeping 2048-tok exact rewind.
        if (PuliConfig::is_sliding(i)) {
            cache_cap_[i] = h2o_kv_ ? std::min(PuliConfig::SLIDING_WIN, h2o_slots_)
                                    : std::min(max_ctx_, PuliConfig::SLIDING_WIN * 2);
            d_h2o_scores_[i] = nullptr;
        } else {
            cache_cap_[i] = h2o_kv_ ? h2o_slots_ : max_ctx_;
            if (h2o_kv_) {
                d_h2o_scores_[i] = static_cast<float*>(gpu_alloc((size_t)cache_cap_[i] * sizeof(float)));
                HIP_CHECK(hipMemset(d_h2o_scores_[i], 0, (size_t)cache_cap_[i] * sizeof(float)));
                kv_gpu_bytes_ += (size_t)cache_cap_[i] * sizeof(float);
            } else {
                d_h2o_scores_[i] = nullptr;
            }
        }
        if (int8_kv_) {
            size_t kv_bytes = (size_t)cache_cap_[i] * PuliConfig::KV_DIM * sizeof(int8_t);
            size_t sc_bytes = (size_t)cache_cap_[i] * PuliConfig::NUM_KV * sizeof(__half);
            d_k_cache_i8_[i] = static_cast<int8_t*>(gpu_alloc(kv_bytes));
            d_v_cache_i8_[i] = static_cast<int8_t*>(gpu_alloc(kv_bytes));
            d_k_scale_[i]    = static_cast<__half*>(gpu_alloc(sc_bytes));
            d_v_scale_[i]    = static_cast<__half*>(gpu_alloc(sc_bytes));
            kv_gpu_bytes_ += (kv_bytes + sc_bytes) * 2;
        } else {
            size_t kv_bytes = (size_t)cache_cap_[i] * PuliConfig::KV_DIM * sizeof(__half);
            d_k_cache_[i] = static_cast<__half*>(gpu_alloc(kv_bytes));
            d_v_cache_[i] = static_cast<__half*>(gpu_alloc(kv_bytes));
            kv_gpu_bytes_ += kv_bytes * 2;
        }
    }

    // Free temporary repack buffers
    free_repack();

    // 5. Scratch buffers (sized for PULI_MAX_BATCH=64; d_rot_ & d_mup_ removed in Pass 11 -> -10.22 MiB)
    d_x_      = static_cast<float*>(gpu_alloc((size_t)PULI_MAX_BATCH * PuliConfig::HIDDEN * sizeof(float)));
    d_norm_   = static_cast<float*>(gpu_alloc((size_t)PULI_MAX_BATCH * PuliConfig::HIDDEN * sizeof(float)));
    d_q8_     = static_cast<Q8Blk16*>(gpu_alloc((size_t)PULI_MAX_BATCH * (PuliConfig::INTER / 16) * sizeof(Q8Blk16)));
    d_q_      = static_cast<float*>(gpu_alloc((size_t)PULI_MAX_BATCH * PuliConfig::Q_DIM  * sizeof(float)));
    d_k_      = static_cast<float*>(gpu_alloc((size_t)PULI_MAX_BATCH * PuliConfig::KV_DIM * sizeof(float)));
    d_v_      = static_cast<float*>(gpu_alloc((size_t)PULI_MAX_BATCH * PuliConfig::KV_DIM * sizeof(float)));
    d_agate_  = static_cast<float*>(gpu_alloc((size_t)PULI_MAX_BATCH * PuliConfig::Q_DIM  * sizeof(float)));
    d_attn_   = static_cast<float*>(gpu_alloc((size_t)PULI_MAX_BATCH * PuliConfig::Q_DIM  * sizeof(float)));
    d_attn_split_o_  = static_cast<float*>(gpu_alloc((size_t)PuliConfig::NUM_HEADS * PULI_ATTN_SPLITS * PuliConfig::HEAD_DIM * sizeof(float)));
    d_attn_split_ml_ = static_cast<float*>(gpu_alloc((size_t)PuliConfig::NUM_HEADS * PULI_ATTN_SPLITS * 2 * sizeof(float)));
    d_branch_ = static_cast<float*>(gpu_alloc((size_t)PULI_MAX_BATCH * PuliConfig::HIDDEN * sizeof(float)));
    d_mgate_  = static_cast<float*>(gpu_alloc((size_t)PULI_MAX_BATCH * PuliConfig::INTER  * sizeof(float)));
    d_logits_ = static_cast<float*>(gpu_alloc(16ULL * PuliConfig::VOCAB * sizeof(float)));
    d_sample_vals_ = static_cast<float*>(gpu_alloc((size_t)PULI_SAMPLE_BLOCKS * PULI_SAMPLE_MAX_K * sizeof(float)));
    d_sample_ids_  = static_cast<int*>(gpu_alloc((size_t)PULI_SAMPLE_BLOCKS * PULI_SAMPLE_MAX_K * sizeof(int)));
    d_spec_vals_   = static_cast<float*>(gpu_alloc(16ULL * PULI_SAMPLE_MAX_K * sizeof(float)));
    d_spec_ids_    = static_cast<int*>(gpu_alloc(16ULL * PULI_SAMPLE_MAX_K * sizeof(int)));

    d_token_  = static_cast<int*>(gpu_alloc((size_t)PULI_MAX_BATCH * sizeof(int)));
    d_pos_    = static_cast<int*>(gpu_alloc(sizeof(int)));
    d_argmax_ = static_cast<int*>(gpu_alloc((size_t)PULI_MAX_BATCH * sizeof(int)));

    if (use_graph_) {
        build_graphs();
    }

    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::fprintf(stderr, "puli-780m: loaded 52 layers (%.2f GiB GPU, KV=%.2f MiB [%s], graph=%s) in %.2f s\n",
                 (double)total_gpu_bytes_ / (1024.0 * 1024.0 * 1024.0),
                 (double)kv_gpu_bytes_ / (1024.0 * 1024.0),
                 h2o_kv_ ? "O(1) H2O" : (int8_kv_ ? "INT8" : "FP16"),
                 use_graph_ ? "ON" : "OFF", ms / 1000.0);
    return true;
}

bool PuliEngine::load_drafter(const std::string& draft_dir) {
    if (!d_taps_) {
        d_taps_ = static_cast<float*>(gpu_alloc(16ULL * DFlash2Config::CONCAT_DIM * sizeof(float)));
    }
    drafter_ = std::make_unique<DFlash2Drafter>();
    if (!drafter_->load(draft_dir, stream_)) {
        drafter_.reset();
        return false;
    }
    total_gpu_bytes_ += drafter_->vram_bytes();
    return true;
}

bool PuliEngine::load_eagle(const std::string& eagle_path) {
    eagle_ = std::make_unique<EagleDrafter>();
    if (!eagle_->load(eagle_path, stream_)) {
        eagle_.reset();
        return false;
    }
    total_gpu_bytes_ += eagle_->vram_bytes();
    return true;
}

void PuliEngine::reset_kv() {
    pos_ = 0;
    cached_ids_.clear();
    if (drafter_) drafter_->reset_cache();
    if (eagle_)   eagle_->reset_cache();
    if (h2o_kv_) {
        for (int i = 0; i < PuliConfig::NUM_LAYERS; ++i) {
            if (d_h2o_scores_[i]) {
                HIP_CHECK(hipMemsetAsync(d_h2o_scores_[i], 0, (size_t)cache_cap_[i] * sizeof(float), stream_));
            }
        }
    }
}

void PuliEngine::emit_step_kernels(bool compute_logits, hipStream_t stream) {
    // 1. Embedding lookup + unpack3 + rot + RMSNorm -> d_x_
    puli_embed_token_f32(d_emb_q_, d_emb_s_, d_emb_d_, d_token_, d_x_, PuliConfig::RMS_EPS, stream);

    // 2. 52 Transformer layers (layer 0 input_norm first; subsequent norms fused with previous res_add!)
    puli_centered_rmsnorm_f32(d_x_, layers_[0].input_norm, d_norm_, PuliConfig::HIDDEN, PuliConfig::RMS_EPS, stream);
    for (int i = 0; i < PuliConfig::NUM_LAYERS; ++i) {
        const auto& L = layers_[i];
        bool sliding = PuliConfig::is_sliding(i);

        // Pass 13: Fused 4-projection FWHT+Q8 (q, k, v, attn_gate share d_norm_ -> -156 launches/tok!)
        constexpr int H_B16 = PuliConfig::HIDDEN / 16;
        puli_mul_fwht512_q8_x4(d_norm_, L.q_proj.d, L.k_proj.d, L.v_proj.d, L.attn_gate.d, d_q8_, PuliConfig::HIDDEN, stream);
        puli_gemv_ternary_sdot4(L.q_proj.blk, L.q_proj.s, L.q_proj.r, d_q8_ + 0 * H_B16, d_q_, L.q_proj.M, L.q_proj.K, stream);
        puli_gemv_quad4_sdot4(static_cast<const uint8_t*>(L.k_proj.q), L.k_proj.s, d_q8_ + 1 * H_B16, d_k_, L.k_proj.M, L.k_proj.K, stream);
        if (L.v_proj.is_int8) {
            puli_gemv_int8_sdot4(static_cast<const int8_t*>(L.v_proj.q), L.v_proj.s, d_q8_ + 2 * H_B16, d_v_, L.v_proj.M, L.v_proj.K, stream);
        } else {
            puli_gemv_quad4_sdot4(static_cast<const uint8_t*>(L.v_proj.q), L.v_proj.s, d_q8_ + 2 * H_B16, d_v_, L.v_proj.M, L.v_proj.K, stream);
        }
        puli_gemv_ternary_sdot4(L.attn_gate.blk, L.attn_gate.s, L.attn_gate.r, d_q8_ + 3 * H_B16, d_agate_, L.attn_gate.M, L.attn_gate.K, stream);

        // QK-Norm + qk_scale + RoPE (if sliding) + write K,V to cache
        int swin = sliding ? (h2o_kv_ ? cache_cap_[i] : PuliConfig::SLIDING_WIN) : 0;
        if (int8_kv_) {
            puli_qk_norm_rope_kv_write_i8(
                d_q_, d_k_, d_v_,
                d_k_cache_i8_[i], d_v_cache_i8_[i], d_k_scale_[i], d_v_scale_[i],
                d_pos_, cache_cap_[i], sliding ? 1 : 0,
                PuliConfig::QK_SCALE, PuliConfig::RMS_EPS, stream
            );
            puli_gqa_attn_decode_gated_i8(
                d_q_, d_k_cache_i8_[i], d_v_cache_i8_[i], d_k_scale_[i], d_v_scale_[i],
                d_agate_, d_attn_, d_attn_split_o_, d_attn_split_ml_,
                d_pos_, cache_cap_[i], swin, stream
            );
        } else {
            puli_qk_norm_rope_kv_write(
                d_q_, d_k_, d_v_,
                d_k_cache_[i], d_v_cache_[i], d_h2o_scores_[i],
                d_pos_, cache_cap_[i], sliding ? 1 : 0,
                PuliConfig::QK_SCALE, PuliConfig::RMS_EPS, stream
            );
            puli_gqa_attn_decode_gated(
                d_q_, d_k_cache_[i], d_v_cache_[i], d_h2o_scores_[i],
                d_agate_, d_attn_, d_attn_split_o_, d_attn_split_ml_,
                d_pos_, cache_cap_[i], swin, stream
            );
        }

        // o_proj -> d_branch_ (RDNA3 PuliBlk128 sudot4!)
        puli_mul_fwht512_q8(d_attn_, L.o_proj.d, d_q8_, PuliConfig::Q_DIM, stream);
        puli_gemv_ternary_sdot4(L.o_proj.blk, L.o_proj.s, L.o_proj.r, d_q8_, d_branch_, L.o_proj.M, L.o_proj.K, stream);

        // Fused x += post_attention_layernorm(branch) + pre_feedforward_layernorm(x) -> d_norm_
        puli_res_add_and_next_rmsnorm_f32(d_x_, d_branch_, L.post_attn_norm, L.pre_ffn_norm, d_norm_, PuliConfig::HIDDEN, PuliConfig::POST_EPS, PuliConfig::RMS_EPS, stream);

        // Pass 13: Fused 2-projection FWHT+Q8 (mlp_gate & mlp_up share d_norm_ -> -52 launches/tok!)
        puli_mul_fwht512_q8_x2(d_norm_, L.mlp_gate.d, L.mlp_up.d, d_q8_, PuliConfig::HIDDEN, stream);
        puli_gemv_ternary_sdot4(L.mlp_gate.blk, L.mlp_gate.s, L.mlp_gate.r, d_q8_ + 0 * H_B16, d_mgate_, L.mlp_gate.M, L.mlp_gate.K, stream);

        // Fused mlp.up_proj + SiLU(d_mgate_) * up -> d_mgate_ (saves 52 launches + d_mup_ traffic!)
        puli_gemv_ternary_sdot4_silu_mul(L.mlp_up.blk, L.mlp_up.s, L.mlp_up.r, d_q8_ + 1 * H_B16, d_mgate_, L.mlp_up.M, L.mlp_up.K, stream);

        // mlp.down_proj -> d_branch_ (RDNA3 PuliBlk128 sudot4!)
        puli_mul_fwht512_q8(d_mgate_, L.mlp_down.d, d_q8_, PuliConfig::INTER, stream);
        puli_gemv_ternary_sdot4(L.mlp_down.blk, L.mlp_down.s, L.mlp_down.r, d_q8_, d_branch_, L.mlp_down.M, L.mlp_down.K, stream);

        // Fused x += post_feedforward_layernorm(branch) + next layer input_layernorm!
        if (i + 1 < PuliConfig::NUM_LAYERS) {
            puli_res_add_and_next_rmsnorm_f32(d_x_, d_branch_, L.post_ffn_norm, layers_[i + 1].input_norm, d_norm_, PuliConfig::HIDDEN, PuliConfig::POST_EPS, PuliConfig::RMS_EPS, stream);
        } else {
            puli_centered_rmsnorm_res_add_f32(d_x_, d_branch_, L.post_ffn_norm, PuliConfig::HIDDEN, PuliConfig::POST_EPS, stream);
        }
    }

    if (compute_logits) {
        puli_rmsnorm_f32(d_x_, d_final_norm_, d_norm_, PuliConfig::HIDDEN, PuliConfig::RMS_EPS, stream);
        puli_mul_fwht512_q8(d_norm_, head_.d, d_q8_, PuliConfig::HIDDEN, stream);
        puli_gemv_quad4_sdot4(static_cast<const uint8_t*>(head_.q), head_.s, d_q8_, d_logits_, head_.M, head_.K, stream);
        puli_argmax_f32(d_logits_, PuliConfig::VOCAB, d_argmax_, d_sample_vals_, d_sample_ids_, stream);
    }
}

void PuliEngine::emit_verify_b2_kernels(hipStream_t stream) {
    constexpr int B = 2;
    puli_embed_tokens_batch_f32(d_emb_q_, d_emb_s_, d_emb_d_, d_token_, B, d_x_, PuliConfig::RMS_EPS, stream);
    puli_centered_rmsnorm_batch_f32(d_x_, layers_[0].input_norm, d_norm_, PuliConfig::HIDDEN, B, PuliConfig::RMS_EPS, stream);

    auto run_tern_b2 = [&](const float* in_x, const TernaryMat& mat, float* out_y, bool fused_silu) {
        puli_mul_fwht512_q8_batch(in_x, mat.d, d_q8_, mat.K, B, stream, true);
        if (fused_silu) puli_gemm_ternary_sdot4_batch_silu_mul(mat.blk, mat.s, mat.r, d_q8_, out_y, mat.M, mat.K, B, stream);
        else            puli_gemm_ternary_sdot4_batch(mat.blk, mat.s, mat.r, d_q8_, out_y, mat.M, mat.K, B, stream);
    };

    for (int i = 0; i < PuliConfig::NUM_LAYERS; ++i) {
        const auto& L = layers_[i];
        bool sliding = PuliConfig::is_sliding(i);
        int swin = sliding ? PuliConfig::SLIDING_WIN : 0;

        run_tern_b2(d_norm_, L.q_proj,    d_q_,     false);
        run_tern_b2(d_norm_, L.attn_gate, d_agate_, false);

        puli_mul_fwht512_q8_batch(d_norm_, L.k_proj.d, d_q8_, PuliConfig::HIDDEN, B, stream, false);
        puli_gemm_quad4_sdot4_batch(static_cast<const uint8_t*>(L.k_proj.q), L.k_proj.s, d_q8_, d_k_, L.k_proj.M, L.k_proj.K, B, stream);

        puli_mul_fwht512_q8_batch(d_norm_, L.v_proj.d, d_q8_, PuliConfig::HIDDEN, B, stream, false);
        if (L.v_proj.is_int8) puli_gemm_int8_sdot4_batch(static_cast<const int8_t*>(L.v_proj.q), L.v_proj.s, d_q8_, d_v_, L.v_proj.M, L.v_proj.K, B, stream);
        else                  puli_gemm_quad4_sdot4_batch(static_cast<const uint8_t*>(L.v_proj.q), L.v_proj.s, d_q8_, d_v_, L.v_proj.M, L.v_proj.K, B, stream);

        if (int8_kv_) {
            puli_qk_norm_rope_kv_write_batch_i8(
                d_q_, d_k_, d_v_, d_k_cache_i8_[i], d_v_cache_i8_[i], d_k_scale_[i], d_v_scale_[i],
                0, B, cache_cap_[i], sliding ? 1 : 0, PuliConfig::QK_SCALE, PuliConfig::RMS_EPS, stream, d_pos_
            );
            puli_gqa_attn_causal_batch_gated_i8(
                d_q_, d_k_cache_i8_[i], d_v_cache_i8_[i], d_k_scale_[i], d_v_scale_[i],
                d_agate_, d_attn_, 0, B, cache_cap_[i], swin, stream, d_pos_
            );
        } else {
            puli_qk_norm_rope_kv_write_batch(
                d_q_, d_k_, d_v_, d_k_cache_[i], d_v_cache_[i], nullptr,
                0, B, cache_cap_[i], sliding ? 1 : 0, PuliConfig::QK_SCALE, PuliConfig::RMS_EPS, stream, d_pos_
            );
            puli_gqa_attn_causal_batch_gated(
                d_q_, d_k_cache_[i], d_v_cache_[i], nullptr,
                d_agate_, d_attn_, 0, B, cache_cap_[i], swin, stream, d_pos_
            );
        }

        run_tern_b2(d_attn_, L.o_proj, d_branch_, false);
        puli_res_add_and_next_rmsnorm_batch_f32(d_x_, d_branch_, L.post_attn_norm, L.pre_ffn_norm, d_norm_, PuliConfig::HIDDEN, B, PuliConfig::POST_EPS, PuliConfig::RMS_EPS, stream);

        run_tern_b2(d_norm_, L.mlp_gate, d_mgate_, false);
        run_tern_b2(d_norm_, L.mlp_up,   d_mgate_, true);
        run_tern_b2(d_mgate_, L.mlp_down, d_branch_, false);

        if (i + 1 < PuliConfig::NUM_LAYERS) {
            puli_res_add_and_next_rmsnorm_batch_f32(d_x_, d_branch_, L.post_ffn_norm, layers_[i + 1].input_norm, d_norm_, PuliConfig::HIDDEN, B, PuliConfig::POST_EPS, PuliConfig::RMS_EPS, stream);
        } else {
            puli_centered_rmsnorm_res_add_batch_f32(d_x_, d_branch_, L.post_ffn_norm, PuliConfig::HIDDEN, B, PuliConfig::POST_EPS, stream);
        }
    }

    puli_rmsnorm_batch_f32(d_x_, d_final_norm_, d_norm_, PuliConfig::HIDDEN, B, PuliConfig::RMS_EPS, stream);
    puli_mul_fwht512_q8_batch(d_norm_, head_.d, d_q8_, PuliConfig::HIDDEN, B, stream, false);
    puli_gemm_quad4_sdot4_batch(static_cast<const uint8_t*>(head_.q), head_.s, d_q8_, d_logits_, head_.M, head_.K, B, stream);
    puli_argmax_batch_f32(d_logits_, PuliConfig::VOCAB, B, d_argmax_, stream);
}

void PuliEngine::build_graphs() {
    int zero[2] = {0, 0};
    HIP_CHECK(hipMemcpy(d_token_, zero, 2 * sizeof(int), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_pos_,   zero, sizeof(int), hipMemcpyHostToDevice));

    // Capture full decode graph (with lm_head + argmax)
    HIP_CHECK(hipStreamBeginCapture(stream_, hipStreamCaptureModeGlobal));
    emit_step_kernels(true, stream_);
    HIP_CHECK(hipStreamEndCapture(stream_, &graph_decode_));
    HIP_CHECK(hipGraphInstantiate(&exec_decode_, graph_decode_, nullptr, nullptr, 0));

    // Capture prefill graph (skips lm_head + argmax for all prompt tokens except last!)
    HIP_CHECK(hipStreamBeginCapture(stream_, hipStreamCaptureModeGlobal));
    emit_step_kernels(false, stream_);
    HIP_CHECK(hipStreamEndCapture(stream_, &graph_prefill_));
    HIP_CHECK(hipGraphInstantiate(&exec_prefill_, graph_prefill_, nullptr, nullptr, 0));

    // Pass 21: Capture static B=2 speculative verify graph (eliminates ~600 kernel launch overheads!)
    if (!h2o_kv_) {
        HIP_CHECK(hipStreamBeginCapture(stream_, hipStreamCaptureModeGlobal));
        emit_verify_b2_kernels(stream_);
        HIP_CHECK(hipStreamEndCapture(stream_, &graph_verify_b2_));
        HIP_CHECK(hipGraphInstantiate(&exec_verify_b2_, graph_verify_b2_, nullptr, nullptr, 0));
    }
}

int PuliEngine::forward_token(int token_id, bool compute_logits, bool sync_argmax) {
    if (!h2o_kv_ && pos_ >= max_ctx_) {
        if (max_ctx_ >= 1024) compact_kv_sink();
        else return 200001;
    }
    int cur_pos = pos_;
    HIP_CHECK(hipMemcpyAsync(d_token_, &token_id, sizeof(int), hipMemcpyHostToDevice, stream_));
    HIP_CHECK(hipMemcpyAsync(d_pos_,   &cur_pos,  sizeof(int), hipMemcpyHostToDevice, stream_));

    if (use_graph_) {
        HIP_CHECK(hipGraphLaunch(compute_logits ? exec_decode_ : exec_prefill_, stream_));
    } else {
        emit_step_kernels(compute_logits, stream_);
    }

    pos_++;
    if (!compute_logits || !sync_argmax) {
        return -1;
    }

    int next_tok = 0;
    HIP_CHECK(hipMemcpyAsync(&next_tok, d_argmax_, sizeof(int), hipMemcpyDeviceToHost, stream_));
    HIP_CHECK(hipStreamSynchronize(stream_));
    return next_tok;
}

std::vector<int> PuliEngine::forward_batch(const int* token_ids, int B, bool compute_logits, bool logits_all, bool capture_taps, bool skip_argmax) {
    if (B <= 0) return {};
    if (B == 1 && !capture_taps) {
        int r = forward_token(token_ids[0], compute_logits);
        return compute_logits ? std::vector<int>{r} : std::vector<int>{};
    }
    if (!h2o_kv_ && pos_ + B > max_ctx_ && max_ctx_ >= 1024) {
        compact_kv_sink();
    }
    int pos_base = pos_;
    HIP_CHECK(hipMemcpyAsync(d_token_, token_ids, (size_t)B * sizeof(int), hipMemcpyHostToDevice, stream_));

    // Pass 21/22: Static HIP Graph fast path for B=2 speculative verify (also active on server temp>0!)
    if (B == 2 && use_graph_ && exec_verify_b2_ && compute_logits && logits_all && !capture_taps && !h2o_kv_) {
        HIP_CHECK(hipMemcpyAsync(d_pos_, &pos_base, sizeof(int), hipMemcpyHostToDevice, stream_));
        HIP_CHECK(hipGraphLaunch(exec_verify_b2_, stream_));
        pos_ += 2;
        if (skip_argmax) return {};
        std::vector<int> out(2);
        HIP_CHECK(hipMemcpyAsync(out.data(), d_argmax_, 2 * sizeof(int), hipMemcpyDeviceToHost, stream_));
        HIP_CHECK(hipStreamSynchronize(stream_));
        return out;
    }

    puli_embed_tokens_batch_f32(d_emb_q_, d_emb_s_, d_emb_d_, d_token_, B, d_x_, PuliConfig::RMS_EPS, stream_);

    const bool use_wmma128 = (B >= 5);
    Q8Blk128* d_q8_128 = reinterpret_cast<Q8Blk128*>(d_q8_);
    auto run_ternary_batch = [&](const float* in_x, const TernaryMat& mat, float* out_y, bool fused_silu) {
        if (use_wmma128) {
            puli_mul_fwht512_q8_128_batch(in_x, mat.d, d_q8_128, mat.K, B, stream_);
            if (fused_silu) puli_gemm_ternary_wmma128_batch_silu_mul(mat.blk, mat.s, mat.r, d_q8_128, out_y, mat.M, mat.K, B, stream_);
            else            puli_gemm_ternary_wmma128_batch(mat.blk, mat.s, mat.r, d_q8_128, out_y, mat.M, mat.K, B, stream_);
        } else {
            puli_mul_fwht512_q8_batch(in_x, mat.d, d_q8_, mat.K, B, stream_, (B >= 2 && B <= 4));
            if (fused_silu) puli_gemm_ternary_sdot4_batch_silu_mul(mat.blk, mat.s, mat.r, d_q8_, out_y, mat.M, mat.K, B, stream_);
            else            puli_gemm_ternary_sdot4_batch(mat.blk, mat.s, mat.r, d_q8_, out_y, mat.M, mat.K, B, stream_);
        }
    };

    puli_centered_rmsnorm_batch_f32(d_x_, layers_[0].input_norm, d_norm_, PuliConfig::HIDDEN, B, PuliConfig::RMS_EPS, stream_);
    for (int i = 0; i < PuliConfig::NUM_LAYERS; ++i) {
        const auto& L = layers_[i];
        bool sliding = PuliConfig::is_sliding(i);

        // Pass 17: Fused 2-projection FWHT+Q8 for (q_proj, attn_gate) -> reads d_norm_ ONCE!
        if (use_wmma128) {
            const size_t q8_128_stride = (size_t)(PuliConfig::HIDDEN >> 7) * B;
            Q8Blk128* d_q8_q  = d_q8_128;
            Q8Blk128* d_q8_ag = d_q8_128 + q8_128_stride;
            puli_mul_fwht512_q8_128_batch_x2(d_norm_, L.q_proj.d, L.attn_gate.d, d_q8_q, d_q8_ag, PuliConfig::HIDDEN, B, stream_);
            puli_gemm_ternary_wmma128_batch(L.q_proj.blk, L.q_proj.s, L.q_proj.r, d_q8_q, d_q_, L.q_proj.M, L.q_proj.K, B, stream_);
            puli_gemm_ternary_wmma128_batch(L.attn_gate.blk, L.attn_gate.s, L.attn_gate.r, d_q8_ag, d_agate_, L.attn_gate.M, L.attn_gate.K, B, stream_);
        } else {
            run_ternary_batch(d_norm_, L.q_proj, d_q_, false);
            run_ternary_batch(d_norm_, L.attn_gate, d_agate_, false);
        }

        puli_mul_fwht512_q8_batch(d_norm_, L.k_proj.d, d_q8_, PuliConfig::HIDDEN, B, stream_);
        puli_gemm_quad4_sdot4_batch(static_cast<const uint8_t*>(L.k_proj.q), L.k_proj.s, d_q8_, d_k_, L.k_proj.M, L.k_proj.K, B, stream_);

        puli_mul_fwht512_q8_batch(d_norm_, L.v_proj.d, d_q8_, PuliConfig::HIDDEN, B, stream_);
        if (L.v_proj.is_int8) {
            puli_gemm_int8_sdot4_batch(static_cast<const int8_t*>(L.v_proj.q), L.v_proj.s, d_q8_, d_v_, L.v_proj.M, L.v_proj.K, B, stream_);
        } else {
            puli_gemm_quad4_sdot4_batch(static_cast<const uint8_t*>(L.v_proj.q), L.v_proj.s, d_q8_, d_v_, L.v_proj.M, L.v_proj.K, B, stream_);
        }

        int swin = sliding ? (h2o_kv_ ? cache_cap_[i] : PuliConfig::SLIDING_WIN) : 0;
        if (int8_kv_) {
            puli_qk_norm_rope_kv_write_batch_i8(
                d_q_, d_k_, d_v_, d_k_cache_i8_[i], d_v_cache_i8_[i], d_k_scale_[i], d_v_scale_[i],
                pos_base, B, cache_cap_[i], sliding ? 1 : 0,
                PuliConfig::QK_SCALE, PuliConfig::RMS_EPS, stream_
            );
            puli_gqa_attn_causal_batch_gated_i8(
                d_q_, d_k_cache_i8_[i], d_v_cache_i8_[i], d_k_scale_[i], d_v_scale_[i],
                d_agate_, d_attn_, pos_base, B, cache_cap_[i], swin, stream_
            );
        } else {
            puli_qk_norm_rope_kv_write_batch(
                d_q_, d_k_, d_v_, d_k_cache_[i], d_v_cache_[i], d_h2o_scores_[i],
                pos_base, B, cache_cap_[i], sliding ? 1 : 0,
                PuliConfig::QK_SCALE, PuliConfig::RMS_EPS, stream_
            );
            puli_gqa_attn_causal_batch_gated(
                d_q_, d_k_cache_[i], d_v_cache_[i], d_h2o_scores_[i],
                d_agate_, d_attn_, pos_base, B, cache_cap_[i], swin, stream_
            );
        }

        run_ternary_batch(d_attn_, L.o_proj, d_branch_, false);

        puli_res_add_and_next_rmsnorm_batch_f32(d_x_, d_branch_, L.post_attn_norm, L.pre_ffn_norm, d_norm_, PuliConfig::HIDDEN, B, PuliConfig::POST_EPS, PuliConfig::RMS_EPS, stream_);

        if (use_wmma128) {
            const size_t q8_128_stride = (size_t)(PuliConfig::HIDDEN >> 7) * B;
            Q8Blk128* d_q8_g = d_q8_128;
            Q8Blk128* d_q8_u = d_q8_128 + q8_128_stride;
            puli_mul_fwht512_q8_128_batch_x2(d_norm_, L.mlp_gate.d, L.mlp_up.d, d_q8_g, d_q8_u, PuliConfig::HIDDEN, B, stream_);
            puli_gemm_ternary_wmma128_batch(L.mlp_gate.blk, L.mlp_gate.s, L.mlp_gate.r, d_q8_g, d_mgate_, L.mlp_gate.M, L.mlp_gate.K, B, stream_);
            puli_gemm_ternary_wmma128_batch_silu_mul(L.mlp_up.blk, L.mlp_up.s, L.mlp_up.r, d_q8_u, d_mgate_, L.mlp_up.M, L.mlp_up.K, B, stream_);
        } else {
            run_ternary_batch(d_norm_, L.mlp_gate, d_mgate_, false);
            run_ternary_batch(d_norm_, L.mlp_up,   d_mgate_, true);
        }
        run_ternary_batch(d_mgate_, L.mlp_down, d_branch_, false);

        if (i + 1 < PuliConfig::NUM_LAYERS) {
            puli_res_add_and_next_rmsnorm_batch_f32(d_x_, d_branch_, L.post_ffn_norm, layers_[i + 1].input_norm, d_norm_, PuliConfig::HIDDEN, B, PuliConfig::POST_EPS, PuliConfig::RMS_EPS, stream_);
        } else {
            puli_centered_rmsnorm_res_add_batch_f32(d_x_, d_branch_, L.post_ffn_norm, PuliConfig::HIDDEN, B, PuliConfig::POST_EPS, stream_);
        }

        if (capture_taps && d_taps_) {
            int tap_idx = -1;
            if      (i == DFlash2Config::TAP_LAYERS[0]) tap_idx = 0;
            else if (i == DFlash2Config::TAP_LAYERS[1]) tap_idx = 1;
            else if (i == DFlash2Config::TAP_LAYERS[2]) tap_idx = 2;
            else if (i == DFlash2Config::TAP_LAYERS[3]) tap_idx = 3;
            else if (i == DFlash2Config::TAP_LAYERS[4]) tap_idx = 4;
            if (tap_idx >= 0) {
                HIP_CHECK(hipMemcpy2DAsync(
                    d_taps_ + (size_t)tap_idx * PuliConfig::HIDDEN,
                    (size_t)DFlash2Config::CONCAT_DIM * sizeof(float),
                    d_x_,
                    (size_t)PuliConfig::HIDDEN * sizeof(float),
                    (size_t)PuliConfig::HIDDEN * sizeof(float),
                    (size_t)B,
                    hipMemcpyDeviceToDevice,
                    stream_
                ));
            }
        }
    }

    pos_ += B;
    if (!compute_logits) {
        return {};
    }

    if (logits_all) {
        puli_rmsnorm_batch_f32(d_x_, d_final_norm_, d_norm_, PuliConfig::HIDDEN, B, PuliConfig::RMS_EPS, stream_);
        puli_mul_fwht512_q8_batch(d_norm_, head_.d, d_q8_, PuliConfig::HIDDEN, B, stream_);
        puli_gemm_quad4_sdot4_batch(static_cast<const uint8_t*>(head_.q), head_.s, d_q8_, d_logits_, head_.M, head_.K, B, stream_);
        if (skip_argmax) return {};
        puli_argmax_batch_f32(d_logits_, PuliConfig::VOCAB, B, d_argmax_, stream_);
        std::vector<int> out(B);
        HIP_CHECK(hipMemcpyAsync(out.data(), d_argmax_, (size_t)B * sizeof(int), hipMemcpyDeviceToHost, stream_));
        HIP_CHECK(hipStreamSynchronize(stream_));
        return out;
    } else {
        // Compute logits only for the last token in the batch (prefill end!)
        const float* d_x_last = d_x_ + (size_t)(B - 1) * PuliConfig::HIDDEN;
        puli_rmsnorm_f32(d_x_last, d_final_norm_, d_norm_, PuliConfig::HIDDEN, PuliConfig::RMS_EPS, stream_);
        puli_mul_fwht512_q8(d_norm_, head_.d, d_q8_, PuliConfig::HIDDEN, stream_);
        puli_gemv_quad4_sdot4(static_cast<const uint8_t*>(head_.q), head_.s, d_q8_, d_logits_, head_.M, head_.K, stream_);
        puli_argmax_f32(d_logits_, PuliConfig::VOCAB, d_argmax_, d_sample_vals_, d_sample_ids_, stream_);
        int last_tok = 0;
        HIP_CHECK(hipMemcpyAsync(&last_tok, d_argmax_, sizeof(int), hipMemcpyDeviceToHost, stream_));
        HIP_CHECK(hipStreamSynchronize(stream_));
        return {last_tok};
    }
}

bool PuliEngine::export_teacher_dataset(const std::vector<int>& all_ids, const std::string& out_path, int seq_len) {
    if (seq_len <= 0 || seq_len > PULI_MAX_BATCH) seq_len = PULI_MAX_BATCH;
    const size_t n_seqs = all_ids.size() / (size_t)seq_len;
    if (n_seqs == 0) {
        std::fprintf(stderr, "export_teacher: need at least %d tokens (got %zu)\n", seq_len, all_ids.size());
        return false;
    }

    FILE* f = std::fopen(out_path.c_str(), "wb");
    if (!f) {
        std::fprintf(stderr, "export_teacher: cannot open %s for writing\n", out_path.c_str());
        return false;
    }

    static constexpr int TOPK = 8;
    struct TeaHdr {
        char     magic[8];
        uint32_t hidden_dim;
        uint32_t topk;
        uint32_t num_tokens;
        uint32_t seq_len;
    } hdr{};
    std::memcpy(hdr.magic, "PULITEA1", 8);
    hdr.hidden_dim = PuliConfig::HIDDEN;
    hdr.topk       = TOPK;
    hdr.num_tokens = (uint32_t)(n_seqs * (size_t)seq_len);
    hdr.seq_len    = (uint32_t)seq_len;
    std::fwrite(&hdr, sizeof(hdr), 1, f);

    std::vector<float>   h_norm((size_t)seq_len * PuliConfig::HIDDEN);
    std::vector<int32_t> h_tk_ids((size_t)seq_len * TOPK);
    std::vector<float>   h_tk_vals((size_t)seq_len * TOPK);
    std::vector<int8_t>  h_i8(PuliConfig::HIDDEN);

    auto f32_to_f16_u16 = [](float v) -> uint16_t {
        __half h = __float2half(v);
        uint16_t u;
        std::memcpy(&u, &h, sizeof(u));
        return u;
    };

    auto t0 = std::chrono::steady_clock::now();
    std::fprintf(stderr, "puli-780m: exporting %u teacher tokens (%zu seqs x %d) -> %s\n",
                 hdr.num_tokens, n_seqs, seq_len, out_path.c_str());

    for (size_t s = 0; s < n_seqs; ++s) {
        // Reset KV every 4 sequences (512 tokens) so teacher captures multi-chunk context!
        if ((s & 3ULL) == 0 || pos_ + seq_len > max_ctx_) {
            reset_kv();
        }
        const int* ids_ptr = all_ids.data() + s * (size_t)seq_len;
        (void)forward_batch(ids_ptr, seq_len, false, false, false);

        // Compute final RMSNorm for all seq_len tokens -> d_norm_
        puli_rmsnorm_batch_f32(d_x_, d_final_norm_, d_norm_, PuliConfig::HIDDEN, seq_len, PuliConfig::RMS_EPS, stream_);
        HIP_CHECK(hipMemcpyAsync(h_norm.data(), d_norm_, (size_t)seq_len * PuliConfig::HIDDEN * sizeof(float), hipMemcpyDeviceToHost, stream_));

        // Compute lm_head + softcapped top-8 logits in sub-chunks of 16 (d_logits_ holds 16 * VOCAB)
        for (int off = 0; off < seq_len; off += 16) {
            int sub = std::min(16, seq_len - off);
            const float* norm_sub = d_norm_ + (size_t)off * PuliConfig::HIDDEN;
            puli_mul_fwht512_q8_batch(norm_sub, head_.d, d_q8_, PuliConfig::HIDDEN, sub, stream_);
            puli_gemm_quad4_sdot4_batch(static_cast<const uint8_t*>(head_.q), head_.s, d_q8_, d_logits_, head_.M, head_.K, sub, stream_);
            puli_extract_topk_batch_f32(
                d_logits_, PuliConfig::VOCAB, sub, TOPK,
                PuliConfig::OUT_MULT, PuliConfig::SOFTCAP,
                d_sample_vals_, d_sample_ids_,
                d_spec_vals_, d_spec_ids_, stream_
            );
            HIP_CHECK(hipMemcpyAsync(h_tk_vals.data() + (size_t)off * TOPK, d_spec_vals_, (size_t)sub * TOPK * sizeof(float), hipMemcpyDeviceToHost, stream_));
            HIP_CHECK(hipMemcpyAsync(h_tk_ids.data()  + (size_t)off * TOPK, d_spec_ids_,  (size_t)sub * TOPK * sizeof(int),   hipMemcpyDeviceToHost, stream_));
            HIP_CHECK(hipStreamSynchronize(stream_));
        }

        // Write fixed-size 6,712-byte records
        for (int t = 0; t < seq_len; ++t) {
            const float* hp = h_norm.data() + (size_t)t * PuliConfig::HIDDEN;
            float amax = 0.0f;
            for (int c = 0; c < PuliConfig::HIDDEN; ++c) {
                float a = std::fabs(hp[c]);
                if (a > amax) amax = a;
            }
            float scale = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
            float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            for (int c = 0; c < PuliConfig::HIDDEN; ++c) {
                int q = (int)std::lrint(hp[c] * inv_s);
                if (q < -127) q = -127; else if (q > 127) q = 127;
                h_i8[c] = (int8_t)q;
            }

            int32_t tid_i32 = (int32_t)ids_ptr[t];
            uint16_t tk_f16[TOPK];
            for (int k = 0; k < TOPK; ++k) tk_f16[k] = f32_to_f16_u16(h_tk_vals[(size_t)t * TOPK + k]);
            uint16_t sc_f16 = f32_to_f16_u16(scale);
            uint16_t pad = 0;

            std::fwrite(&tid_i32, sizeof(int32_t), 1, f);
            std::fwrite(h_tk_ids.data() + (size_t)t * TOPK, sizeof(int32_t), TOPK, f);
            std::fwrite(tk_f16, sizeof(uint16_t), TOPK, f);
            std::fwrite(&sc_f16, sizeof(uint16_t), 1, f);
            std::fwrite(&pad, sizeof(uint16_t), 1, f);
            std::fwrite(h_i8.data(), sizeof(int8_t), PuliConfig::HIDDEN, f);
        }

        if ((s + 1) % 25 == 0 || s + 1 == n_seqs) {
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            size_t done_tok = (s + 1) * (size_t)seq_len;
            std::fprintf(stderr, "  exported %zu / %u tok (%.1f tok/s, %.1fs)\n",
                         done_tok, hdr.num_tokens, (double)done_tok / std::max(0.01, sec), sec);
        }
    }

    std::fclose(f);
    return true;
}

bool PuliEngine::export_eagle_vocab(const std::string& shortlist_ids_path, const std::string& out_vocab_path) {
    FILE* fi = std::fopen(shortlist_ids_path.c_str(), "rb");
    if (!fi) {
        std::fprintf(stderr, "export_eagle_vocab: cannot open %s\n", shortlist_ids_path.c_str());
        return false;
    }
    std::fseek(fi, 0, SEEK_END);
    long fsz = std::ftell(fi);
    std::fseek(fi, 0, SEEK_SET);
    if (fsz <= 0 || (fsz % (long)sizeof(int32_t)) != 0) {
        std::fprintf(stderr, "export_eagle_vocab: invalid shortlist file size %ld\n", fsz);
        std::fclose(fi);
        return false;
    }
    const uint32_t V = (uint32_t)(fsz / (long)sizeof(int32_t));
    std::vector<int32_t> short_ids(V);
    if (std::fread(short_ids.data(), sizeof(int32_t), V, fi) != V) {
        std::fclose(fi);
        return false;
    }
    std::fclose(fi);

    FILE* fo = std::fopen(out_vocab_path.c_str(), "wb");
    if (!fo) {
        std::fprintf(stderr, "export_eagle_vocab: cannot open %s for writing\n", out_vocab_path.c_str());
        return false;
    }

    struct VocHdr {
        char     magic[8];
        uint32_t hidden_dim;
        uint32_t short_vocab;
        uint32_t full_vocab;
    } hdr{};
    std::memcpy(hdr.magic, "PULIVOC2", 8);
    hdr.hidden_dim  = PuliConfig::HIDDEN;
    hdr.short_vocab = V;
    hdr.full_vocab  = PuliConfig::VOCAB;
    std::fwrite(&hdr, sizeof(hdr), 1, fo);
    std::fwrite(short_ids.data(), sizeof(int32_t), V, fo);

    // 1. Dump head_.d [6656] FP16
    std::vector<uint16_t> h_head_d(PuliConfig::HIDDEN);
    HIP_CHECK(hipMemcpy(h_head_d.data(), head_.d, PuliConfig::HIDDEN * sizeof(uint16_t), hipMemcpyDeviceToHost));
    std::fwrite(h_head_d.data(), sizeof(uint16_t), PuliConfig::HIDDEN, fo);

    // 2. Compute exact GPU puli_embed_tokens_batch_f32 for all V shortlist tokens -> INT8 + FP16 scale
    auto f32_to_f16_u16 = [](float v) -> uint16_t {
        __half h = __float2half(v);
        uint16_t u;
        std::memcpy(&u, &h, sizeof(u));
        return u;
    };
    std::vector<float>    h_emb_f32((size_t)PULI_MAX_BATCH * PuliConfig::HIDDEN);
    std::vector<int8_t>   emb_i8((size_t)V * PuliConfig::HIDDEN);
    std::vector<uint16_t> emb_sc(V);
    for (uint32_t off = 0; off < V; off += (uint32_t)PULI_MAX_BATCH) {
        int sub = (int)std::min((uint32_t)PULI_MAX_BATCH, V - off);
        HIP_CHECK(hipMemcpyAsync(d_token_, short_ids.data() + off, (size_t)sub * sizeof(int), hipMemcpyHostToDevice, stream_));
        puli_embed_tokens_batch_f32(d_emb_q_, d_emb_s_, d_emb_d_, d_token_, sub, d_x_, PuliConfig::RMS_EPS, stream_);
        HIP_CHECK(hipMemcpyAsync(h_emb_f32.data(), d_x_, (size_t)sub * PuliConfig::HIDDEN * sizeof(float), hipMemcpyDeviceToHost, stream_));
        HIP_CHECK(hipStreamSynchronize(stream_));
        for (int b = 0; b < sub; ++b) {
            const float* src = h_emb_f32.data() + (size_t)b * PuliConfig::HIDDEN;
            float amax = 0.0f;
            for (int c = 0; c < PuliConfig::HIDDEN; ++c) {
                float a = std::fabs(src[c]);
                if (a > amax) amax = a;
            }
            float scale = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
            float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            emb_sc[off + b] = f32_to_f16_u16(scale);
            int8_t* dst = emb_i8.data() + (size_t)(off + b) * PuliConfig::HIDDEN;
            for (int c = 0; c < PuliConfig::HIDDEN; ++c) {
                int q = (int)std::lrint(src[c] * inv_s);
                if (q < -127) q = -127; else if (q > 127) q = 127;
                dst[c] = (int8_t)q;
            }
        }
    }
    std::fwrite(emb_i8.data(), sizeof(int8_t), emb_i8.size(), fo);
    std::fwrite(emb_sc.data(), sizeof(uint16_t), emb_sc.size(), fo);

    // 3. Copy exact raw Quad4 rows of head_.q [V, 3328] and head_.s [V, 104] from GPU
    constexpr size_t HQ_ROW = PuliConfig::HIDDEN / 2;   // 3328 bytes
    constexpr size_t HS_ROW = PuliConfig::HIDDEN / 64;  // 104 uint16
    std::vector<uint8_t>  all_hq((size_t)PuliConfig::VOCAB * HQ_ROW);
    std::vector<uint16_t> all_hs((size_t)PuliConfig::VOCAB * HS_ROW);
    HIP_CHECK(hipMemcpy(all_hq.data(), head_.q, all_hq.size(), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(all_hs.data(), head_.s, all_hs.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));

    std::vector<uint8_t>  sub_hq((size_t)V * HQ_ROW);
    std::vector<uint16_t> sub_hs((size_t)V * HS_ROW);
    for (uint32_t i = 0; i < V; ++i) {
        int tid = short_ids[i];
        if (tid < 0 || tid >= PuliConfig::VOCAB) tid = 0;
        std::memcpy(sub_hq.data() + (size_t)i * HQ_ROW, all_hq.data() + (size_t)tid * HQ_ROW, HQ_ROW);
        std::memcpy(sub_hs.data() + (size_t)i * HS_ROW, all_hs.data() + (size_t)tid * HS_ROW, HS_ROW * sizeof(uint16_t));
    }
    std::fwrite(sub_hq.data(), 1, sub_hq.size(), fo);
    std::fwrite(sub_hs.data(), sizeof(uint16_t), sub_hs.size(), fo);
    std::fclose(fo);

    std::fprintf(stderr, "puli-780m: exported PULIVOC2 frozen embed+lm_head slice (%u tokens) -> %s\n",
                 V, out_vocab_path.c_str());
    return true;
}

void PuliEngine::get_logits(std::vector<float>& out_logits) {
    out_logits.resize(PuliConfig::VOCAB);
    HIP_CHECK(hipMemcpy(out_logits.data(), d_logits_, PuliConfig::VOCAB * sizeof(float), hipMemcpyDeviceToHost));
}

void PuliEngine::profile_breakdown() {
    auto time_ms = [&](auto&& fn) -> double {
        hipEvent_t e0, e1;
        HIP_CHECK(hipEventCreate(&e0));
        HIP_CHECK(hipEventCreate(&e1));
        HIP_CHECK(hipEventRecord(e0, stream_));
        fn();
        HIP_CHECK(hipEventRecord(e1, stream_));
        HIP_CHECK(hipEventSynchronize(e1));
        float ms = 0.0f;
        HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
        (void)hipEventDestroy(e0);
        (void)hipEventDestroy(e1);
        return (double)ms;
    };

    // Warmup
    reset_kv();
    (void)forward_token(1, true);

    auto prof_decode = [&](int test_pos) {
        int tok = 1;
        HIP_CHECK(hipMemcpy(d_token_, &tok, sizeof(int), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_pos_, &test_pos, sizeof(int), hipMemcpyHostToDevice));
        HIP_CHECK(hipStreamSynchronize(stream_));

        double t_emb = time_ms([&]() {
            puli_embed_token_f32(d_emb_q_, d_emb_s_, d_emb_d_, d_token_, d_x_, PuliConfig::RMS_EPS, stream_);
        });
        double t_norm = 0, t_fwht = 0, t_tern = 0, t_quad = 0, t_qk = 0, t_attn = 0;

        for (int i = 0; i < PuliConfig::NUM_LAYERS; ++i) {
            const auto& L = layers_[i];
            bool sliding = PuliConfig::is_sliding(i);
            int swin = sliding ? (h2o_kv_ ? cache_cap_[i] : PuliConfig::SLIDING_WIN) : 0;

            t_norm += time_ms([&]() {
                puli_centered_rmsnorm_f32(d_x_, L.input_norm, d_norm_, PuliConfig::HIDDEN, PuliConfig::RMS_EPS, stream_);
            });
            t_fwht += time_ms([&]() { puli_mul_fwht512_q8(d_norm_, L.q_proj.d, d_q8_, PuliConfig::HIDDEN, stream_); });
            t_tern += time_ms([&]() { puli_gemv_ternary_sdot4(L.q_proj.blk, L.q_proj.s, L.q_proj.r, d_q8_, d_q_, L.q_proj.M, L.q_proj.K, stream_); });
            t_fwht += time_ms([&]() { puli_mul_fwht512_q8(d_norm_, L.k_proj.d, d_q8_, PuliConfig::HIDDEN, stream_); });
            t_quad += time_ms([&]() { puli_gemv_quad4_sdot4(static_cast<const uint8_t*>(L.k_proj.q), L.k_proj.s, d_q8_, d_k_, L.k_proj.M, L.k_proj.K, stream_); });
            t_fwht += time_ms([&]() { puli_mul_fwht512_q8(d_norm_, L.v_proj.d, d_q8_, PuliConfig::HIDDEN, stream_); });
            if (L.v_proj.is_int8) {
                t_quad += time_ms([&]() { puli_gemv_int8_sdot4(static_cast<const int8_t*>(L.v_proj.q), L.v_proj.s, d_q8_, d_v_, L.v_proj.M, L.v_proj.K, stream_); });
            } else {
                t_quad += time_ms([&]() { puli_gemv_quad4_sdot4(static_cast<const uint8_t*>(L.v_proj.q), L.v_proj.s, d_q8_, d_v_, L.v_proj.M, L.v_proj.K, stream_); });
            }
            t_fwht += time_ms([&]() { puli_mul_fwht512_q8(d_norm_, L.attn_gate.d, d_q8_, PuliConfig::HIDDEN, stream_); });
            t_tern += time_ms([&]() { puli_gemv_ternary_sdot4(L.attn_gate.blk, L.attn_gate.s, L.attn_gate.r, d_q8_, d_agate_, L.attn_gate.M, L.attn_gate.K, stream_); });
            t_qk += time_ms([&]() {
                if (int8_kv_) puli_qk_norm_rope_kv_write_i8(d_q_, d_k_, d_v_, d_k_cache_i8_[i], d_v_cache_i8_[i], d_k_scale_[i], d_v_scale_[i], d_pos_, cache_cap_[i], sliding ? 1 : 0, PuliConfig::QK_SCALE, PuliConfig::RMS_EPS, stream_);
                else          puli_qk_norm_rope_kv_write(d_q_, d_k_, d_v_, d_k_cache_[i], d_v_cache_[i], d_h2o_scores_[i], d_pos_, cache_cap_[i], sliding ? 1 : 0, PuliConfig::QK_SCALE, PuliConfig::RMS_EPS, stream_);
            });
            t_attn += time_ms([&]() {
                if (int8_kv_) puli_gqa_attn_decode_gated_i8(d_q_, d_k_cache_i8_[i], d_v_cache_i8_[i], d_k_scale_[i], d_v_scale_[i], d_agate_, d_attn_, d_attn_split_o_, d_attn_split_ml_, d_pos_, cache_cap_[i], swin, stream_);
                else          puli_gqa_attn_decode_gated(d_q_, d_k_cache_[i], d_v_cache_[i], d_h2o_scores_[i], d_agate_, d_attn_, d_attn_split_o_, d_attn_split_ml_, d_pos_, cache_cap_[i], swin, stream_);
            });
            t_fwht += time_ms([&]() { puli_mul_fwht512_q8(d_attn_, L.o_proj.d, d_q8_, PuliConfig::Q_DIM, stream_); });
            t_tern += time_ms([&]() { puli_gemv_ternary_sdot4(L.o_proj.blk, L.o_proj.s, L.o_proj.r, d_q8_, d_branch_, L.o_proj.M, L.o_proj.K, stream_); });
            t_norm += time_ms([&]() {
                puli_centered_rmsnorm_res_add_f32(d_x_, d_branch_, L.post_attn_norm, PuliConfig::HIDDEN, PuliConfig::POST_EPS, stream_);
                puli_centered_rmsnorm_f32(d_x_, L.pre_ffn_norm, d_norm_, PuliConfig::HIDDEN, PuliConfig::RMS_EPS, stream_);
            });
            t_fwht += time_ms([&]() { puli_mul_fwht512_q8(d_norm_, L.mlp_gate.d, d_q8_, PuliConfig::HIDDEN, stream_); });
            t_tern += time_ms([&]() { puli_gemv_ternary_sdot4(L.mlp_gate.blk, L.mlp_gate.s, L.mlp_gate.r, d_q8_, d_mgate_, L.mlp_gate.M, L.mlp_gate.K, stream_); });
            t_fwht += time_ms([&]() { puli_mul_fwht512_q8(d_norm_, L.mlp_up.d, d_q8_, PuliConfig::HIDDEN, stream_); });
            t_tern += time_ms([&]() { puli_gemv_ternary_sdot4_silu_mul(L.mlp_up.blk, L.mlp_up.s, L.mlp_up.r, d_q8_, d_mgate_, L.mlp_up.M, L.mlp_up.K, stream_); });
            t_fwht += time_ms([&]() { puli_mul_fwht512_q8(d_mgate_, L.mlp_down.d, d_q8_, PuliConfig::INTER, stream_); });
            t_tern += time_ms([&]() { puli_gemv_ternary_sdot4(L.mlp_down.blk, L.mlp_down.s, L.mlp_down.r, d_q8_, d_branch_, L.mlp_down.M, L.mlp_down.K, stream_); });
            t_norm += time_ms([&]() {
                puli_centered_rmsnorm_res_add_f32(d_x_, d_branch_, L.post_ffn_norm, PuliConfig::HIDDEN, PuliConfig::POST_EPS, stream_);
            });
        }
        double t_head = time_ms([&]() {
            puli_rmsnorm_f32(d_x_, d_final_norm_, d_norm_, PuliConfig::HIDDEN, PuliConfig::RMS_EPS, stream_);
            puli_mul_fwht512_q8(d_norm_, head_.d, d_q8_, PuliConfig::HIDDEN, stream_);
            puli_gemv_quad4_sdot4(static_cast<const uint8_t*>(head_.q), head_.s, d_q8_, d_logits_, head_.M, head_.K, stream_);
            puli_argmax_f32(d_logits_, PuliConfig::VOCAB, d_argmax_, d_sample_vals_, d_sample_ids_, stream_);
        });
        double tot = t_emb + t_norm + t_fwht + t_tern + t_quad + t_qk + t_attn + t_head;
        std::fprintf(stderr,
            "=== PROFILE B=1 (pos=%d) | sum=%.2f ms (%.2f tok/s) ===\n"
            "  Ternary GEMV : %6.2f ms (%4.1f%%)\n"
            "  lm_head      : %6.2f ms (%4.1f%%)\n"
            "  FWHT+Q8      : %6.2f ms (%4.1f%%)\n"
            "  GQA Attn     : %6.2f ms (%4.1f%%)\n"
            "  Quad4/Int8   : %6.2f ms (%4.1f%%)\n"
            "  RMSNorm      : %6.2f ms (%4.1f%%)\n"
            "  QK+RoPE+KV   : %6.2f ms (%4.1f%%)\n"
            "  Embed        : %6.2f ms (%4.1f%%)\n",
            test_pos, tot, 1000.0 / tot,
            t_tern, 100.0 * t_tern / tot,
            t_head, 100.0 * t_head / tot,
            t_fwht, 100.0 * t_fwht / tot,
            t_attn, 100.0 * t_attn / tot,
            t_quad, 100.0 * t_quad / tot,
            t_norm, 100.0 * t_norm / tot,
            t_qk,   100.0 * t_qk   / tot,
            t_emb,  100.0 * t_emb  / tot);
    };

    prof_decode(128);
    prof_decode(2048);

    // Profile prefill batch B = PULI_MAX_BATCH
    int B = PULI_MAX_BATCH;
    std::vector<int> toks(B, 1);
    HIP_CHECK(hipMemcpy(d_token_, toks.data(), (size_t)B * sizeof(int), hipMemcpyHostToDevice));
    HIP_CHECK(hipStreamSynchronize(stream_));

    double t_emb = time_ms([&]() {
        puli_embed_tokens_batch_f32(d_emb_q_, d_emb_s_, d_emb_d_, d_token_, B, d_x_, PuliConfig::RMS_EPS, stream_);
    });
    double t_norm = 0, t_fwht = 0, t_tern = 0, t_quad = 0, t_qk = 0, t_attn = 0, t_silu = 0;
    int pos_base = 256;
    const size_t q8_128_stride = (size_t)(PuliConfig::HIDDEN >> 7) * B;
    Q8Blk128* d_q8_128 = reinterpret_cast<Q8Blk128*>(d_q8_);
    t_norm += time_ms([&]() {
        puli_centered_rmsnorm_batch_f32(d_x_, layers_[0].input_norm, d_norm_, PuliConfig::HIDDEN, B, PuliConfig::RMS_EPS, stream_);
    });
    for (int i = 0; i < PuliConfig::NUM_LAYERS; ++i) {
        const auto& L = layers_[i];
        bool sliding = PuliConfig::is_sliding(i);
        int swin = sliding ? (h2o_kv_ ? cache_cap_[i] : PuliConfig::SLIDING_WIN) : 0;

        t_fwht += time_ms([&]() { puli_mul_fwht512_q8_128_batch_x2(d_norm_, L.q_proj.d, L.attn_gate.d, d_q8_128, d_q8_128 + q8_128_stride, PuliConfig::HIDDEN, B, stream_); });
        t_tern += time_ms([&]() { puli_gemm_ternary_wmma128_batch(L.q_proj.blk, L.q_proj.s, L.q_proj.r, d_q8_128, d_q_, L.q_proj.M, L.q_proj.K, B, stream_); });
        t_tern += time_ms([&]() { puli_gemm_ternary_wmma128_batch(L.attn_gate.blk, L.attn_gate.s, L.attn_gate.r, d_q8_128 + q8_128_stride, d_agate_, L.attn_gate.M, L.attn_gate.K, B, stream_); });
        t_fwht += time_ms([&]() { puli_mul_fwht512_q8_batch(d_norm_, L.k_proj.d, d_q8_, PuliConfig::HIDDEN, B, stream_); });
        t_quad += time_ms([&]() { puli_gemm_quad4_sdot4_batch(static_cast<const uint8_t*>(L.k_proj.q), L.k_proj.s, d_q8_, d_k_, L.k_proj.M, L.k_proj.K, B, stream_); });
        t_fwht += time_ms([&]() { puli_mul_fwht512_q8_batch(d_norm_, L.v_proj.d, d_q8_, PuliConfig::HIDDEN, B, stream_); });
        if (L.v_proj.is_int8) {
            t_quad += time_ms([&]() { puli_gemm_int8_sdot4_batch(static_cast<const int8_t*>(L.v_proj.q), L.v_proj.s, d_q8_, d_v_, L.v_proj.M, L.v_proj.K, B, stream_); });
        } else {
            t_quad += time_ms([&]() { puli_gemm_quad4_sdot4_batch(static_cast<const uint8_t*>(L.v_proj.q), L.v_proj.s, d_q8_, d_v_, L.v_proj.M, L.v_proj.K, B, stream_); });
        }
        t_qk += time_ms([&]() {
            if (int8_kv_) puli_qk_norm_rope_kv_write_batch_i8(d_q_, d_k_, d_v_, d_k_cache_i8_[i], d_v_cache_i8_[i], d_k_scale_[i], d_v_scale_[i], pos_base, B, cache_cap_[i], sliding ? 1 : 0, PuliConfig::QK_SCALE, PuliConfig::RMS_EPS, stream_);
            else          puli_qk_norm_rope_kv_write_batch(d_q_, d_k_, d_v_, d_k_cache_[i], d_v_cache_[i], d_h2o_scores_[i], pos_base, B, cache_cap_[i], sliding ? 1 : 0, PuliConfig::QK_SCALE, PuliConfig::RMS_EPS, stream_);
        });
        t_attn += time_ms([&]() {
            if (int8_kv_) puli_gqa_attn_causal_batch_gated_i8(d_q_, d_k_cache_i8_[i], d_v_cache_i8_[i], d_k_scale_[i], d_v_scale_[i], d_agate_, d_attn_, pos_base, B, cache_cap_[i], swin, stream_);
            else          puli_gqa_attn_causal_batch_gated(d_q_, d_k_cache_[i], d_v_cache_[i], d_h2o_scores_[i], d_agate_, d_attn_, pos_base, B, cache_cap_[i], swin, stream_);
        });
        t_fwht += time_ms([&]() { puli_mul_fwht512_q8_128_batch(d_attn_, L.o_proj.d, d_q8_128, PuliConfig::Q_DIM, B, stream_); });
        t_tern += time_ms([&]() { puli_gemm_ternary_wmma128_batch(L.o_proj.blk, L.o_proj.s, L.o_proj.r, d_q8_128, d_branch_, L.o_proj.M, L.o_proj.K, B, stream_); });
        t_norm += time_ms([&]() {
            puli_res_add_and_next_rmsnorm_batch_f32(d_x_, d_branch_, L.post_attn_norm, L.pre_ffn_norm, d_norm_, PuliConfig::HIDDEN, B, PuliConfig::POST_EPS, PuliConfig::RMS_EPS, stream_);
        });
        t_fwht += time_ms([&]() { puli_mul_fwht512_q8_128_batch_x2(d_norm_, L.mlp_gate.d, L.mlp_up.d, d_q8_128, d_q8_128 + q8_128_stride, PuliConfig::HIDDEN, B, stream_); });
        t_tern += time_ms([&]() { puli_gemm_ternary_wmma128_batch(L.mlp_gate.blk, L.mlp_gate.s, L.mlp_gate.r, d_q8_128, d_mgate_, L.mlp_gate.M, L.mlp_gate.K, B, stream_); });
        t_tern += time_ms([&]() { puli_gemm_ternary_wmma128_batch_silu_mul(L.mlp_up.blk, L.mlp_up.s, L.mlp_up.r, d_q8_128 + q8_128_stride, d_mgate_, L.mlp_up.M, L.mlp_up.K, B, stream_); });
        t_fwht += time_ms([&]() { puli_mul_fwht512_q8_128_batch(d_mgate_, L.mlp_down.d, d_q8_128, PuliConfig::INTER, B, stream_); });
        t_tern += time_ms([&]() { puli_gemm_ternary_wmma128_batch(L.mlp_down.blk, L.mlp_down.s, L.mlp_down.r, d_q8_128, d_branch_, L.mlp_down.M, L.mlp_down.K, B, stream_); });
        t_norm += time_ms([&]() {
            if (i + 1 < PuliConfig::NUM_LAYERS)
                puli_res_add_and_next_rmsnorm_batch_f32(d_x_, d_branch_, L.post_ffn_norm, layers_[i + 1].input_norm, d_norm_, PuliConfig::HIDDEN, B, PuliConfig::POST_EPS, PuliConfig::RMS_EPS, stream_);
            else
                puli_centered_rmsnorm_res_add_batch_f32(d_x_, d_branch_, L.post_ffn_norm, PuliConfig::HIDDEN, B, PuliConfig::POST_EPS, stream_);
        });
    }
    double tot = t_emb + t_norm + t_fwht + t_tern + t_quad + t_qk + t_attn + t_silu;
    std::fprintf(stderr,
        "=== PROFILE PREFILL B=%d (pos_base=%d) | sum=%.2f ms (%.1f tok/s) ===\n"
        "  Ternary GEMM : %6.2f ms (%4.1f%%)\n"
        "  FWHT+Q8      : %6.2f ms (%4.1f%%)\n"
        "  GQA Attn     : %6.2f ms (%4.1f%%)\n"
        "  Quad4/Int8   : %6.2f ms (%4.1f%%)\n"
        "  RMSNorm      : %6.2f ms (%4.1f%%)\n"
        "  SiLU         : %6.2f ms (%4.1f%%)\n"
        "  QK+RoPE+KV   : %6.2f ms (%4.1f%%)\n"
        "  Embed        : %6.2f ms (%4.1f%%)\n",
        B, pos_base, tot, B * 1000.0 / tot,
        t_tern, 100.0 * t_tern / tot,
        t_fwht, 100.0 * t_fwht / tot,
        t_attn, 100.0 * t_attn / tot,
        t_quad, 100.0 * t_quad / tot,
        t_norm, 100.0 * t_norm / tot,
        t_silu, 100.0 * t_silu / tot,
        t_qk,   100.0 * t_qk   / tot,
        t_emb,  100.0 * t_emb  / tot);

    // Pass 21: End-to-end unsynced VERIFY sweep (B=1 graph vs B=2,3,4 sdot4_2row vs B=5,8 WMMA128<1>)
    {
        pos_ = 128; (void)forward_token(1, true, true); // warmup
        pos_ = 128;
        auto t1_0 = std::chrono::steady_clock::now();
        (void)forward_token(1, true, true);
        double b1_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1_0).count();
        std::fprintf(stderr, "=== VERIFY SWEEP: B= 1 (HIP Graph) = %6.2f ms (%6.2f ms/tok) ===\n", b1_ms, b1_ms);
        for (int vb : {2, 3, 4, 5, 8}) {
            std::vector<int> vtoks(vb, 1);
            pos_ = 128; (void)forward_batch(vtoks.data(), vb, true, true, false); // warmup
            pos_ = 128;
            auto tv0 = std::chrono::steady_clock::now();
            (void)forward_batch(vtoks.data(), vb, true, true, false);
            double vms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
            std::fprintf(stderr, "=== VERIFY SWEEP: B=%2d (%s) = %6.2f ms (%6.2f ms/tok, %.2fx B=1) ===\n",
                         vb, (vb <= 4 ? "sdot4_2r" : "WMMA128 "), vms, vms / vb, vms / b1_ms);
        }
    }
}

int PuliEngine::sample_from_logits(const GenerateParams& params, uint64_t& rng, const std::vector<int>* recent_gen) {
    // xorshift64*
    rng ^= rng >> 12;
    rng ^= rng << 25;
    rng ^= rng >> 27;
    double u = (double)(rng * 0x2545F4914F6CDD1DULL) / (double)UINT64_MAX;

    const bool has_penalty = recent_gen && !recent_gen->empty() &&
                             (params.presence_penalty != 0.0f || params.repetition_penalty != 1.0f);

    // Pass 11/18: GPU Top-K / Top-P sampling fast path (4B D2H without penalty; 512B D2H with penalty!)
    if (params.top_k >= 1 && params.top_k <= PULI_SAMPLE_MAX_K) {
        if (!has_penalty) {
            puli_sample_topk_topp_f32(
                d_logits_, PuliConfig::VOCAB, params.top_k,
                params.temperature, params.top_p,
                PuliConfig::OUT_MULT, PuliConfig::SOFTCAP, (float)u,
                d_sample_vals_, d_sample_ids_, d_argmax_, stream_
            );
            int out_tok = 0;
            HIP_CHECK(hipMemcpyAsync(&out_tok, d_argmax_, sizeof(int), hipMemcpyDeviceToHost, stream_));
            HIP_CHECK(hipStreamSynchronize(stream_));
            return out_tok;
        }
        const int K = params.top_k;
        puli_extract_topk_batch_f32(
            d_logits_, PuliConfig::VOCAB, 1, K,
            PuliConfig::OUT_MULT, PuliConfig::SOFTCAP,
            d_sample_vals_, d_sample_ids_,
            d_spec_vals_, d_spec_ids_, stream_
        );
        float h_vals[PULI_SAMPLE_MAX_K];
        int   h_ids[PULI_SAMPLE_MAX_K];
        HIP_CHECK(hipMemcpyAsync(h_vals, d_spec_vals_, (size_t)K * sizeof(float), hipMemcpyDeviceToHost, stream_));
        HIP_CHECK(hipMemcpyAsync(h_ids,  d_spec_ids_,  (size_t)K * sizeof(int),   hipMemcpyDeviceToHost, stream_));
        HIP_CHECK(hipStreamSynchronize(stream_));

        const size_t rstart = (recent_gen->size() > 256) ? (recent_gen->size() - 256) : 0;
        for (int k = 0; k < K; ++k) {
            int tid = h_ids[k];
            bool seen = false;
            for (size_t r = rstart; r < recent_gen->size(); ++r) {
                if ((*recent_gen)[r] == tid) { seen = true; break; }
            }
            if (seen) {
                if (params.repetition_penalty != 1.0f) {
                    h_vals[k] = (h_vals[k] > 0.0f) ? (h_vals[k] / params.repetition_penalty)
                                                   : (h_vals[k] * params.repetition_penalty);
                }
                if (params.presence_penalty != 0.0f) {
                    h_vals[k] -= params.presence_penalty;
                }
            }
        }
        // Re-sort top-K after penalty
        int order[PULI_SAMPLE_MAX_K];
        for (int k = 0; k < K; ++k) order[k] = k;
        std::sort(order, order + K, [&](int a, int b) { return h_vals[a] > h_vals[b]; });

        float max_l = h_vals[order[0]];
        float probs[PULI_SAMPLE_MAX_K];
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            probs[k] = std::exp((h_vals[order[k]] - max_l) / params.temperature);
            sum += probs[k];
        }
        float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
        float cum = 0.0f;
        int cut = K;
        for (int k = 0; k < K; ++k) {
            probs[k] *= inv_sum;
            cum += probs[k];
            if (cum >= params.top_p) { cut = k + 1; break; }
        }
        float r = (float)u * cum;
        float acc = 0.0f;
        for (int k = 0; k < cut; ++k) {
            acc += probs[k];
            if (r <= acc) return h_ids[order[k]];
        }
        return h_ids[order[0]];
    }

    get_logits(h_logits_);

    int k = std::min(params.top_k, PuliConfig::VOCAB);
    std::vector<int> idx(PuliConfig::VOCAB);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) {
        return h_logits_[a] > h_logits_[b];
    });

    // Apply Puli's exact output_multiplier + softcap (tanh(y * mult / cap) * cap) before temperature!
    auto softcap = [](float y) -> float {
        return std::tanh(y * (PuliConfig::OUT_MULT / PuliConfig::SOFTCAP)) * PuliConfig::SOFTCAP;
    };

    float max_l = softcap(h_logits_[idx[0]]);
    std::vector<float> probs(k);
    float sum = 0.0f;
    for (int i = 0; i < k; ++i) {
        float p = std::exp((softcap(h_logits_[idx[i]]) - max_l) / params.temperature);
        probs[i] = p;
        sum += p;
    }
    float cum = 0.0f;
    int cut = k;
    for (int i = 0; i < k; ++i) {
        probs[i] /= sum;
        cum += probs[i];
        if (cum >= params.top_p) { cut = i + 1; break; }
    }
    float r = (float)(u * cum);
    float acc = 0.0f;
    for (int i = 0; i < cut; ++i) {
        acc += probs[i];
        if (r <= acc) return idx[i];
    }
    return idx[0];
}

void PuliEngine::save_prefix_slot() {
    if (h2o_kv_ || cached_ids_.size() < 128) return;
    const int L = (int)cached_ids_.size();

    // Compute total bytes needed across all 52 layers
    size_t total_elems = 0, total_scales = 0;
    for (int i = 0; i < PuliConfig::NUM_LAYERS; ++i) {
        size_t n_slots = (size_t)std::min(L, cache_cap_[i]);
        total_elems  += n_slots * PuliConfig::KV_DIM * 2;
        total_scales += n_slots * PuliConfig::NUM_KV * 2;
    }
    size_t total_bytes = int8_kv_ ? (total_elems * sizeof(int8_t) + total_scales * sizeof(__half))
                                  : (total_elems * sizeof(__half));
    // Cap per-slot host RAM at 1024 MiB (fits full 32K INT8 KV = 845 MiB!)
    if (total_bytes > (1024ULL << 20)) return;

    // Reuse slot with identical token prefix or evict LRU
    int target = -1;
    for (int s = 0; s < (int)prefix_slots_.size(); ++s) {
        if (prefix_slots_[s].tokens == cached_ids_) {
            prefix_slots_[s].last_used = ++prefix_lru_tick_;
            return; // already saved identically
        }
    }
    if ((int)prefix_slots_.size() < MAX_PREFIX_SLOTS) {
        prefix_slots_.emplace_back();
        target = (int)prefix_slots_.size() - 1;
    } else {
        target = 0;
        for (int s = 1; s < (int)prefix_slots_.size(); ++s) {
            if (prefix_slots_[s].last_used < prefix_slots_[target].last_used) target = s;
        }
    }

    auto& slot = prefix_slots_[target];
    slot.tokens = cached_ids_;
    slot.last_used = ++prefix_lru_tick_;

    if (int8_kv_) {
        slot.kv_i8_host.resize(total_elems);
        slot.kv_sc_host.resize(total_scales);
        int8_t* dst = slot.kv_i8_host.data();
        __half* dsc = slot.kv_sc_host.data();
        for (int i = 0; i < PuliConfig::NUM_LAYERS; ++i) {
            size_t n_s   = (size_t)std::min(L, cache_cap_[i]);
            size_t elems = n_s * PuliConfig::KV_DIM;
            size_t scs   = n_s * PuliConfig::NUM_KV;
            HIP_CHECK(hipMemcpyAsync(dst, d_k_cache_i8_[i], elems * sizeof(int8_t), hipMemcpyDeviceToHost, stream_)); dst += elems;
            HIP_CHECK(hipMemcpyAsync(dst, d_v_cache_i8_[i], elems * sizeof(int8_t), hipMemcpyDeviceToHost, stream_)); dst += elems;
            HIP_CHECK(hipMemcpyAsync(dsc, d_k_scale_[i],    scs   * sizeof(__half), hipMemcpyDeviceToHost, stream_)); dsc += scs;
            HIP_CHECK(hipMemcpyAsync(dsc, d_v_scale_[i],    scs   * sizeof(__half), hipMemcpyDeviceToHost, stream_)); dsc += scs;
        }
    } else {
        slot.kv_host.resize(total_elems);
        __half* dst = slot.kv_host.data();
        for (int i = 0; i < PuliConfig::NUM_LAYERS; ++i) {
            size_t elems = (size_t)std::min(L, cache_cap_[i]) * PuliConfig::KV_DIM;
            HIP_CHECK(hipMemcpyAsync(dst, d_k_cache_[i], elems * sizeof(__half), hipMemcpyDeviceToHost, stream_)); dst += elems;
            HIP_CHECK(hipMemcpyAsync(dst, d_v_cache_[i], elems * sizeof(__half), hipMemcpyDeviceToHost, stream_)); dst += elems;
        }
    }
    HIP_CHECK(hipStreamSynchronize(stream_));
}

bool PuliEngine::restore_prefix_slot(int slot_idx, size_t keep_len) {
    if (slot_idx < 0 || slot_idx >= (int)prefix_slots_.size()) return false;
    auto& slot = prefix_slots_[slot_idx];
    const int L = (int)slot.tokens.size();
    const int K = (int)keep_len;
    if (int8_kv_) {
        const int8_t* src = slot.kv_i8_host.data();
        const __half* ssc = slot.kv_sc_host.data();
        for (int i = 0; i < PuliConfig::NUM_LAYERS; ++i) {
            size_t st_slots = (size_t)std::min(L, cache_cap_[i]);
            // If sliding ring buffer wrapped (L > cache_cap_[i]), restore the full ring!
            size_t cp_slots = (L > cache_cap_[i]) ? st_slots : (size_t)std::min(K, cache_cap_[i]);
            size_t st_e = st_slots * PuliConfig::KV_DIM;
            size_t cp_e = cp_slots * PuliConfig::KV_DIM;
            size_t st_s = st_slots * PuliConfig::NUM_KV;
            size_t cp_s = cp_slots * PuliConfig::NUM_KV;
            HIP_CHECK(hipMemcpyAsync(d_k_cache_i8_[i], src, cp_e * sizeof(int8_t), hipMemcpyHostToDevice, stream_)); src += st_e;
            HIP_CHECK(hipMemcpyAsync(d_v_cache_i8_[i], src, cp_e * sizeof(int8_t), hipMemcpyHostToDevice, stream_)); src += st_e;
            HIP_CHECK(hipMemcpyAsync(d_k_scale_[i],    ssc, cp_s * sizeof(__half), hipMemcpyHostToDevice, stream_)); ssc += st_s;
            HIP_CHECK(hipMemcpyAsync(d_v_scale_[i],    ssc, cp_s * sizeof(__half), hipMemcpyHostToDevice, stream_)); ssc += st_s;
        }
    } else {
        const __half* src = slot.kv_host.data();
        for (int i = 0; i < PuliConfig::NUM_LAYERS; ++i) {
            size_t st_slots = (size_t)std::min(L, cache_cap_[i]);
            size_t cp_slots = (L > cache_cap_[i]) ? st_slots : (size_t)std::min(K, cache_cap_[i]);
            size_t stored_elems = st_slots * PuliConfig::KV_DIM;
            size_t copy_elems   = cp_slots * PuliConfig::KV_DIM;
            HIP_CHECK(hipMemcpyAsync(d_k_cache_[i], src, copy_elems * sizeof(__half), hipMemcpyHostToDevice, stream_));
            src += stored_elems;
            HIP_CHECK(hipMemcpyAsync(d_v_cache_[i], src, copy_elems * sizeof(__half), hipMemcpyHostToDevice, stream_));
            src += stored_elems;
        }
    }
    HIP_CHECK(hipStreamSynchronize(stream_));
    slot.last_used = ++prefix_lru_tick_;
    pos_ = K;
    cached_ids_.assign(slot.tokens.begin(), slot.tokens.begin() + keep_len);
    return true;
}

// Pass 18/22: Graceful 32K Attention-Sink KV Compaction (modulo-4096 invariant for sliding rings!)
void PuliEngine::compact_kv_sink() {
    if (h2o_kv_ || max_ctx_ < 1024) return;
    constexpr int SINK = 64;
    constexpr int RING = PuliConfig::SLIDING_WIN * 2; // 4096
    // Drop a multiple of RING (4096) tokens when max_ctx_ > RING so sliding ring indices stay invariant!
    const int drop = (max_ctx_ > RING) ? RING : 512;
    if (pos_ <= SINK + drop) return;
    const int keep_tail = pos_ - SINK - drop;
    const int src_start = SINK + drop;
    const int step = drop;
    for (int i = 0; i < PuliConfig::NUM_LAYERS; ++i) {
        if (PuliConfig::is_sliding(i) && cache_cap_[i] == RING) continue; // modulo-4096 invariant!
        for (int off = 0; off < keep_tail; off += step) {
            int cnt = std::min(step, keep_tail - off);
            size_t dst_slot = (size_t)(SINK + off);
            size_t src_slot = (size_t)(src_start + off);
            if (int8_kv_) {
                size_t kb = (size_t)cnt * PuliConfig::KV_DIM * sizeof(int8_t);
                size_t sb = (size_t)cnt * PuliConfig::NUM_KV * sizeof(__half);
                HIP_CHECK(hipMemcpyAsync(d_k_cache_i8_[i] + dst_slot * PuliConfig::KV_DIM, d_k_cache_i8_[i] + src_slot * PuliConfig::KV_DIM, kb, hipMemcpyDeviceToDevice, stream_));
                HIP_CHECK(hipMemcpyAsync(d_v_cache_i8_[i] + dst_slot * PuliConfig::KV_DIM, d_v_cache_i8_[i] + src_slot * PuliConfig::KV_DIM, kb, hipMemcpyDeviceToDevice, stream_));
                HIP_CHECK(hipMemcpyAsync(d_k_scale_[i]    + dst_slot * PuliConfig::NUM_KV, d_k_scale_[i]    + src_slot * PuliConfig::NUM_KV, sb, hipMemcpyDeviceToDevice, stream_));
                HIP_CHECK(hipMemcpyAsync(d_v_scale_[i]    + dst_slot * PuliConfig::NUM_KV, d_v_scale_[i]    + src_slot * PuliConfig::NUM_KV, sb, hipMemcpyDeviceToDevice, stream_));
            } else {
                size_t kb = (size_t)cnt * PuliConfig::KV_DIM * sizeof(__half);
                HIP_CHECK(hipMemcpyAsync(d_k_cache_[i] + dst_slot * PuliConfig::KV_DIM, d_k_cache_[i] + src_slot * PuliConfig::KV_DIM, kb, hipMemcpyDeviceToDevice, stream_));
                HIP_CHECK(hipMemcpyAsync(d_v_cache_[i] + dst_slot * PuliConfig::KV_DIM, d_v_cache_[i] + src_slot * PuliConfig::KV_DIM, kb, hipMemcpyDeviceToDevice, stream_));
            }
        }
    }
    HIP_CHECK(hipStreamSynchronize(stream_));
    if ((int)cached_ids_.size() >= pos_) {
        std::vector<int> compacted;
        compacted.reserve(SINK + keep_tail);
        compacted.insert(compacted.end(), cached_ids_.begin(), cached_ids_.begin() + SINK);
        compacted.insert(compacted.end(), cached_ids_.begin() + src_start, cached_ids_.begin() + pos_);
        cached_ids_.swap(compacted);
    } else {
        cached_ids_.clear();
    }
    pos_ = SINK + keep_tail;
    std::fprintf(stderr, "puli-780m: 32K sink-compacted KV cache (%d -> %d tokens, kept %d sinks + %d tail)\n",
                 src_start + keep_tail, pos_, SINK, keep_tail);
}

// Pass 18: Disk-Backed KV Prefix Cache (~/.cache/puli-780m/kv_prefix_v1.bin)
struct DiskKvHeader {
    char     magic[8];
    uint32_t int8_kv;
    uint32_t max_ctx;
    uint32_t num_layers;
    uint32_t num_tokens;
    uint64_t kv_bytes;
    uint64_t sc_bytes;
};

void PuliEngine::enable_disk_kv_cache(bool enable, const std::string& path) {
    disk_kv_enabled_ = enable;
    if (!enable) return;
    if (!path.empty()) {
        disk_kv_path_ = path;
    } else {
        const char* home = std::getenv("HOME");
        std::string dir = (home ? std::string(home) : "/tmp") + "/.cache/puli-780m";
        (void)mkdir(((home ? std::string(home) : "/tmp") + "/.cache").c_str(), 0755);
        (void)mkdir(dir.c_str(), 0755);
        disk_kv_path_ = dir + "/kv_prefix_v1.bin";
    }
    (void)load_disk_kv_cache();
}

bool PuliEngine::save_disk_kv_cache() {
    if (!disk_kv_enabled_ || h2o_kv_ || disk_kv_path_.empty()) return false;
    // Snapshot active GPU KV into LRU slots first so we always persist the best prefix
    if (cached_ids_.size() >= 128) save_prefix_slot();
    if (prefix_slots_.empty()) return false;

    int best = -1;
    size_t best_len = 0;
    for (int s = 0; s < (int)prefix_slots_.size(); ++s) {
        size_t kv_b = int8_kv_ ? (prefix_slots_[s].kv_i8_host.size() * sizeof(int8_t) + prefix_slots_[s].kv_sc_host.size() * sizeof(__half))
                               : (prefix_slots_[s].kv_host.size() * sizeof(__half));
        if (kv_b <= (512ULL << 20) && prefix_slots_[s].tokens.size() > best_len) {
            best_len = prefix_slots_[s].tokens.size();
            best = s;
        }
    }
    if (best < 0 || best_len == disk_kv_saved_len_) return false;

    const auto& slot = prefix_slots_[best];
    DiskKvHeader hdr{};
    std::memcpy(hdr.magic, "PULIKV2\0", 8);
    hdr.int8_kv    = int8_kv_ ? 1u : 0u;
    hdr.max_ctx    = (uint32_t)max_ctx_;
    hdr.num_layers = (uint32_t)PuliConfig::NUM_LAYERS;
    hdr.num_tokens = (uint32_t)slot.tokens.size();
    hdr.kv_bytes   = int8_kv_ ? (uint64_t)(slot.kv_i8_host.size() * sizeof(int8_t))
                              : (uint64_t)(slot.kv_host.size() * sizeof(__half));
    hdr.sc_bytes   = int8_kv_ ? (uint64_t)(slot.kv_sc_host.size() * sizeof(__half)) : 0ULL;

    std::string tmp_path = disk_kv_path_ + ".tmp";
    FILE* f = std::fopen(tmp_path.c_str(), "wb");
    if (!f) return false;
    bool ok = (std::fwrite(&hdr, sizeof(hdr), 1, f) == 1) &&
              (std::fwrite(slot.tokens.data(), sizeof(int), slot.tokens.size(), f) == slot.tokens.size());
    if (ok && hdr.kv_bytes > 0) {
        const void* kv_ptr = int8_kv_ ? (const void*)slot.kv_i8_host.data() : (const void*)slot.kv_host.data();
        ok = (std::fwrite(kv_ptr, 1, (size_t)hdr.kv_bytes, f) == (size_t)hdr.kv_bytes);
    }
    if (ok && hdr.sc_bytes > 0) {
        ok = (std::fwrite(slot.kv_sc_host.data(), 1, (size_t)hdr.sc_bytes, f) == (size_t)hdr.sc_bytes);
    }
    std::fclose(f);
    if (!ok) { std::remove(tmp_path.c_str()); return false; }
    if (std::rename(tmp_path.c_str(), disk_kv_path_.c_str()) != 0) { std::remove(tmp_path.c_str()); return false; }

    disk_kv_saved_len_ = best_len;
    std::fprintf(stderr, "puli-780m: saved disk KV cache (%zu tokens, %.1f MiB -> %s)\n",
                 best_len, (double)(hdr.kv_bytes + hdr.sc_bytes) / (1024.0 * 1024.0), disk_kv_path_.c_str());
    return true;
}

bool PuliEngine::load_disk_kv_cache() {
    if (h2o_kv_ || disk_kv_path_.empty()) return false;
    FILE* f = std::fopen(disk_kv_path_.c_str(), "rb");
    if (!f) return false;

    auto t0 = std::chrono::steady_clock::now();
    DiskKvHeader hdr{};
    if (std::fread(&hdr, sizeof(hdr), 1, f) != 1 ||
        std::memcmp(hdr.magic, "PULIKV2\0", 8) != 0 ||
        hdr.int8_kv != (int8_kv_ ? 1u : 0u) ||
        hdr.num_layers != (uint32_t)PuliConfig::NUM_LAYERS ||
        hdr.num_tokens < 128 || (int)hdr.num_tokens > max_ctx_) {
        std::fclose(f);
        return false;
    }

    KvPrefixSlot slot;
    slot.tokens.resize(hdr.num_tokens);
    bool ok = (std::fread(slot.tokens.data(), sizeof(int), hdr.num_tokens, f) == hdr.num_tokens);
    if (ok && int8_kv_) {
        slot.kv_i8_host.resize((size_t)hdr.kv_bytes);
        slot.kv_sc_host.resize((size_t)(hdr.sc_bytes / sizeof(__half)));
        ok = (std::fread(slot.kv_i8_host.data(), 1, (size_t)hdr.kv_bytes, f) == (size_t)hdr.kv_bytes) &&
             (std::fread(slot.kv_sc_host.data(), 1, (size_t)hdr.sc_bytes, f) == (size_t)hdr.sc_bytes);
    } else if (ok) {
        slot.kv_host.resize((size_t)(hdr.kv_bytes / sizeof(__half)));
        ok = (std::fread(slot.kv_host.data(), 1, (size_t)hdr.kv_bytes, f) == (size_t)hdr.kv_bytes);
    }
    std::fclose(f);
    if (!ok) return false;

    slot.last_used = ++prefix_lru_tick_;
    prefix_slots_.clear();
    prefix_slots_.push_back(std::move(slot));
    disk_kv_saved_len_ = hdr.num_tokens;
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "puli-780m: loaded disk KV cache (%u tokens, %.1f MiB) in %.1f ms\n",
                 hdr.num_tokens, (double)(hdr.kv_bytes + hdr.sc_bytes) / (1024.0 * 1024.0), ms);
    return true;
}

GenerateStats PuliEngine::generate(
    const std::vector<int>& prompt_ids,
    const GenerateParams& params,
    const std::function<bool(int)>& on_token
) {
    GenerateStats st;
    if (prompt_ids.empty()) return st;
    st.prompt_tokens = (int)prompt_ids.size();

    // 1. Batched Prefill with Multi-Slot Host-RAM LRU KV Prefix Caching (FP16 linear max_ctx_ on all 52 layers!)
    const bool use_dflash = (drafter_ && drafter_->is_loaded() && params.speculative && params.temperature <= 0.0f);
    auto match_prefix = [&](const std::vector<int>& cached) -> size_t {
        if (cached.empty() || prompt_ids.size() <= 1) return 0;
        size_t max_k = std::min(cached.size(), prompt_ids.size() - 1);
        size_t k = 0;
        while (k < max_k && cached[k] == prompt_ids[k]) k++;
        // Pass 22: Sliding layers use 4096-slot ring (2048 window + 2048 rewind headroom).
        // If cached wrapped past 4096 and we rewind deeper than 2048 tokens, sliding slots were overwritten.
        constexpr size_t RING = (size_t)PuliConfig::SLIDING_WIN * 2;
        if (cached.size() > RING && (cached.size() - k) > (size_t)PuliConfig::SLIDING_WIN) return 0;
        return k;
    };

    size_t keep = 0;
    if (!h2o_kv_ && !use_dflash) {
        size_t keep_gpu = match_prefix(cached_ids_);
        int best_slot = -1;
        size_t best_slot_keep = 0;
        for (int s = 0; s < (int)prefix_slots_.size(); ++s) {
            size_t ks = match_prefix(prefix_slots_[s].tokens);
            if (ks > best_slot_keep) { best_slot_keep = ks; best_slot = s; }
        }

        if (best_slot >= 0 && best_slot_keep > keep_gpu + 64) {
            // Session switch! Protect best_slot as MRU before snapshotting active GPU KV
            prefix_slots_[best_slot].last_used = ++prefix_lru_tick_;
            save_prefix_slot();
            if (restore_prefix_slot(best_slot, best_slot_keep)) {
                keep = best_slot_keep;
            }
        } else if (keep_gpu > 0) {
            // If switching sessions that only share a short common header, snapshot active GPU KV first!
            if (cached_ids_.size() >= 128 && cached_ids_.size() > keep_gpu + 64) {
                save_prefix_slot();
            }
            pos_ = (int)keep_gpu;
            cached_ids_.resize(keep_gpu);
            keep = keep_gpu;
        } else {
            // New session: preserve previous session's KV in Host-RAM LRU before resetting
            save_prefix_slot();
            reset_kv();
        }
    } else {
        reset_kv();
    }
    st.cached_tokens = (int)keep;

    const bool use_eagle = (eagle_ && eagle_->is_loaded() && params.speculative);
    if (use_eagle) eagle_->reset_cache();
    const float* last_norm_ptr = d_norm_;

    auto tp0 = std::chrono::steady_clock::now();
    int tok = -1;
    size_t idx = keep;
    const size_t max_pf_chunk = use_dflash ? 16ULL : (size_t)PULI_MAX_BATCH;
    while (idx < prompt_ids.size()) {
        int chunk = (int)std::min(max_pf_chunk, prompt_ids.size() - idx);
        bool is_last = (idx + chunk == prompt_ids.size());
        auto res = forward_batch(prompt_ids.data() + idx, chunk, is_last, false, use_dflash);
        if (!h2o_kv_ && !use_dflash) {
            cached_ids_.insert(cached_ids_.end(), prompt_ids.begin() + idx, prompt_ids.begin() + idx + chunk);
        }
        if (use_dflash) {
            drafter_->ingest_context(d_taps_, chunk);
        }
        if (is_last && !res.empty()) {
            tok = res[0];
            // Pass 21: Ingest up to 64 prompt tokens into PuliEagleV2 KV cache (~5 ms once!)
            if (use_eagle && chunk >= 2) {
                int n_tail = std::min(chunk, 65);
                int start  = chunk - n_tail;
                puli_rmsnorm_batch_f32(
                    d_x_ + (size_t)start * PuliConfig::HIDDEN,
                    d_final_norm_, d_norm_, PuliConfig::HIDDEN, n_tail, PuliConfig::RMS_EPS, stream_
                );
                for (int t = 0; t < n_tail - 1; ++t) {
                    eagle_->ingest_step(
                        d_norm_ + (size_t)t * PuliConfig::HIDDEN,
                        prompt_ids[idx + (size_t)start + (size_t)t + 1],
                        d_emb_q_, d_emb_s_, d_emb_d_
                    );
                }
                last_norm_ptr = d_norm_ + (size_t)(n_tail - 1) * PuliConfig::HIDDEN;
            } else {
                last_norm_ptr = d_norm_;
            }
        }
        idx += chunk;
    }
    auto tp1 = std::chrono::steady_clock::now();
    st.prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
    // Pass 18: Auto-persist disk KV cache when a significant new prefix (>= 128 tokens) was computed
    if (disk_kv_enabled_ && !h2o_kv_ && !use_dflash &&
        cached_ids_.size() >= 128 &&
        (cached_ids_.size() >= disk_kv_saved_len_ + 128 || disk_kv_saved_len_ == 0)) {
        (void)save_disk_kv_cache();
    }

    // Pass 16 (Track 2B): O(1) LZ77 3-gram suffix hash index + longest-match (12..3-gram) + ATEM structural drafter (0 VRAM!)
    static constexpr uint32_t SPEC_HASH_BITS = 16;
    static constexpr uint32_t SPEC_HASH_SIZE = 1u << SPEC_HASH_BITS;
    auto hash3 = [](int a, int b, int c) -> uint32_t {
        uint32_t h = (uint32_t)a * 2654435761u ^ ((uint32_t)b * 2246822519u) ^ ((uint32_t)c * 3266489917u);
        return h >> (32 - SPEC_HASH_BITS);
    };
    std::vector<int>     history;
    std::vector<int32_t> prev_pos;
    std::vector<int32_t> head(SPEC_HASH_SIZE, -1);
    history.reserve(prompt_ids.size() + (size_t)params.max_tokens + 16);
    prev_pos.reserve(prompt_ids.size() + (size_t)params.max_tokens + 16);

    auto push_hist = [&](int t) {
        history.push_back(t);
        prev_pos.push_back(-1);
        const size_t n = history.size();
        if (n >= 3) {
            const size_t idx = n - 3;
            const uint32_t h = hash3(history[idx], history[idx + 1], history[idx + 2]);
            prev_pos[idx] = head[h];
            head[h] = (int32_t)idx;
        }
    };
    for (int t : prompt_ids) push_hist(t);

    auto find_ngram_draft = [&](int max_draft) -> std::vector<int> {
        const size_t n = history.size();
        if (n >= 4) {
            const int a = history[n - 3], b = history[n - 2], c = history[n - 1];
            const uint32_t h = hash3(a, b, c);
            int32_t best_p = -1;
            int best_len = 0;
            int hops = 0;
            for (int32_t p = head[h]; p >= 0 && hops < 32; p = prev_pos[p], ++hops) {
                if ((size_t)p + 3 >= n) continue; // skip self or no continuation
                if (history[p] != a || history[p + 1] != b || history[p + 2] != c) continue;
                int mlen = 3;
                while (mlen < 12 && (size_t)p >= (size_t)(mlen - 2) && n >= (size_t)(mlen + 1)) {
                    if (history[(size_t)p + 2 - mlen] != history[n - 1 - mlen]) break;
                    ++mlen;
                }
                if (mlen > best_len) {
                    best_len = mlen;
                    best_p = p;
                    if (best_len >= 12) break;
                }
            }
            if (best_p >= 0) {
                std::vector<int> draft;
                draft.reserve(max_draft);
                for (int d = 0; d < max_draft && (size_t)best_p + 3 + d < n; ++d) {
                    int cand = history[(size_t)best_p + 3 + d];
                    if (cand == 200001 || cand == 200008) break;
                    draft.push_back(cand);
                }
                if (!draft.empty()) return draft;
            }
        }
        // ATEM structural framing drafter: <|eom|> (200007) -> <|start|>assistant to=user<|message|>
        if (n >= 1 && history.back() == 200007 && max_draft >= 4) {
            static constexpr int ATEM_USER[6] = {200022, 140680, 328, 41, 1556, 200023};
            int cnt = std::min(max_draft, 6);
            return std::vector<int>(ATEM_USER, ATEM_USER + cnt);
        }
        return {};
    };

    int cur_max_d = 8; // Adaptive draft length controller (4..15)

    uint64_t rng = params.seed ? params.seed : 42;
    auto td0 = std::chrono::steady_clock::now();
    int step = 0;
    bool need_first_emit = true;
    std::vector<int> recent_gen;
    recent_gen.reserve((size_t)params.max_tokens);

    while (step < params.max_tokens) {
        if (need_first_emit) {
            need_first_emit = false;
            if (params.temperature > 0.0f) tok = sample_from_logits(params, rng, &recent_gen);
            if (tok == 200001 || tok == 200008) break;
            push_hist(tok);
            recent_gen.push_back(tok);
            st.generated_tokens++;
            step++;
            if (!on_token(tok)) break;
            continue;
        }

        // Path A: DFlash-2 neural diffusion speculative decoding (100% bit-exact greedy!)
        if (use_dflash && (params.max_tokens - step) >= 2) {
            int dlen = std::min(params.draft_len, std::min(DFlash2Config::BLOCK_SIZE - 1, params.max_tokens - step - 1));
            auto draft = drafter_->propose(
                tok, dlen,
                d_emb_q_, d_emb_s_, d_emb_d_,
                static_cast<const uint8_t*>(head_.q), head_.s, head_.d,
                d_logits_
            );
            if (!draft.empty()) {
                int saved_pos = pos_;
                int batch_ids[PULI_MAX_BATCH];
                batch_ids[0] = tok;
                int B = 1 + (int)draft.size();
                for (size_t d = 0; d < draft.size(); ++d) batch_ids[1 + d] = draft[d];

                st.spec_drafted += (int)draft.size();
                auto preds = forward_batch(batch_ids, B, true, true, true);

                int accepted = 0;
                bool stopped = false;
                for (int j = 0; j < B && step < params.max_tokens; ++j) {
                    int pt = preds[j];
                    if (pt == 200001 || pt == 200008) { stopped = true; break; }
                    push_hist(pt);
                    st.generated_tokens++;
                    step++;
                    tok = pt;
                    if (!on_token(pt)) { stopped = true; break; }

                    if (j < (int)draft.size() && pt == draft[j]) {
                        accepted++;
                        st.spec_accepted++;
                    } else {
                        pos_ = saved_pos + 1 + accepted;
                        break;
                    }
                }
                if (stopped) break;
                if (step < params.max_tokens) {
                    drafter_->ingest_context(d_taps_, 1 + accepted);
                }
                continue;
            }
        }

        // Path B: Pass 16-20 Speculative Decode (PuliMiniEagle ~3ms OR Zero-VRAM O(1) LZ77 + ATEM!)
        const bool has_penalty = (params.presence_penalty != 0.0f || params.repetition_penalty != 1.0f);
        const bool can_spec_sample = (params.temperature <= 0.0f) || (!has_penalty && params.top_k >= 1 && params.top_k <= PULI_SAMPLE_MAX_K);
        if (!use_dflash && params.speculative && can_spec_sample && (params.max_tokens - step) >= 2) {
            int rem = params.max_tokens - step - 1;
            int saved_eagle_pos = use_eagle ? eagle_->pos() : 0;
            // Pass 21: Hybrid LZ77/ATEM + PuliEagleV2! Always prefer 0-ms exact LZ77/ATEM hits first!
            std::vector<int> draft;
            bool drafted_by_eagle = false;
            if (use_eagle) {
                draft = find_ngram_draft(std::min(3, rem));
                if (!draft.empty()) {
                    // Sync current (last_norm_ptr, tok) into Eagle KV before forward_batch overwrites d_norm_!
                    eagle_->ingest_step(last_norm_ptr, tok, d_emb_q_, d_emb_s_, d_emb_d_);
                } else {
                    int max_d = std::min(std::min(params.draft_len, 8), rem);
                    draft = eagle_->propose(last_norm_ptr, tok, max_d,
                                            d_emb_q_, d_emb_s_, d_emb_d_,
                                            static_cast<const uint8_t*>(head_.q), head_.s, head_.d,
                                            params.eagle_thresh);
                    drafted_by_eagle = true;
                }
            } else {
                int max_d = std::min(cur_max_d, rem);
                draft = find_ngram_draft(max_d);
            }
            if (!draft.empty()) {
                int saved_pos = pos_;
                int batch_ids[16];
                batch_ids[0] = tok;
                int B = 1 + (int)draft.size();
                for (size_t d = 0; d < draft.size(); ++d) batch_ids[1 + d] = draft[d];

                st.spec_drafted += (int)draft.size();
                auto preds = forward_batch(batch_ids, B, true, true, false, params.temperature > 0.0f);

                int accepted = 0;
                bool stopped = false;

                if (params.temperature <= 0.0f) {
                    // 100% bit-exact greedy verify
                    for (int j = 0; j < B && step < params.max_tokens; ++j) {
                        int pt = preds[j];
                        if (pt == 200001 || pt == 200008) { stopped = true; break; }
                        push_hist(pt);
                        st.generated_tokens++;
                        step++;
                        tok = pt;
                        if (!on_token(pt)) { stopped = true; break; }

                        if (j < (int)draft.size() && pt == draft[j]) {
                            accepted++;
                            st.spec_accepted++;
                        } else {
                            pos_ = saved_pos + 1 + accepted;
                            break;
                        }
                    }
                } else {
                    // Exact Leviathan rejection sampling on GPU-extracted softcapped top-K (0 distribution bias!)
                    const int K = params.top_k;
                    puli_extract_topk_batch_f32(
                        d_logits_, PuliConfig::VOCAB, B, K,
                        PuliConfig::OUT_MULT, PuliConfig::SOFTCAP,
                        d_sample_vals_, d_sample_ids_,
                        d_spec_vals_, d_spec_ids_, stream_
                    );
                    float h_vals[16 * PULI_SAMPLE_MAX_K];
                    int   h_ids[16 * PULI_SAMPLE_MAX_K];
                    HIP_CHECK(hipMemcpyAsync(h_vals, d_spec_vals_, (size_t)B * K * sizeof(float), hipMemcpyDeviceToHost, stream_));
                    HIP_CHECK(hipMemcpyAsync(h_ids,  d_spec_ids_,  (size_t)B * K * sizeof(int),   hipMemcpyDeviceToHost, stream_));
                    HIP_CHECK(hipStreamSynchronize(stream_));

                    auto next_u = [&]() -> float {
                        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
                        return (float)((double)(rng * 0x2545F4914F6CDD1DULL) / (double)UINT64_MAX);
                    };

                    for (int j = 0; j < B && step < params.max_tokens; ++j) {
                        const float* vj = h_vals + j * K;
                        const int*   ij = h_ids  + j * K;
                        float probs[PULI_SAMPLE_MAX_K];
                        float max_l = vj[0];
                        float sum = 0.0f;
                        for (int k = 0; k < K; ++k) {
                            float p = std::exp((vj[k] - max_l) / params.temperature);
                            probs[k] = p;
                            sum += p;
                        }
                        float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
                        float cum = 0.0f;
                        int cut = K;
                        for (int k = 0; k < K; ++k) {
                            probs[k] *= inv_sum;
                            cum += probs[k];
                            if (cum >= params.top_p) { cut = k + 1; break; }
                        }
                        // Renormalize nucleus to sum=1
                        float inv_cum = (cum > 0.0f) ? (1.0f / cum) : 0.0f;
                        for (int k = 0; k < cut; ++k) probs[k] *= inv_cum;

                        if (j < (int)draft.size()) {
                            int d_tok = draft[j];
                            int d_idx = -1;
                            for (int k = 0; k < cut; ++k) {
                                if (ij[k] == d_tok) { d_idx = k; break; }
                            }
                            float p_d = (d_idx >= 0) ? probs[d_idx] : 0.0f;
                            if (next_u() < p_d) {
                                // Accept draft token!
                                if (d_tok == 200001 || d_tok == 200008) { stopped = true; break; }
                                push_hist(d_tok);
                                st.generated_tokens++;
                                step++;
                                tok = d_tok;
                                accepted++;
                                st.spec_accepted++;
                                if (!on_token(d_tok)) { stopped = true; break; }
                                continue;
                            } else {
                                // Reject: sample from exact residual distribution (zero out p_d, renormalize)
                                if (d_idx >= 0) probs[d_idx] = 0.0f;
                                float rsum = 0.0f;
                                for (int k = 0; k < cut; ++k) rsum += probs[k];
                                int bonus = ij[0];
                                if (rsum > 0.0f) {
                                    float r = next_u() * rsum;
                                    float acc = 0.0f;
                                    for (int k = 0; k < cut; ++k) {
                                        acc += probs[k];
                                        if (r <= acc) { bonus = ij[k]; break; }
                                    }
                                }
                                if (bonus == 200001 || bonus == 200008) { stopped = true; break; }
                                push_hist(bonus);
                                st.generated_tokens++;
                                step++;
                                tok = bonus;
                                pos_ = saved_pos + 1 + accepted;
                                if (!on_token(bonus)) { stopped = true; break; }
                                break;
                            }
                        } else {
                            // All draft tokens accepted: sample final bonus token from target distribution!
                            float r = next_u();
                            float acc = 0.0f;
                            int bonus = ij[0];
                            for (int k = 0; k < cut; ++k) {
                                acc += probs[k];
                                if (r <= acc) { bonus = ij[k]; break; }
                            }
                            if (bonus == 200001 || bonus == 200008) { stopped = true; break; }
                            push_hist(bonus);
                            st.generated_tokens++;
                            step++;
                            tok = bonus;
                            if (!on_token(bonus)) { stopped = true; break; }
                        }
                    }
                }
                // Update adaptive draft_len controller & zero-gap Eagle KV cache
                if (use_eagle) {
                    if (drafted_by_eagle) {
                        eagle_->rewind(saved_eagle_pos + 1 + accepted);
                        // If all draft tokens were accepted, ingest the final accepted token so Eagle KV has 0 gaps!
                        if (accepted == (int)draft.size() && accepted > 0) {
                            eagle_->ingest_step(
                                d_norm_ + (size_t)(accepted - 1) * PuliConfig::HIDDEN,
                                draft[accepted - 1], d_emb_q_, d_emb_s_, d_emb_d_
                            );
                        }
                    } else {
                        // LZ77/ATEM step: ingest all accepted draft tokens into Eagle KV (0 gaps!)
                        for (int c = 0; c < accepted; ++c) {
                            eagle_->ingest_step(
                                d_norm_ + (size_t)c * PuliConfig::HIDDEN,
                                draft[c], d_emb_q_, d_emb_s_, d_emb_d_
                            );
                        }
                    }
                    last_norm_ptr = d_norm_ + (size_t)accepted * PuliConfig::HIDDEN;
                } else if (accepted >= (int)draft.size() - 1 && (int)draft.size() >= 4) {
                    cur_max_d = std::min(15, cur_max_d + 3);
                } else if (accepted == 0) {
                    cur_max_d = std::max(4, cur_max_d - 2);
                } else if (accepted >= 2) {
                    cur_max_d = std::min(15, cur_max_d + 1);
                }
                if (!h2o_kv_) {
                    cached_ids_.resize(saved_pos);
                    for (int c = 0; c < 1 + accepted && c < B; ++c) cached_ids_.push_back(batch_ids[c]);
                }
                if (stopped) break;
                continue;
            }
        }

        // Standard fast static HIP Graph single-token decode (single sync on temp>0!)
        int in_tok = tok;
        if (params.temperature > 0.0f) {
            (void)forward_token(in_tok, true, false);
            tok = sample_from_logits(params, rng, &recent_gen);
        } else {
            tok = forward_token(in_tok, true, true);
        }
        last_norm_ptr = d_norm_;
        if (!h2o_kv_ && !use_dflash) cached_ids_.push_back(in_tok);
        if (tok == 200001 || tok == 200008) break;
        push_hist(tok);
        recent_gen.push_back(tok);
        st.generated_tokens++;
        step++;
        if (!on_token(tok)) break;
    }

    auto td1 = std::chrono::steady_clock::now();
    st.decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
    return st;
}
