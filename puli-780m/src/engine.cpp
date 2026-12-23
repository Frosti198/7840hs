#include "engine.hpp"
#include "kernels_puli.hpp"
#include "safetensors.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>

#define HIP_CHECK(call) do { \
    hipError_t err__ = (call); \
    if (err__ != hipSuccess) { \
        std::fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(err__), __FILE__, __LINE__); \
        std::abort(); \
    } \
} while (0)

PuliEngine::~PuliEngine() {
    if (exec_decode_)  (void)hipGraphExecDestroy(exec_decode_);
    if (graph_decode_) (void)hipGraphDestroy(graph_decode_);
    if (exec_prefill_) (void)hipGraphExecDestroy(exec_prefill_);
    if (graph_prefill_)(void)hipGraphDestroy(graph_prefill_);
    if (stream_)       (void)hipStreamDestroy(stream_);
    for (void* p : gpu_allocs_) {
        (void)hipFree(p);
    }
}

void* PuliEngine::gpu_alloc(size_t nbytes) {
    void* ptr = nullptr;
    HIP_CHECK(hipMalloc(&ptr, nbytes));
    gpu_allocs_.push_back(ptr);
    total_gpu_bytes_ += nbytes;
    return ptr;
}

void* PuliEngine::gpu_upload(const void* src, size_t nbytes) {
    void* ptr = gpu_alloc(nbytes);
    HIP_CHECK(hipMemcpy(ptr, src, nbytes, hipMemcpyHostToDevice));
    return ptr;
}

bool PuliEngine::load(const std::string& model_dir, int max_ctx, bool use_graph, bool h2o_kv, int h2o_slots) {
    auto t0 = std::chrono::steady_clock::now();
    max_ctx_ = max_ctx;
    use_graph_ = use_graph;
    h2o_kv_ = h2o_kv;
    h2o_slots_ = h2o_slots;
    kv_gpu_bytes_ = 0;

    HIP_CHECK(hipStreamCreate(&stream_));
    puli_init_luts();

    // 1. Load scales.st (all layer norms, .d vectors, and .s scales)
    SafeTensorsFile scales_st;
    if (!scales_st.open(model_dir + "/scales.st")) return false;

    // 2. Load embedding.st
    {
        SafeTensorsFile emb_st;
        if (!emb_st.open(model_dir + "/embedding.st")) return false;
        const std::string k = "model.language_model.embed_tokens.weight";
        d_emb_q_ = static_cast<uint8_t*>(gpu_upload(emb_st.data(k + ".q"), emb_st.info(k + ".q").nbytes));
        d_emb_s_ = static_cast<__half*>(gpu_upload(emb_st.data(k + ".s"), emb_st.info(k + ".s").nbytes));
        d_emb_d_ = static_cast<__half*>(gpu_upload(emb_st.data(k + ".d"), emb_st.info(k + ".d").nbytes));
    }

    // 3. Load head.st
    {
        SafeTensorsFile head_st;
        if (!head_st.open(model_dir + "/head.st")) return false;
        const std::string nk = "model.language_model.norm.weight";
        d_final_norm_ = static_cast<hip_bfloat16*>(gpu_upload(head_st.data(nk), head_st.info(nk).nbytes));

        const std::string hk = "lm_head.weight";
        head_.q = gpu_upload(head_st.data(hk + ".q"), head_st.info(hk + ".q").nbytes);
        head_.s = static_cast<__half*>(gpu_upload(head_st.data(hk + ".s"), head_st.info(hk + ".s").nbytes));
        head_.d = static_cast<__half*>(gpu_upload(head_st.data(hk + ".d"), head_st.info(hk + ".d").nbytes));
        head_.M = PuliConfig::VOCAB;
        head_.K = PuliConfig::HIDDEN;
        head_.is_int8 = false;
    }

    // Temporary reusable GPU buffer for 5-trit -> 2-bit repack (max size ~26.6 MB)
    uint8_t* d_repack_tmp = nullptr;
    HIP_CHECK(hipMalloc(&d_repack_tmp, 32 * 1024 * 1024));

    // 4. Load 52 layers
    for (int i = 0; i < PuliConfig::NUM_LAYERS; ++i) {
        char fname[64];
        std::snprintf(fname, sizeof(fname), "/layer-%02d.st", i);
        SafeTensorsFile lst;
        if (!lst.open(model_dir + fname)) { (void)hipFree(d_repack_tmp); return false; }

        std::string pfx = std::to_string(i) + ".";
        auto& L = layers_[i];

        auto load_norm = [&](const std::string& name) -> hip_bfloat16* {
            std::string sk = pfx + name + ".weight";
            return static_cast<hip_bfloat16*>(gpu_upload(scales_st.data(sk), scales_st.info(sk).nbytes));
        };
        L.input_norm     = load_norm("input_layernorm");
        L.post_attn_norm = load_norm("post_attention_layernorm");
        L.pre_ffn_norm   = load_norm("pre_feedforward_layernorm");
        L.post_ffn_norm  = load_norm("post_feedforward_layernorm");

        auto load_ternary = [&](const std::string& name, int M, int K) -> TernaryMat {
            TernaryMat tm;
            tm.M = M;
            tm.K = K;
            std::string lk = name + ".weight";
            std::string sk = pfx + lk;
            const auto& qi = lst.info(lk + ".q");
            HIP_CHECK(hipMemcpyAsync(d_repack_tmp, lst.data(lk + ".q"), qi.nbytes, hipMemcpyHostToDevice, stream_));
            size_t q2_bytes = (size_t)M * (size_t)(K >> 4) * sizeof(uint32_t);
            tm.q2 = static_cast<uint32_t*>(gpu_alloc(q2_bytes));
            puli_repack_ternary_5to2(d_repack_tmp, tm.q2, M, K, stream_);
            HIP_CHECK(hipStreamSynchronize(stream_));
            tm.g = static_cast<uint8_t*>(gpu_upload(lst.data(lk + ".g"), lst.info(lk + ".g").nbytes));
            tm.r = static_cast<__half*>(gpu_upload(lst.data(lk + ".r"), lst.info(lk + ".r").nbytes));
            tm.s = static_cast<uint8_t*>(gpu_upload(scales_st.data(sk + ".s"), scales_st.info(sk + ".s").nbytes));
            tm.d = static_cast<__half*>(gpu_upload(scales_st.data(sk + ".d"), scales_st.info(sk + ".d").nbytes));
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
            qm.q = gpu_upload(lst.data(lk + ".q"), qi.nbytes);
            qm.s = static_cast<__half*>(gpu_upload(scales_st.data(sk + ".s"), scales_st.info(sk + ".s").nbytes));
            qm.d = static_cast<__half*>(gpu_upload(scales_st.data(sk + ".d"), scales_st.info(sk + ".d").nbytes));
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

        // Allocate KV cache:
        // - sliding layers: ring buffer of 2048 (or h2o_slots if h2o_kv && h2o_slots < 2048)
        // - full layers: O(1) fixed h2o_slots (e.g. 512 = 6.5 MiB total!) when h2o_kv, else max_ctx
        if (PuliConfig::is_sliding(i)) {
            cache_cap_[i] = h2o_kv_ ? std::min(PuliConfig::SLIDING_WIN, h2o_slots_) : PuliConfig::SLIDING_WIN;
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
        size_t kv_bytes = (size_t)cache_cap_[i] * PuliConfig::KV_DIM * sizeof(__half);
        d_k_cache_[i] = static_cast<__half*>(gpu_alloc(kv_bytes));
        d_v_cache_[i] = static_cast<__half*>(gpu_alloc(kv_bytes));
        kv_gpu_bytes_ += kv_bytes * 2;
    }

    // Free temporary repack buffer
    HIP_CHECK(hipFree(d_repack_tmp));

    // 5. Scratch buffers
    d_x_      = static_cast<float*>(gpu_alloc(PuliConfig::HIDDEN * sizeof(float)));
    d_norm_   = static_cast<float*>(gpu_alloc(PuliConfig::HIDDEN * sizeof(float)));
    d_rot_    = static_cast<float*>(gpu_alloc(PuliConfig::INTER  * sizeof(float)));
    d_q8_     = static_cast<Q8Blk16*>(gpu_alloc((PuliConfig::INTER / 16) * sizeof(Q8Blk16)));
    d_q_      = static_cast<float*>(gpu_alloc(PuliConfig::Q_DIM  * sizeof(float)));
    d_k_      = static_cast<float*>(gpu_alloc(PuliConfig::KV_DIM * sizeof(float)));
    d_v_      = static_cast<float*>(gpu_alloc(PuliConfig::KV_DIM * sizeof(float)));
    d_agate_  = static_cast<float*>(gpu_alloc(PuliConfig::Q_DIM  * sizeof(float)));
    d_attn_   = static_cast<float*>(gpu_alloc(PuliConfig::Q_DIM  * sizeof(float)));
    d_branch_ = static_cast<float*>(gpu_alloc(PuliConfig::HIDDEN * sizeof(float)));
    d_mgate_  = static_cast<float*>(gpu_alloc(PuliConfig::INTER  * sizeof(float)));
    d_mup_    = static_cast<float*>(gpu_alloc(PuliConfig::INTER  * sizeof(float)));
    d_logits_ = static_cast<float*>(gpu_alloc(PuliConfig::VOCAB  * sizeof(float)));

    d_token_  = static_cast<int*>(gpu_alloc(sizeof(int)));
    d_pos_    = static_cast<int*>(gpu_alloc(sizeof(int)));
    d_argmax_ = static_cast<int*>(gpu_alloc(sizeof(int)));

    if (use_graph_) {
        build_graphs();
    }

    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::fprintf(stderr, "puli-780m: loaded 52 layers (%.2f GiB GPU, KV=%.2f MiB [%s], graph=%s) in %.2f s\n",
                 (double)total_gpu_bytes_ / (1024.0 * 1024.0 * 1024.0),
                 (double)kv_gpu_bytes_ / (1024.0 * 1024.0),
                 h2o_kv_ ? "O(1) H2O" : "FP16",
                 use_graph_ ? "ON" : "OFF", ms / 1000.0);
    return true;
}

void PuliEngine::reset_kv() {
    pos_ = 0;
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

    // 2. 52 Transformer layers
    for (int i = 0; i < PuliConfig::NUM_LAYERS; ++i) {
        const auto& L = layers_[i];
        bool sliding = PuliConfig::is_sliding(i);

        // input_layernorm -> d_norm_
        puli_centered_rmsnorm_f32(d_x_, L.input_norm, d_norm_, PuliConfig::HIDDEN, PuliConfig::RMS_EPS, stream);

        // q_proj (RDNA3 sudot4!)
        puli_mul_fwht512_q8(d_norm_, L.q_proj.d, d_q8_, PuliConfig::HIDDEN, stream);
        puli_gemv_ternary_sdot4(L.q_proj.q2, L.q_proj.s, L.q_proj.g, L.q_proj.r, d_q8_, d_q_, L.q_proj.M, L.q_proj.K, stream);

        // k_proj (RDNA3 sudot4!)
        puli_mul_fwht512_q8(d_norm_, L.k_proj.d, d_q8_, PuliConfig::HIDDEN, stream);
        puli_gemv_quad4_sdot4(static_cast<const uint8_t*>(L.k_proj.q), L.k_proj.s, d_q8_, d_k_, L.k_proj.M, L.k_proj.K, stream);

        // v_proj (quad4 sudot4 or protected int8)
        if (L.v_proj.is_int8) {
            puli_mul_fwht512_f32(d_norm_, L.v_proj.d, d_rot_, PuliConfig::HIDDEN, stream);
            puli_gemv_int8_f32(static_cast<const int8_t*>(L.v_proj.q), L.v_proj.s, d_rot_, d_v_, L.v_proj.M, L.v_proj.K, stream);
        } else {
            puli_mul_fwht512_q8(d_norm_, L.v_proj.d, d_q8_, PuliConfig::HIDDEN, stream);
            puli_gemv_quad4_sdot4(static_cast<const uint8_t*>(L.v_proj.q), L.v_proj.s, d_q8_, d_v_, L.v_proj.M, L.v_proj.K, stream);
        }

        // attn gate_proj (RDNA3 sudot4!)
        puli_mul_fwht512_q8(d_norm_, L.attn_gate.d, d_q8_, PuliConfig::HIDDEN, stream);
        puli_gemv_ternary_sdot4(L.attn_gate.q2, L.attn_gate.s, L.attn_gate.g, L.attn_gate.r, d_q8_, d_agate_, L.attn_gate.M, L.attn_gate.K, stream);

        // QK-Norm + qk_scale + RoPE (if sliding) + write K,V to cache
        puli_qk_norm_rope_kv_write(
            d_q_, d_k_, d_v_,
            d_k_cache_[i], d_v_cache_[i], d_h2o_scores_[i],
            d_pos_, cache_cap_[i], sliding ? 1 : 0,
            PuliConfig::QK_SCALE, PuliConfig::RMS_EPS, stream
        );

        // GQA 32:2 Attention + sigmoid(gate) -> d_attn_
        puli_gqa_attn_decode_gated(
            d_q_, d_k_cache_[i], d_v_cache_[i], d_h2o_scores_[i],
            d_agate_, d_attn_,
            d_pos_, cache_cap_[i], sliding ? cache_cap_[i] : 0, stream
        );

        // o_proj -> d_branch_ (RDNA3 sudot4!)
        puli_mul_fwht512_q8(d_attn_, L.o_proj.d, d_q8_, PuliConfig::Q_DIM, stream);
        puli_gemv_ternary_sdot4(L.o_proj.q2, L.o_proj.s, L.o_proj.g, L.o_proj.r, d_q8_, d_branch_, L.o_proj.M, L.o_proj.K, stream);

        // x += post_attention_layernorm(branch)
        puli_centered_rmsnorm_res_add_f32(d_x_, d_branch_, L.post_attn_norm, PuliConfig::HIDDEN, PuliConfig::POST_EPS, stream);

        // pre_feedforward_layernorm -> d_norm_
        puli_centered_rmsnorm_f32(d_x_, L.pre_ffn_norm, d_norm_, PuliConfig::HIDDEN, PuliConfig::RMS_EPS, stream);

        // mlp.gate_proj -> d_mgate_ (RDNA3 sudot4!)
        puli_mul_fwht512_q8(d_norm_, L.mlp_gate.d, d_q8_, PuliConfig::HIDDEN, stream);
        puli_gemv_ternary_sdot4(L.mlp_gate.q2, L.mlp_gate.s, L.mlp_gate.g, L.mlp_gate.r, d_q8_, d_mgate_, L.mlp_gate.M, L.mlp_gate.K, stream);

        // mlp.up_proj -> d_mup_ (RDNA3 sudot4!)
        puli_mul_fwht512_q8(d_norm_, L.mlp_up.d, d_q8_, PuliConfig::HIDDEN, stream);
        puli_gemv_ternary_sdot4(L.mlp_up.q2, L.mlp_up.s, L.mlp_up.g, L.mlp_up.r, d_q8_, d_mup_, L.mlp_up.M, L.mlp_up.K, stream);

        // SiLU(gate) * up -> d_mgate_
        puli_silu_mul_f32(d_mgate_, d_mup_, d_mgate_, PuliConfig::INTER, stream);

        // mlp.down_proj -> d_branch_ (RDNA3 sudot4!)
        puli_mul_fwht512_q8(d_mgate_, L.mlp_down.d, d_q8_, PuliConfig::INTER, stream);
        puli_gemv_ternary_sdot4(L.mlp_down.q2, L.mlp_down.s, L.mlp_down.g, L.mlp_down.r, d_q8_, d_branch_, L.mlp_down.M, L.mlp_down.K, stream);

        // x += post_feedforward_layernorm(branch)
        puli_centered_rmsnorm_res_add_f32(d_x_, d_branch_, L.post_ffn_norm, PuliConfig::HIDDEN, PuliConfig::POST_EPS, stream);
    }

    if (compute_logits) {
        puli_rmsnorm_f32(d_x_, d_final_norm_, d_norm_, PuliConfig::HIDDEN, PuliConfig::RMS_EPS, stream);
        puli_mul_fwht512_q8(d_norm_, head_.d, d_q8_, PuliConfig::HIDDEN, stream);
        puli_gemv_quad4_sdot4(static_cast<const uint8_t*>(head_.q), head_.s, d_q8_, d_logits_, head_.M, head_.K, stream);
        puli_argmax_f32(d_logits_, PuliConfig::VOCAB, d_argmax_, stream);
    }
}

void PuliEngine::build_graphs() {
    int zero = 0;
    HIP_CHECK(hipMemcpy(d_token_, &zero, sizeof(int), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_pos_,   &zero, sizeof(int), hipMemcpyHostToDevice));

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
}

int PuliEngine::forward_token(int token_id, bool compute_logits) {
    if (!h2o_kv_ && pos_ >= max_ctx_) return 200001; // EOS (H2O mode supports infinite context!)
    int cur_pos = pos_;
    HIP_CHECK(hipMemcpyAsync(d_token_, &token_id, sizeof(int), hipMemcpyHostToDevice, stream_));
    HIP_CHECK(hipMemcpyAsync(d_pos_,   &cur_pos,  sizeof(int), hipMemcpyHostToDevice, stream_));

    if (use_graph_) {
        HIP_CHECK(hipGraphLaunch(compute_logits ? exec_decode_ : exec_prefill_, stream_));
    } else {
        emit_step_kernels(compute_logits, stream_);
    }

    pos_++;
    if (!compute_logits) {
        return -1;
    }

    int next_tok = 0;
    HIP_CHECK(hipMemcpyAsync(&next_tok, d_argmax_, sizeof(int), hipMemcpyDeviceToHost, stream_));
    HIP_CHECK(hipStreamSynchronize(stream_));
    return next_tok;
}

void PuliEngine::get_logits(std::vector<float>& out_logits) {
    out_logits.resize(PuliConfig::VOCAB);
    HIP_CHECK(hipMemcpy(out_logits.data(), d_logits_, PuliConfig::VOCAB * sizeof(float), hipMemcpyDeviceToHost));
}

int PuliEngine::sample_from_logits(const GenerateParams& params, uint64_t& rng) {
    get_logits(h_logits_);
    // xorshift64*
    rng ^= rng >> 12;
    rng ^= rng << 25;
    rng ^= rng >> 27;
    double u = (double)(rng * 0x2545F4914F6CDD1DULL) / (double)UINT64_MAX;

    int k = std::min(params.top_k, PuliConfig::VOCAB);
    std::vector<int> idx(PuliConfig::VOCAB);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) {
        return h_logits_[a] > h_logits_[b];
    });

    float max_l = h_logits_[idx[0]];
    std::vector<float> probs(k);
    float sum = 0.0f;
    for (int i = 0; i < k; ++i) {
        float p = std::exp((h_logits_[idx[i]] - max_l) / params.temperature);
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

GenerateStats PuliEngine::generate(
    const std::vector<int>& prompt_ids,
    const GenerateParams& params,
    const std::function<bool(int)>& on_token
) {
    GenerateStats st;
    if (prompt_ids.empty()) return st;
    st.prompt_tokens = (int)prompt_ids.size();

    auto tp0 = std::chrono::steady_clock::now();
    int tok = -1;
    for (size_t i = 0; i + 1 < prompt_ids.size(); ++i) {
        forward_token(prompt_ids[i], false);
    }
    tok = forward_token(prompt_ids.back(), true);
    auto tp1 = std::chrono::steady_clock::now();
    st.prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

    uint64_t rng = params.seed ? params.seed : 42;
    auto td0 = std::chrono::steady_clock::now();
    for (int step = 0; step < params.max_tokens; ++step) {
        if (step > 0) {
            tok = forward_token(tok, true);
        }
        if (params.temperature > 0.0f) {
            tok = sample_from_logits(params, rng);
        }
        if (tok == 200001 || tok == 200008) break; // <|end_of_text|> or <|eot|>
        st.generated_tokens++;
        if (!on_token(tok)) break;
    }
    auto td1 = std::chrono::steady_clock::now();
    st.decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
    return st;
}
