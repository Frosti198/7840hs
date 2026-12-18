/*
 * Native C23 LADSPA plugin for Fast-DPDFNet INT8 (Ceva DPDFNet optimized with Gemini 4 Carbon)
 * Zero Python in runtime, zero per-frame heap allocations, 10 ms hop @ 16 kHz (Vorbis 320-pt STFT).
 */
#define _POSIX_C_SOURCE 200809L

#include "ladspa.h"
#include <fftw3.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ORT_API_VERSION 17
#include "onnxruntime_c_api.h"

#define N_FFT       320
#define HOP         160
#define N_BINS      161
#define STATE_LEN   38256
#define RING_CAP    1024

#define PORT_INPUT  0
#define PORT_OUTPUT 1
#define PORT_MIX    2
#define NUM_PORTS   3

typedef struct {
    const OrtApi *api;
    OrtEnv *env;
    OrtSessionOptions *opts;
    OrtSession *session;
    OrtMemoryInfo *mem_info;

    OrtValue *val_spec_in;
    OrtValue *val_state_in;
    OrtValue *val_spec_out;
    OrtValue *val_state_out;

    fftwf_plan r2c_plan;
    fftwf_plan c2r_plan;

    float *fft_in;      /* [320] */
    fftwf_complex *spec_in;  /* [161] == float[161][2] */
    fftwf_complex *spec_out; /* [161] == float[161][2] */
    float *ifft_out;    /* [320] */

    float *state_a;     /* [38256] */
    float *state_b;     /* [38256] */
    bool state_flip;

    float vorbis_win[N_FFT];
    float synth_win[N_FFT];  /* vorbis_win / N_FFT */
    float stft_prev[HOP];
    float ola_tail[HOP];

    float in_buf[HOP];
    size_t in_fill;

    float out_ring[RING_CAP];
    size_t out_r;
    size_t out_w;
    size_t out_count;

    float *port_in;
    float *port_out;
    float *port_mix;
    bool ready;
} FastDpdfInst;

static void init_vorbis_window(float *win, float *synth) {
    const double pi = 3.14159265358979323846;
    for (int i = 0; i < N_FFT; ++i) {
        double s = sin(pi * ((double)i + 0.5) / (double)N_FFT);
        double w = sin(0.5 * pi * s * s);
        win[i] = (float)w;
        synth[i] = (float)(w / (double)N_FFT);
    }
}

static void ort_check(const OrtApi *api, OrtStatus *st) {
    if (st) {
        fprintf(stderr, "[fast-dpdfnet] ORT error: %s\n", api->GetErrorMessage(st));
        api->ReleaseStatus(st);
    }
}

static void process_hop(FastDpdfInst *inst) {
    /* 1. Assemble 320-sample windowed analysis frame: [prev 160 | new 160] */
    for (int i = 0; i < HOP; ++i) {
        inst->fft_in[i] = inst->stft_prev[i] * inst->vorbis_win[i];
        inst->fft_in[HOP + i] = inst->in_buf[i] * inst->vorbis_win[HOP + i];
    }
    memcpy(inst->stft_prev, inst->in_buf, sizeof(float) * HOP);

    /* 2. Forward RFFT (unnormalized, matches numpy.fft.rfft) */
    fftwf_execute(inst->r2c_plan);

    /* 3. Zero-alloc ONNX Runtime inference */
    const char *in_names[2]  = { "spec", "state_in" };
    const char *out_names[2] = { "spec_e", "state_out" };
    const OrtValue *inputs[2] = {
        inst->val_spec_in,
        inst->state_flip ? inst->val_state_out : inst->val_state_in
    };
    OrtValue *outputs[2] = {
        inst->val_spec_out,
        inst->state_flip ? inst->val_state_in : inst->val_state_out
    };

    OrtStatus *st = inst->api->Run(
        inst->session, NULL, in_names, inputs, 2, out_names, 2, outputs
    );
    if (st) {
        inst->api->ReleaseStatus(st);
        /* Fail-safe passthrough on error */
        for (int i = 0; i < HOP; ++i) {
            inst->out_ring[inst->out_w] = inst->in_buf[i];
            inst->out_w = (inst->out_w + 1) % RING_CAP;
            if (inst->out_count < RING_CAP) inst->out_count++;
        }
        return;
    }
    inst->state_flip = !inst->state_flip;

    /* 4. Inverse RFFT + Vorbis synthesis window + Overlap-Add */
    fftwf_execute(inst->c2r_plan);

    for (int i = 0; i < HOP; ++i) {
        float y = inst->ola_tail[i] + inst->ifft_out[i] * inst->synth_win[i];
        if (!isfinite(y)) y = 0.0f;
        if (y > 1.0f) y = 1.0f;
        else if (y < -1.0f) y = -1.0f;
        inst->out_ring[inst->out_w] = y;
        inst->out_w = (inst->out_w + 1) % RING_CAP;
        if (inst->out_count < RING_CAP) inst->out_count++;
    }
    for (int i = 0; i < HOP; ++i) {
        inst->ola_tail[i] = inst->ifft_out[HOP + i] * inst->synth_win[HOP + i];
    }
}

static LADSPA_Handle dpdf_instantiate(const LADSPA_Descriptor *desc, unsigned long sample_rate) {
    (void)desc;
    (void)sample_rate;
    FastDpdfInst *inst = calloc(1, sizeof(FastDpdfInst));
    if (!inst) return NULL;

    init_vorbis_window(inst->vorbis_win, inst->synth_win);

    inst->fft_in   = fftwf_alloc_real(N_FFT);
    inst->spec_in  = fftwf_alloc_complex(N_BINS);
    inst->spec_out = fftwf_alloc_complex(N_BINS);
    inst->ifft_out = fftwf_alloc_real(N_FFT);
    inst->state_a  = calloc(STATE_LEN, sizeof(float));
    inst->state_b  = calloc(STATE_LEN, sizeof(float));
    if (!inst->fft_in || !inst->spec_in || !inst->spec_out || !inst->ifft_out || !inst->state_a || !inst->state_b) {
        goto fail;
    }

    inst->r2c_plan = fftwf_plan_dft_r2c_1d(N_FFT, inst->fft_in, inst->spec_in, FFTW_ESTIMATE);
    inst->c2r_plan = fftwf_plan_dft_c2r_1d(N_FFT, inst->spec_out, inst->ifft_out, FFTW_ESTIMATE);

    inst->api = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    if (!inst->api) {
        fprintf(stderr, "[fast-dpdfnet] Failed to obtain ORT API v%d\n", ORT_API_VERSION);
        goto fail;
    }

    OrtStatus *st = inst->api->CreateEnv(ORT_LOGGING_LEVEL_ERROR, "fast_dpdfnet", &inst->env);
    if (st) { ort_check(inst->api, st); goto fail; }

    st = inst->api->CreateSessionOptions(&inst->opts);
    if (st) { ort_check(inst->api, st); goto fail; }
    ort_check(inst->api, inst->api->SetIntraOpNumThreads(inst->opts, 1));
    ort_check(inst->api, inst->api->SetInterOpNumThreads(inst->opts, 1));
    ort_check(inst->api, inst->api->SetSessionGraphOptimizationLevel(inst->opts, ORT_ENABLE_ALL));

    char model_path[512];
    const char *env_model = getenv("FAST_DPDFNET_MODEL");
    if (env_model && env_model[0]) {
        snprintf(model_path, sizeof(model_path), "%s", env_model);
    } else {
        const char *home = getenv("HOME");
        snprintf(model_path, sizeof(model_path), "%s/.local/share/fast-dpdfnet/dpdfnet_baseline_t1_qint8.onnx",
                 home ? home : "/tmp");
    }

    st = inst->api->CreateSession(inst->env, model_path, inst->opts, &inst->session);
    if (st) { ort_check(inst->api, st); goto fail; }

    st = inst->api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &inst->mem_info);
    if (st) { ort_check(inst->api, st); goto fail; }

    const int64_t spec_shape[4] = { 1, 1, N_BINS, 2 };
    const int64_t state_shape[1] = { STATE_LEN };

    st = inst->api->CreateTensorWithDataAsOrtValue(
        inst->mem_info, inst->spec_in, sizeof(float) * N_BINS * 2, spec_shape, 4,
        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &inst->val_spec_in);
    if (st) { ort_check(inst->api, st); goto fail; }

    st = inst->api->CreateTensorWithDataAsOrtValue(
        inst->mem_info, inst->spec_out, sizeof(float) * N_BINS * 2, spec_shape, 4,
        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &inst->val_spec_out);
    if (st) { ort_check(inst->api, st); goto fail; }

    st = inst->api->CreateTensorWithDataAsOrtValue(
        inst->mem_info, inst->state_a, sizeof(float) * STATE_LEN, state_shape, 1,
        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &inst->val_state_in);
    if (st) { ort_check(inst->api, st); goto fail; }

    st = inst->api->CreateTensorWithDataAsOrtValue(
        inst->mem_info, inst->state_b, sizeof(float) * STATE_LEN, state_shape, 1,
        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &inst->val_state_out);
    if (st) { ort_check(inst->api, st); goto fail; }

    inst->ready = true;
    return (LADSPA_Handle)inst;

fail:
    if (inst->val_spec_in)   inst->api->ReleaseValue(inst->val_spec_in);
    if (inst->val_spec_out)  inst->api->ReleaseValue(inst->val_spec_out);
    if (inst->val_state_in)  inst->api->ReleaseValue(inst->val_state_in);
    if (inst->val_state_out) inst->api->ReleaseValue(inst->val_state_out);
    if (inst->mem_info)      inst->api->ReleaseMemoryInfo(inst->mem_info);
    if (inst->session)       inst->api->ReleaseSession(inst->session);
    if (inst->opts)          inst->api->ReleaseSessionOptions(inst->opts);
    if (inst->env)           inst->api->ReleaseEnv(inst->env);
    if (inst->r2c_plan)      fftwf_destroy_plan(inst->r2c_plan);
    if (inst->c2r_plan)      fftwf_destroy_plan(inst->c2r_plan);
    fftwf_free(inst->fft_in);
    fftwf_free(inst->spec_in);
    fftwf_free(inst->spec_out);
    fftwf_free(inst->ifft_out);
    free(inst->state_a);
    free(inst->state_b);
    free(inst);
    return NULL;
}

static void dpdf_connect_port(LADSPA_Handle h, unsigned long port, LADSPA_Data *data) {
    FastDpdfInst *inst = (FastDpdfInst *)h;
    if (port == PORT_INPUT)       inst->port_in = data;
    else if (port == PORT_OUTPUT) inst->port_out = data;
    else if (port == PORT_MIX)    inst->port_mix = data;
}

static void dpdf_activate(LADSPA_Handle h) {
    FastDpdfInst *inst = (FastDpdfInst *)h;
    memset(inst->state_a, 0, sizeof(float) * STATE_LEN);
    memset(inst->state_b, 0, sizeof(float) * STATE_LEN);
    memset(inst->stft_prev, 0, sizeof(inst->stft_prev));
    memset(inst->ola_tail, 0, sizeof(inst->ola_tail));
    inst->state_flip = false;
    inst->in_fill = 0;
    inst->out_r = 0;
    inst->out_w = 0;
    inst->out_count = 0;
}

static void dpdf_run(LADSPA_Handle h, unsigned long n_samples) {
    FastDpdfInst *inst = (FastDpdfInst *)h;
    if (!inst->ready || !inst->port_in || !inst->port_out) return;

    float wet = inst->port_mix ? (*inst->port_mix * 0.01f) : 1.0f;
    if (wet < 0.0f) wet = 0.0f;
    if (wet > 1.0f) wet = 1.0f;
    float dry = 1.0f - wet;

    for (unsigned long i = 0; i < n_samples; ++i) {
        float x = inst->port_in[i];
        inst->in_buf[inst->in_fill++] = x;
        if (inst->in_fill == HOP) {
            process_hop(inst);
            inst->in_fill = 0;
        }
        float y = 0.0f;
        if (inst->out_count > 0) {
            y = inst->out_ring[inst->out_r];
            inst->out_r = (inst->out_r + 1) % RING_CAP;
            inst->out_count--;
        }
        inst->port_out[i] = y * wet + x * dry;
    }
}

static void dpdf_cleanup(LADSPA_Handle h) {
    FastDpdfInst *inst = (FastDpdfInst *)h;
    if (!inst) return;
    if (inst->api) {
        if (inst->val_spec_in)   inst->api->ReleaseValue(inst->val_spec_in);
        if (inst->val_spec_out)  inst->api->ReleaseValue(inst->val_spec_out);
        if (inst->val_state_in)  inst->api->ReleaseValue(inst->val_state_in);
        if (inst->val_state_out) inst->api->ReleaseValue(inst->val_state_out);
        if (inst->mem_info)      inst->api->ReleaseMemoryInfo(inst->mem_info);
        if (inst->session)       inst->api->ReleaseSession(inst->session);
        if (inst->opts)          inst->api->ReleaseSessionOptions(inst->opts);
        if (inst->env)           inst->api->ReleaseEnv(inst->env);
    }
    if (inst->r2c_plan) fftwf_destroy_plan(inst->r2c_plan);
    if (inst->c2r_plan) fftwf_destroy_plan(inst->c2r_plan);
    fftwf_free(inst->fft_in);
    fftwf_free(inst->spec_in);
    fftwf_free(inst->spec_out);
    fftwf_free(inst->ifft_out);
    free(inst->state_a);
    free(inst->state_b);
    free(inst);
}

static const LADSPA_PortDescriptor port_descs[NUM_PORTS] = {
    LADSPA_PORT_INPUT | LADSPA_PORT_AUDIO,
    LADSPA_PORT_OUTPUT | LADSPA_PORT_AUDIO,
    LADSPA_PORT_INPUT | LADSPA_PORT_CONTROL,
};

static const char *const port_names[NUM_PORTS] = {
    "Input",
    "Output",
    "Mix (%)",
};

static const LADSPA_PortRangeHint port_hints[NUM_PORTS] = {
    { 0, 0.0f, 0.0f },
    { 0, 0.0f, 0.0f },
    { LADSPA_HINT_BOUNDED_BELOW | LADSPA_HINT_BOUNDED_ABOVE | LADSPA_HINT_DEFAULT_MAXIMUM, 0.0f, 100.0f },
};

static const LADSPA_Descriptor plugin_desc = {
    .UniqueID = 9354101,
    .Label = "fast_dpdfnet_mono",
    .Properties = LADSPA_PROPERTY_HARD_RT_CAPABLE,
    .Name = "Fast-DPDFNet INT8 Noise Suppressor (Mono 16kHz)",
    .Maker = "Ceva DPDFNet + Fast-DPDFNet (Gemini 4 Carbon) / Native C23 LADSPA",
    .Copyright = "Apache-2.0",
    .PortCount = NUM_PORTS,
    .PortDescriptors = port_descs,
    .PortNames = port_names,
    .PortRangeHints = port_hints,
    .ImplementationData = NULL,
    .instantiate = dpdf_instantiate,
    .connect_port = dpdf_connect_port,
    .activate = dpdf_activate,
    .run = dpdf_run,
    .run_adding = NULL,
    .set_run_adding_gain = NULL,
    .deactivate = NULL,
    .cleanup = dpdf_cleanup,
};

const LADSPA_Descriptor *ladspa_descriptor(unsigned long index) {
    return (index == 0) ? &plugin_desc : NULL;
}
