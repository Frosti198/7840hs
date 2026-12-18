/*
 * jd10_hifi_ladspa.c (v2) — Native C23 + NASM ZMM Time-Skewed 8-Stage Pipelined
 * 64-bit Hi-Fi DSP LADSPA plugin for FiiO JD10 Type-C (AMD Zen 4 AVX-512)
 *
 * Steady-state audio blocks execute in hand-tuned x86-64 NASM AVX-512F/VL+FMA
 * (jd10_process_block_asm) running ALL 7 PEQ bands + BS2B 700 Hz LPF in parallel
 * inside a single 512-bit ZMM register per channel, with vrcp14pd NR limiter.
 * Zero heap allocations in RT run(), click-free 20 ms profile crossfade.
 */
#define _POSIX_C_SOURCE 200809L

#include "/home/erolox/Games/fast-dpdfnet-ladspa/include/ladspa.h"
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define PI 3.14159265358979323846
#define NUM_PEQ_BANDS 7
#define NUM_ZMM_LANES 8
#define ITD_MAX_SAMPLES 32

#define PORT_IN_L   0
#define PORT_IN_R   1
#define PORT_OUT_L  2
#define PORT_OUT_R  3
#define PORT_MODE   4
#define PORT_XFEED  5
#define NUM_PORTS   6

enum {
    MODE_STOCK = 0,
    MODE_HIFI  = 1,
    MODE_STAGE = 2,
    MODE_BASS  = 3,
    NUM_MODES  = 4
};

enum { F_PEAK = 0, F_LS = 1, F_HS = 2 };

typedef struct {
    int type;
    double freq;
    double gain_db;
    double q;
} BandSpec;

typedef struct {
    double preamp_db;
    double default_xfeed; /* 0.0 .. 1.0 */
    double itd_ms;
    int num_bands;
    BandSpec bands[NUM_PEQ_BANDS];
} ProfileSpec;

static const ProfileSpec PROFILES[NUM_MODES] = {
    [MODE_STOCK] = {
        .preamp_db = 0.0,
        .default_xfeed = 0.0,
        .itd_ms = 0.0,
        .num_bands = 0,
    },
    [MODE_HIFI] = {
        .preamp_db = -3.0,
        .default_xfeed = 0.35,
        .itd_ms = 0.14,
        .num_bands = 7,
        .bands = {
            { F_LS,   48.0,   2.2, 0.707 },
            { F_PEAK, 210.0, -2.4, 1.15  },
            { F_PEAK, 950.0,  0.8, 1.00  },
            { F_PEAK, 2400.0, 1.8, 1.35  },
            { F_PEAK, 4800.0, 1.0, 2.00  },
            { F_PEAK, 6800.0,-3.2, 2.60  },
            { F_HS,  12500.0, 1.6, 0.707 },
        },
    },
    [MODE_STAGE] = {
        .preamp_db = -3.5,
        .default_xfeed = 0.80,
        .itd_ms = 0.22,
        .num_bands = 7,
        .bands = {
            { F_LS,   52.0,   2.6, 0.707 },
            { F_PEAK, 220.0, -2.6, 1.10  },
            { F_PEAK, 1100.0, 0.6, 0.95  },
            { F_PEAK, 2700.0, 2.2, 1.40  },
            { F_PEAK, 6800.0,-3.5, 2.50  },
            { F_HS,  11500.0, 2.4, 0.707 },
            { F_PEAK, 4000.0, 1.0, 1.80  },
        },
    },
    [MODE_BASS] = {
        .preamp_db = -5.0,
        .default_xfeed = 0.30,
        .itd_ms = 0.12,
        .num_bands = 6,
        .bands = {
            { F_LS,   58.0,   4.8, 0.707 },
            { F_PEAK, 105.0,  1.6, 1.40  },
            { F_PEAK, 230.0, -2.8, 1.15  },
            { F_PEAK, 2500.0, 1.6, 1.30  },
            { F_PEAK, 6800.0,-2.8, 2.60  },
            { F_HS,  12000.0, 2.0, 0.707 },
        },
    },
};

/* SoA 64-byte aligned layout shared 1:1 with jd10_dsp_avx512.asm (v3) */
typedef struct __attribute__((aligned(64))) {
    double  b0[NUM_ZMM_LANES];            /*    0..63  (lanes 0..6 = PEQ, lane 7 = BS2B LPF) */
    double  b1[NUM_ZMM_LANES];            /*   64..127 */
    double  b2[NUM_ZMM_LANES];            /*  128..191 */
    double  a1[NUM_ZMM_LANES];            /*  192..255 */
    double  a2[NUM_ZMM_LANES];            /*  256..319 */
    double  z1_l[NUM_ZMM_LANES];          /*  320..383 */
    double  z2_l[NUM_ZMM_LANES];          /*  384..447 */
    double  pipe_l[NUM_ZMM_LANES];        /*  448..511 */
    double  z1_r[NUM_ZMM_LANES];          /*  512..575 */
    double  z2_r[NUM_ZMM_LANES];          /*  576..639 */
    double  pipe_r[NUM_ZMM_LANES];        /*  640..703 */
    double  itd_l[ITD_MAX_SAMPLES * 2];   /*  704..1215 (mirrored [0..31] & [32..63]) */
    double  itd_r[ITD_MAX_SAMPLES * 2];   /* 1216..1727 (mirrored [0..31] & [32..63]) */
    double  preamp_lin;                   /* 1728 */
    double  bleed_gain;                   /* 1736 */
    double  norm;                         /* 1744 */
    int32_t itd_idx;                      /* 1752 */
    int32_t itd_delay;                    /* 1756 */
    int32_t use_xfeed;                    /* 1760 */
    int32_t _pad[7];                      /* 1764..1791 -> total 1792B (28 * 64B) */
} Jd10AsmChain;

_Static_assert(offsetof(Jd10AsmChain, b0)         == 0,    "OFF_B0");
_Static_assert(offsetof(Jd10AsmChain, b1)         == 64,   "OFF_B1");
_Static_assert(offsetof(Jd10AsmChain, b2)         == 128,  "OFF_B2");
_Static_assert(offsetof(Jd10AsmChain, a1)         == 192,  "OFF_A1");
_Static_assert(offsetof(Jd10AsmChain, a2)         == 256,  "OFF_A2");
_Static_assert(offsetof(Jd10AsmChain, z1_l)       == 320,  "OFF_Z1_L");
_Static_assert(offsetof(Jd10AsmChain, z2_l)       == 384,  "OFF_Z2_L");
_Static_assert(offsetof(Jd10AsmChain, pipe_l)     == 448,  "OFF_PIPE_L");
_Static_assert(offsetof(Jd10AsmChain, z1_r)       == 512,  "OFF_Z1_R");
_Static_assert(offsetof(Jd10AsmChain, z2_r)       == 576,  "OFF_Z2_R");
_Static_assert(offsetof(Jd10AsmChain, pipe_r)     == 640,  "OFF_PIPE_R");
_Static_assert(offsetof(Jd10AsmChain, itd_l)      == 704,  "OFF_ITD_L");
_Static_assert(offsetof(Jd10AsmChain, itd_r)      == 1216, "OFF_ITD_R");
_Static_assert(offsetof(Jd10AsmChain, preamp_lin) == 1728, "OFF_PREAMP");
_Static_assert(offsetof(Jd10AsmChain, bleed_gain) == 1736, "OFF_BLEED");
_Static_assert(offsetof(Jd10AsmChain, norm)       == 1744, "OFF_NORM");
_Static_assert(offsetof(Jd10AsmChain, itd_idx)    == 1752, "OFF_ITD_IDX");
_Static_assert(offsetof(Jd10AsmChain, itd_delay)  == 1756, "OFF_ITD_DELAY");
_Static_assert(offsetof(Jd10AsmChain, use_xfeed)  == 1760, "OFF_USE_XFEED");
_Static_assert(sizeof(Jd10AsmChain)               == 1792, "SIZE_CHAIN");

extern void jd10_process_block_asm(Jd10AsmChain *c,
                                   const float *in_l, const float *in_r,
                                   float *out_l, float *out_r,
                                   size_t n_samples);

typedef struct __attribute__((aligned(64))) {
    Jd10AsmChain chains[NUM_MODES];

    double sr;
    int active_mode;
    int prev_mode;
    double xfade_pos;
    double xfade_step;

    LADSPA_Data *port_in_l;
    LADSPA_Data *port_in_r;
    LADSPA_Data *port_out_l;
    LADSPA_Data *port_out_r;
    LADSPA_Data *port_mode;
    LADSPA_Data *port_xfeed;
} Jd10Inst;

static void biquad_design(Jd10AsmChain *c, int lane, double sr, BandSpec s) {
    double w0 = 2.0 * PI * s.freq / sr;
    if (w0 > PI * 0.95) w0 = PI * 0.95;
    double cw = cos(w0);
    double sw = sin(w0);
    double A  = pow(10.0, s.gain_db / 40.0);
    double alpha = sw / (2.0 * s.q);

    double b0, b1, b2, a0, a1, a2;
    if (s.type == F_LS) {
        double sq = 2.0 * sqrt(A) * alpha;
        b0 =      A * ((A + 1.0) - (A - 1.0) * cw + sq);
        b1 = 2.0 * A * ((A - 1.0) - (A + 1.0) * cw);
        b2 =      A * ((A + 1.0) - (A - 1.0) * cw - sq);
        a0 =           (A + 1.0) + (A - 1.0) * cw + sq;
        a1 = -2.0 *   ((A - 1.0) + (A + 1.0) * cw);
        a2 =           (A + 1.0) + (A - 1.0) * cw - sq;
    } else if (s.type == F_HS) {
        double sq = 2.0 * sqrt(A) * alpha;
        b0 =      A * ((A + 1.0) + (A - 1.0) * cw + sq);
        b1 = -2.0 * A * ((A - 1.0) + (A + 1.0) * cw);
        b2 =      A * ((A + 1.0) + (A - 1.0) * cw - sq);
        a0 =           (A + 1.0) - (A - 1.0) * cw + sq;
        a1 =  2.0 *   ((A - 1.0) - (A + 1.0) * cw);
        a2 =           (A + 1.0) - (A - 1.0) * cw - sq;
    } else {
        b0 = 1.0 + alpha * A;
        b1 = -2.0 * cw;
        b2 = 1.0 - alpha * A;
        a0 = 1.0 + alpha / A;
        a1 = -2.0 * cw;
        a2 = 1.0 - alpha / A;
    }
    double inv_a0 = 1.0 / a0;
    c->b0[lane] = b0 * inv_a0;
    c->b1[lane] = b1 * inv_a0;
    c->b2[lane] = b2 * inv_a0;
    c->a1[lane] = a1 * inv_a0;
    c->a2[lane] = a2 * inv_a0;
}

static void init_chain(Jd10AsmChain *c, double sr, const ProfileSpec *p) {
    memset(c, 0, sizeof(*c));
    c->preamp_lin = pow(10.0, p->preamp_db / 20.0);
    for (int i = 0; i < NUM_PEQ_BANDS; ++i) {
        if (i < p->num_bands) {
            biquad_design(c, i, sr, p->bands[i]);
        } else {
            /* Identity passthrough for unused PEQ bands (e.g. band 6 in MODE_BASS) */
            c->b0[i] = 1.0;
        }
    }
    /* Lane 7 = BS2B 700 Hz 1-pole LPF as DF-II Transposed biquad:
     * y = lp_a0 * x + z1; z1 = 0 - (-lp_b1) * y = lp_b1 * y
     */
    double fc = 700.0;
    double x = exp(-2.0 * PI * fc / sr);
    c->b0[7] = 1.0 - x;
    c->b1[7] = 0.0;
    c->b2[7] = 0.0;
    c->a1[7] = -x;
    c->a2[7] = 0.0;

    int d = (int)llround(p->itd_ms * 0.001 * sr);
    if (d < 0) d = 0;
    if (d >= ITD_MAX_SAMPLES) d = ITD_MAX_SAMPLES - 1;
    c->itd_delay = d;
}

static inline void update_xfeed_params(Jd10AsmChain *c, double xfeed_amt) {
    if (xfeed_amt > 1e-4) {
        double bleed = 0.42 * xfeed_amt;
        c->bleed_gain = bleed;
        c->norm = 1.0 / (1.0 + 0.35 * bleed);
        c->use_xfeed = 1;
    } else {
        c->bleed_gain = 0.0;
        c->norm = 1.0;
        c->use_xfeed = 0;
    }
}

/* Scalar mirror of the 8-stage ZMM pipeline, used ONLY during 20 ms profile crossfade */
static inline void process_sample_xfade(Jd10AsmChain *c, int mode,
                                        double in_l, double in_r,
                                        double *out_l, double *out_r) {
    if (mode == MODE_STOCK) {
        *out_l = in_l;
        *out_r = in_r;
        return;
    }
    c->pipe_l[0] = in_l * c->preamp_lin;
    c->pipe_r[0] = in_r * c->preamp_lin;

    double yl[NUM_ZMM_LANES], yr[NUM_ZMM_LANES];
    for (int i = 0; i < NUM_ZMM_LANES; ++i) {
        double xl = c->pipe_l[i];
        yl[i] = c->b0[i] * xl + c->z1_l[i];
        c->z1_l[i] = c->b1[i] * xl - c->a1[i] * yl[i] + c->z2_l[i];
        c->z2_l[i] = c->b2[i] * xl - c->a2[i] * yl[i];

        double xr = c->pipe_r[i];
        yr[i] = c->b0[i] * xr + c->z1_r[i];
        c->z1_r[i] = c->b1[i] * xr - c->a1[i] * yr[i] + c->z2_r[i];
        c->z2_r[i] = c->b2[i] * xr - c->a2[i] * yr[i];
    }

    double dry_l = c->pipe_l[7];
    double dry_r = c->pipe_r[7];
    double lp_l  = yl[7];
    double lp_r  = yr[7];

    for (int i = 7; i >= 1; --i) {
        c->pipe_l[i] = yl[i - 1];
        c->pipe_r[i] = yr[i - 1];
    }

    if (c->use_xfeed) {
        c->itd_l[c->itd_idx] = lp_l;
        c->itd_l[c->itd_idx + ITD_MAX_SAMPLES] = lp_l;
        c->itd_r[c->itd_idx] = lp_r;
        c->itd_r[c->itd_idx + ITD_MAX_SAMPLES] = lp_r;
        int rd = (c->itd_idx - c->itd_delay) & (ITD_MAX_SAMPLES - 1);
        double bleed_to_l = c->itd_r[rd];
        double bleed_to_r = c->itd_l[rd];
        c->itd_idx = (c->itd_idx + 1) & (ITD_MAX_SAMPLES - 1);
        dry_l = (dry_l + c->bleed_gain * bleed_to_l) * c->norm;
        dry_r = (dry_r + c->bleed_gain * bleed_to_r) * c->norm;
    }

    *out_l = dry_l;
    *out_r = dry_r;
}

static inline double soft_limit_scalar(double x) {
    const double thresh = 0.89;
    const double knee = 0.076;
    double ax = fabs(x);
    if (ax <= thresh) return x;
    double over = (ax - thresh) / knee;
    double y = thresh + knee * tanh(over);
    return (x >= 0.0) ? y : -y;
}

static LADSPA_Handle jd10_instantiate(const LADSPA_Descriptor *desc, unsigned long sample_rate) {
    (void)desc;
    Jd10Inst *inst = NULL;
    if (posix_memalign((void **)&inst, 64, sizeof(Jd10Inst)) != 0 || !inst) return NULL;
    memset(inst, 0, sizeof(Jd10Inst));
    inst->sr = (sample_rate > 8000) ? (double)sample_rate : 48000.0;
    inst->active_mode = MODE_HIFI;
    inst->prev_mode = MODE_HIFI;
    inst->xfade_pos = 1.0;
    inst->xfade_step = 1.0 / (0.020 * inst->sr);

    for (int m = 0; m < NUM_MODES; ++m) {
        init_chain(&inst->chains[m], inst->sr, &PROFILES[m]);
    }
    return (LADSPA_Handle)inst;
}

static void jd10_connect_port(LADSPA_Handle h, unsigned long port, LADSPA_Data *data) {
    Jd10Inst *inst = (Jd10Inst *)h;
    switch (port) {
        case PORT_IN_L:  inst->port_in_l  = data; break;
        case PORT_IN_R:  inst->port_in_r  = data; break;
        case PORT_OUT_L: inst->port_out_l = data; break;
        case PORT_OUT_R: inst->port_out_r = data; break;
        case PORT_MODE:  inst->port_mode  = data; break;
        case PORT_XFEED: inst->port_xfeed = data; break;
        default: break;
    }
}

static void jd10_activate(LADSPA_Handle h) {
    Jd10Inst *inst = (Jd10Inst *)h;
    for (int m = 0; m < NUM_MODES; ++m) {
        init_chain(&inst->chains[m], inst->sr, &PROFILES[m]);
    }
    inst->xfade_pos = 1.0;
}

static void jd10_run(LADSPA_Handle h, unsigned long n_samples) {
    Jd10Inst *inst = (Jd10Inst *)h;
    if (!inst->port_in_l || !inst->port_in_r || !inst->port_out_l || !inst->port_out_r || !n_samples)
        return;

    int target_mode = MODE_HIFI;
    if (inst->port_mode) {
        int m = (int)llround((double)*inst->port_mode);
        if (m < 0) m = 0;
        if (m >= NUM_MODES) m = NUM_MODES - 1;
        target_mode = m;
    }

    if (target_mode != inst->active_mode) {
        inst->prev_mode = inst->active_mode;
        inst->active_mode = target_mode;
        inst->xfade_pos = 0.0;
    }

    double xfeed_override = -1.0;
    if (inst->port_xfeed && *inst->port_xfeed >= 0.0f) {
        double v = (double)*inst->port_xfeed * 0.01;
        if (v > 1.0) v = 1.0;
        xfeed_override = v;
    }

    double xf_cur = (xfeed_override >= 0.0) ? xfeed_override : PROFILES[inst->active_mode].default_xfeed;
    update_xfeed_params(&inst->chains[inst->active_mode], xf_cur);

    /* Steady-state hot path (99.99% of blocks): ZMM 8-stage pipelined ASM! */
    if (inst->xfade_pos >= 1.0) {
        if (inst->active_mode == MODE_STOCK) {
            if (inst->port_out_l != inst->port_in_l)
                memcpy(inst->port_out_l, inst->port_in_l, n_samples * sizeof(float));
            if (inst->port_out_r != inst->port_in_r)
                memcpy(inst->port_out_r, inst->port_in_r, n_samples * sizeof(float));
            return;
        }
        jd10_process_block_asm(&inst->chains[inst->active_mode],
                               inst->port_in_l, inst->port_in_r,
                               inst->port_out_l, inst->port_out_r,
                               (size_t)n_samples);
        return;
    }

    /* 20 ms click-free crossfade path */
    double xf_prev = (xfeed_override >= 0.0) ? xfeed_override : PROFILES[inst->prev_mode].default_xfeed;
    update_xfeed_params(&inst->chains[inst->prev_mode], xf_prev);

    for (unsigned long i = 0; i < n_samples; ++i) {
        double xl = (double)inst->port_in_l[i];
        double xr = (double)inst->port_in_r[i];
        double yl, yr, pl, pr;
        process_sample_xfade(&inst->chains[inst->active_mode], inst->active_mode, xl, xr, &yl, &yr);
        process_sample_xfade(&inst->chains[inst->prev_mode], inst->prev_mode, xl, xr, &pl, &pr);

        double t = inst->xfade_pos;
        yl = pl * (1.0 - t) + yl * t;
        yr = pr * (1.0 - t) + yr * t;
        inst->xfade_pos += inst->xfade_step;
        if (inst->xfade_pos > 1.0) inst->xfade_pos = 1.0;

        if (inst->active_mode != MODE_STOCK) {
            yl = soft_limit_scalar(yl);
            yr = soft_limit_scalar(yr);
        }
        if (!isfinite(yl)) yl = 0.0;
        if (!isfinite(yr)) yr = 0.0;
        inst->port_out_l[i] = (float)yl;
        inst->port_out_r[i] = (float)yr;
    }
}

static void jd10_cleanup(LADSPA_Handle h) {
    free(h);
}

static const LADSPA_PortDescriptor port_descs[NUM_PORTS] = {
    LADSPA_PORT_INPUT  | LADSPA_PORT_AUDIO,
    LADSPA_PORT_INPUT  | LADSPA_PORT_AUDIO,
    LADSPA_PORT_OUTPUT | LADSPA_PORT_AUDIO,
    LADSPA_PORT_OUTPUT | LADSPA_PORT_AUDIO,
    LADSPA_PORT_INPUT  | LADSPA_PORT_CONTROL,
    LADSPA_PORT_INPUT  | LADSPA_PORT_CONTROL,
};

static const char *const port_names[NUM_PORTS] = {
    "Input L",
    "Input R",
    "Output L",
    "Output R",
    "Mode",
    "Crossfeed",
};

static const LADSPA_PortRangeHint port_hints[NUM_PORTS] = {
    { 0, 0.0f, 0.0f },
    { 0, 0.0f, 0.0f },
    { 0, 0.0f, 0.0f },
    { 0, 0.0f, 0.0f },
    { LADSPA_HINT_BOUNDED_BELOW | LADSPA_HINT_BOUNDED_ABOVE, 0.0f, 3.0f },
    { LADSPA_HINT_BOUNDED_BELOW | LADSPA_HINT_BOUNDED_ABOVE, -1.0f, 100.0f },
};

static const LADSPA_Descriptor plugin_desc = {
    .UniqueID = 9354102,
    .Label = "jd10_hifi_stereo",
    .Properties = LADSPA_PROPERTY_HARD_RT_CAPABLE,
    .Name = "FiiO JD10 Hi-Fi DSP (ZMM Pipelined AVX-512 ASM)",
    .Maker = "Native NASM AVX-512 ZMM + C23 PipeWire DSP",
    .Copyright = "MIT",
    .PortCount = NUM_PORTS,
    .PortDescriptors = port_descs,
    .PortNames = port_names,
    .PortRangeHints = port_hints,
    .ImplementationData = NULL,
    .instantiate = jd10_instantiate,
    .connect_port = jd10_connect_port,
    .activate = jd10_activate,
    .run = jd10_run,
    .run_adding = NULL,
    .set_run_adding_gain = NULL,
    .deactivate = NULL,
    .cleanup = jd10_cleanup,
};

const LADSPA_Descriptor *ladspa_descriptor(unsigned long index) {
    return (index == 0) ? &plugin_desc : NULL;
}
