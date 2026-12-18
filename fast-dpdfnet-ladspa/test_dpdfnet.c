#define _POSIX_C_SOURCE 200809L
#include <dlfcn.h>
#include "ladspa.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int main(void) {
    void *lib = dlopen("/home/erolox/.local/lib/ladspa/libfast_dpdfnet_ladspa.so", RTLD_NOW);
    if (!lib) {
        fprintf(stderr, "dlopen failed: %s\n", dlerror());
        return 1;
    }
    LADSPA_Descriptor_Function fn = (LADSPA_Descriptor_Function)dlsym(lib, "ladspa_descriptor");
    const LADSPA_Descriptor *desc = fn(0);
    printf("Loaded LADSPA: %s (%s)\n", desc->Label, desc->Name);

    LADSPA_Handle h = desc->instantiate(desc, 16000);
    if (!h) {
        fprintf(stderr, "instantiate failed\n");
        return 1;
    }
    desc->activate(h);

    /* 2 seconds of synthetic noisy speech (16 kHz = 32000 samples) in 160-sample blocks */
    const int total = 32000;
    float in[160], out[160], mix = 100.0f;
    desc->connect_port(h, 0, in);
    desc->connect_port(h, 1, out);
    desc->connect_port(h, 2, &mix);

    /* Warmup 10 frames */
    for (int f = 0; f < 10; ++f) {
        for (int i = 0; i < 160; ++i) in[i] = 0.05f * sinf((float)(f * 160 + i) * 0.1f);
        desc->run(h, 160);
    }

    double t0 = now_sec();
    int nan_cnt = 0;
    double rms_in = 0.0, rms_out = 0.0;
    for (int f = 0; f < total / 160; ++f) {
        for (int i = 0; i < 160; ++i) {
            /* Pure broadband white-ish noise -> should be strongly attenuated! */
            float n = ((float)((f * 160 + i) * 1103515245 + 12345 & 0x7FFF) / 16384.0f - 1.0f) * 0.15f;
            in[i] = n;
            rms_in += (double)n * (double)n;
        }
        desc->run(h, 160);
        for (int i = 0; i < 160; ++i) {
            if (!isfinite(out[i])) nan_cnt++;
            rms_out += (double)out[i] * (double)out[i];
        }
    }
    double dt = now_sec() - t0;
    double rtf = dt / 2.0;
    double atten_db = 10.0 * log10((rms_out + 1e-12) / (rms_in + 1e-12));

    printf("Processed 2.0s (200 frames x 10ms) in %.2f ms -> RTF=%.4f (%.1fx real-time)\n",
           dt * 1000.0, rtf, 1.0 / rtf);
    printf("Noise attenuation: %.1f dB | NaNs: %d\n", atten_db, nan_cnt);

    desc->cleanup(h);
    dlclose(lib);
    return (nan_cnt == 0) ? 0 : 1;
}
