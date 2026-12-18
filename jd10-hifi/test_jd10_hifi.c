#define _POSIX_C_SOURCE 200809L
#include "/home/erolox/Games/fast-dpdfnet-ladspa/include/ladspa.h"
#include <dlfcn.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static double measure_gain_db(const LADSPA_Descriptor *d, LADSPA_Handle h, float mode, double freq) {
    float in_l[512], in_r[512], out_l[512], out_r[512];
    float xf = -1.0f;
    d->connect_port(h, 0, in_l);
    d->connect_port(h, 1, in_r);
    d->connect_port(h, 2, out_l);
    d->connect_port(h, 3, out_r);
    d->connect_port(h, 4, &mode);
    d->connect_port(h, 5, &xf);

    double e_in = 0.0, e_out = 0.0;
    for (int blk = 0; blk < 20; ++blk) {
        for (int i = 0; i < 512; ++i) {
            double t = (double)(blk * 512 + i) / 48000.0;
            float s = 0.25f * sinf((float)(2.0 * 3.14159265358979323846 * freq * t));
            in_l[i] = s;
            in_r[i] = s;
        }
        d->run(h, 512);
        if (blk >= 10) {
            for (int i = 0; i < 512; ++i) {
                e_in += (double)in_l[i] * in_l[i];
                e_out += (double)out_l[i] * out_l[i];
            }
        }
    }
    return 10.0 * log10((e_out + 1e-18) / (e_in + 1e-18));
}

int main(void) {
    void *lib = dlopen("/home/erolox/.local/lib/ladspa/libjd10_hifi_ladspa.so", RTLD_NOW);
    if (!lib) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
    LADSPA_Descriptor_Function fn = (LADSPA_Descriptor_Function)dlsym(lib, "ladspa_descriptor");
    const LADSPA_Descriptor *d = fn(0);
    printf("Loaded: %s (%s)\n", d->Label, d->Name);

    LADSPA_Handle h = d->instantiate(d, 48000);
    d->activate(h);

    const char *names[4] = { "stock", "hifi", "stage", "bass" };
    const double freqs[5] = { 50.0, 210.0, 1000.0, 6800.0, 12500.0 };
    printf("Mode  |   50Hz |  210Hz |  1kHz  |  6.8kHz | 12.5kHz\n");
    for (int m = 0; m < 4; ++m) {
        printf("%-5s |", names[m]);
        for (int f = 0; f < 5; ++f) {
            double g = measure_gain_db(d, h, (float)m, freqs[f]);
            printf(" %+5.1fdB|", g);
        }
        printf("\n");
    }

    float in_l[512], in_r[512], out_l[512], out_r[512], mode = 1.0f, xf = -1.0f;
    d->connect_port(h, 0, in_l); d->connect_port(h, 1, in_r);
    d->connect_port(h, 2, out_l); d->connect_port(h, 3, out_r);
    d->connect_port(h, 4, &mode); d->connect_port(h, 5, &xf);

    /* 1. Normal music benchmark (-6 dBFS, hifi mode, 10.0s @ 48 kHz) */
    for (int i = 0; i < 512; ++i) { in_l[i] = 0.5f * sinf(i * 0.05f); in_r[i] = 0.5f * cosf(i * 0.05f); }
    for (int w = 0; w < 20; ++w) d->run(h, 512); /* warmup + finish crossfade */

    double t0 = now_sec();
    for (int blk = 0; blk < 938; ++blk) d->run(h, 512);
    double dt_norm = now_sec() - t0;
    printf("Normal (-6 dBFS, hifi)  10.0s @ 48kHz: %5.2f ms -> %4.0fx real-time\n",
           dt_norm * 1000.0, 10.0 / dt_norm);

    /* 2. Overload limiter benchmark (+6 dBFS, bass mode, 10.0s @ 48 kHz) */
    mode = 3.0f;
    for (int i = 0; i < 512; ++i) { in_l[i] = 2.0f * sinf(i * 0.05f); in_r[i] = 2.0f * cosf(i * 0.05f); }
    for (int w = 0; w < 20; ++w) d->run(h, 512);

    t0 = now_sec();
    float peak = 0.0f;
    int nans = 0;
    for (int blk = 0; blk < 938; ++blk) {
        d->run(h, 512);
        for (int i = 0; i < 512; ++i) {
            if (!isfinite(out_l[i]) || !isfinite(out_r[i])) nans++;
            if (fabsf(out_l[i]) > peak) peak = fabsf(out_l[i]);
            if (fabsf(out_r[i]) > peak) peak = fabsf(out_r[i]);
        }
    }
    double dt_over = now_sec() - t0;
    printf("Overload (+6 dBFS, bass) 10.0s @ 48kHz: %5.2f ms -> %4.0fx real-time | Peak=%.4f (<=0.97) | NaNs=%d\n",
           dt_over * 1000.0, 10.0 / dt_over, peak, nans);

    d->cleanup(h);
    dlclose(lib);
    return (nans == 0 && peak <= 0.98f) ? 0 : 1;
}
