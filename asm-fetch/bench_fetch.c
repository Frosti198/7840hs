#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <fcntl.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

extern char **environ;

#define WARMUP_ITERS 5
#define BENCH_ITERS 50

typedef struct {
    double min_ms;
    double p50_ms;
    double avg_ms;
    double p95_ms;
} stats_t;

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static double now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

static int run_once(const char *path, char *const argv[], int devnull_fd, double *out_ms) {
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_adddup2(&fa, devnull_fd, STDOUT_FILENO);
    posix_spawn_file_actions_adddup2(&fa, devnull_fd, STDERR_FILENO);

    pid_t pid = 0;
    double t0 = now_ns();
    int rc = posix_spawn(&pid, path, &fa, NULL, argv, environ);
    int status = 0;
    if (rc == 0) {
        while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {
        }
    }
    double t1 = now_ns();
    posix_spawn_file_actions_destroy(&fa);

    if (rc != 0 || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        return -1;
    }
    *out_ms = (t1 - t0) / 1e6;
    return 0;
}

static stats_t bench_target(const char *label, const char *path, char *const argv[], int devnull_fd) {
    double samples[BENCH_ITERS];
    for (int i = 0; i < WARMUP_ITERS; ++i) {
        double dummy = 0.0;
        if (run_once(path, argv, devnull_fd, &dummy) != 0) {
            fprintf(stderr, "Warmup failed for %s\n", label);
            exit(1);
        }
    }
    double sum = 0.0;
    for (int i = 0; i < BENCH_ITERS; ++i) {
        if (run_once(path, argv, devnull_fd, &samples[i]) != 0) {
            fprintf(stderr, "Iteration %d failed for %s\n", i, label);
            exit(1);
        }
        sum += samples[i];
    }
    qsort(samples, BENCH_ITERS, sizeof(double), cmp_double);
    stats_t st;
    st.min_ms = samples[0];
    st.p50_ms = 0.5 * (samples[BENCH_ITERS / 2 - 1] + samples[BENCH_ITERS / 2]);
    st.avg_ms = sum / BENCH_ITERS;
    st.p95_ms = samples[(size_t)((BENCH_ITERS - 1) * 0.95)];
    return st;
}

static long file_size_bytes(const char *path) {
    struct stat st;
    return (stat(path, &st) == 0) ? (long)st.st_size : -1;
}

int main(void) {
    int devnull_fd = open("/dev/null", O_WRONLY);
    if (devnull_fd < 0) {
        perror("open /dev/null");
        return 1;
    }

    const char *ff_bin = "/usr/bin/fastfetch";
    char *const ff_argv[] = {"fastfetch", "--pipe", NULL};

    const char *asm_bin = "/home/erolox/.local/bin/asm-fetch";
    char *const asm_pipe_argv[] = {"asm-fetch", "--pipe", NULL};
    char *const asm_color_argv[] = {"asm-fetch", "--color", NULL};

    const char *fish_bin = "/usr/bin/fish";
    char *const fish_argv[] = {"fish", "-i", "-c", "fish_greeting", NULL};

    stats_t s_ff = bench_target("fastfetch --pipe", ff_bin, ff_argv, devnull_fd);
    stats_t s_asm_pipe = bench_target("asm-fetch --pipe", asm_bin, asm_pipe_argv, devnull_fd);
    stats_t s_asm_color = bench_target("asm-fetch --color", asm_bin, asm_color_argv, devnull_fd);
    stats_t s_fish = bench_target("fish -i (greeting)", fish_bin, fish_argv, devnull_fd);
    close(devnull_fd);

    long sz_ff = file_size_bytes(ff_bin);
    long sz_asm = file_size_bytes(asm_bin);

    printf("%-28s %10s %10s %10s %10s %12s\n",
           "Variant (50 iters)", "Min (ms)", "P50 (ms)", "Avg (ms)", "P95 (ms)", "Size (B)");
    printf("-------------------------------------------------------------------------------------\n");
    printf("%-28s %10.3f %10.3f %10.3f %10.3f %12ld\n",
           "/usr/bin/fastfetch --pipe", s_ff.min_ms, s_ff.p50_ms, s_ff.avg_ms, s_ff.p95_ms, sz_ff);
    printf("%-28s %10.3f %10.3f %10.3f %10.3f %12ld\n",
           "asm-fetch --pipe (NASM)", s_asm_pipe.min_ms, s_asm_pipe.p50_ms, s_asm_pipe.avg_ms, s_asm_pipe.p95_ms, sz_asm);
    printf("%-28s %10.3f %10.3f %10.3f %10.3f %12ld\n",
           "asm-fetch --color (NASM)", s_asm_color.min_ms, s_asm_color.p50_ms, s_asm_color.avg_ms, s_asm_color.p95_ms, sz_asm);
    printf("%-28s %10.3f %10.3f %10.3f %10.3f %12s\n",
           "fish -i -c fish_greeting", s_fish.min_ms, s_fish.p50_ms, s_fish.avg_ms, s_fish.p95_ms, "-");
    printf("-------------------------------------------------------------------------------------\n");
    printf("Speedup vs fastfetch (--pipe):  %.1fx (P50) | %.1fx (Avg)\n",
           s_ff.p50_ms / s_asm_pipe.p50_ms, s_ff.avg_ms / s_asm_pipe.avg_ms);
    printf("Speedup vs fastfetch (--color): %.1fx (P50) | %.1fx (Avg)\n",
           s_ff.p50_ms / s_asm_color.p50_ms, s_ff.avg_ms / s_asm_color.avg_ms);
    printf("Binary size reduction:          %.0fx (%ld B vs %ld B)\n",
           (double)sz_ff / (double)sz_asm, sz_asm, sz_ff);

    return 0;
}
