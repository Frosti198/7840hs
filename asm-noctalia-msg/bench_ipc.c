#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <fcntl.h>
#include <spawn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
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
    if (devnull_fd >= 0) {
        posix_spawn_file_actions_adddup2(&fa, devnull_fd, STDOUT_FILENO);
        posix_spawn_file_actions_adddup2(&fa, devnull_fd, STDERR_FILENO);
    }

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

static int verify_output_pipe(const char *path, char *const argv[], char *buf, size_t cap) {
    int pfd[2];
    if (pipe(pfd) != 0) return -1;

    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_addclose(&fa, pfd[0]);
    posix_spawn_file_actions_adddup2(&fa, pfd[1], STDOUT_FILENO);
    posix_spawn_file_actions_addclose(&fa, pfd[1]);

    pid_t pid = 0;
    int rc = posix_spawn(&pid, path, &fa, NULL, argv, environ);
    posix_spawn_file_actions_destroy(&fa);
    close(pfd[1]);
    if (rc != 0) {
        close(pfd[0]);
        return -1;
    }

    size_t total = 0;
    while (total + 1 < cap) {
        ssize_t n = read(pfd[0], buf + total, cap - 1 - total);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        total += (size_t)n;
    }
    buf[total] = '\0';
    close(pfd[0]);

    int status = 0;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {
    }
    return (WIFEXITED(status) && WEXITSTATUS(status) == 0) ? (int)total : -1;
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
    st.p50_ms = (BENCH_ITERS % 2 == 0)
                    ? 0.5 * (samples[BENCH_ITERS / 2 - 1] + samples[BENCH_ITERS / 2])
                    : samples[BENCH_ITERS / 2];
    st.avg_ms = sum / BENCH_ITERS;
    st.p95_ms = samples[(size_t)((BENCH_ITERS - 1) * 0.95)];
    return st;
}

static long file_size_bytes(const char *path) {
    struct stat st;
    if (stat(path, &st) != 0) return -1;
    return (long)st.st_size;
}

int main(void) {
    const char *sh_bin = "/bin/sh";
    char *const sh_argv[] = {"sh", "-c", "/usr/bin/noctalia msg bluetooth-status", NULL};

    const char *orig_bin = "/usr/bin/noctalia";
    char *const orig_argv[] = {"noctalia", "msg", "bluetooth-status", NULL};

    const char *asm_bin = "/home/erolox/.local/bin/noctalia-msg";
    char *const asm_argv[] = {"noctalia-msg", "bluetooth-status", NULL};

    char out_orig[256] = {0};
    char out_asm[256] = {0};
    int len_orig = verify_output_pipe(orig_bin, orig_argv, out_orig, sizeof(out_orig));
    int len_asm = verify_output_pipe(asm_bin, asm_argv, out_asm, sizeof(out_asm));

    if (len_orig <= 0 || len_asm <= 0 || strcmp(out_orig, out_asm) != 0) {
        fprintf(stderr, "Parity mismatch! orig='%s' (%d) vs asm='%s' (%d)\n",
                out_orig, len_orig, out_asm, len_asm);
        return 1;
    }
    printf("IPC output parity verified: '%.*s' (%d bytes)\n\n",
           len_asm > 0 && out_asm[len_asm - 1] == '\n' ? len_asm - 1 : len_asm,
           out_asm, len_asm);

    int devnull_fd = open("/dev/null", O_WRONLY);
    if (devnull_fd < 0) {
        perror("open /dev/null");
        return 1;
    }

    stats_t s_sh = bench_target("sh + noctalia msg", sh_bin, sh_argv, devnull_fd);
    stats_t s_orig = bench_target("noctalia msg", orig_bin, orig_argv, devnull_fd);
    stats_t s_asm = bench_target("noctalia-msg (NASM)", asm_bin, asm_argv, devnull_fd);
    close(devnull_fd);

    long sz_orig = file_size_bytes(orig_bin);
    long sz_asm = file_size_bytes(asm_bin);

    printf("%-28s %10s %10s %10s %10s %12s\n",
           "Variant (50 iters)", "Min (ms)", "P50 (ms)", "Avg (ms)", "P95 (ms)", "Size (B)");
    printf("-------------------------------------------------------------------------------------\n");
    printf("%-28s %10.3f %10.3f %10.3f %10.3f %12s\n",
           "/bin/sh -c \"noctalia msg\"", s_sh.min_ms, s_sh.p50_ms, s_sh.avg_ms, s_sh.p95_ms, "-");
    printf("%-28s %10.3f %10.3f %10.3f %10.3f %12ld\n",
           "/usr/bin/noctalia msg", s_orig.min_ms, s_orig.p50_ms, s_orig.avg_ms, s_orig.p95_ms, sz_orig);
    printf("%-28s %10.3f %10.3f %10.3f %10.3f %12ld\n",
           "noctalia-msg (NASM ELF64)", s_asm.min_ms, s_asm.p50_ms, s_asm.avg_ms, s_asm.p95_ms, sz_asm);
    printf("-------------------------------------------------------------------------------------\n");
    printf("Speedup vs old Niri hotkey (/bin/sh + noctalia msg): %.1fx (P50) | %.1fx (Avg)\n",
           s_sh.p50_ms / s_asm.p50_ms, s_sh.avg_ms / s_asm.avg_ms);
    printf("Speedup vs direct /usr/bin/noctalia msg:            %.1fx (P50) | %.1fx (Avg)\n",
           s_orig.p50_ms / s_asm.p50_ms, s_orig.avg_ms / s_asm.avg_ms);
    printf("Binary size reduction:                              %.0fx (%ld B vs %ld B)\n",
           (double)sz_orig / (double)sz_asm, sz_asm, sz_orig);

    return 0;
}
