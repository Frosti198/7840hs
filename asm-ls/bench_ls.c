#define _POSIX_C_SOURCE 200809L
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

static void bench(const char *label, char *const argv[], int iters) {
    double *t = malloc((size_t)iters * sizeof(double));
    int devnull = open("/dev/null", O_WRONLY);
    for (int i = 0; i < iters; i++) {
        double t0 = now_ms();
        pid_t pid = fork();
        if (pid == 0) {
            dup2(devnull, STDOUT_FILENO);
            dup2(devnull, STDERR_FILENO);
            execv(argv[0], argv);
            _exit(127);
        }
        int status = 0;
        waitpid(pid, &status, 0);
        t[i] = now_ms() - t0;
    }
    close(devnull);
    qsort(t, (size_t)iters, sizeof(double), cmp_double);
    double sum = 0;
    for (int i = 0; i < iters; i++) sum += t[i];
    printf("%-34s min=%6.3f ms  p50=%6.3f ms  avg=%6.3f ms  p95=%6.3f ms\n",
           label, t[0], t[iters / 2], sum / iters, t[(iters * 95) / 100]);
    free(t);
}

int main(void) {
    char *eza_home[] = {"/usr/bin/eza", "--icons", "--group-directories-first", "-1", "/home/erolox", NULL};
    char *asm_home[] = {"./asm-ls", "--icons", "--group-directories-first", "-1", "/home/erolox", NULL};
    char *eza_bin[]  = {"/usr/bin/eza", "--icons", "--group-directories-first", "-1", "/usr/bin", NULL};
    char *asm_bin[]  = {"./asm-ls", "--icons", "--group-directories-first", "-1", "/usr/bin", NULL};

    bench("eza    on ~        (93 entries)", eza_home, 25);
    bench("asm-ls on ~        (93 entries)", asm_home, 25);
    bench("eza    on /usr/bin (4633 entries)", eza_bin, 15);
    bench("asm-ls on /usr/bin (4633 entries)", asm_bin, 25);
    return 0;
}
