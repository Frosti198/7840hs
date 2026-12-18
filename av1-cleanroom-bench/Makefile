CC      := gcc
NASM    := nasm
CFLAGS_REF := -std=c23 -O2 -fno-tree-vectorize -Wall -Wextra
CFLAGS_OPT := -std=c23 -O3 -march=native -funroll-loops -Wall -Wextra
LDFLAGS := -pthread

all: av1_bench

av1_ref.o: av1_ref.c av1_kernels.h
	$(CC) $(CFLAGS_REF) -c av1_ref.c -o $@

av1_c23.o: av1_c23.c av1_kernels.h
	$(CC) $(CFLAGS_OPT) -c av1_c23.c -o $@

av1_avx512.o: av1_avx512.asm
	$(NASM) -f elf64 av1_avx512.asm -o $@

bench.o: bench.c av1_kernels.h
	$(CC) $(CFLAGS_OPT) -c bench.c -o $@

av1_bench: av1_ref.o av1_c23.o av1_avx512.o bench.o
	$(CC) $(CFLAGS_OPT) $^ -o $@ $(LDFLAGS)

clean:
	rm -f *.o av1_bench test_4k.ivf
