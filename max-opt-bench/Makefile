RUSTC ?= rustc

all: bench_runner

kernels_asm.o: kernels_asm.asm
	nasm -f elf64 -O3 kernels_asm.asm -o kernels_asm.o

kernels_c.o: kernels_c.c
	gcc -std=c23 -O3 -march=native -ffast-math -funroll-loops -c kernels_c.c -o kernels_c.o

libkernels_rust.a: kernels_rust.rs
	$(RUSTC) --crate-type=staticlib --edition=2024 -C opt-level=3 -C target-cpu=native -C lto=fat -C codegen-units=1 kernels_rust.rs -o libkernels_rust.a

bench_runner: bench_main.c kernels_asm.o kernels_c.o libkernels_rust.a
	gcc -std=c23 -O3 -march=native bench_main.c kernels_asm.o kernels_c.o libkernels_rust.a -lpthread -lm -o bench_runner

run: bench_runner
	./bench_runner

clean:
	rm -f *.o *.a bench_runner
