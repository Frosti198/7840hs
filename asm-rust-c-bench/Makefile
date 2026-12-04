CC       ?= gcc
CFLAGS   := -O3 -march=znver4 -Wall -Wextra -std=gnu11
NASM     := nasm
NASMFLAGS:= -f elf64
RUSTC    := rustc
RUSTFLAGS:= --edition=2021 --crate-type=staticlib -C opt-level=3 -C target-cpu=znver4

TARGET   := bench_runner
OBJS     := bench_main.o kernels_c.o kernels_asm.o libkernels_rust.a

.PHONY: all run disasm clean

all: $(TARGET)

kernels_asm.o: kernels_asm.asm
	$(NASM) $(NASMFLAGS) -o $@ $<

kernels_c.o: kernels_c.c
	$(CC) $(CFLAGS) -c -o $@ $<

bench_main.o: bench_main.c
	$(CC) $(CFLAGS) -c -o $@ $<

libkernels_rust.a: kernels_rust.rs
	$(RUSTC) $(RUSTFLAGS) -o $@ $<

$(TARGET): $(OBJS)
	$(CC) $(CFLAGS) -o $@ bench_main.o kernels_c.o kernels_asm.o libkernels_rust.a -lm -lpthread -ldl

run: $(TARGET)
	./$(TARGET)

disasm: $(TARGET)
	@echo "=== C (c_compact_ws) ==="
	objdump -d -M intel kernels_c.o | awk '/<c_compact_ws>:/,/^$$/' | head -n 45
	@echo "=== Rust (rust_compact_ws) ==="
	objdump -d -M intel $(TARGET) | awk '/<rust_compact_ws>:/,/^$$/' | head -n 45
	@echo "=== ASM (asm_compact_ws) ==="
	objdump -d -M intel kernels_asm.o | awk '/<asm_compact_ws>:/,/^$$/' | head -n 45
	@echo "=== C (c_lut64_xor_alias vs c_lut64_xor_restrict) ==="
	objdump -d -M intel kernels_c.o | awk '/<c_lut64_xor_alias>:/,/^$$/' | head -n 40
	objdump -d -M intel kernels_c.o | awk '/<c_lut64_xor_restrict>:/,/^$$/' | head -n 40
	@echo "=== ASM (asm_lut64_xor) ==="
	objdump -d -M intel kernels_asm.o | awk '/<asm_lut64_xor>:/,/^$$/' | head -n 45
	@echo "=== C (c_aosoa_step) vs Rust (rust_aosoa_step) vs ASM (asm_aosoa_step) ==="
	objdump -d -M intel kernels_c.o | awk '/<c_aosoa_step>:/,/^$$/' | head -n 35
	objdump -d -M intel $(TARGET) | awk '/<rust_aosoa_step>:/,/^$$/' | head -n 40
	objdump -d -M intel kernels_asm.o | awk '/<asm_aosoa_step>:/,/^$$/' | head -n 35

clean:
	rm -f $(TARGET) *.o *.a
