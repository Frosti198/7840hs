NASM := nasm
CC := gcc
CFLAGS := -O3 -march=znver4 -Wall -Wextra
LIBS := -lzstd -llz4

.PHONY: all run dict clean

all: bench_zram

shuffle_avx512.o: shuffle_avx512.asm
	$(NASM) -f elf64 -o $@ $<

bench_zram: bench_zram.c shuffle_avx512.o
	$(CC) $(CFLAGS) -o $@ $^ $(LIBS)

zram_ram.dict: bench_zram
	@rm -rf /tmp/zram_train && mkdir -p /tmp/zram_train
	./bench_zram --dump-train /tmp/zram_train
	zstd --train --maxdict=32768 /tmp/zram_train/*.bin -o zram_ram.dict 2>/dev/null
	@rm -rf /tmp/zram_train

run: bench_zram zram_ram.dict
	./bench_zram zram_ram.dict

clean:
	rm -f shuffle_avx512.o bench_zram zram_ram.dict
