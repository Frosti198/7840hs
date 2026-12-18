NASM := nasm
LD := ld
CC := gcc

TARGET := asm-ls
INSTALL_PATH := $(HOME)/.local/bin/asm-ls

.PHONY: all clean test bench install

all: $(TARGET)

$(TARGET): asm_ls.o
	$(LD) --gc-sections -z noseparate-code -s -o $@ $<

asm_ls.o: asm_ls.asm
	$(NASM) -f elf64 -o $@ $<

bench_ls: bench_ls.c
	$(CC) -O2 -Wall -Wextra -o $@ $<

test: $(TARGET)
	python3 test_suite.py

bench: $(TARGET) bench_ls
	./bench_ls

install: $(TARGET)
	install -Dm755 $(TARGET) $(INSTALL_PATH)

clean:
	rm -f $(TARGET) asm_ls.o bench_ls
