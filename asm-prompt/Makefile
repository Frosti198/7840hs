NASM := nasm
LD := ld
CC := gcc

TARGET := asm-prompt
INSTALL_PATH := $(HOME)/.local/bin/asm-prompt

.PHONY: all clean test bench install

all: $(TARGET)

$(TARGET): asm_prompt.o
	$(LD) --gc-sections -z noseparate-code -s -o $@ $<

asm_prompt.o: asm_prompt.asm
	$(NASM) -f elf64 -o $@ $<

bench_prompt: bench_prompt.c
	$(CC) -O2 -Wall -Wextra -o $@ $<

test: $(TARGET)
	python3 test_suite.py

bench: $(TARGET) bench_prompt
	./bench_prompt

install: $(TARGET)
	install -Dm755 $(TARGET) $(INSTALL_PATH)

clean:
	rm -f $(TARGET) asm_prompt.o bench_prompt
