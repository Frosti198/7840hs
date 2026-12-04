NASM     := nasm
LD       := ld
CC       := gcc
PREFIX   := $(HOME)/.local/bin
TARGET   := asm-fetch
BENCH    := bench_fetch

.PHONY: all install test verify bench clean

all: $(TARGET) $(BENCH)

asm_fetch.o: asm_fetch.asm
	$(NASM) -f elf64 -O2 $< -o $@

$(TARGET): asm_fetch.o
	$(LD) --nostdlib --strip-all -z noseparate-code $< -o $@

$(BENCH): bench_fetch.c
	$(CC) -O3 -Wall -Wextra $< -o $@

install: $(TARGET)
	install -Dm755 $(TARGET) $(PREFIX)/$(TARGET)

test: install $(BENCH)
	python3 test_suite.py

verify: test

bench: install $(BENCH)
	./$(BENCH)

clean:
	rm -f asm_fetch.o $(TARGET) $(BENCH)
