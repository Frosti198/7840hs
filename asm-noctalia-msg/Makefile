NASM     := nasm
LD       := ld
CC       := gcc
PREFIX   := $(HOME)/.local/bin
TARGET   := noctalia-msg
BENCH    := bench_ipc

.PHONY: all install verify test bench clean

all: $(TARGET) $(BENCH)

noctalia_msg.o: noctalia_msg.asm
	$(NASM) -f elf64 -O2 $< -o $@

$(TARGET): noctalia_msg.o
	$(LD) --nostdlib --strip-all -z noseparate-code $< -o $@

$(BENCH): bench_ipc.c
	$(CC) -O3 -Wall -Wextra $< -o $@

install: $(TARGET)
	install -Dm755 $(TARGET) $(PREFIX)/$(TARGET)

test: install $(BENCH)
	python3 test_suite.py

verify: test

bench: install $(BENCH)
	./$(BENCH)

clean:
	rm -f noctalia_msg.o $(TARGET) $(BENCH)
