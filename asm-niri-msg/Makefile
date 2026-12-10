NASM := nasm
LD := ld
CC := gcc

TARGET := niri-msg
INSTALL_PATH := $(HOME)/.local/bin/niri-msg

.PHONY: all clean test bench install

all: $(TARGET)

$(TARGET): niri_msg.o
	$(LD) --gc-sections -z noseparate-code -s -o $@ $<

niri_msg.o: niri_msg.asm
	$(NASM) -f elf64 -o $@ $<

bench_niri_msg: bench_niri_msg.c
	$(CC) -O2 -Wall -Wextra -o $@ $<

test: $(TARGET)
	python3 test_suite.py

bench: $(TARGET) bench_niri_msg
	./bench_niri_msg

install: $(TARGET)
	install -Dm755 $(TARGET) $(INSTALL_PATH)

clean:
	rm -f $(TARGET) niri_msg.o bench_niri_msg
