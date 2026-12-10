NASM := nasm
LD := ld
CC := gcc

TARGET := niri-game-mode
INSTALL_PATH := $(HOME)/.local/bin/niri-game-mode

.PHONY: all clean test bench install

all: $(TARGET)

$(TARGET): niri_game_mode.o
	$(LD) --gc-sections -z noseparate-code -s -o $@ $<

niri_game_mode.o: niri_game_mode.asm
	$(NASM) -f elf64 -o $@ $<

bench_game_mode: bench_game_mode.c
	$(CC) -O2 -Wall -Wextra -o $@ $<

test: $(TARGET)
	python3 test_suite.py

bench: $(TARGET) bench_game_mode
	./bench_game_mode

install: $(TARGET)
	install -Dm755 $(TARGET) $(INSTALL_PATH)

clean:
	rm -f $(TARGET) niri_game_mode.o bench_game_mode
