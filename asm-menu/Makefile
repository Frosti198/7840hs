NASM := nasm
CC   := gcc
DST  := $(HOME)/.local/bin/asm-menu

.PHONY: all install clean

all: asm-menu

font_data.inc: font_gen.py
	python3 font_gen.py font_data.inc

asm_menu.o: asm_menu.asm font_data.inc
	$(NASM) -f elf64 asm_menu.asm -o $@

png_thumb.o: png_thumb.c
	$(CC) -O3 -march=native -Wall -Wextra -c png_thumb.c -o $@

asm-menu: asm_menu.o png_thumb.o
	$(CC) -O3 -no-pie -s -Wl,--gc-sections -Wl,-z,noexecstack asm_menu.o png_thumb.o -lpng16 -o $@

install: asm-menu
	install -Dm755 asm-menu $(DST)

clean:
	rm -f asm_menu.o png_thumb.o asm-menu font_data.inc
