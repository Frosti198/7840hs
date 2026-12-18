NASM := nasm
LD   := ld
DST  := $(HOME)/.local/bin/asm-menu

.PHONY: all install clean

all: asm-menu

font_data.inc: font_gen.py
	python3 font_gen.py font_data.inc

asm_menu.o: asm_menu.asm font_data.inc
	$(NASM) -f elf64 asm_menu.asm -o $@

asm-menu: asm_menu.o
	$(LD) -s --gc-sections -z noseparate-code -z noexecstack $< -o $@

install: asm-menu
	install -Dm755 asm-menu $(DST)

clean:
	rm -f asm_menu.o asm-menu font_data.inc
