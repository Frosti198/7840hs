NASM := nasm
LD   := ld

all: asm-idle

asm-idle: asm_idle.asm
	$(NASM) -f elf64 $< -o asm_idle.o
	$(LD) -s -n --gc-sections -o $@ asm_idle.o
	rm -f asm_idle.o

install: asm-idle
	install -m 0755 asm-idle $(HOME)/.local/bin/asm-idle

clean:
	rm -f asm-idle asm_idle.o

.PHONY: all install clean
