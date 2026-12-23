NASM := nasm
LD   := ld
DST  := $(HOME)/.local/bin/asm-du

.PHONY: all install clean

all: asm-du

asm_du.o: asm_du.asm
	$(NASM) -f elf64 asm_du.asm -o $@

asm-du: asm_du.o
	$(LD) -s --gc-sections -z noseparate-code -z noexecstack $< -o $@

install: asm-du
	install -Dm755 asm-du $(DST)

clean:
	rm -f asm_du.o asm-du
