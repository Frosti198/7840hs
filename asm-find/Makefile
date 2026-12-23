NASM := nasm
LD   := ld
DST  := $(HOME)/.local/bin/asm-find

.PHONY: all install clean

all: asm-find

asm_find.o: asm_find.asm
	$(NASM) -f elf64 asm_find.asm -o $@

asm-find: asm_find.o
	$(LD) -s --gc-sections -z noseparate-code -z noexecstack $< -o $@

install: asm-find
	install -Dm755 asm-find $(DST)

clean:
	rm -f asm_find.o asm-find
