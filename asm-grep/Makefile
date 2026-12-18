NASM := nasm
LD   := ld
DST  := $(HOME)/.local/bin/asm-grep

all: asm-grep

asm_grep.o: asm_grep.asm
	$(NASM) -f elf64 asm_grep.asm -o $@

asm-grep: asm_grep.o
	$(LD) -s --gc-sections -z noexecstack $< -o $@

install: asm-grep
	install -Dm755 asm-grep $(DST)

clean:
	rm -f asm_grep.o asm-grep
