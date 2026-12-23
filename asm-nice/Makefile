NASM   := nasm
LD     := ld
TARGET := asm-nice

.PHONY: all rules clean

all: $(TARGET)

asm_nice.o: asm_nice.asm
	$(NASM) -f elf64 -O2 $< -o $@

$(TARGET): asm_nice.o
	$(LD) --nostdlib --strip-all -z noseparate-code -z noexecstack $< -o $@

rules:
	python3 compile_rules.py --input /etc/ananicy.d --output $(HOME)/.config/asm-nice.bin

clean:
	rm -f asm_nice.o $(TARGET)
