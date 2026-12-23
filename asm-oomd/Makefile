NASM   := nasm
LD     := ld
TARGET := asm-oomd

.PHONY: all clean

all: $(TARGET)

asm_oomd.o: asm_oomd.asm
	$(NASM) -f elf64 -O2 $< -o $@

$(TARGET): asm_oomd.o
	$(LD) --nostdlib --strip-all -z noseparate-code -z noexecstack $< -o $@

clean:
	rm -f asm_oomd.o $(TARGET)
