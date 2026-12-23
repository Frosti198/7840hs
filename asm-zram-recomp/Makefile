NASM   := nasm
LD     := ld
TARGET := asm-zram-recomp

.PHONY: all clean

all: $(TARGET)

asm_zram_recomp.o: asm_zram_recomp.asm
	$(NASM) -f elf64 -O2 $< -o $@

$(TARGET): asm_zram_recomp.o
	$(LD) --nostdlib --strip-all -z noseparate-code -z noexecstack $< -o $@

clean:
	rm -f asm_zram_recomp.o $(TARGET)
