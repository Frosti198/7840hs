NASM   := nasm
LD     := ld
PREFIX := $(HOME)/.local/bin
TARGET := asm-clip

.PHONY: all install test verify clean

all: $(TARGET)

asm_clip.o: asm_clip.asm
	$(NASM) -f elf64 -O2 $< -o $@

$(TARGET): asm_clip.o
	$(LD) --nostdlib --strip-all -z noseparate-code -z noexecstack $< -o $@

install: $(TARGET)
	install -Dm755 $(TARGET) $(PREFIX)/$(TARGET)

test: all install
	python3 test_suite.py

verify: test

clean:
	rm -f asm_clip.o $(TARGET)
