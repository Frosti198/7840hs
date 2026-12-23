NASM := nasm
LD := ld
CC := gcc
PREFIX := $(HOME)/.local/bin
TARGET := asm-sysinfo

.PHONY: all install test bench clean

all: $(TARGET)

asm_sysinfo.o: asm_sysinfo.asm
	$(NASM) -f elf64 -O2 -o $@ $<

$(TARGET): asm_sysinfo.o
	$(LD) --gc-sections --nostdlib --strip-all -z noseparate-code -o $@ $<

install: $(TARGET)
	install -Dm755 $(TARGET) $(PREFIX)/$(TARGET)
	ln -sf $(PREFIX)/$(TARGET) $(PREFIX)/asm-ps
	ln -sf $(PREFIX)/$(TARGET) $(PREFIX)/asm-free
	ln -sf $(PREFIX)/$(TARGET) $(PREFIX)/asm-df

test: install
	python3 test_suite.py

bench: install
	python3 bench.py

clean:
	rm -f $(TARGET) asm_sysinfo.o
