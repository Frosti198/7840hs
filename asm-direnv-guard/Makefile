NASM := nasm
LD := ld

TARGET := asm-direnv-guard
INSTALL_PATH := $(HOME)/.local/bin/asm-direnv-guard

.PHONY: all clean install

all: $(TARGET)

$(TARGET): asm_direnv_guard.o
	$(LD) --gc-sections -z noseparate-code -z noexecstack -s -o $@ $<

asm_direnv_guard.o: asm_direnv_guard.asm
	$(NASM) -f elf64 -o $@ $<

install: $(TARGET)
	install -Dm755 $(TARGET) $(INSTALL_PATH)

clean:
	rm -f $(TARGET) asm_direnv_guard.o
