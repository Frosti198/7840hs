NASM := nasm
LD := ld

TARGET := llm-launch
INSTALL_PATH := $(HOME)/.local/bin/llm-launch
BACKUP_PATH := $(HOME)/.local/bin/llm-launch.bak

.PHONY: all clean install

all: $(TARGET)

$(TARGET): llm_launch.o
	$(LD) --gc-sections -z noseparate-code -s -o $@ $<

llm_launch.o: llm_launch.asm
	$(NASM) -f elf64 -o $@ $<

install: $(TARGET)
	@if [ -f "$(INSTALL_PATH)" ] && [ ! -f "$(BACKUP_PATH)" ]; then \
		cp -a "$(INSTALL_PATH)" "$(BACKUP_PATH)"; \
	fi
	install -Dm755 $(TARGET) $(INSTALL_PATH)

clean:
	rm -f $(TARGET) llm_launch.o
