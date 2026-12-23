NASM := nasm
LD := ld

TARGET := jd10-mode
INSTALL_PATH := $(HOME)/.local/bin/jd10-mode
BACKUP_PATH := $(HOME)/.local/bin/jd10-mode.bak

.PHONY: all clean install

all: $(TARGET)

$(TARGET): jd10_mode.o
	$(LD) --gc-sections -z noseparate-code -s -o $@ $<

jd10_mode.o: jd10_mode.asm
	$(NASM) -f elf64 -o $@ $<

install: $(TARGET)
	@if [ -f "$(INSTALL_PATH)" ] && [ ! -f "$(BACKUP_PATH)" ]; then \
		cp -a "$(INSTALL_PATH)" "$(BACKUP_PATH)"; \
	fi
	install -Dm755 $(TARGET) $(INSTALL_PATH)

clean:
	rm -f $(TARGET) jd10_mode.o
