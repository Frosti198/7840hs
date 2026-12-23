NASM := nasm
LD := ld

TARGET := niri-cast-privacy
INSTALL_PATH := $(HOME)/.local/bin/niri-cast-privacy
BACKUP_PATH := $(HOME)/.local/bin/niri-cast-privacy.bak

.PHONY: all clean install

all: $(TARGET)

$(TARGET): niri_cast_privacy.o
	$(LD) --gc-sections -z noseparate-code -s -o $@ $<

niri_cast_privacy.o: niri_cast_privacy.asm
	$(NASM) -f elf64 -o $@ $<

install: $(TARGET)
	@if [ -f "$(INSTALL_PATH)" ] && [ ! -f "$(BACKUP_PATH)" ]; then \
		cp -a "$(INSTALL_PATH)" "$(BACKUP_PATH)"; \
	fi
	install -Dm755 $(TARGET) $(INSTALL_PATH)

clean:
	rm -f $(TARGET) niri_cast_privacy.o
