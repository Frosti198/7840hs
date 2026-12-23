NASM := nasm
LD := ld

CTL_TARGET := camera-snapshot-ctl
WAIT_TARGET := camera-snapshot-wait
BIN_DIR := $(HOME)/.local/bin

.PHONY: all clean install

all: $(CTL_TARGET) $(WAIT_TARGET)

$(CTL_TARGET): camera_snapshot_ctl.o
	$(LD) --gc-sections -z noseparate-code -s -o $@ $<

$(WAIT_TARGET): camera_snapshot_wait.o
	$(LD) --gc-sections -z noseparate-code -s -o $@ $<

camera_snapshot_ctl.o: camera_snapshot_ctl.asm
	$(NASM) -f elf64 -o $@ $<

camera_snapshot_wait.o: camera_snapshot_wait.asm
	$(NASM) -f elf64 -o $@ $<

install: all
	@if [ -f "$(BIN_DIR)/$(CTL_TARGET)" ] && [ ! -f "$(BIN_DIR)/$(CTL_TARGET).bak" ]; then \
		cp -a "$(BIN_DIR)/$(CTL_TARGET)" "$(BIN_DIR)/$(CTL_TARGET).bak"; \
	fi
	@if [ -f "$(BIN_DIR)/$(WAIT_TARGET)" ] && [ ! -f "$(BIN_DIR)/$(WAIT_TARGET).bak" ]; then \
		cp -a "$(BIN_DIR)/$(WAIT_TARGET)" "$(BIN_DIR)/$(WAIT_TARGET).bak"; \
	fi
	install -Dm755 $(CTL_TARGET) $(BIN_DIR)/$(CTL_TARGET)
	install -Dm755 $(WAIT_TARGET) $(BIN_DIR)/$(WAIT_TARGET)

clean:
	rm -f $(CTL_TARGET) $(WAIT_TARGET) camera_snapshot_ctl.o camera_snapshot_wait.o
