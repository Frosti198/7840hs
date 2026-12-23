NASM := nasm
LD := ld
TARGET := asm-sleep-guard
SRC := asm_sleep_guard.asm
OBJ := asm_sleep_guard.o

.PHONY: all clean install-clean

all: $(TARGET)

$(OBJ): $(SRC)
	$(NASM) -f elf64 -O2 $< -o $@

$(TARGET): $(OBJ)
	$(LD) --nostdlib --strip-all -z noseparate-code -z noexecstack $< -o $@

clean:
	rm -f $(OBJ) $(TARGET)

# Run as root: sudo make -C /home/erolox/Проекты/7840hs/asm-sleep-guard install-clean
install-clean: $(TARGET)
	@echo "=== [1/4] Removing amd-debug-tools and its unused Python dependencies ==="
	@if pacman -Q amd-debug-tools >/dev/null 2>&1; then \
		pacman -Rns --noconfirm amd-debug-tools; \
	else \
		echo "amd-debug-tools already removed."; \
	fi
	@echo "=== [2/4] Removing old bash sleep/wakeup hooks ==="
	@systemctl disable --now disable-spurious-wakeup.service 2>/dev/null || true
	@rm -f /etc/systemd/system/disable-spurious-wakeup.service
	@rm -f /etc/systemd/system-sleep/50-phoenix-sleep-guard.sh
	@rm -f /home/erolox/Games/apply-sleep-fix.sh
	@echo "=== [3/4] Installing zero-libc asm-sleep-guard ==="
	install -Dm755 $(TARGET) /usr/local/sbin/$(TARGET)
	mkdir -p /etc/systemd/system-sleep
	ln -sf /usr/local/sbin/$(TARGET) /etc/systemd/system-sleep/50-asm-sleep-guard
	@echo "=== [4/4] Enabling asm-sleep-guard-boot.service ==="
	printf '[Unit]\nDescription=Disable spurious ACPI wakeup sources via asm-sleep-guard\nAfter=multi-user.target\n\n[Service]\nType=oneshot\nExecStart=/usr/local/sbin/asm-sleep-guard boot\nRemainAfterExit=yes\n\n[Install]\nWantedBy=multi-user.target\n' > /etc/systemd/system/asm-sleep-guard-boot.service
	systemctl daemon-reload
	systemctl enable --now asm-sleep-guard-boot.service
	@echo "=== DONE! Status: ==="
	/usr/local/sbin/$(TARGET) status
