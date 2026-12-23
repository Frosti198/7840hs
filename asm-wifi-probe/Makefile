NASM := nasm
LD   := ld

all: asm-wifi-probe

asm-wifi-probe: asm_wifi_probe.asm
	$(NASM) -f elf64 $< -o asm_wifi_probe.o
	$(LD) -s -n --gc-sections -o $@ asm_wifi_probe.o
	rm -f asm_wifi_probe.o

install: asm-wifi-probe
	install -m 0755 asm-wifi-probe $(HOME)/.local/bin/asm-wifi-probe

clean:
	rm -f asm-wifi-probe asm_wifi_probe.o

.PHONY: all install clean
