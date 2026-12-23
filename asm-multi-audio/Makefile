TARGET := asm-multi-audio
DST    := $(HOME)/.local/bin/multi-audio-ctl

all: $(TARGET)

asm_multi_audio.o: asm_multi_audio.asm
	nasm -f elf64 -O2 $< -o $@

$(TARGET): asm_multi_audio.o
	ld --nostdlib --strip-all -z noseparate-code -z noexecstack $< -o $@

install: $(TARGET)
	@if [ -f $(DST) ] && head -n1 $(DST) 2>/dev/null | grep -q python; then \
		cp -a $(DST) $(DST).py.bak; \
	fi
	install -Dm755 $(TARGET) $(DST)

clean:
	rm -f asm_multi_audio.o $(TARGET)
