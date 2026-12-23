NASM    := nasm
LD      := ld
LDFLAGS := --gc-sections -z noseparate-code -z noexecstack -s
BINDIR  := $(HOME)/.local/bin

TARGET   := asm-fs
SYMLINKS := asm-rm asm-mkdir asm-mv asm-cp asm-touch

.PHONY: all install clean

all: $(TARGET)

asm_fs.o: asm_fs.asm
	$(NASM) -f elf64 -o $@ $<

$(TARGET): asm_fs.o
	$(LD) $(LDFLAGS) -o $@ $<

install: all
	install -Dm755 $(TARGET) $(BINDIR)/$(TARGET)
	@for s in $(SYMLINKS); do \
		ln -sf $(TARGET) $(BINDIR)/$$s; \
	done

clean:
	rm -f *.o $(TARGET)
