NASM    := nasm
LD      := ld
LDFLAGS := --gc-sections -z noseparate-code -z noexecstack -s
BINDIR  := $(HOME)/.local/bin

TARGETS := asm-cat asm-head asm-tail

.PHONY: all install clean

all: $(TARGETS)

%.o: %.asm
	$(NASM) -f elf64 -o $@ $<

asm-cat: asm_cat.o
	$(LD) $(LDFLAGS) -o $@ $<

asm-head: asm_head.o
	$(LD) $(LDFLAGS) -o $@ $<

asm-tail: asm_tail.o
	$(LD) $(LDFLAGS) -o $@ $<

install: all
	install -Dm755 asm-cat $(BINDIR)/asm-cat
	install -Dm755 asm-head $(BINDIR)/asm-head
	install -Dm755 asm-tail $(BINDIR)/asm-tail

clean:
	rm -f *.o $(TARGETS)
