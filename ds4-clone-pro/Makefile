NASM     := nasm
LD       := ld
PREFIX   := $(HOME)/.local/bin
TARGET   := ds4-clone-tune

.PHONY: all install-user install-root test verify clean

all: $(TARGET)

ds4_clone_tune.o: ds4_clone_tune.asm
	$(NASM) -f elf64 -O2 $< -o $@

$(TARGET): ds4_clone_tune.o
	$(LD) --nostdlib --strip-all -z noseparate-code $< -o $@

install-user: $(TARGET)
	install -Dm755 $(TARGET) $(PREFIX)/$(TARGET)

install-root: $(TARGET)
	pkexec $(CURDIR)/install_root.sh

test: install-user
	python3 test_suite.py

verify: test

clean:
	rm -f ds4_clone_tune.o $(TARGET)
