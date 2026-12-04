NASM    := nasm
CC      := gcc
PREFIX  := $(HOME)/.local/bin
TARGET  := noctalia-bt-guardian

CFLAGS  := -std=gnu23 -O2 -flto -ffunction-sections -fdata-sections \
           -fno-unwind-tables -fno-asynchronous-unwind-tables \
           -Wall -Wextra -Werror
LDFLAGS := -lsystemd -Wl,--gc-sections -Wl,-z,noexecstack -s

.PHONY: all install test verify clean

all: $(TARGET)

sys_fast.o: sys_fast.asm
	$(NASM) -f elf64 -O2 $< -o $@

$(TARGET): bt_guardian.c sys_fast.o
	$(CC) $(CFLAGS) bt_guardian.c sys_fast.o -o $@ $(LDFLAGS)

install: $(TARGET)
	install -Dm755 $(TARGET) $(PREFIX)/$(TARGET)

test: install
	python3 test_suite.py

verify: test

clean:
	rm -f sys_fast.o $(TARGET)
