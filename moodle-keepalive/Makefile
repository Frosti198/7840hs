CC      := gcc
CFLAGS  := -Os -std=c11 -Wall -Wextra -flto -ffunction-sections -fdata-sections
LDFLAGS := -flto -Wl,--gc-sections -s -lcurl

all: moodle-keepalive

moodle-keepalive: moodle_keepalive.c
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS)

install: moodle-keepalive
	install -m 0755 moodle-keepalive $(HOME)/.local/bin/moodle-keepalive

clean:
	rm -f moodle-keepalive

.PHONY: all install clean
