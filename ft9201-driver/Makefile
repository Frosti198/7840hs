CC := gcc
CFLAGS := -std=c11 -O2 -Wall -Wextra -Werror
LDFLAGS := -lusb-1.0

all: ft9201-ctl

ft9201-ctl: ft9201_ctl.c ft9201_usb.c ft9201.h ft9201_fw_all.h
	$(CC) $(CFLAGS) -o $@ ft9201_ctl.c ft9201_usb.c $(LDFLAGS)

test_driver: test_driver.c ft9201_usb.c ft9201.h ft9201_fw_all.h
	$(CC) $(CFLAGS) -o $@ test_driver.c ft9201_usb.c $(LDFLAGS)

test: test_driver
	./test_driver

clean:
	rm -f ft9201-ctl test_driver

.PHONY: all test clean
