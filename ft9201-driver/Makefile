CC := gcc
CFLAGS := -std=c11 -O2 -Wall -Wextra -Werror
LDFLAGS := -lusb-1.0

all: ft9201-ctl pam_ft_dual.so

ft9201-ctl: ft9201_ctl.c ft9201_usb.c ft9201.h ft9201_fw_all.h
	$(CC) $(CFLAGS) -o $@ ft9201_ctl.c ft9201_usb.c $(LDFLAGS)

pam_ft_dual.so: pam_ft_dual.c
	$(CC) $(CFLAGS) -fPIC -shared -o $@ pam_ft_dual.c -lpam -lsystemd

test_driver: test_driver.c ft9201_usb.c ft9201.h ft9201_fw_all.h
	$(CC) $(CFLAGS) -o $@ test_driver.c ft9201_usb.c $(LDFLAGS)

test_pam_dual: test_pam_dual.c pam_ft_dual.so
	$(CC) $(CFLAGS) -rdynamic -o $@ test_pam_dual.c -lsystemd -ldl

test: test_driver test_pam_dual
	./test_driver
	./test_pam_dual

clean:
	rm -f ft9201-ctl pam_ft_dual.so test_driver test_pam_dual

.PHONY: all test clean
