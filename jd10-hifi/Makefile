CC     := gcc
NASM   := nasm
CFLAGS := -std=c23 -O3 -march=native -fPIC -Wall -Wextra
SO_LOCAL := libjd10_hifi_ladspa.so
SO_DST   := $(HOME)/.local/lib/ladspa/libjd10_hifi_ladspa.so

.PHONY: all install clean

all: $(SO_LOCAL) test_jd10_hifi

jd10_dsp_avx512.o: jd10_dsp_avx512.asm
	$(NASM) -f elf64 jd10_dsp_avx512.asm -o $@

jd10_hifi_ladspa.o: jd10_hifi_ladspa.c
	$(CC) $(CFLAGS) -c jd10_hifi_ladspa.c -o $@

$(SO_LOCAL): jd10_hifi_ladspa.o jd10_dsp_avx512.o
	$(CC) -shared -Wl,-z,noexecstack $^ -lm -o $@

install: $(SO_LOCAL)
	install -Dm755 $(SO_LOCAL) $(SO_DST)

test_jd10_hifi: test_jd10_hifi.c
	$(CC) -O2 -Wall -Wextra test_jd10_hifi.c -ldl -lm -o $@

clean:
	rm -f *.o $(SO_LOCAL) test_jd10_hifi
