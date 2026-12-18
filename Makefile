NATIVE_DIRS := \
	asm-bt-guardian \
	asm-clip \
	asm-fetch \
	asm-grep \
	asm-ls \
	asm-menu \
	asm-niri-game-mode \
	asm-niri-msg \
	asm-noctalia-msg \
	asm-prompt \
	asm-rust-c-bench \
	av1-cleanroom-bench \
	ds4-clone-pro \
	ft9201-driver \
	jd10-hifi \
	max-opt-bench \
	zram-bench-opt

.PHONY: all test clean bundle

all:
	@for dir in $(NATIVE_DIRS); do \
		echo "==> Building $$dir"; \
		$(MAKE) -C "$$dir" all || exit $$?; \
	done

test: all
	@echo "==> Running ft9201-driver unit tests"
	@$(MAKE) -C ft9201-driver test
	@echo "==> Checking Python test suites syntax"
	@python3 -m py_compile \
		asm-bt-guardian/test_suite.py \
		asm-clip/test_suite.py \
		asm-fetch/test_suite.py \
		asm-ls/test_suite.py \
		asm-niri-game-mode/test_suite.py \
		asm-niri-msg/test_suite.py \
		asm-noctalia-msg/test_suite.py \
		asm-prompt/test_suite.py \
		ds4-clone-pro/test_suite.py
	@echo "==> Smoke checking compiled binaries"
	@./asm-fetch/asm-fetch --pipe >/dev/null
	@./asm-prompt/asm-prompt --left --no-newline >/dev/null
	@printf 'hello avx512\n' | ./asm-grep/asm-grep -i avx512 >/dev/null
	@./asm-ls/asm-ls . >/dev/null
	@test -x ./asm-niri-msg/niri-msg
	@test -x ./asm-niri-game-mode/niri-game-mode
	@test -x ./asm-noctalia-msg/noctalia-msg
	@test -x ./asm-clip/asm-clip
	@test -x ./asm-bt-guardian/noctalia-bt-guardian
	@test -x ./av1-cleanroom-bench/av1_bench
	@test -x ./ds4-clone-pro/ds4-clone-tune
	@test -x ./asm-rust-c-bench/bench_runner
	@test -x ./max-opt-bench/bench_runner
	@test -x ./ft9201-driver/ft9201-ctl
	@test -f ./ft9201-driver/pam_ft_dual.so
	@test -f ./jd10-hifi/libjd10_hifi_ladspa.so
	@test -x ./jd10-hifi/test_jd10_hifi
	@test -x ./zram-bench-opt/bench_zram
	@echo "ALL MONOREPO BUILD & SMOKE CHECKS PASSED"

bundle:
	@mkdir -p dist
	@git archive --format=tar.gz --prefix=7840hs/ HEAD -o dist/7840hs.tar.gz
	@echo "Created dist/7840hs.tar.gz"

clean:
	@for dir in $(NATIVE_DIRS); do \
		$(MAKE) -C "$$dir" clean; \
	done
	@rm -rf dist
