NATIVE_DIRS := \
	asm-bt-guardian \
	asm-clip \
	asm-fetch \
	asm-niri-game-mode \
	asm-niri-msg \
	asm-noctalia-msg \
	asm-prompt \
	asm-rust-c-bench \
	ds4-clone-pro \
	ft9201-driver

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
		asm-niri-game-mode/test_suite.py \
		asm-niri-msg/test_suite.py \
		asm-noctalia-msg/test_suite.py \
		asm-prompt/test_suite.py \
		ds4-clone-pro/test_suite.py
	@echo "==> Smoke checking compiled binaries"
	@./asm-fetch/asm-fetch --pipe >/dev/null
	@./asm-prompt/asm-prompt --left --no-newline >/dev/null
	@test -x ./asm-niri-msg/niri-msg
	@test -x ./asm-niri-game-mode/niri-game-mode
	@test -x ./asm-noctalia-msg/noctalia-msg
	@test -x ./asm-clip/asm-clip
	@test -x ./asm-bt-guardian/noctalia-bt-guardian
	@test -x ./ds4-clone-pro/ds4-clone-tune
	@test -x ./asm-rust-c-bench/bench_runner
	@test -x ./ft9201-driver/ft9201-ctl
	@test -f ./ft9201-driver/pam_ft_dual.so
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
