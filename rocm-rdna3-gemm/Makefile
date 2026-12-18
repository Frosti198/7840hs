HIPCC   := /opt/rocm/bin/hipcc
OBJDUMP := /opt/rocm/lib/llvm/bin/llvm-objdump
ARCH    := gfx1103
CXXFLAGS := --offload-arch=$(ARCH) -O3 -std=c++20 -Wall -Wextra
LDFLAGS  := -L/opt/rocm/lib -lrocblas -lpthread

TARGET   := rdna3_gemm_bench
SHIM_SO  := librocblas_780m_wmma.so
TEST_BIN := test_preload
LIB_DST  := $(HOME)/.local/lib/$(SHIM_SO)
BIN_DST  := $(HOME)/.local/bin/rocm-780m-fast

.PHONY: all isa run install clean

all: $(TARGET) $(SHIM_SO) $(TEST_BIN)

$(TARGET): bench_main.cpp kernels_wmma.hpp telemetry.hpp
	$(HIPCC) $(CXXFLAGS) bench_main.cpp -o $@ $(LDFLAGS)

$(SHIM_SO): rocblas_780m_preload.cpp preload_kernels.hpp
	$(HIPCC) $(CXXFLAGS) -fPIC -shared rocblas_780m_preload.cpp -o $@ -ldl

$(TEST_BIN): test_preload.cpp
	$(HIPCC) $(CXXFLAGS) test_preload.cpp -o $@ $(LDFLAGS)

install: $(SHIM_SO)
	install -Dm755 $(SHIM_SO) $(LIB_DST)
	@mkdir -p $(dir $(BIN_DST))
	@printf '#!/usr/bin/env bash\nexport LD_PRELOAD="%s$${LD_PRELOAD:+:$$LD_PRELOAD}"\nexec "$$@"\n' "$(LIB_DST)" > $(BIN_DST)
	@chmod 755 $(BIN_DST)
	@echo "Installed $(LIB_DST) and $(BIN_DST)"

isa: bench_main.cpp kernels_wmma.hpp
	$(HIPCC) --offload-arch=$(ARCH) -O3 -std=c++20 --genco -x hip -c bench_main.cpp -o kernels_$(ARCH).hsaco 2>/dev/null || \
	$(HIPCC) --offload-arch=$(ARCH) -O3 -std=c++20 -S --cuda-device-only bench_main.cpp -o kernels_$(ARCH).s
	@if [ -f kernels_$(ARCH).s ]; then \
		echo "=== RDNA 3 ($(ARCH)) ISA SUMMARY ==="; \
		grep -E '^\.amdhsa_next_free_vgpr|^\.amdhsa_private_segment_fixed_size|^[a-zA-Z0-9_]+:' kernels_$(ARCH).s | grep -E 'k0_|k1_|k2_|k3_|k4_|next_free_vgpr|private_segment_fixed_size' | head -n 40; \
		echo "--- Instruction counts ---"; \
		printf "v_wmma_f32_16x16x16_f16 : %d\n" $$(grep -c 'v_wmma_f32_16x16x16_f16' kernels_$(ARCH).s); \
		printf "v_wmma_i32_16x16x16_iu8 : %d\n" $$(grep -c 'v_wmma_i32_16x16x16_iu8' kernels_$(ARCH).s); \
		printf "v_dual_fmac_f32         : %d\n" $$(grep -c 'v_dual_fmac_f32' kernels_$(ARCH).s); \
		printf "ds_load_b128            : %d\n" $$(grep -c 'ds_load_b128' kernels_$(ARCH).s); \
		printf "global_load_b128        : %d\n" $$(grep -c 'global_load_b128' kernels_$(ARCH).s); \
	fi

run: $(TARGET)
	./$(TARGET)

clean:
	rm -f $(TARGET) $(SHIM_SO) $(TEST_BIN) kernels_$(ARCH).s kernels_$(ARCH).hsaco
