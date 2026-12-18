HIPCC   := /opt/rocm/bin/hipcc
OBJDUMP := /opt/rocm/lib/llvm/bin/llvm-objdump
ARCH    := gfx1103
CXXFLAGS := --offload-arch=$(ARCH) -O3 -std=c++20 -Wall -Wextra
LDFLAGS  := -L/opt/rocm/lib -lrocblas -lpthread

TARGET := rdna3_gemm_bench

.PHONY: all isa run clean

all: $(TARGET)

$(TARGET): bench_main.cpp kernels_wmma.hpp telemetry.hpp
	$(HIPCC) $(CXXFLAGS) bench_main.cpp -o $@ $(LDFLAGS)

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
	rm -f $(TARGET) kernels_$(ARCH).s kernels_$(ARCH).hsaco
