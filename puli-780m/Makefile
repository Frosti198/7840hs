HIPCC    := /opt/rocm/bin/hipcc
ARCH     := gfx1103
CXXFLAGS := --offload-arch=$(ARCH) -O3 -std=c++20 -march=znver4 -Wall -Wextra -Wno-unused-parameter -Isrc
HIPFLAGS := $(CXXFLAGS) -fno-math-errno -ffp-contract=fast -funsafe-math-optimizations -fgpu-flush-denormals-to-zero -fgpu-approx-transcendentals
LDFLAGS  := --offload-arch=$(ARCH) -O3 -lpthread

TARGET   := puli-780m
BUILD    := build

CPP_SRCS := src/safetensors.cpp src/tokenizer.cpp src/dflash2.cpp src/eagle_drafter.cpp src/engine.cpp src/server.cpp src/main.cpp
HIP_SRCS := src/kernels_puli.hip src/dflash2_kernels.hip src/eagle_kernels.hip
HDRS     := src/safetensors.hpp src/tokenizer.hpp src/kernels_puli.hpp src/dflash2.hpp src/eagle_drafter.hpp src/engine.hpp src/server.hpp

OBJS := $(patsubst src/%.cpp,$(BUILD)/%.o,$(CPP_SRCS)) \
        $(patsubst src/%.hip,$(BUILD)/%.o,$(HIP_SRCS))

.PHONY: all install clean

all: $(TARGET)

install: $(TARGET)
	install -Dm755 $(TARGET) $(HOME)/.local/bin/$(TARGET)
	@echo "Installed $(HOME)/.local/bin/$(TARGET)"

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/%.o: src/%.cpp $(HDRS) | $(BUILD)
	$(HIPCC) $(CXXFLAGS) -c $< -o $@

$(BUILD)/%.o: src/%.hip $(HDRS) | $(BUILD)
	$(HIPCC) $(HIPFLAGS) -x hip -c $< -o $@

$(TARGET): $(OBJS)
	$(HIPCC) $(LDFLAGS) $^ -o $@

clean:
	rm -rf $(BUILD) $(TARGET)
