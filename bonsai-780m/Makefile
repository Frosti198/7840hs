HIPCC   := /opt/rocm/bin/hipcc
ARCH    := gfx1103
CXXFLAGS := --offload-arch=$(ARCH) -O3 -std=c++20 -march=znver4 -Wall -Wextra -Isrc
LDFLAGS := --offload-arch=$(ARCH) -O3

TARGET  := bonsai-780m
BUILD   := build

CPP_SRCS := src/gguf.cpp src/tokenizer.cpp src/engine.cpp src/server.cpp src/main.cpp
HIP_SRCS := src/kernels_ptq1.hip src/kernels_ops.hip
HDRS     := src/model_meta.hpp src/gguf.hpp src/tokenizer.hpp src/kernels.hpp src/engine.hpp src/server.hpp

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
	$(HIPCC) $(CXXFLAGS) -x hip -c $< -o $@

$(TARGET): $(OBJS)
	$(HIPCC) $(LDFLAGS) $^ -o $@

clean:
	rm -rf $(BUILD) $(TARGET)
