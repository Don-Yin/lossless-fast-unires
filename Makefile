ARCH ?= cascadelake
NVCC ?= nvcc
CUDA_ARCH ?= sm_70
CUDA ?= $(shell command -v $(NVCC) >/dev/null && echo 1 || echo 0)
OUT := lossless_fast_unires/_native
CPU := $(addprefix $(OUT)/,atlas_r2.so atlas_v4.so grid_ops.so admm_base.so admm_cg.so slice_lanes.so)
FLAGS := -std=c++17 -O3 -march=$(ARCH) -ffp-contract=off -fopenmp -shared -fPIC

.PHONY: all cpu cuda purge
all: cpu
ifeq ($(CUDA),1)
all: cuda
endif
cpu: $(CPU)
cuda: $(OUT)/gpu_unires.so
$(OUT):
	mkdir -p $@
$(CPU): | $(OUT)
$(OUT)/atlas_v4.so: native/atlas_v4.cpp native/atlas_halo.cpp
	$(CXX) $(FLAGS) $< -o $@
$(OUT)/atlas_r2.so: native/atlas_r2.cpp native/atlas_smooth.cpp
	$(CXX) $(FLAGS) -DATLAS_R2 $^ -o $@
$(OUT)/grid_ops.so $(OUT)/admm_cg.so: $(OUT)/%.so: native/%.cpp native/push_plan.hpp native/affine.hpp
	$(CXX) $(FLAGS) -mprefer-vector-width=512 $< -o $@
$(OUT)/admm_base.so: native/admm_base.cpp native/profile_conv.cpp
	$(CXX) $(FLAGS) -mprefer-vector-width=512 -fno-math-errno $^ -o $@
$(OUT)/slice_lanes.so: native/slice_lanes.cpp
	$(CXX) $(FLAGS) $< -o $@
$(OUT)/gpu_unires.so: native/gpu_unires.cu native/entropy_lut.inc | $(OUT)
	$(NVCC) -arch=$(CUDA_ARCH) -O3 --fmad=false -shared -Xcompiler -fPIC $< -o $@
purge:
	rm -f $(CPU) $(OUT)/gpu_unires.so
