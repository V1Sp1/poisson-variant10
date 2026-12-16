CXX = c++
MPICXX = mpicxx
CXXFLAGS = -O3 -std=c++11 -Wall -Wextra -Wpedantic
ARCH = sm_60
HOST_COMP = mpicc
NVCC = nvcc
OMPFLAGS = -fopenmp
CPPFLAGS =
LDFLAGS =

.PHONY: all local clean test cuda
all: local build/poisson_mpi build/poisson_hybrid
local: build/poisson_seq build/poisson_omp build/test_core

build:
	mkdir -p build

cuda: build/poisson_cuda

build/poisson_cuda: src/main.cpp src/solver.hpp src/gpu.cu Makefile | build
	$(NVCC) -ccbin $(HOST_COMP) -arch=$(ARCH) -std=c++11 -O3 -DUSE_MPI -DUSE_CUDA -DOMPI_SKIP_MPICXX $(CPPFLAGS) src/main.cpp src/gpu.cu -lstdc++ -lm $(LDFLAGS) -o $@

build/poisson_seq: src/main.cpp src/solver.hpp | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) src/main.cpp $(LDFLAGS) -o $@

build/poisson_omp: src/main.cpp src/solver.hpp | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(OMPFLAGS) src/main.cpp $(LDFLAGS) -o $@

build/poisson_mpi: src/main.cpp src/solver.hpp | build
	$(MPICXX) $(CPPFLAGS) $(CXXFLAGS) -DUSE_MPI src/main.cpp $(LDFLAGS) -o $@

build/poisson_hybrid: src/main.cpp src/solver.hpp | build
	$(MPICXX) $(CPPFLAGS) $(CXXFLAGS) $(OMPFLAGS) -DUSE_MPI src/main.cpp $(LDFLAGS) -o $@

build/test_core: tests/test_core.cpp src/solver.hpp | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) tests/test_core.cpp $(LDFLAGS) -o $@

test: all
	./build/test_core

clean:
	$(RM) build/poisson_cuda
	$(RM) build/poisson_seq build/poisson_omp build/poisson_mpi build/poisson_hybrid build/test_core
