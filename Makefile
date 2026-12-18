CXX = c++
MPICXX = mpicxx
MPIEXEC = mpiexec
CXXFLAGS = -O3 -std=c++11 -Wall -Wextra -Wpedantic
ARCH = sm_60
HOST_COMP = mpicc
NVCC = nvcc
OMPFLAGS = -fopenmp
CPPFLAGS =
LDFLAGS =

.DELETE_ON_ERROR:
.PHONY: all local clean test test-gpu cuda stage4
all: local build/poisson_mpi build/poisson_hybrid
local: build/poisson_seq build/poisson_omp build/test_core

build:
	mkdir -p build

cuda: build/poisson_cuda

stage4: cuda build/reference build/profile_seq build/profile_omp build/poisson_mpi build/poisson_hybrid build/cores build/compare build/summary

build/reference: stage1/submission/poisson_seq.cpp | build
	$(CXX) $(CXXFLAGS) $< -o $@

build/profile build/cores build/summary: build/%: stage4/%.cpp | build
	$(CXX) $(CXXFLAGS) $< -o $@

build/profile_%.cpp: stage1/submission/poisson_%.cpp build/profile | build
	./build/profile < $< > $@

build/profile_omp: build/profile_omp.cpp
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) $< -o $@

build/profile_seq: build/profile_seq.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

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

build/compare: tests/compare.cpp | build
	$(CXX) $(CXXFLAGS) $< -o $@

test: all build/compare
	./build/test_core
	./build/poisson_seq --solution build/ref.csv
	./build/poisson_omp --threads 4 --solution build/omp.csv
	./build/compare 80 80 build/ref.csv build/omp.csv
	$(MPIEXEC) -np 2 ./build/poisson_hybrid --threads 4 --solution build/hybrid.csv
	./build/compare 80 80 build/ref.csv build/hybrid.csv
	./build/poisson_seq --M 43 --N 37 --solution build/odd.csv
	$(MPIEXEC) -np 4 ./build/poisson_mpi --M 43 --N 37 --solution build/mpi.csv
	./build/compare 43 37 build/odd.csv build/mpi.csv

test-gpu: cuda build/reference build/compare
	./build/reference --solution build/reference.csv
	$(MPIEXEC) -np 1 ./build/poisson_cuda --solution build/gpu1.csv
	./build/compare 80 80 build/reference.csv build/gpu1.csv
	$(MPIEXEC) -np 2 ./build/poisson_cuda --solution build/gpu2.csv
	./build/compare 80 80 build/reference.csv build/gpu2.csv
	./build/reference --M 43 --N 37 --solution build/odd-reference.csv
	$(MPIEXEC) -np 2 ./build/poisson_cuda --M 43 --N 37 --solution build/odd-gpu.csv
	./build/compare 43 37 build/odd-reference.csv build/odd-gpu.csv

clean:
	$(RM) build/reference build/profile build/profile_seq build/profile_omp build/profile_seq.cpp build/profile_omp.cpp
	$(RM) build/cores build/compare build/summary build/ref.csv build/omp.csv build/hybrid.csv build/odd.csv build/mpi.csv
	$(RM) build/reference.csv build/gpu1.csv build/gpu2.csv build/odd-reference.csv build/odd-gpu.csv
	$(RM) build/poisson_cuda
	$(RM) build/poisson_seq build/poisson_omp build/poisson_mpi build/poisson_hybrid build/test_core
