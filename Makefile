CXX = c++
MPICXX = mpicxx
CXXFLAGS = -O3 -std=c++17 -Wall -Wextra -Wpedantic
OMPFLAGS = -fopenmp
CPPFLAGS =
LDFLAGS =

.PHONY: all local clean test
all: local build/poisson_mpi build/poisson_hybrid
local: build/poisson_seq build/poisson_omp build/test_core

build:
	mkdir -p build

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
	$(RM) build/poisson_seq build/poisson_omp build/poisson_mpi build/poisson_hybrid build/test_core
