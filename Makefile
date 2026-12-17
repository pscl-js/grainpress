CXX ?= c++
CXXFLAGS ?= -O3 -Wall -Wextra -Wpedantic
grainpress_kernel.so: kernel.cpp
	$(CXX) $(CXXFLAGS) -std=c++17 -fPIC -shared -o $@ $<
.PHONY: test
test: grainpress_kernel.so
	python3 -B -m unittest -v test_grainpress
