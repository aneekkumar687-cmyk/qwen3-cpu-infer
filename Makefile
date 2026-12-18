CXX      := g++
CXXFLAGS := -std=c++20 -O3 -Wall -Wextra -Wpedantic -Iinclude

CORE_SRCS := src/gguf.cpp src/tokenizer.cpp src/model.cpp src/backend_scalar.cpp src/engine.cpp
CORE_OBJS := $(CORE_SRCS:.cpp=.o)

.PHONY: all test clean

all: cpuinfer

%.o: %.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

cpuinfer: $(CORE_OBJS) src/main.o
	$(CXX) $(CXXFLAGS) $^ -o $@

test_suite: $(CORE_OBJS) tests/test_suite.o
	$(CXX) $(CXXFLAGS) $^ -o $@

test: test_suite
	./test_suite

clean:
	rm -f $(CORE_OBJS) src/main.o tests/test_suite.o cpuinfer test_suite
