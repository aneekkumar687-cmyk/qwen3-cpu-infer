cmake_minimum_required(VERSION 3.20)
project(qwen3_cpu_infer VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_library(infer_core
  src/gguf.cpp
  src/tokenizer.cpp
  src/model.cpp
  src/backend_scalar.cpp
  src/engine.cpp
)

target_include_directories(infer_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

if(MSVC)
  target_compile_options(infer_core PRIVATE /W4 /O2)
else()
  target_compile_options(infer_core PRIVATE -Wall -Wextra -Wpedantic)
  target_compile_options(infer_core PRIVATE $<$<CONFIG:Release>:-O3 -march=native>)
endif()

add_executable(cpuinfer src/main.cpp)
target_link_libraries(cpuinfer PRIVATE infer_core)

enable_testing()
add_executable(test_suite tests/test_suite.cpp)
target_link_libraries(test_suite PRIVATE infer_core)
add_test(NAME infer_unit_tests COMMAND test_suite)
