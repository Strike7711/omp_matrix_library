cmake_minimum_required(VERSION 3.16)
project(omp_matrix_library LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenMP REQUIRED)

add_executable(demo examples/demo.cpp)
target_include_directories(demo PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(demo PRIVATE OpenMP::OpenMP_CXX)

add_executable(benchmark src/benchmark.cpp)
target_include_directories(benchmark PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(benchmark PRIVATE OpenMP::OpenMP_CXX)

if(MSVC)
    target_compile_options(demo PRIVATE /W4)
    target_compile_options(benchmark PRIVATE /W4)
else()
    target_compile_options(demo PRIVATE -Wall -Wextra -Wpedantic)
    target_compile_options(benchmark PRIVATE -Wall -Wextra -Wpedantic)
endif()
