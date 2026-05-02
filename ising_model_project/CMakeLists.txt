cmake_minimum_required(VERSION 3.10)

set(CMAKE_C_COMPILER "/opt/homebrew/opt/llvm/bin/clang") # use clang for openmp support
set(CMAKE_CXX_COMPILER "/opt/homebrew/opt/llvm/bin/clang++")

project(Assignment01)

set(CMAKE_CXX_STANDARD 17)
find_package(OpenMP REQUIRED)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -g ${OpenMP_CXX_FLAGS}") # adds debug flag and openmp flag

# Common library
add_library(common
    common/utils.cpp
)
target_include_directories(common PUBLIC ${CMAKE_SOURCE_DIR})

# Debug
add_executable(debug debug/main.cpp)
target_link_libraries(debug common)

# Task 1
add_executable(t1_s1 task1/subtask1/main.cpp)
target_link_libraries(t1_s1 common)

add_executable(t1_s2 task1/subtask2/main.cpp)
target_link_libraries(t1_s2 common)

add_executable(t1_s3 task1/subtask3/main.cpp)
target_link_libraries(t1_s3 common)

add_executable(t1_s4 task1/subtask4/main.cpp)
target_link_libraries(t1_s4 common)

add_executable(t1_s5 task1/subtask5/main.cpp)
target_link_libraries(t1_s5 common)

# ...

# Task 2
add_executable(t2_s1 task2/subtask1/main.cpp)
target_link_libraries(t2_s1 common)

add_executable(t2_s2 task2/subtask2/main.cpp)
target_link_libraries(t2_s2 common)

# ...