cmake_minimum_required(VERSION 3.16)
project(Nearwise VERSION 1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Header-only search library
add_library(nearwise INTERFACE)
add_library(nearwise::nearwise ALIAS nearwise)
target_include_directories(nearwise INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)

find_package(Threads REQUIRED)

if(MSVC)
  set(WARN /W4)
else()
  set(WARN -Wall -Wextra -Wpedantic)
endif()

add_executable(nearwise_server src/server.cpp)
target_include_directories(nearwise_server PRIVATE src third_party)
target_link_libraries(nearwise_server PRIVATE nearwise Threads::Threads)
if(WIN32)
  target_link_libraries(nearwise_server PRIVATE ws2_32)
endif()

add_executable(bench bench/bench.cpp)
target_link_libraries(bench PRIVATE nearwise)
target_compile_options(bench PRIVATE ${WARN})

add_executable(tests tests/tests.cpp)
target_include_directories(tests PRIVATE src)
target_link_libraries(tests PRIVATE nearwise)
target_compile_options(tests PRIVATE ${WARN})

enable_testing()
add_test(NAME unit COMMAND tests)
