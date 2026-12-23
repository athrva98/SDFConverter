cmake_minimum_required(VERSION 3.21)

project(SDFConverter VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(CTest)

option(SDF_BUILD_BENCHMARKS "Build the SDFConverter benchmark executable" ON)

add_subdirectory(SDFConverter)

if(BUILD_TESTING)
  add_subdirectory(tests)
endif()

if(SDF_BUILD_BENCHMARKS)
  add_subdirectory(bench)
endif()
