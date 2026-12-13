cmake_minimum_required(VERSION 3.24)

if(NOT DEFINED TORSION_VERSION)
  set(TORSION_VERSION 0.0.0)
endif()

project(torsion_native VERSION ${TORSION_VERSION} LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(TORSION_CUDA "Build the CUDA backend" OFF) # unused until M2

add_library(torsion_native STATIC core/version.cpp)
target_include_directories(torsion_native PUBLIC include)
target_compile_definitions(torsion_native PRIVATE TORSION_VERSION_STRING="${TORSION_VERSION}")

install(TARGETS torsion_native ARCHIVE DESTINATION lib)
