cmake_minimum_required(VERSION 3.24)

if(NOT DEFINED TORSION_VERSION)
  set(TORSION_VERSION 0.0.0)
endif()

# TORSION_VERSION is numeric (project(VERSION) rejects pre-release suffixes);
# TORSION_VERSION_FULL carries the complete Cargo version string.
if(NOT DEFINED TORSION_VERSION_FULL)
  set(TORSION_VERSION_FULL ${TORSION_VERSION})
endif()

project(torsion_native VERSION ${TORSION_VERSION} LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(TORSION_CUDA "Build the CUDA plugin (torsion_cuda shared library)" OFF)
set(TORSION_CUDA_ARCHS "native" CACHE STRING "CUDA architectures for torsion_cuda (CMake syntax)")

add_library(torsion_native STATIC core/version.cpp core/error.cpp core/registry.cpp core/toy_engine.cpp core/ple_hash.cpp)
target_include_directories(torsion_native PUBLIC include)
target_compile_definitions(torsion_native PRIVATE TORSION_VERSION_STRING="${TORSION_VERSION_FULL}")

install(TARGETS torsion_native ARCHIVE DESTINATION lib)

if(TORSION_CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  set(CMAKE_CUDA_ARCHITECTURES ${TORSION_CUDA_ARCHS})
  enable_language(CUDA)
  find_package(CUDAToolkit 12.8 REQUIRED)

  # core/error.cpp gives the plugin its own torsion_last_error (exported: TORSION_BUILDING_PLUGIN).
  add_library(torsion_cuda SHARED
    cuda/plugin.cu
    engines/qwen35/qwen35_cuda.cu
    engines/qwen4exp/qwen4exp_cuda.cu
    core/error.cpp)
  # qwen4exp reproduces llama.cpp's -use_fast_math arithmetic (ruling PF5); qwen35's TU stays untouched.
  set_source_files_properties(engines/qwen4exp/qwen4exp_cuda.cu PROPERTIES
    COMPILE_OPTIONS "--use_fast_math")
  target_include_directories(torsion_cuda PRIVATE include cuda core)
  target_compile_definitions(torsion_cuda PRIVATE TORSION_BUILDING_PLUGIN)
  # nvcc flags of the port source (qwen-coder-kernel 8461273, CMakeLists.txt): the CMake defaults of its Release
  # build (MSVC: -Xcompiler="-O2 -Ob2" -DNDEBUG; nvcc optimizes device code at -O3 by default) plus
  #   --generate-line-info -Xcompiler=/EHsc
  # and no separable compilation. Cargo's debug builds use RelWithDebInfo, which changes only host flags
  # (-Zi -O2 -Ob1 / -O2 -g), so device code is the same in both profiles.
  target_compile_options(torsion_cuda PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--generate-line-info>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>>:-Xcompiler=/EHsc>)
  target_link_libraries(torsion_cuda PRIVATE CUDA::cudart_static CUDA::cublas)
  set_target_properties(torsion_cuda PROPERTIES
    CUDA_VISIBILITY_PRESET hidden
    CXX_VISIBILITY_PRESET hidden
    CUDA_SEPARABLE_COMPILATION OFF)

  install(TARGETS torsion_cuda RUNTIME DESTINATION bin LIBRARY DESTINATION lib)
endif()
