cmake_minimum_required(VERSION 3.22)
project(ttnn_wan_cpp CXX)

# A nanobind extension that runs Wan2.2 transformer pieces with direct ttnn C++ calls and takes and returns the
# Python ttnn.Tensor objects. It must use the same nanobind source, compiler and flags as tt-metal's own _ttnn
# module (clang++-20, -std=c++20, the nanobind checkout in tt-metal's .cpmcache), or the Tensor type is not shared.
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -march=x86-64-v3 -fvisibility=default -fvisibility-inlines-hidden -Wno-c++11-narrowing -ffp-contract=off")

set(Python_FIND_STRATEGY LOCATION)
find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
find_package(nanobind CONFIG REQUIRED)
find_package(TT-Metalium REQUIRED)
find_package(TT-NN REQUIRED)

nanobind_add_module(ttnn_wan_cpp NB_STATIC ttnn_wan_cpp.cpp wan_noise.cpp)
# torch.randn bit for bit needs the multiply-add fusion that torch's GCC build has; the rest of the module is built with it off
set_source_files_properties(wan_noise.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=fast")
target_link_libraries(ttnn_wan_cpp PRIVATE TT::Metalium TTNN::TTNN)
# some ttnn operation headers include device-operation headers that the build tree does not install
target_include_directories(ttnn_wan_cpp PRIVATE ${TTNN_SOURCE_INCLUDE})
